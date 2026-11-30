"""Live hybrid features for the wide candidate ranker."""

from pathlib import Path
from threading import RLock

import json
import numpy as np
import torch

from common import zscore
from query_parser import parse_query
from search_engine import KEEP_AFTER_LAYER2, WEIGHTS, EmbeddingModels, SearchEngine


_ARCHIVE_WEIGHTS = dict(WEIGHTS, people_count=0.5, people_count_exact=3.0, name=1.125,
                        bm25_vi=0.5, bm25_en=0.5, sentence_similarity=0.5, image=2.0,
                        person_match=4.5, person_crop=3.0, scene_detail=0.75)
_LEGACY_WEIGHTS = dict(_ARCHIVE_WEIGHTS, people_count=1.0, people_count_exact=6.0, name=1.5,
                       bm25_vi=1.0, bm25_en=1.0, sentence_similarity=1.0,
                       person_match=3.0, person_crop=2.0, scene_detail=1.0)
_TRANSLATION_PROMPT = (
    "Translate this Vietnamese kitchen-camera description to English. Keep proper nouns "
    "(e.g. Samsung, Linh) unchanged. Output only the translation.\n\n"
)


class _QwenTranslation:
    """Use the same SigLIP text encoder with a second independent translator."""

    def __init__(self, path: Path, encoder: EmbeddingModels) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = encoder.device
        self.encode = encoder.encode
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.tokenizer.padding_side = "left"
        self.tokenizer.pad_token = self.tokenizer.eos_token
        dtype = torch.float16 if torch.device(self.device).type == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype, local_files_only=True).eval()

    @torch.inference_mode()
    def translate(self, texts: list[str]) -> list[str]:
        translations = []
        for offset in range(0, len(texts), 8):
            prompts = [self.tokenizer.apply_chat_template(
                [{"role": "user", "content": _TRANSLATION_PROMPT + segment}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False,
            ) for segment in texts[offset:offset + 8]]
            batch = self.tokenizer(prompts, return_tensors="pt", padding=True,
                                   truncation=True, max_length=384).to(self.device)
            generated = self.model.generate(**batch, max_new_tokens=160, do_sample=False,
                                            pad_token_id=self.tokenizer.pad_token_id)
            translations.extend(text.strip() for text in self.tokenizer.batch_decode(
                generated[:, batch["input_ids"].shape[1]:], skip_special_tokens=True,
            ))
        return translations


def _ordered_scores(s1, s2, s3, kept1, kept2, extra=0.0):
    passed1, passed2 = np.zeros(len(s1), bool), np.zeros(len(s1), bool)
    passed1[kept1], passed2[kept2] = True, True
    final = np.where(passed2, s3, np.where(passed1, s2, s1)) + extra
    return np.lexsort((-final, ~passed1, ~passed2))


def _trace(engine, parsed, encoded):
    s1, parts, kept1 = engine.layer1(parsed, encoded)
    s2, person_match, _, kept2 = engine.layer2(parsed, encoded, s1, kept1)
    s3, _ = engine.layer3(parsed, encoded, s2, kept2)
    trace = {
        "order": _ordered_scores(s1, s2, s3, kept1, kept2),
        "parts": {key: np.asarray(parts[key], dtype=np.float32) for key in ("count", "name", "scene", "image")},
        "s1": s1.astype(np.float32), "s2": s2.astype(np.float32), "s3": s3.astype(np.float32),
        "count": parsed["count"],
    }
    return trace, (s1, kept1, person_match)


class HistoricalHybridChannels:
    def __init__(self, legacy_index_dir, base_index_dir, teacher_index_dir, embeddings_dir,
                 tile_dir, records_path, qwen_model_dir, *, device="cuda") -> None:
        self._lock = RLock()
        self.device = device
        self._resident = device
        self.marian = EmbeddingModels(device)
        self.qwen = _QwenTranslation(Path(qwen_model_dir), self.marian)
        self.qwen.model.to(device)

        paths = {"models": self.marian, "image_embeddings_dir": Path(embeddings_dir),
                 "records_path": Path(records_path)}
        self.old = SearchEngine(index_dir=Path(legacy_index_dir), weights=_LEGACY_WEIGHTS, **paths)
        self.base = SearchEngine(index_dir=Path(base_index_dir), weights=_ARCHIVE_WEIGHTS, **paths)
        self.teacher = SearchEngine(index_dir=Path(teacher_index_dir), weights=_ARCHIVE_WEIGHTS, **paths)
        self.image_ids = self.teacher.image_ids
        self.known_names = sorted(self.teacher.known_names, key=lambda name: (-len(name), name))
        if self.old.image_ids != self.image_ids or self.base.image_ids != self.image_ids:
            raise ValueError("Hybrid indexes must contain the same ordered image IDs")
        self._engines = (self.old, self.base, self.teacher)

        tile_dir = Path(tile_dir)
        tile_ids = json.loads((tile_dir / "image_ids.json").read_text(encoding="utf-8"))
        tile_row = {image: row for row, image in enumerate(tile_ids)}
        tile_values = np.load(tile_dir / "vectors.npy", allow_pickle=False)
        if (len(tile_row) != len(tile_ids) or set(tile_row) != set(self.image_ids)
                or tile_values.ndim != 3 or tile_values.shape[:2] != (len(tile_ids), 5)):
            raise ValueError("Quadrant embeddings must contain five tiles per indexed image")
        self._tiles = torch.from_numpy(tile_values[[tile_row[image] for image in self.image_ids]]).to(device)

    def _move(self, device):
        if device == self._resident:
            return
        for model in (self.marian.siglip, self.marian.translator, self.qwen.model):
            model.to(device)
        for engine in self._engines:
            for name in ("person_vectors", "scene_sentence_vectors", "scene_sentence_image", "person_crop_vectors"):
                setattr(engine, name, getattr(engine, name).to(device))
            engine.image_vectors = [vector.to(device) for vector in engine.image_vectors]
        self._tiles = self._tiles.to(device)
        self._resident = device

    def offload(self):
        """Release accelerator memory before running the visual model."""
        with self._lock:
            self._move("cpu")
            if torch.device(self.device).type == "cuda":
                torch.cuda.empty_cache()

    def _quad_order(self, parsed, encoded, s1, kept1, person_match):
        s2 = s1.copy()
        if encoded["clauses"]:
            s2[kept1] += 3.0 * zscore(person_match[kept1])
        kept2 = kept1[np.argsort(-s2[kept1])[:KEEP_AFTER_LAYER2]]
        s3, _ = self.teacher.layer3(parsed, encoded, s2, kept2)
        vectors = torch.nn.functional.normalize(encoded["sentence_vectors"].float(), dim=-1)
        tiles = self._tiles[:, 1:].reshape(len(self.image_ids) * 4, -1).float()
        similarity = (vectors @ tiles.T).reshape(len(vectors), len(self.image_ids), 4)
        bonus = zscore(similarity.max(dim=2).values.mean(0).cpu().numpy())
        return _ordered_scores(s1, s2, s3, kept1, kept2, extra=2.0 * bonus)[:50]

    @torch.inference_mode()
    def score(self, query, parsed=None):
        """Return four full hybrid traces and the leading quadrant-augmented order."""
        with self._lock:
            self._move(self.device)
            current = parsed if parsed is not None else parse_query(query, self.known_names, profile="archive")
            legacy = parsed if parsed is not None else parse_query(query, self.old.known_names, profile="legacy")
            old, _ = _trace(self.old, legacy, self.old._encode_query(legacy))
            self.base.models = self.marian
            marian, _ = _trace(self.base, current, self.base._encode_query(current))
            self.base.models = self.qwen
            encoded = self.base._encode_query(current)
            qwen, _ = _trace(self.base, current, encoded)
            teacher, details = _trace(self.teacher, current, encoded)
            quad = self._quad_order(current, encoded, *details)
            traces = {"old": old, "marian": marian, "qwen_parser": qwen, "teacher_vi": teacher}
            return traces, quad
