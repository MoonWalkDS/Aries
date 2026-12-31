"""Score unseen queries against the caption, teacher and image embedding indexes."""

import csv
import hashlib
from itertools import batched
import json
import os
from pathlib import Path
import tempfile
from threading import RLock
from zipfile import BadZipFile

import numpy as np


E5_MODEL = "intfloat/multilingual-e5-small"
E5_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
DOCUMENT_INSTRUCTION = "Represent the user's input."
QUERY_INSTRUCTION = (
    "Retrieve the kitchen camera image that matches the scene, people, actions, clothing and objects described."
)


class E5Encoder:
    """Mean-pool masked E5 tokens and normalize the result for cosine similarity."""

    def __init__(self, model_path, device):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.device = torch.device(device)
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.model = AutoModel.from_pretrained(model_path, local_files_only=True).eval()
        if self.device.type == "cuda":
            self.model.half()

    def _encode(self, texts, prefix):
        self.model.to(self.device)
        vectors = []
        with self.torch.inference_mode():
            for batch in batched(texts, 32):
                inputs = self.tokenizer(
                    [prefix + text for text in batch], padding=True, truncation=True,
                    max_length=512, return_tensors="pt",
                ).to(self.device)
                hidden = self.model(**inputs).last_hidden_state.float()
                mask = inputs.attention_mask[..., None]
                vectors.append(self.torch.nn.functional.normalize((hidden * mask).sum(dim=1)).cpu().numpy())
        return np.concatenate(vectors)

    def encode_passages(self, texts):
        return self._encode(texts, "passage: ")

    def encode_query(self, query):
        return self._encode([query], "query: ")[0]

    def offload(self):
        if self.device.type == "cuda":
            self.model.to("cpu")


class VisualEncoder:
    """Match the Qwen3-VL last-token pooling and 384² image budget of the experiment."""

    def __init__(self, model_path, device):
        import torch
        from transformers import Qwen3VLModel, Qwen3VLProcessor

        self.device = torch.device(device)
        self.torch = torch
        self.processor = Qwen3VLProcessor.from_pretrained(model_path, local_files_only=True)
        self.processor.tokenizer.padding_side = "right"
        self.processor.image_processor.size = {"shortest_edge": 4096, "longest_edge": 384 * 384}
        self.model = Qwen3VLModel.from_pretrained(
            model_path, local_files_only=True, dtype=torch.bfloat16,
            device_map={"": "cpu"},
        ).eval()

    def _embed(self, content, instruction, images=None):
        self.model.to(self.device)
        messages = [[{"role": "system", "content": instruction},
                     {"role": "user", "content": [item]}] for item in content]
        prompts = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        inputs = self.processor(text=prompts, images=images, padding=True, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            output = self.model(**inputs, use_cache=False).last_hidden_state
            last = inputs.attention_mask.sum(dim=1) - 1
            rows = self.torch.arange(len(prompts), device=output.device)
            states = output[rows, last].float()
            return self.torch.nn.functional.normalize(states).cpu().numpy()

    def encode_images(self, paths):
        from PIL import Image

        images = []
        for path in paths:
            with Image.open(path) as image:
                images.append(image.convert("RGB"))
        content = [{"type": "image", "image": image} for image in images]
        return self._embed(content, DOCUMENT_INSTRUCTION, images)

    def encode_query(self, query):
        return self._embed([{"type": "text", "text": query}], QUERY_INSTRUCTION)[0]

    def offload(self):
        if self.device.type == "cuda":
            self.model.to("cpu")


def _resolve_model(path):
    path = Path(path)
    if path.is_dir():
        return path
    if path.is_absolute():
        raise FileNotFoundError(f"Local embedding model directory does not exist: {path}")
    from huggingface_hub import hf_hub_download

    repo_id = path.as_posix()
    revision = E5_REVISION if repo_id == E5_MODEL else None
    config = hf_hub_download(repo_id=repo_id, revision=revision, filename="config.json", local_files_only=True)
    return Path(config).parent


def _file_stamp(path):
    stat = path.stat()
    return path.name, stat.st_size, stat.st_mtime_ns


def _model_stamp(path):
    fingerprints = []
    for file in sorted(path.iterdir()):
        if file.is_file() and file.name not in {"README.md", ".gitattributes"}:
            fingerprints.append(_file_stamp(file))
    return fingerprints


def _index_key(*sources):
    return hashlib.sha256(json.dumps(sources, ensure_ascii=False).encode("utf-8")).hexdigest()


def _load_index(path, key, ids, names):
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as data:
            if data["key"].item() != key or not np.array_equal(data["ids"], ids):
                return None
            matrices = {name: data[name] for name in names}
    except (BadZipFile, KeyError, OSError, ValueError):
        return None
    if any(matrix.ndim != 2 or matrix.shape[0] != len(ids) or matrix.shape[1] == 0
           or matrix.dtype != np.float32 or not np.isfinite(matrix).all() for matrix in matrices.values()):
        return None
    return matrices


def _write_index(path, key, ids, matrices):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        np.savez_compressed(temporary, key=np.array(key), ids=np.asarray(ids), **matrices)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _standardize_cosines(scores):
    spread = scores.std()
    return (scores - scores.mean()) / spread if spread else np.zeros_like(scores)


class SemanticChannels:
    """Cache corpus embeddings only, return three freshly scored arrays in app index order."""

    @classmethod
    def from_paths(cls, image_ids, *, teacher_metadata, captions, image_dir, vl_model,
                   cache_dir, e5_model=E5_MODEL, device=None, release_cuda=True,
                   image_batch_size=4, progress=None):
        if device is None:
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
        return cls(image_ids, teacher_metadata, captions, image_dir, vl_model, cache_dir,
                   e5_model, device, release_cuda, image_batch_size, progress)

    def __init__(self, image_ids, teacher_metadata, captions, image_dir, vl_model,
                 cache_dir, e5_model, device, release_cuda, image_batch_size, progress):
        image_ids = list(image_ids)
        if not image_ids or len(set(image_ids)) != len(image_ids):
            raise ValueError("Semantic channels require unique, nonempty image IDs")
        if image_batch_size < 1:
            raise ValueError("Image batch size must be positive")
        self.ids = sorted(image_ids)
        index = {image_id: row for row, image_id in enumerate(self.ids)}
        self._order = np.array([index[image_id] for image_id in image_ids])
        self._teacher = Path(teacher_metadata)
        self._captions = Path(captions)
        self._images = Path(image_dir)
        self._cache_dir = Path(cache_dir)
        self._e5_path = _resolve_model(e5_model)
        self._vl_path = _resolve_model(vl_model)
        self._device = str(device)
        self._release_cuda = release_cuda
        self._image_batch_size = image_batch_size
        self._progress = progress
        self._e5, self._vl = None, None
        self._e5_vectors, self._vl_vectors = None, None
        self._lock = RLock()

    def _e5_encoder(self):
        if self._e5 is None:
            self._e5 = E5Encoder(self._e5_path, self._device)
        return self._e5

    def _vl_encoder(self):
        if self._vl is None:
            self._vl = VisualEncoder(self._vl_path, self._device)
        return self._vl

    def _report(self, message):
        if self._progress is not None:
            self._progress(message)

    def _build_e5(self):
        with self._teacher.open(encoding="utf-8-sig", newline="") as stream:
            teacher = {row["imageID"].removeprefix("day1_Kitchen_"): row["description"]
                       for row in csv.DictReader(stream)}
        with self._captions.open(encoding="utf-8-sig") as stream:
            captions = {row["image_id"]: row["caption"] for row in map(json.loads, stream)}
        missing = (set(self.ids) - teacher.keys()) | (set(self.ids) - captions.keys())
        if missing:
            raise ValueError(f"Missing caption or teacher text for {len(missing)} images, including {min(missing)}")
        encoder = self._e5_encoder()
        matrices = {}
        try:
            for name, documents in (("caption", captions), ("teacher", teacher)):
                matrices[name] = encoder.encode_passages([documents[id_] for id_ in self.ids])
                self._report(f"Embedded {len(self.ids)} E5 {name} documents")
        finally:
            self._park(encoder)
        return matrices

    def _build_vl(self, image_paths):
        encoder = self._vl_encoder()
        parts = []
        try:
            for start in range(0, len(image_paths), self._image_batch_size):
                batch = image_paths[start:start + self._image_batch_size]
                parts.append(encoder.encode_images(batch))
                done = start + len(batch)
                if done % 200 == 0 or done == len(image_paths):
                    self._report(f"Embedded {done}/{len(image_paths)} Qwen3-VL images")
        finally:
            self._park(encoder)
        return {"image": np.concatenate(parts)}

    def prepare(self):
        with self._lock:
            if self._e5_vectors is None:
                e5_key = _index_key("e5-v1", self._device, self.ids, _model_stamp(self._e5_path),
                                    hashlib.sha256(self._teacher.read_bytes()).hexdigest(),
                                    hashlib.sha256(self._captions.read_bytes()).hexdigest())
                path = self._cache_dir / "e5_documents.npz"
                matrices = _load_index(path, e5_key, self.ids, ("caption", "teacher"))
                if matrices is None:
                    matrices = self._build_e5()
                    _write_index(path, e5_key, self.ids, matrices)
                self._e5_vectors = matrices
            if self._vl_vectors is None:
                image_paths = [self._images / f"{id_}.jpg" for id_ in self.ids]
                vl_key = _index_key("vl-v1", self._device, self._image_batch_size, self.ids,
                                    _model_stamp(self._vl_path), [_file_stamp(path) for path in image_paths])
                path = self._cache_dir / "vl_images.npz"
                matrices = _load_index(path, vl_key, self.ids, ("image",))
                if matrices is None:
                    matrices = self._build_vl(image_paths)
                    _write_index(path, vl_key, self.ids, matrices)
                self._vl_vectors = matrices["image"]

    def _park(self, encoder):
        if self._release_cuda:
            encoder.offload()

    def score(self, query):
        """Return standardized E5 and raw visual cosine scores in image_ids order."""
        with self._lock:
            self.prepare()
            e5 = self._e5_encoder()
            try:
                text_query = e5.encode_query(query)
            finally:
                self._park(e5)
            vl = self._vl_encoder()
            try:
                visual_query = vl.encode_query(query)
            finally:
                self._park(vl)
            return (_standardize_cosines(text_query @ self._e5_vectors["caption"].T)[self._order],
                    _standardize_cosines(text_query @ self._e5_vectors["teacher"].T)[self._order],
                    (visual_query @ self._vl_vectors.T)[self._order])
