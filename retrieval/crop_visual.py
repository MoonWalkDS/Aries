"""Score candidates against the leading retrieval frame with matching close-ups."""

from collections.abc import Sequence
import gc
from itertools import batched
from pathlib import Path
from threading import Lock

import numpy as np
from PIL import Image


IMAGE_PIXEL_BUDGET = 480 ** 2
SYSTEM = ('Judge whether the Document meets the requirements based on the Query and the '
          'Instruct provided. Note that the answer can only be "yes" or "no".')
INSTRUCTION = "Given a search query, retrieve relevant candidates that answer the query."


def _open_image(image_dir: Path, image_id: str) -> Image.Image:
    with Image.open(image_dir / f"{image_id}.jpg") as original:
        return original.convert("RGB")


def difference_box(first: Image.Image, second: Image.Image) -> tuple[float, float, float, float]:
    """Select a shared window spanning half the width and height of both frames."""
    width, height = 96, 54
    first_small = np.asarray(first.resize((width, height)), dtype=np.float32)
    second_small = np.asarray(second.resize((width, height)), dtype=np.float32)
    change = first_small - second_small
    change -= np.median(change, axis=(0, 1), keepdims=True)
    energy = np.abs(change).mean(axis=2)
    integral = np.pad(energy, ((1, 0), (1, 0))).cumsum(axis=0).cumsum(axis=1)
    win_width, win_height = width // 2, height // 2
    sums = integral[win_height:, win_width:] - integral[:-win_height, win_width:]
    sums -= integral[win_height:, :-win_width] - integral[:-win_height, :-win_width]
    y, x = np.unravel_index(sums.argmax(), sums.shape)
    return (x / width, y / height, (x + win_width) / width, (y + win_height) / height)


class VisualRelevance:
    def __init__(self, model_dir: Path, image_dir: Path):
        import torch
        from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("Crop reranking requires a CUDA GPU with bfloat16 support.")
        self.image_dir = image_dir
        self.processor = Qwen3VLProcessor.from_pretrained(model_dir, local_files_only=True)
        self.processor.tokenizer.padding_side = "left"
        self.processor.image_processor.size = {"shortest_edge": 4096, "longest_edge": IMAGE_PIXEL_BUDGET}
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_dir, local_files_only=True, dtype=torch.bfloat16, device_map={"": 0},
        ).eval()
        vocab = self.processor.tokenizer.get_vocab()
        self.yes_minus_no = (model.lm_head.weight[vocab["yes"]] -
                             model.lm_head.weight[vocab["no"]]).detach().float()
        self.backbone = model.model
        del model
        gc.collect()
        torch.cuda.empty_cache()

    def score(self, query: str, image_ids: Sequence[str], focus_boxes: Sequence[tuple]) -> np.ndarray:
        import torch

        images, messages = [], []
        for image_id, fractions in zip(image_ids, focus_boxes, strict=True):
            image = _open_image(self.image_dir, image_id)
            box = tuple(round(fraction * size) for fraction, size in
                        zip(fractions, (*image.size, *image.size), strict=True))
            crop = image.crop(box)
            images.extend((image, crop))
            messages.append([
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": [
                    {"type": "text", "text": f"<Instruct>: {INSTRUCTION}"},
                    {"type": "text", "text": "<Query>:"},
                    {"type": "text", "text": query},
                    {"type": "text", "text": "\n<Document>:"},
                    {"type": "image", "image": image},
                    {"type": "text", "text": "\nEnlarged detail of the same frame:"},
                    {"type": "image", "image": crop},
                ]},
            ])
        prompts = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        with torch.inference_mode():
            batch = self.processor(text=prompts, images=images, padding=True, return_tensors="pt").to("cuda")
            states = self.backbone(**batch, use_cache=False).last_hidden_state[:, -1].float()
            return (states @ self.yes_minus_no).cpu().numpy()


def _score_batch(ranker, query, image_ids, boxes):
    values = np.asarray(ranker.score(query, image_ids, boxes))
    if values.shape != (len(image_ids),) or not np.isfinite(values).all():
        raise ValueError("The visual model returned non-finite or misaligned crop scores.")
    return values


def score_against_reference(ranker, query, reference_id, candidate_ids, image_dir, batch_size):
    reference = _open_image(image_dir, reference_id)
    reference_scores = {}
    values = {reference_id: 0.0}
    for batch in batched((image_id for image_id in candidate_ids if image_id != reference_id), batch_size):
        boxes = []
        for image_id in batch:
            x, y, _, _ = difference_box(reference, _open_image(image_dir, image_id))
            x, y = round(x * 8) / 8, round(y * 8) / 8
            boxes.append((x, y, x + 0.5, y + 0.5))
        missing = list(dict.fromkeys(box for box in boxes if box not in reference_scores))
        if missing:
            scores = _score_batch(ranker, query, [reference_id] * len(missing), missing)
            reference_scores.update(zip(missing, scores, strict=True))
        scores = _score_batch(ranker, query, batch, boxes)
        for image_id, score, box in zip(batch, scores, boxes, strict=True):
            values[image_id] = float(score - reference_scores[box])
    aligned = np.array([values[image_id] for image_id in candidate_ids], dtype=float)
    if not np.isfinite(aligned).all():
        raise ValueError("The visual model returned non-finite crop score differences.")
    return aligned


class CropVisualScorer:
    """Load the GPU model only for scoring and release it before the next search."""

    def __init__(self, model_dir: Path, image_dir: Path):
        self.model_dir = Path(model_dir)
        self.image_dir = Path(image_dir)
        self._lock = Lock()

    def score(self, query: str, reference_id: str, candidate_ids: Sequence[str]) -> np.ndarray:
        ids = tuple(candidate_ids)
        if all(image_id == reference_id for image_id in ids):
            return np.zeros(len(ids), dtype=float)

        import torch

        with self._lock:
            ranker = None
            try:
                ranker = VisualRelevance(self.model_dir, self.image_dir)
                try:
                    return score_against_reference(ranker, query, reference_id, ids, self.image_dir, 4)
                except torch.OutOfMemoryError:
                    pass
                torch.cuda.empty_cache()
                return score_against_reference(ranker, query, reference_id, ids, self.image_dir, 2)
            finally:
                del ranker
                gc.collect()
                torch.cuda.empty_cache()
