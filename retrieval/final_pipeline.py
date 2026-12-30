from __future__ import annotations

import gc
import hashlib
import json
from pathlib import Path

import numpy as np

import final_config as cfg


def empty_cache() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def patch_torchvision_nms() -> None:
    import torch
    import torchvision.ops

    def nms(boxes, scores, iou_threshold):
        order = scores.argsort(descending=True)
        keep = []
        while order.numel() > 0:
            current = order[0]
            keep.append(current)
            if order.numel() == 1:
                break
            rest = order[1:]
            x1 = torch.maximum(boxes[current, 0], boxes[rest, 0])
            y1 = torch.maximum(boxes[current, 1], boxes[rest, 1])
            x2 = torch.minimum(boxes[current, 2], boxes[rest, 2])
            y2 = torch.minimum(boxes[current, 3], boxes[rest, 3])
            inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
            area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            iou = inter / (area[current] + area[rest] - inter + 1e-6)
            order = rest[iou <= iou_threshold]
        if not keep:
            return torch.empty(0, dtype=torch.long, device=boxes.device)
        return torch.stack(keep)

    def batched_nms(boxes, scores, idxs, iou_threshold):
        if boxes.numel() == 0:
            return torch.empty(0, dtype=torch.long, device=boxes.device)
        offsets = idxs.to(boxes.dtype) * (boxes.max() + 1)
        return nms(boxes + offsets, scores, iou_threshold)

    torchvision.ops.nms = nms
    torchvision.ops.batched_nms = batched_nms


def load_metadata() -> dict[str, dict]:
    raw = json.loads(Path(cfg.METADATA_PATH).read_text(encoding="utf-8"))
    out: dict[str, dict] = {}
    for image_id, value in raw.items():
        filename = cfg.filename_of(image_id)
        value["person_count"] = image_count(value)
        value["person_descriptions"] = list(value.get("danh_sach_nguoi") or value.get("person_descriptions") or [])
        out[filename] = value
    return out


def image_count(meta: dict) -> int:
    for key in ("person_count", "so_nguoi", "so_nguoi_thay"):
        value = meta.get(key)
        if isinstance(value, int):
            return value
    return len(meta.get("person_descriptions") or meta.get("danh_sach_nguoi") or [])


def count_ok(person_count: int, min_count: int, max_count: int | None, tolerance: int | None = None) -> bool:
    tol = cfg.COUNT_TOLERANCE if tolerance is None else tolerance
    if person_count < min_count - tol:
        return False
    if max_count is not None and person_count > max_count + tol:
        return False
    return True


def image_paths() -> dict[str, Path]:
    root = Path(cfg.DATASET_DIR)
    if not root.exists():
        return {}
    return {path.name: path for path in root.rglob("*" + cfg.IMAGE_EXT)}


def box_iou(a: list[float], b: list[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (area_a + area_b - inter + 1e-6)


def detect_boxes(
    candidates: list[str],
    paths: dict[str, Path],
    metadata: dict[str, dict],
    use_meta_boxes: bool | None = None,
    det_cache: Path | None = None,
) -> dict[str, list[list[float]]]:
    cache_path = Path(det_cache or cfg.DET_CACHE)
    boxes_by_id: dict[str, list[list[float]]] = {}
    if cache_path.exists():
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        for image_id, boxes in raw.items():
            boxes_by_id[cfg.filename_of(image_id)] = boxes
    missing = [image_id for image_id in candidates if image_id not in boxes_by_id]
    if missing:
        from ultralytics import YOLO

        patch_torchvision_nms()
        yolo = YOLO(str(cfg.YOLO_PATH))
        for done, image_id in enumerate(missing):
            if done % 250 == 0:
                print(f"Tìm người bằng YOLO26x: {done}/{len(missing)} ảnh", flush=True)
            path = paths.get(image_id)
            if path is None:
                boxes_by_id[image_id] = []
                continue
            result = yolo(str(path), conf=0.25, iou=0.5, device=cfg.EMBED_DEVICE, verbose=False)[0]
            boxes = []
            if result.boxes is not None:
                for box in result.boxes:
                    if int(box.cls.item()) == 0:
                        boxes.append([float(v) for v in box.xyxy[0].tolist()])
            boxes.sort(key=lambda b: b[0])
            boxes_by_id[image_id] = boxes
        del yolo
        empty_cache()
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(boxes_by_id), encoding="utf-8")
    use_meta = cfg.USE_META_BOXES if use_meta_boxes is None else use_meta_boxes
    merged: dict[str, list[list[float]]] = {}
    for image_id in candidates:
        boxes = [list(box) for box in boxes_by_id.get(image_id, [])]
        if use_meta:
            for person in metadata.get(image_id, {}).get("nguoi", []):
                box = person.get("box")
                if not (isinstance(box, list) and len(box) == 4 and all(isinstance(v, (int, float)) for v in box)):
                    continue
                box = [float(v) for v in box]
                if not any(box_iou(box, existing) >= cfg.META_IOU for existing in boxes):
                    boxes.append(box)
        boxes.sort(key=lambda b: b[0])
        merged[image_id] = boxes
    return merged


def make_crops(boxes_by_id: dict[str, list[list[float]]], paths: dict[str, Path]) -> dict[str, list]:
    from PIL import Image

    crops: dict[str, list] = {}
    for image_id, boxes in boxes_by_id.items():
        path = paths.get(image_id)
        if path is None:
            crops[image_id] = []
            continue
        image = Image.open(path).convert("RGB")
        width, height = image.size
        person_crops = []
        for x1, y1, x2, y2 in boxes:
            pad = 0.03
            bx1 = max(0, int(x1 - pad * (x2 - x1)))
            by1 = max(0, int(y1 - pad * (y2 - y1)))
            bx2 = min(width, int(x2 + pad * (x2 - x1)))
            by2 = min(height, int(y2 + pad * (y2 - y1)))
            if bx2 > bx1 and by2 > by1:
                person_crops.append(image.crop((bx1, by1, bx2, by2)))
        crops[image_id] = person_crops
    return crops


def crop_signature(candidates: list[str], crops: dict[str, list]) -> str:
    digest = hashlib.md5()
    for image_id in candidates:
        digest.update(str(image_id).encode("utf-8"))
        for crop in crops.get(image_id, []):
            digest.update(f"{crop.size[0]}x{crop.size[1]};".encode("utf-8"))
    return digest.hexdigest()


def load_crop_cache(candidates: list[str], crops: dict[str, list], cache_path: Path | None = None) -> tuple[np.ndarray | None, dict[str, list[int]] | None, list[str] | None]:
    path = Path(cache_path or cfg.CROP_CACHE)
    if not path.exists():
        return None, None, None
    try:
        data = np.load(path, allow_pickle=False)
        ids = [str(x) for x in data["image_ids"]]
        offsets = [int(x) for x in data["offsets"]]
        lengths = [int(x) for x in data["lengths"]]
        mapping = {image_id: list(range(offsets[i], offsets[i] + lengths[i])) for i, image_id in enumerate(ids)}
        if not set(candidates).issubset(mapping):
            return None, None, None
        if "signature" in data:
            expected = str(data["signature"][0])
            if all(image_id in crops for image_id in ids):
                actual = crop_signature(ids, crops)
                if expected != actual:
                    return None, None, None
        embeddings = data["embeddings"].astype(np.float32)
        if embeddings.shape[0] < max((max(v) for v in mapping.values() if v), default=-1) + 1:
            return None, None, None
        return embeddings, mapping, ids
    except Exception:
        return None, None, None


def embed_crops(model, processor, crops: dict[str, list], candidates: list[str], cache_path: Path | None = None) -> tuple[np.ndarray, dict[str, list[int]]]:
    import torch

    flat: list = []
    owner: list[str] = []
    offsets: list[int] = []
    lengths: list[int] = []
    for image_id in candidates:
        person_crops = crops.get(image_id, [])
        offsets.append(len(flat))
        lengths.append(len(person_crops))
        for crop in person_crops:
            flat.append(crop)
            owner.append(image_id)
    if not flat:
        embeddings = np.zeros((0, 768), dtype=np.float32)
        mapping = {image_id: [] for image_id in candidates}
    else:
        parts = []
        batch_size = 32
        for start in range(0, len(flat), batch_size):
            if start % (batch_size * 50) == 0:
                print(f"Tính vector người bằng SigLIP2: {start}/{len(flat)}", flush=True)
            batch = flat[start:start + batch_size]
            inputs = processor(images=batch, return_tensors="pt")
            inputs = {key: value.to(model.device) for key, value in inputs.items()}
            with torch.no_grad():
                output = model.get_image_features(**inputs)
                features = output.pooler_output if hasattr(output, "pooler_output") else output
                parts.append(torch.nn.functional.normalize(features.float(), p=2, dim=-1).cpu().numpy())
            del inputs, batch
            if start and start % (batch_size * 10) == 0:
                empty_cache()
        embeddings = np.concatenate(parts, axis=0).astype(np.float32)
        mapping = {}
        for row, image_id in enumerate(owner):
            mapping.setdefault(image_id, []).append(row)
    if cache_path is not None:
        path = Path(cache_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            image_ids=np.array([str(x) for x in candidates]),
            offsets=np.array(offsets, dtype=np.int64),
            lengths=np.array(lengths, dtype=np.int32),
            signature=np.array([crop_signature(candidates, crops)]),
            embeddings=embeddings,
        )
    return embeddings, mapping


def load_siglip(device: str | None = None):
    import torch
    from transformers import AutoModel, AutoProcessor

    path = str(cfg.SIGLIP_PATH)
    processor = AutoProcessor.from_pretrained(path)
    model = AutoModel.from_pretrained(path, dtype=torch.float16)
    return model.eval().to(device or cfg.EMBED_DEVICE), processor


def embed_texts(model, processor, persons: list[str]) -> np.ndarray:
    import torch

    texts = [str(person).lower() for person in persons]
    inputs = processor(text=texts, padding="max_length", max_length=64, truncation=True, return_tensors="pt")
    inputs = {key: value.to(model.device) for key, value in inputs.items()}
    with torch.no_grad():
        output = model.get_text_features(**inputs)
        features = output.pooler_output if hasattr(output, "pooler_output") else output
        return torch.nn.functional.normalize(features.float(), p=2, dim=-1).cpu().numpy()


def expected_max(m: int, sorted_values: np.ndarray, cache: dict[int, float]) -> float:
    if m in cache:
        return cache[m]
    length = len(sorted_values)
    k = np.arange(1, length + 1, dtype=np.float64)
    weights = (k / length) ** m - ((k - 1) / length) ** m
    value = float(sorted_values @ weights)
    cache[m] = value
    return value


def score_query(
    model,
    processor,
    query_id: str,
    persons: list[str],
    candidates: list[str],
    image_embeddings: np.ndarray,
    mapping: dict[str, list[int]],
    bm25_values: dict[tuple[str, str], float],
) -> tuple[dict[str, float], dict[str, dict]]:
    from scipy.optimize import linear_sum_assignment

    query_embeddings = embed_texts(model, processor, persons)
    sims = query_embeddings @ image_embeddings.T
    null_sorted = np.sort(sims.astype(np.float64).ravel()) if cfg.CROWD_ALPHA > 0 else None
    exp_cache: dict[int, float] = {}
    scores: dict[str, float] = {}
    details: dict[str, dict] = {}
    for image_id in candidates:
        rows = mapping.get(image_id, [])
        sim = sims[:, rows] if rows else np.zeros((len(persons), 0), dtype=np.float32)
        matches: list[dict] = []
        if rows:
            if cfg.CROWD_ALPHA > 0 and len(rows) > len(persons) and null_sorted is not None:
                shift = cfg.CROWD_ALPHA * max(
                    0.0,
                    expected_max(len(rows), null_sorted, exp_cache) - expected_max(len(persons), null_sorted, exp_cache),
                )
                sim = sim - shift
            assigned_rows, assigned_cols = linear_sum_assignment(-sim)
            crop_score = float(sim[assigned_rows, assigned_cols].sum())
            assigned = {int(row): int(col) for row, col in zip(assigned_rows.tolist(), assigned_cols.tolist())}
            for row in range(len(persons)):
                col = assigned.get(row)
                matches.append({"clause": persons[row], "col": int(col) if col is not None else None,
                                "similarity": float(sim[row, col]) if col is not None else -1.0})
        else:
            crop_score = -float(len(persons))
            matches = [{"clause": person, "col": None, "similarity": -1.0} for person in persons]
        crop_norm = crop_score / max(1, len(persons))
        bm25 = bm25_values.get((query_id, image_id), 0.0)
        scores[image_id] = crop_norm + cfg.BM25_WEIGHT * bm25
        details[image_id] = {"crop_norm": crop_norm, "bm25": bm25, "matches": matches}
    return scores, details
