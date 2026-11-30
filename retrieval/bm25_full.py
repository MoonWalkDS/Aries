from __future__ import annotations

import math
import re
from collections import Counter

WORD_RE = re.compile(r"\w+")


def _text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, dict):
        return " ".join(_text(v) for v in value.values())
    if isinstance(value, (list, tuple, set)):
        return " ".join(_text(v) for v in value)
    return str(value)


def _values(mapping: dict, keys: tuple[str, ...]) -> list[str]:
    return [str(mapping[key]) for key in keys if mapping.get(key)]


def doc_text(converted: dict, full: dict, fields: str) -> str:
    parts: list[str] = []
    if fields in ("person", "all"):
        descriptions = converted.get("person_descriptions") or converted.get("danh_sach_nguoi") or []
        parts.extend(str(x) for x in descriptions)
        for person in full.get("nguoi") or []:
            for key in ("ten", "ten_du_doan", "mo_ta", "gioi_tinh", "hanh_dong", "vi_tri", "ghi_chu_trang_phuc", "cum", "huong", "vung"):
                value = person.get(key)
                if value:
                    parts.append(str(value))
            appearance = person.get("ngoai_hinh")
            if isinstance(appearance, dict):
                parts.extend(str(v) for v in appearance.values() if v)
    if fields in ("scene", "all"):
        for key in ("caption", "mo_ta_thay", "gio", "thay"):
            parts.append(_text(full.get(key)))
        raw = full.get("goc")
        if isinstance(raw, str):
            parts.append(raw)
        for key in ("vat_the", "vat_the_trang_thai", "ten_nguoi"):
            value = full.get(key)
            if isinstance(value, list):
                parts.extend(str(x) for x in value if x)
        for key in ("do_vat_theo_vung", "trang_thai_vung"):
            value = full.get(key)
            if isinstance(value, dict):
                for k, v in value.items():
                    parts.append(str(k))
                    parts.append(_text(v))
    return " ".join(p for p in parts if p)


def build_index(image_ids: list[str], metadata: dict, fields: str) -> dict:
    docs: dict[str, list[str]] = {}
    tfs: dict[str, Counter] = {}
    lengths: dict[str, int] = {}
    doc_freq: Counter = Counter()
    for image_id in image_ids:
        tokens = WORD_RE.findall(doc_text(metadata.get(image_id, {}), metadata.get(image_id, {}), fields).lower())
        docs[image_id] = tokens
        tfs[image_id] = Counter(tokens)
        lengths[image_id] = len(tokens)
        doc_freq.update(set(tokens))
    total = max(1, len(image_ids))
    idf = {token: math.log(1.0 + (total - freq + 0.5) / (freq + 0.5)) for token, freq in doc_freq.items()}
    return {"docs": docs, "tf": tfs, "idf": idf, "lens": lengths, "avgdl": sum(lengths.values()) / total}


def score(queries: dict[str, list[str]], candidates: list[str], index: dict, k1: float = 1.5, b: float = 0.75) -> dict[tuple[str, str], float]:
    out: dict[tuple[str, str], float] = {}
    for query_id, terms in queries.items():
        query_terms = set(WORD_RE.findall(" ".join(str(t) for t in terms).lower()))
        for image_id in candidates:
            tf = index["tf"].get(image_id, {})
            length = index["lens"].get(image_id, 0)
            value = 0.0
            for term in query_terms:
                freq = tf.get(term, 0)
                if not freq:
                    continue
                denom = freq + k1 * (1.0 - b + b * length / max(index["avgdl"], 1e-6))
                value += index["idf"].get(term, 0.0) * freq * (k1 + 1.0) / denom
            out[(query_id, image_id)] = value
    return out


def normalize(scores: dict[tuple[str, str], float], candidates: list[str]) -> dict[tuple[str, str], float]:
    out: dict[tuple[str, str], float] = {}
    for query_id in {key[0] for key in scores}:
        values = [scores.get((query_id, image_id), 0.0) for image_id in candidates]
        peak = max(values) if values else 0.0
        for image_id, value in zip(candidates, values):
            out[(query_id, image_id)] = value / peak if peak > 0 else 0.0
    return out
