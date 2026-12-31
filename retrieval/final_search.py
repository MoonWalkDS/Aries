from __future__ import annotations

import threading
from typing import Any

import numpy as np

import bm25_full as bm25
import final_config as cfg
import final_pipeline as pipeline
from common import find_names, split_sentences
from llm_query_parser import LlamaServerParser, QueryParseCache, parse_cached, query_key
from query_parser import apply_edits, parse_query as parse_query_rule


MANUAL_FILTERS = ("hour_filter", "required_names")   # chỉ có khi người dùng sửa form trên web


def matches_manual_filters(image_id: str, meta: dict, parsed: dict[str, Any]) -> bool:
    hour = parsed.get("hour_filter")
    if hour and not hour[:2] <= _id_number(image_id)[0] <= hour[-2:]:
        return False
    return set(parsed.get("required_names") or ()) <= set(meta.get("ten_nguoi") or ())


def final_to_ui_parsed(query: str, parsed: dict[str, Any], known_names: list[str] | None = None) -> dict[str, Any]:
    persons = [str(p) for p in parsed.get("persons") or [] if str(p).strip()]
    min_count = int(parsed.get("min_count") or 0)
    max_count = parsed.get("max_count")
    max_count = None if max_count in (None, "", "nan") else int(max_count)
    names: list[str] = []
    people = []
    for person in persons:
        found = find_names(person, known_names or [])
        for name in found:
            if name not in names:
                names.append(name)
        people.append({"text": person, "gender": None, "name": found[0] if found else None})
    if max_count is not None and max_count == min_count:
        count: int | None = min_count
    else:
        count = None
    return {"sentences": [query], "names": names, "count": count, "count_min": min_count,
            "count_max": max_count, "people": people, "group": None, "scene": [], "edited": False,
            **{key: parsed[key] for key in (*MANUAL_FILTERS, "parser_fallback") if key in parsed}}


def ui_to_final(edits: dict[str, Any], query: str, known_names: list[str]) -> dict[str, Any]:
    base = {"sentences": split_sentences(query), "names": [], "count": None, "count_min": 0,
            "people": [], "group": None, "scene": [], "edited": False}
    edited = apply_edits(base, edits, known_names)
    persons = [person["text"] for person in edited["people"] if person["text"].strip()]
    if edited["group"]:
        persons.extend([edited["group"]["text"]] * edited["group"]["n"])
    count = edited["count"]
    min_count = int(count) if count is not None else int(edited["count_min"])
    max_count = int(count) if count is not None else edited.get("count_max")
    max_count = None if max_count in (None, "", "nan") else int(max_count)
    min_count = max(min_count, len(persons), 0)
    if max_count is not None and max_count < min_count:
        max_count = None
    return {"persons": persons or [""], "min_count": min_count, "max_count": max_count,
            **{key: edited[key] for key in MANUAL_FILTERS if key in edited}}


def _id_number(image_id: str) -> tuple[str, int | None]:
    text = cfg.normalize_image_id(image_id)
    hour, separator, number = text.partition("_")
    if not separator or not number.isdigit():
        return hour, None
    return hour, int(number)


def suppress_neighbors(order: list[str], span: int) -> list[str]:
    if span <= 0:
        return order
    used: dict[str, set[int]] = {}
    kept: list[str] = []
    for image_id in order:
        hour, number = _id_number(image_id)
        if number is None:
            kept.append(image_id)
            continue
        seen = used.setdefault(hour, set())
        if not seen.isdisjoint(range(number - span, number + span + 1)):
            continue
        seen.add(number)
        kept.append(image_id)
    return kept


class FinalSearchEngine:
    def __init__(self, device: str | None = None, final_models: tuple | None = None) -> None:
        self.device = device or cfg.EMBED_DEVICE
        self._lock = threading.RLock()
        self._final_models = final_models
        self._siglip = None
        self._processor = None
        self._parse_cache = QueryParseCache()
        self._parser = LlamaServerParser()
        self.metadata = pipeline.load_metadata()
        self.image_ids_internal = sorted(self.metadata)
        self.image_ids = [cfg.normalize_image_id(image_id) for image_id in self.image_ids_internal]
        self.image_row = {image_id: row for row, image_id in enumerate(self.image_ids)}
        self.image_paths = pipeline.image_paths()
        self.records: dict[str, dict] = {}
        names: set[str] = set()
        for filename, value in self.metadata.items():
            stem = cfg.normalize_image_id(filename)
            raw = value.get("goc")
            self.records[stem] = raw if isinstance(raw, dict) else {"image_id": stem, "people": [], "rois": {}, "objects": []}
            for name in value.get("ten_nguoi") or []:
                if str(name).strip():
                    names.add(str(name).strip())
            for person in value.get("nguoi") or []:
                name = person.get("ten")
                if name and str(name).strip():
                    names.add(str(name).strip())
        self.known_names = sorted(names, key=len, reverse=True)
        self.bm25_index = bm25.build_index(self.image_ids_internal, self.metadata, cfg.BM25_FIELDS)
        self._boxes: dict[str, list[list[float]]] | None = None
        self._crops: dict[str, list] | None = None
        self._image_embeddings: np.ndarray | None = None
        self._crop_mapping: dict[str, list[int]] | None = None
        self._ensure_embeddings()
        self._get_siglip()

    def _get_siglip(self):
        if self._siglip is None:
            if self._final_models is not None:
                self._siglip, self._processor = self._final_models
            else:
                self._siglip, self._processor = pipeline.load_siglip(self.device)
        return self._siglip, self._processor

    def _ensure_crops(self) -> None:
        if self._crops is None:
            self._boxes = pipeline.detect_boxes(self.image_ids_internal, self.image_paths, self.metadata)
            self._crops = pipeline.make_crops(self._boxes, self.image_paths)

    def _ensure_embeddings(self) -> None:
        if self._image_embeddings is None:
            embeddings, mapping, _ = pipeline.load_crop_cache(self.image_ids_internal, {})
            if embeddings is None or mapping is None:
                self._ensure_crops()
                model, processor = self._get_siglip()
                embeddings, mapping = pipeline.embed_crops(model, processor, self._crops or {}, self.image_ids_internal, cfg.CROP_CACHE)
            self._image_embeddings = embeddings
            self._crop_mapping = mapping

    def _parse(self, query: str, edits: dict[str, Any] | None = None) -> dict[str, Any]:
        if edits is not None:
            return ui_to_final(edits, query, self.known_names)
        try:
            return parse_cached(query, self._parse_cache, self._parser)
        except Exception as exc:
            print(f"LLM parse failed ({exc}); using rule parser")
            rule = parse_query_rule(query, self.known_names)
            persons = [person["text"] for person in rule["people"] if person["text"].strip()]
            if rule["group"]:
                persons.extend([rule["group"]["text"]] * rule["group"]["n"])
            count = rule["count"]
            min_count = int(count) if count is not None else int(rule["count_min"])
            max_count = int(count) if count is not None else None
            return {"persons": persons or [query], "min_count": min_count, "max_count": max_count,
                    "parser_fallback": ["server"]}

    def parse_only(self, query: str) -> dict[str, Any]:
        if not query.strip():
            return final_to_ui_parsed(query, {"persons": [], "min_count": 0, "max_count": None}, self.known_names)
        with self._lock:
            return final_to_ui_parsed(query, self._parse(query), self.known_names)

    def search(self, query: str, top: int = 200, edits: dict[str, Any] | None = None) -> dict[str, Any]:
        if not query.strip():
            return {"sentences": [], "english": [], "names": [],
                    "parsed": final_to_ui_parsed(query, {"persons": [], "min_count": 0, "max_count": None}, self.known_names),
                    "layers": [len(self.image_ids), 0, 0], "results": [], "ranking_profile": "yolo26x_siglip2_bm25"}
        with self._lock:
            parsed = self._parse(query, edits)
            persons = [str(person) for person in parsed["persons"] if str(person).strip()]
            if not persons:
                persons = [query]
            min_count = int(parsed["min_count"])
            max_count = parsed["max_count"]
            max_count = None if max_count in (None, "", "nan") else int(max_count)
            candidates = [image_id for image_id in self.image_ids_internal
                          if pipeline.count_ok(pipeline.image_count(self.metadata[image_id]), min_count, max_count)
                          and matches_manual_filters(image_id, self.metadata[image_id], parsed)]
            if not candidates:
                return {"sentences": [query], "english": [], "names": [],
                        "parsed": final_to_ui_parsed(query, parsed, self.known_names),
                        "layers": [len(self.image_ids), 0, 0], "results": [], "ranking_profile": "yolo26x_siglip2_bm25"}
            query_id = query_key(query if edits is None else query + "|edited")
            if cfg.BM25_QUERY_SOURCE == "parsed":
                terms = persons
            elif cfg.BM25_QUERY_SOURCE == "full":
                terms = [query]
            else:
                terms = persons + [query]
            bm25_values = bm25.score({query_id: terms}, self.image_ids_internal, self.bm25_index)
            bm25_norm = bm25.normalize(bm25_values, self.image_ids_internal)
            self._ensure_embeddings()
            model, processor = self._get_siglip()
            embeddings = self._image_embeddings if self._image_embeddings is not None else np.zeros((0, 0), np.float32)
            mapping = self._crop_mapping if self._crop_mapping is not None else {}
            scores, details = pipeline.score_query(model, processor, query_id, persons, candidates,
                                                   embeddings, mapping, bm25_norm)
            count_bonus: dict[str, float] = {}
            if cfg.COUNT_BONUS > 0:
                for image_id in candidates:
                    count = pipeline.image_count(self.metadata[image_id])
                    count_bonus[image_id] = cfg.COUNT_BONUS / (1.0 + abs(count - min_count))
                    scores[image_id] = scores.get(image_id, -1e9) + count_bonus[image_id]
            order = sorted(candidates, key=lambda image_id: (-scores.get(image_id, -1e9), image_id))
            order = suppress_neighbors(order, cfg.NEIGHBOR_SPAN)
            results = []
            for image_id in order[:top]:
                detail = details.get(image_id, {"crop_norm": 0.0, "bm25": 0.0, "matches": []})
                boxes = (self._boxes or {}).get(image_id, [])
                pairs = []
                for match in detail["matches"]:
                    col = match["col"]
                    pairs.append({"clause": match["clause"],
                                  "person": f"crop_{col}" if col is not None else None,
                                  "tag": None,
                                  "box": boxes[col] if col is not None and col < len(boxes) else None,
                                  "similarity": round(float(match["similarity"]), 3)})
                results.append({"id": cfg.normalize_image_id(image_id), "score": round(float(scores[image_id]), 3),
                                "explain": {"pairs": pairs,
                                            "parts": {"count": int(pipeline.count_ok(pipeline.image_count(self.metadata[image_id]), min_count, max_count)),
                                                      "count_bonus": round(float(count_bonus.get(image_id, 0.0)), 3),
                                                      "name": 0, "scene": round(float(detail["bm25"]), 3), "image": 0,
                                                      "person": round(float(detail["crop_norm"]), 3),
                                                      "final": round(float(scores[image_id]), 3)}}})
            parsed_ui = final_to_ui_parsed(query, parsed, self.known_names)
            if edits is not None:
                parsed_ui["edited"] = True
            profile = "yolo26x_siglip2_bm25"
            if cfg.COUNT_BONUS > 0:
                profile += "+count"
            if cfg.NEIGHBOR_SPAN > 0:
                profile += f"+nms{cfg.NEIGHBOR_SPAN}"
            return {"sentences": [query], "english": [], "names": parsed_ui["names"], "parsed": parsed_ui,
                    "layers": [len(self.image_ids), len(candidates), len(order)],
                    "results": results, "ranking_profile": profile}

    def rank_of(self, query: str, answers: set[str]) -> int:
        wanted = {cfg.normalize_image_id(answer) for answer in answers}
        results = self.search(query, top=len(self.image_ids))["results"]
        return next((rank for rank, result in enumerate(results, 1) if result["id"] in wanted), len(self.image_ids) + 1)
