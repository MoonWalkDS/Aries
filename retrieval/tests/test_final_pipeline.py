import sys
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import bm25_full as bm25  # noqa: E402
import final_config as cfg  # noqa: E402
import final_pipeline as pipeline  # noqa: E402
from final_search import FinalSearchEngine, final_to_ui_parsed, matches_manual_filters, suppress_neighbors, ui_to_final  # noqa: E402


def test_normalize_image_id():
    assert cfg.normalize_image_id("09_1574.jpg") == "09_1574"
    assert cfg.normalize_image_id("day1_Kitchen_09_1574") == "09_1574"
    assert cfg.filename_of("09_1574") == "09_1574.jpg"


def test_count_ok_uses_tolerance():
    assert pipeline.count_ok(4, 5, None, tolerance=1)
    assert not pipeline.count_ok(3, 5, None, tolerance=1)
    assert pipeline.count_ok(7, 1, 6, tolerance=1)
    assert not pipeline.count_ok(8, 1, 6, tolerance=1)


def test_bm25_normalizes_by_peak():
    metadata = {"a.jpg": {"person_descriptions": ["áo len xanh"], "caption": "bếp"},
                "b.jpg": {"person_descriptions": ["áo len đỏ"], "caption": "bếp"}}
    index = bm25.build_index(["a.jpg", "b.jpg"], metadata, "all")
    scores = bm25.score({"q": ["áo len xanh"]}, ["a.jpg", "b.jpg"], index)
    norm = bm25.normalize(scores, ["a.jpg", "b.jpg"])
    assert norm[("q", "a.jpg")] > norm[("q", "b.jpg")]
    assert max(norm.values()) == pytest.approx(1.0)


def test_suppress_neighbors_drops_nearby_ids_per_hour():
    order = ["08_1115.jpg", "08_1116.jpg", "08_1112.jpg", "08_1119.jpg", "09_1115.jpg", "08_1120.jpg"]
    assert suppress_neighbors(order, 0) == order
    assert suppress_neighbors(order, 3) == ["08_1115.jpg", "08_1119.jpg", "09_1115.jpg"]


def test_final_to_ui_and_ui_to_final_roundtrip():
    final = {"persons": ["thầy Linh áo xanh"], "min_count": 2, "max_count": 2}
    ui = final_to_ui_parsed("thầy Linh áo xanh và một người khác", final, ["Linh"])
    assert ui["count"] == 2 and ui["count_min"] == 2 and ui["names"] == ["Linh"]
    edits = {"count": 2, "count_min": 2, "names": [], "people": ui["people"], "group": None, "scene": []}
    assert ui_to_final(edits, "thầy Linh áo xanh và một người khác", ["Linh"]) == final


def test_parser_failure_is_reported_to_ui(monkeypatch):
    def fail(*args):
        raise ConnectionError("offline")

    monkeypatch.setattr("final_search.parse_cached", fail)
    engine = object.__new__(FinalSearchEngine)
    engine.known_names, engine._parse_cache, engine._parser, engine._lock = [], {}, None, nullcontext()
    assert engine.parse_only("Một người mở tủ lạnh.")["parser_fallback"] == ["server"]


def test_ui_to_final_honors_count_range():
    edits = {"count": None, "count_min": 2, "count_max": 5, "names": [],
             "people": [{"text": "một người", "gender": None, "name": None}],
             "group": None, "scene": []}
    assert ui_to_final(edits, "một người", []) == {"persons": ["một người"], "min_count": 2, "max_count": 5}


def test_manual_hour_and_name_filters():
    edits = {"hour_filter": "9-10", "count_min": None, "count_max": None, "names": ["Linh"], "people": [], "group": None, "scene": []}
    final = ui_to_final(edits, "bếp", ["Linh"])
    assert final["hour_filter"] == "09-10" and final_to_ui_parsed("bếp", final)["required_names"] == ["Linh"]
    assert matches_manual_filters("09_1.jpg", {"ten_nguoi": ["Linh"]}, final)
    assert not matches_manual_filters("11_1.jpg", {"ten_nguoi": ["Linh"]}, final)
    assert not matches_manual_filters("09_1.jpg", {"ten_nguoi": []}, final)
    assert matches_manual_filters("11_1.jpg", {}, {"persons": []})
    with pytest.raises(ValueError):
        ui_to_final({**edits, "hour_filter": "25"}, "bếp", [])


class FakeProcessor:
    def __call__(self, text=None, images=None, **kwargs):
        return {"input_ids": torch.ones((len(text), 1), dtype=torch.long)}


class FakeModel:
    device = "cpu"

    def get_text_features(self, **kwargs):
        input_ids = kwargs["input_ids"]
        features = torch.zeros((input_ids.shape[0], 4), dtype=torch.float32)
        features[:, 0] = 1.0
        return features


def test_score_query_ranks_image_with_matching_crop(monkeypatch):
    monkeypatch.setattr(cfg, "CROWD_ALPHA", 0.0)
    monkeypatch.setattr(cfg, "BM25_WEIGHT", 0.0)
    embeddings = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 1.0, 0], [0, 0, 0, 1.0]], dtype=np.float32)
    mapping = {"a.jpg": [0, 1], "b.jpg": [2, 3]}
    scores, details = pipeline.score_query(FakeModel(), FakeProcessor(), "q", ["áo xanh"], ["a.jpg", "b.jpg"],
                                           embeddings, mapping, {})
    assert scores["a.jpg"] > scores["b.jpg"]
    assert len(details["a.jpg"]["matches"]) == 1
