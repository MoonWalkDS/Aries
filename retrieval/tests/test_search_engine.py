"""Chạy cả luồng SearchEngine trên chỉ mục mini (40 ảnh thật) với model giả: không cần GPU, không tải model."""
import re
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from build_search_index import build_index, load_sources  # noqa: E402
from common import remove_accents  # noqa: E402
from search_engine import SearchEngine  # noqa: E402


class FakeModels:
    """Dịch = giữ nguyên; nhúng = túi từ băm vào 256 chiều (câu chung chữ thì gần nhau)."""
    device = "cpu"

    def translate(self, texts, beams=None):
        return list(texts)

    def encode(self, texts):
        v = torch.zeros(len(texts), 256)
        for i, t in enumerate(texts):
            for w in re.findall(r"\w+", remove_accents(t)):
                v[i, zlib.crc32(w.encode()) % 256] += 1
        return torch.nn.functional.normalize(v + 1e-6, dim=-1)

    def encode_many(self, texts):
        return self.encode(texts).numpy().astype(np.float16)


@pytest.fixture(scope="module")
def engine(tmp_path_factory):
    from common import EXPORTS_DIR
    if not (EXPORTS_DIR / "castle_dataset.jsonl").exists():
        pytest.skip("chưa có data/ (chạy tools/download_data.bat)")
    records, captions, teacher = load_sources()
    records = [r for r in records if r["people"]][:40]
    out = tmp_path_factory.mktemp("search_index")
    build_index(records, captions, teacher, FakeModels(), out)
    e = SearchEngine(device="cpu", index_dir=out, models=FakeModels(), image_embeddings_dir=None, parser_mode="rule")
    e.captions, e.index_dir = captions, out
    return e


def test_empty_query(engine):
    assert engine.search("   ")["results"] == []


def test_rule_mode_skips_slm_and_preserves_exact_count(engine, monkeypatch):
    def unexpected_slm(*args, **kwargs):
        pytest.fail("Rule mode must not call the SLM server")

    monkeypatch.setattr("ai_parser.query_pipeline.requests.post", unexpected_slm)
    query = "Ảnh bếp có 0 người. Trên bàn có cốc trắng."
    parsed = engine.parse_query(query)
    assert parsed["count"] == 0 and not parsed["people"]
    assert engine.search(query, top=1)["parsed"] == parsed


def test_caption_sentence_finds_its_image(engine):
    target = engine.image_ids[7]
    first = re.split(r"(?<=[.!?;:])\s+", engine.captions[target])[1]
    assert engine.rank_of(first, {target}) <= 8   # 40 khung liền nhau có cùng người: nhiều ảnh khớp gần như nhau


def test_multi_person_query_layers_and_explain(engine):
    r = engine.search("Một người đàn ông mở cửa tủ lạnh. Anh ấy mặc áo len. Những người khác đang rửa chén", top=10)
    assert r["layers"][0] == 40 and 0 < r["layers"][2] <= r["layers"][1] <= 40
    assert len(r["results"]) == 10 and len({x["id"] for x in r["results"]}) == 10
    top = r["results"][0]["explain"]
    assert len(top["pairs"]) == 1 and set(top["parts"]) == {"count", "name", "scene", "image", "person", "final"}
    assert all(x["id"] in engine.records for x in r["results"])


def test_search_orders_live_results_before_applying_top(engine, monkeypatch):
    class Ranker:
        def rank(self, query, parsed):
            assert query == "Kitchen" and parsed is None
            return list(reversed(engine.image_ids))

    monkeypatch.setattr(engine, "reranker", Ranker())
    result = engine.search("Kitchen", top=1)
    assert result["results"][0]["id"] == engine.image_ids[-1]


def test_rewrite_cues_add_scores_before_candidate_cutoff(engine, monkeypatch):
    from types import SimpleNamespace

    parsed = engine.parse_query("Trong bếp có một chiếc thớt.")
    encoded = engine._encode_query(parsed)
    baseline, _, _ = engine.layer1(parsed, encoded)
    evidence = np.zeros(len(engine.image_ids))
    evidence[0] = 1
    monkeypatch.setattr(engine, "query_rewrite", True)
    monkeypatch.setattr(engine, "rewrite_metadata", SimpleNamespace(
        score_rewrite=lambda query, ids: evidence,
    ))
    rewritten = {**parsed, "metadata_query": {"phrases": [], "object_zones": [
        {"segments": [1], "zone": "island", "object": "cutting board"},
    ]}}
    scores, _, kept = engine.layer1(rewritten, encoded)
    np.testing.assert_allclose(scores, baseline + 0.5 * evidence)
    assert kept.tolist() == np.argsort(-scores).tolist()


def test_rewrite_same_person_names_match_both_without_double_counting(engine, monkeypatch):
    first, second = "Áo thun xanh đen", "Áo khoác xanh đen có in hình"
    left = np.zeros(len(engine.image_ids), dtype=bool)
    right = left.copy()
    left[[0, 2]] = True
    right[[1, 2]] = True
    monkeypatch.setattr(engine, "images_with_name", {first: left, second: right})
    monkeypatch.setattr(engine, "query_rewrite", True)
    parsed = engine.parse_query("Một người đứng cạnh bàn.")
    parsed["names"] = [first, second]
    _, parts, _ = engine.layer1(parsed, engine._encode_query(parsed))
    np.testing.assert_array_equal(parts["name"], left | right)


def test_strict_color_filter_never_backfills_nonmatching_images(engine, monkeypatch):
    from types import SimpleNamespace

    target = engine.image_ids[-1]
    parsed = engine.parse_query("Một người mặc áo len xanh đứng cạnh bàn.")
    monkeypatch.setattr(engine, "parse_query", lambda query: parsed)
    monkeypatch.setattr(engine, "query_rewrite", True)
    metadata = SimpleNamespace(color_compatible_ids=lambda requirements: {target})
    monkeypatch.setattr(engine, "rewrite_metadata", metadata)
    result = engine.search("Một người mặc áo len xanh đứng cạnh bàn.", top=len(engine.image_ids))
    assert result["layers"][1:] == [1, 1]
    assert [item["id"] for item in result["results"]] == [target]
    metadata.color_compatible_ids = lambda requirements: set()
    assert engine.search("Một người mặc áo len xanh đứng cạnh bàn.")["results"] == []


def test_rank_of_covers_every_image(engine):
    assert len(engine.search("bếp", top=10_000)["results"]) == 40


def test_named_clause_pairs_with_that_person(engine):
    r = engine.search("Một người đàn ông mở cửa tủ lạnh. Anh ấy mặc áo len. Thầy Linh mặc áo len xanh.", top=40)
    with_linh = [x for x in r["results"] if "Linh" in engine.names_in_image[engine.image_row[x["id"]]]]
    assert with_linh and all(x["explain"]["pairs"][1]["tag"] == "Linh" for x in with_linh)


def test_image_channel_maps_rows_by_id(engine, tmp_path):
    """Embedding ảnh lưu theo thứ tự khác chỉ mục text (và có id thừa): ảnh mang vector của đề phải lên đầu."""
    import json
    fake, q = FakeModels(), "zzz quả bóng tím"
    target = engine.image_ids[11]
    ids = list(reversed(engine.image_ids)) + ["99_0001"]
    vec = fake.encode([q]).numpy()[0]
    imgs = np.random.default_rng(0).normal(size=(len(ids), 256)).astype(np.float32) * 0.01
    imgs[ids.index(target)] = vec * 5
    pids = [p["id"] for p in engine.persons][::-1]
    json.dump([f"{i}.jpg" for i in ids], open(tmp_path / "image_ids.json", "w"))
    json.dump([f"{i}.jpg" for i in pids], open(tmp_path / "people_ids.json", "w"))
    for f in ("images.npy", "images_global.npy"):
        np.save(tmp_path / f, imgs)
    np.save(tmp_path / "people.npy", np.random.default_rng(1).normal(size=(len(pids), 256)).astype(np.float32))
    e = SearchEngine(device="cpu", index_dir=engine.index_dir, models=fake, image_embeddings_dir=tmp_path,
                     parser_mode="rule")
    assert e.search(q, top=1)["results"][0]["id"] == target


def test_explicit_count_dominates(engine):
    """Đề nêu rõ số người: ảnh khớp số người (theo detector hoặc thầy) phải đứng trên ảnh lệch."""
    nums = ["không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín", "mười"]
    fits = lambda c: sum(c in (engine.people_count_detector[i], engine.people_count_teacher[i]) for i in range(len(engine.image_ids)))  # noqa: E731
    target = next(c for c in range(2, 11) if 3 <= fits(c) <= len(engine.image_ids) // 2)   # đủ ảnh khớp nhưng không phải đa số
    top = engine.search(f"Ảnh bếp có {nums[target]} người, trên đảo bếp có nhiều nồi inox, hai quả dứa, đĩa trắng và cốc sứ.", top=3)["results"]
    assert all(target in (engine.people_count_detector[engine.image_row[x["id"]]], engine.people_count_teacher[engine.image_row[x["id"]]]) for x in top)


def test_manual_filters_apply_before_cutoff_and_to_full_results(engine, monkeypatch):
    counts = np.full(len(engine.image_ids), 5)
    counts[:3] = [1, 2, 2]
    other = np.full(len(engine.image_ids), 0)
    named = np.zeros(len(engine.image_ids), dtype=bool)
    named[[0, 1]] = True
    monkeypatch.setattr(engine, "people_count_detector", counts)
    monkeypatch.setattr(engine, "people_count_teacher", other)
    monkeypatch.setattr(engine, "images_with_name", {"Linh": named})
    monkeypatch.setattr(engine, "known_names", ["Linh"])
    query = "Bếp."
    hour = engine.image_ids[1].split("_", 1)[0]
    edits = {"hour_filter": hour, "count_min": 1, "count_max": 2, "names": ["Linh"]}
    result = engine.search(query, top=len(engine.image_ids), edits=edits)
    expected = {image for image in engine.image_ids[:2] if image.startswith(hour + "_")}
    assert {item["id"] for item in result["results"]} == expected
    assert result["layers"][1:] == [len(expected)] * 2
    assert engine.search(query, edits={**edits, "hour_filter": "00"})["results"] == []


def test_edits_override_only_what_was_edited(engine):
    q = "Một người đàn ông mở cửa tủ lạnh. Anh ấy mặc áo len. Những người khác đang rửa chén"
    auto = engine.search(q, top=10)
    same = engine.search(q, top=10, edits={k: auto["parsed"][k] for k in ("count", "count_min", "names", "people", "group", "scene")})
    assert [x["id"] for x in same["results"]] == [x["id"] for x in auto["results"]] and same["parsed"]["edited"]
    edited = engine.search(q, top=10, edits={"people": [], "group": None, "scene": ["bồn rửa"], "count": 1})
    assert edited["parsed"]["count"] == 1 and edited["results"][0]["explain"]["pairs"] == []
