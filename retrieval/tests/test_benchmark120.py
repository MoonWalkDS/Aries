import json

import pytest

from benchmark120 import HERE, summarize

CASES = [json.loads(line) for line in (HERE / "benchmark120.jsonl").read_text(encoding="utf-8").splitlines()]


@pytest.mark.parametrize("run", sorted(p.parent for p in HERE.glob("logs/*/summary.json")), ids=lambda p: p.name)
def test_committed_logs_match_queries_and_scores(run):
    rows = [json.loads(line) for line in (run / "queries.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [(r["id"], r["answer"]) for r in rows] == [(c["id"], c["answer"]) for c in CASES]
    assert all(r["rank"] == (r["top20"].index(r["answer"]) + 1 if r["answer"] in r["top20"] else 0) for r in rows)
    saved = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    saved = {k.replace("R@", "Hit@") if k.startswith("R@") else k: v for k, v in saved.get("all", saved).items()}
    scores = summarize([{"ms": 0, **r} for r in rows])   # log của v2 ghi giờ tách đề và giờ tìm riêng, không có "ms"
    assert all(saved[k] == v for k, v in scores.items() if k != "median_ms")


def test_summarize_counts_misses_and_errors():
    rows = [{"rank": r, "error": e, "ms": ms} for r, e, ms in ((1, None, 10), (4, None, 20), (0, None, 30), (0, "E", 40))]
    assert summarize(rows) == {"n": 4, "errors": 1, "Hit@1": 0.25, "Hit@5": 0.5, "Hit@10": 0.5, "Hit@20": 0.5,
                               "MRR@20": 0.3125, "found@20": 2, "median_ms": 25.0}
