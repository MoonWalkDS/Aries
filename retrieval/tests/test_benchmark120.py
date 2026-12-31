from benchmark120 import summarize


def test_summarize_counts_misses_and_errors():
    rows = [{"rank": r, "error": e, "ms": ms} for r, e, ms in ((1, None, 10), (4, None, 20), (0, None, 30), (0, "E", 40))]
    assert summarize(rows) == {"n": 4, "errors": 1, "Hit@1": 0.25, "Hit@5": 0.5, "Hit@10": 0.5, "Hit@20": 0.5,
                               "MRR@20": 0.3125, "found@20": 2, "median_ms": 25.0}
