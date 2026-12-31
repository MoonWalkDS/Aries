import numpy as np
import pytest

from crop_rerank import CROP_DEPTH, fuse_crop


def test_crop_rerank_changes_only_first_40_and_preserves_ties():
    initial = list(range(50))
    scores = np.zeros(CROP_DEPTH)
    scores[4] = 1
    ranked = fuse_crop(initial, scores)
    assert ranked[:5] == [0, 1, 2, 4, 3]
    assert ranked[40:] == initial[40:]
    assert sorted(ranked) == initial


def test_crop_rerank_checks_alignment_and_handles_short_results():
    assert fuse_crop([], []) == []
    assert fuse_crop(["single"], [0.0]) == ["single"]
    with pytest.raises(ValueError):
        fuse_crop(["one", "two"], [1])
    with pytest.raises(ValueError):
        fuse_crop(["one"], [float("nan")])
