from pathlib import Path
import sys

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import crop_visual
from crop_visual import CropVisualScorer


@pytest.fixture
def images(tmp_path):
    for number, image_id in enumerate(("reference", "candidate1", "candidate2", "candidate3", "candidate4")):
        Image.new("RGB", (96, 54), (number, 0, 0)).save(tmp_path / f"{image_id}.jpg", quality=100)
    return tmp_path


def test_crop_scores_keep_candidate_order_and_reuse_the_reference(images, monkeypatch):
    calls = []

    class Ranker:
        def score(self, query, image_ids, boxes):
            calls.append((query, list(image_ids), list(boxes)))
            values = {"reference": 8.0, "candidate1": 11.0, "candidate2": 4.0}
            return np.array([values[image_id] for image_id in image_ids])

    monkeypatch.setattr(crop_visual, "VisualRelevance", lambda *_: Ranker())
    scorer = CropVisualScorer(images / "model", images)
    assert not calls
    assert scorer.score("có ghế đỏ", "reference", []).shape == (0,)
    assert scorer.score("có ghế đỏ", "reference", ["reference"]).tolist() == [0.0]
    assert not calls
    result = scorer.score("có ghế đỏ", "reference", ["candidate2", "reference", "candidate1"])
    assert result.tolist() == [-4.0, 0.0, 3.0]
    assert calls == [
        ("có ghế đỏ", ["reference"], [(0.0, 0.0, 0.5, 0.5)]),
        ("có ghế đỏ", ["candidate2", "candidate1"], [(0.0, 0.0, 0.5, 0.5)] * 2),
    ]


def test_crop_scores_retry_in_smaller_batches_after_cuda_oom(images, monkeypatch):
    import torch

    sizes = []

    class Ranker:
        def score(self, query, image_ids, boxes):
            sizes.append(len(image_ids))
            if len(image_ids) > 2:
                raise torch.OutOfMemoryError("test CUDA allocation")
            return np.array([0.0 if image_id == "reference" else float(image_id[-1]) for image_id in image_ids])

    monkeypatch.setattr(crop_visual, "VisualRelevance", lambda *_: Ranker())
    scorer = CropVisualScorer(images / "model", images)
    result = scorer.score("bếp", "reference", ["candidate4", "candidate1", "candidate2", "candidate3"])
    assert result.tolist() == [4.0, 1.0, 2.0, 3.0]
    assert sizes == [1, 4, 1, 2, 2]


def test_crop_scores_reject_nonfinite_model_values(images, monkeypatch):
    class Ranker:
        def score(self, query, image_ids, boxes):
            return np.full(len(image_ids), np.nan)

    monkeypatch.setattr(crop_visual, "VisualRelevance", lambda *_: Ranker())
    with pytest.raises(ValueError, match="non-finite"):
        CropVisualScorer(images / "model", images).score("bếp", "reference", ["candidate1"])
