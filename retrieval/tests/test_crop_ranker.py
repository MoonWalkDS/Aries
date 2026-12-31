import numpy as np

from crop_ranker import CHANNELS, build_inputs, neighbor_table


def test_candidate_features_and_temporal_expansion():
    image_ids = ["10_40", "09_3", "09_6", "09_4", "10_2", "10_5"]
    neighbors = neighbor_table(image_ids)
    assert neighbors[3].tolist() == [1, 1, 3, 2, 2]
    assert neighbors[0].tolist() == [4, 5, 0, 0, 0]
    order = np.array([3, 2, 1, 4, 5, 0])
    zeros = np.zeros(len(image_ids), np.float32)
    channel = {"order": order, "parts": {key: zeros for key in ("scene", "count", "name", "image")},
               "s1": zeros, "s2": zeros, "s3": zeros, "count": None}
    ids, features = build_inputs(image_ids, neighbors, "two words", dict.fromkeys(CHANNELS, channel),
                                [5, 1], (zeros, zeros, zeros))
    assert ids[:2].tolist() == [5, 1]
    assert len(set(ids)) == len(image_ids)
    assert features.shape == (len(image_ids), 42)
    np.testing.assert_allclose(features[0, 0], -np.log1p(4))
    assert features[0, 28] == -1
    assert features[0, 30] == 2
