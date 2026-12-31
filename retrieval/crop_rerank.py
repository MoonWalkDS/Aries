"""Fuse the visual relevance ranking into the leading 40 retrieval results."""

import numpy as np

CROP_DEPTH = 40
RRF_OFFSET = 25


def stable_ranks(scores):
    order = np.argsort(-np.asarray(scores), kind="stable")
    return np.argsort(order) + 1


def fuse_crop(ranked, scores):
    """Reorder only the leading candidates, using one crop score per candidate."""
    ranked = list(ranked)
    depth = min(CROP_DEPTH, len(ranked))
    values = np.asarray(scores, dtype=np.float64)
    if values.shape != (depth,) or not np.isfinite(values).all():
        raise ValueError(f"Expected {depth} finite crop scores in candidate order")
    prior = np.arange(1, depth + 1)
    visual = stable_ranks(values)
    fused = 1 / (RRF_OFFSET + prior) + 0.5 / (RRF_OFFSET + visual)
    order = np.argsort(-fused, kind="stable")
    return [ranked[i] for i in order] + ranked[depth:]
