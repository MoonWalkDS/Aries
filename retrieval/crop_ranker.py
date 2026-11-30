"""Build candidate features and rank them using the top-40 crop pipeline."""
from collections import defaultdict

import numpy as np

from crop_rerank import CROP_DEPTH, RRF_OFFSET, fuse_crop, stable_ranks
from query_parser import parse_query


CHANNELS = ("old", "marian", "qwen_parser", "teacher_vi")
FEATURE_COUNT = 42
PARTS = ("scene", "count", "name", "image")


def neighbor_table(image_ids):
    groups = defaultdict(list)
    for row, image_id in enumerate(image_ids):
        hour, frame = image_id.split("_", 1)
        groups[hour].append((int(frame), row))
    neighbors = np.empty((len(image_ids), 5), dtype=np.int32)
    for frames in groups.values():
        order = np.array([row for _, row in sorted(frames)])
        offsets = np.arange(len(order))[:, None] + np.arange(-2, 3)
        neighbors[order] = order[offsets.clip(0, len(order) - 1)]
    return neighbors


def candidate_pool(orders, quad, neighbors):
    parts = []
    for order, weight in [*((order, 1) for order in orders), (quad, 2)]:
        values = np.zeros(len(neighbors), dtype=np.float32)
        values[order] = weight / (30 + np.arange(1, len(order) + 1))
        parts.append(values)
    rrf = np.argsort(-sum(parts), kind="stable")
    temporal = dict.fromkeys(quad[:20])
    for position, row in enumerate(rrf[:401]):
        temporal.setdefault(row, None)
        if position < 40:
            for neighbor in neighbors[row]:
                temporal.setdefault(neighbor, None)
    temporal.update(dict.fromkeys(rrf))
    return np.asarray(list(dict.fromkeys([*list(temporal)[:500], *rrf[:200]])), dtype=np.int32)


def _norm(values):
    return (values - values.mean()) / np.maximum(0.1, values.std())


def build_inputs(image_ids, neighbors, query, channels, quad, semantic):
    """Return pool rows and the corresponding 42-column feature matrix."""
    features = []
    for key in CHANNELS:
        channel = channels[key]
        features.append((-np.log1p(np.argsort(channel["order"]))).astype(np.float32))
        features.extend(_norm(channel["parts"][part]) for part in PARTS)
        features.extend(_norm(channel[second] - channel[first]) for first, second in (("s1", "s2"), ("s2", "s3")))
    count = channels["teacher_vi"]["count"]
    features.append(np.full(len(image_ids), -1 if count is None else count, dtype=np.float32))
    quad_rank = np.full(len(image_ids), 50, dtype=np.float32)
    quad_rank[quad] = np.arange(len(quad))
    features.append(-np.log1p(quad_rank))
    features.append(np.full(len(image_ids), len(query.split()), dtype=np.float32))
    features.extend(_norm(values) for values in semantic)
    for column in (29, 14, 21, 0):
        values = features[column][neighbors]
        features.extend((values.max(axis=1), values.mean(axis=1)))
    pool = candidate_pool([channels[key]["order"] for key in CHANNELS], quad, neighbors)
    matrix = np.column_stack(features).astype(np.float32, copy=False)
    return pool, matrix[pool]


def prior_scores(decisions, metadata, metadata_weight):
    prior = np.arange(1, len(decisions) + 1)
    return 1 / (RRF_OFFSET + prior) + 1 / (RRF_OFFSET + stable_ranks(decisions)) + metadata_weight * metadata


class TreeRanker:
    """Evaluate exported sklearn histogram trees without deserializing Python objects."""

    def __init__(self, weights):
        with np.load(weights, allow_pickle=False) as data:
            self.offsets = data["offsets"]
            self.features = data["features"]
            self.thresholds = data["thresholds"]
            self.left = data["left"]
            self.right = data["right"]
            self.leaves = data["leaves"]
            self.missing_left = data["missing_left"]
            self.values = data["values"]
            self.baseline = float(data["baseline"])
            self.metadata_weight = float(data["metadata_weight"])

    def predict(self, features):
        rows = np.arange(len(features))
        score = np.full(len(rows), self.baseline, dtype=np.float64)
        for offset in self.offsets:
            nodes = np.full(len(rows), offset, dtype=np.int32)
            while True:
                active = ~self.leaves[nodes]
                if not active.any():
                    break
                selected = nodes[active]
                values = features[rows[active], self.features[selected]]
                go_left = np.where(np.isnan(values), self.missing_left[selected], values <= self.thresholds[selected])
                nodes[active] = np.where(go_left, self.left[selected], self.right[selected])
            score += self.values[nodes]
        return score

    def order(self, ids, features, metadata):
        score = prior_scores(self.predict(features), metadata, self.metadata_weight)
        return [ids[i] for i in np.argsort(-score, kind="stable")]


class CropRanker:
    def __init__(self, hybrid, semantic, constraints, tree, visual):
        self.hybrid, self.semantic, self.constraints = hybrid, semantic, constraints
        self.tree, self.visual = tree, visual
        self.image_ids = hybrid.image_ids
        self.neighbors = neighbor_table(self.image_ids)

    def rank(self, query, parsed, *, eligible_ids=None):
        try:
            hybrid, quad = self.hybrid.score(query, parsed)
        finally:
            self.hybrid.offload()
        semantic = self.semantic.score(query)
        pool, features = build_inputs(self.image_ids, self.neighbors, query, hybrid, quad, semantic)
        ids = [self.image_ids[i] for i in pool]
        if eligible_ids is not None:
            eligible = np.array([image in eligible_ids for image in ids], dtype=bool)
            ids = [image for image, keep in zip(ids, eligible, strict=True) if keep]
            features = features[eligible]
            if not ids:
                return []
        if parsed is None:
            parsed = parse_query(query, self.hybrid.known_names, profile="archive")
        evidence = self.constraints.score(parsed, ids)
        if parsed.get("metadata_query"):
            evidence = np.maximum(evidence, self.constraints.score_rewrite(parsed, ids))
        ranked = self.tree.order(ids, features, evidence)
        crop_scores = self.visual.score(query, ids[0], ranked[:CROP_DEPTH])
        return fuse_crop(ranked, crop_scores)
