"""Train crop prior models on numeric candidate features and exact-ID judgments."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from crop_ranker import TreeRanker, prior_scores
from crop_rerank import CROP_DEPTH, fuse_crop


def fit(features, targets, training):
    cases = [i for i in training if targets[i].any()]
    data = np.concatenate([features[i] for i in cases])
    labels = np.concatenate([targets[i] for i in cases])
    weights = np.concatenate([np.where(targets[i], 1.0, 1 / (len(targets[i]) - 1)) for i in cases])
    return HistGradientBoostingClassifier(
        max_iter=120, max_leaf_nodes=7, learning_rate=0.07, l2_regularization=2, early_stopping=False,
    ).fit(data, labels, sample_weight=weights)


def exact_rank(ranked, target):
    return ranked.index(target) + 1 if target in ranked else 0


def choose_weight(features, targets, metadata, hours, training):
    settings = (0, .003, .006, .012, .024)
    results = {weight: [] for weight in settings}
    # Inner folds split only cases whose answer is in the pool, as in the run that scored 91/120.
    training = np.asarray([i for i in training if targets[i].any()])
    for train, test in GroupKFold(n_splits=3).split(training, groups=hours[training]):
        model = fit(features, targets, training[train])
        for i in training[test]:
            if not targets[i].any():
                continue
            decisions = model.decision_function(features[i])
            for weight, ranks in results.items():
                order = np.argsort(-prior_scores(decisions, metadata[i], weight), kind="stable")
                ranks.append(int(np.flatnonzero(targets[i][order])[0]) + 1)
    return max(settings, key=lambda w: (sum(r <= 20 for r in results[w]), sum(r <= 50 for r in results[w])))


def save_model(model, metadata_weight, path):
    # Export only the numeric tree structure. The app never loads pickled estimators.
    trees = [iteration[0].nodes for iteration in model._predictors]
    offsets = np.array([0, *np.cumsum([len(tree) for tree in trees[:-1]])], dtype=np.int32)
    nodes = np.concatenate(trees)
    repeated_offsets = np.repeat(offsets, [len(tree) for tree in trees])
    np.savez_compressed(
        path, offsets=offsets, features=nodes["feature_idx"], thresholds=nodes["num_threshold"],
        left=nodes["left"] + repeated_offsets, right=nodes["right"] + repeated_offsets,
        leaves=nodes["is_leaf"].astype(bool), missing_left=nodes["missing_go_to_left"].astype(bool),
        values=nodes["value"], baseline=np.asarray(model._baseline_prediction).item(),
        metadata_weight=metadata_weight,
    )


def train(inputs_path, answers_path, output, verify_archive=None):
    with answers_path.open(encoding="utf-8-sig", newline="") as stream:
        cases = list(csv.DictReader(stream))
    answers = [case["target_id"] for case in cases]
    hours = np.array([target.split("_", 1)[0] for target in answers])
    with np.load(inputs_path, allow_pickle=False) as fixture:
        indices = fixture["offsets"][1:-1]
        features = np.split(fixture["features"], indices)
        metadata = np.split(fixture["metadata"], indices)
        ids = np.split(fixture["image_ids"][fixture["candidates"]], indices)
        observed_ids, observed_scores = fixture["crop_ids"], fixture["crop_scores"]
    targets = [pool == target for pool, target in zip(ids, answers, strict=True)]
    output.mkdir(parents=True, exist_ok=True)
    all_cases = np.arange(len(cases))
    folds, out_rows = [], [{} for _ in cases]
    archive = json.loads(verify_archive.read_text(encoding="utf-8")) if verify_archive else None
    with threadpool_limits(limits=6):
        for fold, (training, test) in enumerate(GroupKFold(n_splits=5).split(all_cases, groups=hours)):
            weight = choose_weight(features, targets, metadata, hours, training)
            model = fit(features, targets, training)
            filename = f"fold-{fold}.npz"
            save_model(model, weight, output / filename)
            runtime = TreeRanker(output / filename)
            for i in test:
                decisions = model.decision_function(features[i])
                np.testing.assert_array_equal(runtime.predict(features[i]), decisions)
                # A query without its answer in the pool contributes an exact miss at every depth.
                if not targets[i].any():
                    out_rows[i] = {"prior": 0, "final": 0}
                    continue
                ranked = runtime.order(ids[i], features[i], metadata[i])
                prior = exact_rank(ranked, answers[i])
                if ranked[:CROP_DEPTH] != observed_ids[i].tolist():
                    raise ValueError(f"Crop scores are not aligned to case {i}")
                final = fuse_crop(ranked, observed_scores[i])
                rank = exact_rank(final, answers[i])
                if archive:
                    assert final[:CROP_DEPTH] == archive["crop40_ids"][i]
                    assert prior == archive["prior_ranks"][i] and rank == archive["final_ranks"][i]
                out_rows[i] = {"prior": prior, "final": rank}
            folds.append({"model": filename, "hours": sorted(set(hours[test])), "metadata_weight": weight})
        weight = choose_weight(features, targets, metadata, hours, all_cases)
        save_model(fit(features, targets, all_cases), weight, output / "crop_ranker_weights.npz")
    groups = {}
    for group in ("all", *dict.fromkeys(case["workbook"] for case in cases)):
        rows = [row for case, row in zip(cases, out_rows, strict=True) if group in ("all", case["workbook"])]
        groups[group] = {"queries": len(rows), "prior_hits20": sum(0 < r["prior"] <= 20 for r in rows),
                         "crop_hits20": sum(0 < r["final"] <= 20 for r in rows)}
    (output / "folds.json").write_text(json.dumps(folds, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(groups, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("answers", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--verify-archive", type=Path)
    args = parser.parse_args()
    train(args.inputs, args.answers, args.output, args.verify_archive)
