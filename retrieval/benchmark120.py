import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RETRIEVAL_DIR = Path(__file__).resolve().parent
for path in (ROOT, RETRIEVAL_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import final_config as cfg
from final_search import FinalSearchEngine

DEFAULT_VARIANTS = [
    {"name": "current", "count_bonus": cfg.COUNT_BONUS, "neighbor_span": cfg.NEIGHBOR_SPAN},
]


def evaluate(engine, rows, variant):
    cfg.COUNT_BONUS = float(variant.get("count_bonus", cfg.COUNT_BONUS))
    cfg.NEIGHBOR_SPAN = int(variant.get("neighbor_span", cfg.NEIGHBOR_SPAN))
    hits = {1: 0, 5: 0, 10: 0, 20: 0}
    ranks = []
    latencies = []
    profile = None

    for row in rows:
        started = time.perf_counter()
        result = engine.search(row["query"], top=20)
        latencies.append((time.perf_counter() - started) * 1000)
        profile = result["ranking_profile"]
        ids = [item["id"] for item in result["results"]]
        rank = ids.index(row["answer"]) + 1 if row["answer"] in ids else 0
        if rank:
            ranks.append(rank)
            for k in hits:
                if rank <= k:
                    hits[k] += 1

    total = len(rows)
    summary = {
        "name": variant.get("name", profile),
        "profile": profile,
        "count_bonus": cfg.COUNT_BONUS,
        "neighbor_span": cfg.NEIGHBOR_SPAN,
        "n": total,
        "R@1": round(hits[1] / total, 4),
        "R@5": round(hits[5] / total, 4),
        "R@10": round(hits[10] / total, 4),
        "R@20": round(hits[20] / total, 4),
        "MRR@20": round(sum(1 / rank for rank in ranks) / total, 4),
        "mean_rank_found": round(statistics.mean(ranks), 2) if ranks else None,
        "found@20": len(ranks),
        "mean_latency_ms": round(statistics.mean(latencies), 1),
        "median_latency_ms": round(statistics.median(latencies), 1),
    }
    return summary


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--queries", default="data/runtime/benchmark120.jsonl")
    parser.add_argument("--out", default="data/runtime/benchmark120_results.jsonl")
    parser.add_argument("--variants", default=json.dumps(DEFAULT_VARIANTS))
    parser.add_argument("--variants-file", default=None)
    args = parser.parse_args()

    rows = [json.loads(line) for line in Path(args.queries).read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.variants_file:
        variants = json.loads(Path(args.variants_file).read_text(encoding="utf-8"))
    else:
        variants = json.loads(args.variants)
    engine = FinalSearchEngine()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    for variant in variants:
        summary = evaluate(engine, rows, variant)
        payload = json.dumps(summary, ensure_ascii=False)
        print(payload, flush=True)
        with out.open("a", encoding="utf-8") as handle:
            handle.write(payload + "\n")


if __name__ == "__main__":
    main()
