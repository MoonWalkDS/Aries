"""Đánh giá trên 120 truy vấn (benchmark120.jsonl), chấm đúng ID ảnh, ghi log từng truy vấn.

    .venv/Scripts/python.exe experiments/benchmark120.py --run-id chay-lai
Ghi experiments/logs/<run-id>/: config.json (lệnh, commit, máy chạy), queries.jsonl (top 20, hạng đúng, thời gian, lỗi), summary.json.
Mỗi câu có một đáp án nên Hit@K bằng Recall@K. Thời gian gồm tách đề và xếp hạng, không gồm nạp model.
"""
from __future__ import annotations

import argparse
import datetime
import json
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "retrieval"))
from common import EXPORTS_DIR, REPO_ROOT, TRANSLATION_REVISION  # noqa: E402


def summarize(rows: list[dict]) -> dict:
    n, ranks = len(rows), [r["rank"] for r in rows if r["rank"]]   # rank 0 = không có trong top 20
    return {"n": n, "errors": sum(bool(r["error"]) for r in rows),
            **{f"Hit@{k}": round(sum(r <= k for r in ranks) / n, 4) for k in (1, 5, 10, 20)},
            "MRR@20": round(sum(1 / r for r in ranks) / n, 4), "found@20": len(ranks),
            "median_ms": round(statistics.median(r["ms"] for r in rows), 1)}


def git(*args: str) -> str | None:
    try:
        return subprocess.check_output(["git", "-C", str(REPO_ROOT), *args], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):   # gói nộp không kèm .git
        return None


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--parser", choices=("rule", "slm", "openai"), default="rule")
    args = ap.parse_args()
    out = HERE / "logs" / args.run_id
    if out.exists():
        raise SystemExit(f"{out} đã có. Chọn --run-id khác để không ghi đè log cũ.")

    import torch
    from search_engine import SearchEngine

    engine = SearchEngine(parser_mode=args.parser)
    lines = (HERE / "benchmark120.jsonl").read_text(encoding="utf-8").splitlines()
    engine.search("Một người đứng cạnh tủ lạnh.", top=20)   # làm nóng, không tính giờ
    out.mkdir(parents=True)
    config = {"run_id": args.run_id, "command": sys.argv, "parser": args.parser, "commit": git("rev-parse", "HEAD"),
              "uncommitted": git("status", "--short", "retrieval"), "exports": EXPORTS_DIR.relative_to(REPO_ROOT).as_posix(), "translation_revision": TRANSLATION_REVISION,
              "started": datetime.datetime.now().astimezone().isoformat(timespec="seconds"), "python": platform.python_version(),
              "torch": torch.__version__, "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None}
    (out / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    rows = []
    with (out / "queries.jsonl").open("w", encoding="utf-8") as f:
        for case in map(json.loads, lines):
            top, error, started = [], None, time.perf_counter()
            try:
                top = [r["id"] for r in engine.search(case["query"], top=20)["results"]]
            except Exception as exc:  # noqa: BLE001 - một câu lỗi thì ghi lại và chạy tiếp, tính là trượt
                error = repr(exc)
            rows.append({"id": case["id"], "answer": case["answer"], "rank": top.index(case["answer"]) + 1 if case["answer"] in top else 0,
                         "ms": round((time.perf_counter() - started) * 1000, 1), "error": error, "top20": top})
            f.write(json.dumps(rows[-1], ensure_ascii=False) + "\n")
    summary = summarize(rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary), f"\nLog: {out}")


if __name__ == "__main__":
    main()
