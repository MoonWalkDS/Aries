"""Truy vấn một câu từ dòng lệnh, không cần mở web.

    .venv/Scripts/python.exe retrieval/query.py "Một người đang mở tủ lạnh." --top 5
In mỗi ảnh một dòng: hạng, id, điểm. --out ghi toàn bộ kết quả ra file JSON.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from search_engine import SearchEngine


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("query")
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--parser", choices=("rule", "slm", "openai"), default="rule", help="rule chạy được ngay, không cần Qwen hay API key")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    result = SearchEngine(parser_mode=args.parser).search(args.query, top=args.top)
    for rank, item in enumerate(result["results"], 1):
        print(f'{rank:>3}  {item["id"]}  {item["score"]:.3f}')
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
