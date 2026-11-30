from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import requests

import final_config as cfg

QUERY_SCHEMA = {
    "type": "object",
    "properties": {
        "persons": {"type": "array", "items": {"type": "string"}},
        "person_count_constraint": {
            "type": "object",
            "properties": {
                "min_count": {"type": "integer"},
                "max_count": {"type": ["integer", "null"]},
            },
            "required": ["min_count", "max_count"],
            "additionalProperties": False,
        },
    },
    "required": ["persons", "person_count_constraint"],
    "additionalProperties": False,
}

SYSTEM_PROMPT = """Bạn là bộ phân tích truy vấn truy xuất ảnh tiếng Việt. Chỉ trả về JSON hợp lệ, không giải thích.

Nhiệm vụ:
1) "persons": danh sách mọi người riêng biệt được nhắc đến. Đọc HẾT câu, kể cả các cụm ở cuối như "phía sau có...", "bên cạnh là...", "còn người...", "cùng người...". Mỗi phần tử mô tả đúng 1 người, gộp ngoại hình/trang phục/hành động/vị trí của cùng người đó vào một chuỗi. Gộp các lần nhắc lại cùng một người (thầy Linh / anh ấy / người đó) thành MỘT phần tử. Không tách 1 người thành nhiều phần tử.
2) "person_count_constraint.min_count": số người tối thiểu trong ảnh, ưu tiên theo các từ chỉ số lượng trong truy vấn.
3) "person_count_constraint.max_count": số người tối đa trong ảnh, hoặc null nếu không có giới hạn trên.

Quy tắc đếm người (áp dụng theo thứ tự ưu tiên):
- "chính xác N người", "chỉ có N người", "duy nhất N người", "có N người đang...", "N người đang..." => min_count=max_count=N, dù bạn chỉ liệt kê được ít hơn N người.
- "đứng một mình", "một mình", "không có ai khác", "trong bếp không có ai khác" => min_count=max_count=1.
- "ít nhất N người", "hơn N người", "từ N người trở lên" => min_count=N, max_count=null.
- "tối đa N người", "không quá N người", "dưới N người" => min_count=len(persons), max_count=N.
- "từ A đến B người", "khoảng A đến B người" => min_count=A, max_count=B.
- Mỗi cụm "phía sau có người...", "bên cạnh có người...", "còn người...", "cùng người..." là một người riêng; phải thêm vào "persons" trước khi đếm.
- Nếu không có từ chỉ tổng số thì min_count=len(persons), max_count=null. Không tự đặt max_count bằng số người đã mô tả.
- Ràng buộc mâu thuẫn: giữ min_count=max(min_count,len(persons)), nếu max_count<min_count thì đặt max_count=null.

Ví dụ 1:
Truy vấn: "Bốn người đang đứng trò chuyện trong bếp: người áo len xám, người đeo kính áo navy, người đội mũ áo xám, và người áo xanh cạnh bếp."
Output: {"persons":["người áo len xám","người đeo kính áo navy","người đội mũ áo xám","người áo xanh cạnh bếp"],"person_count_constraint":{"min_count":4,"max_count":4}}

Ví dụ 2:
Truy vấn: "Người đàn ông áo polo xanh đang bước ngang bếp. Phía sau, người áo nỉ xám cầm vật nhỏ, còn người áo sơ mi trắng ngồi trên sofa."
Output: {"persons":["Người đàn ông áo polo xanh đang bước ngang bếp","người áo nỉ xám cầm vật nhỏ","người áo sơ mi trắng ngồi trên sofa"],"person_count_constraint":{"min_count":3,"max_count":null}}

Ví dụ 3:
Truy vấn: "Một người đàn ông áo xanh đứng một mình nấu ăn. Trong bếp không có ai khác."
Output: {"persons":["Một người đàn ông áo xanh đứng một mình nấu ăn"],"person_count_constraint":{"min_count":1,"max_count":1}}

Ví dụ 4:
Truy vấn: "Ít nhất 6 người trong bếp, có thầy Linh áo len xanh đứng gần bồn rửa; anh ấy đeo kính. Phía sau có người áo caro đỏ và người áo kem."
Output: {"persons":["thầy Linh áo len xanh đứng gần bồn rửa, đeo kính","người áo caro đỏ","người áo kem"],"person_count_constraint":{"min_count":6,"max_count":null}}
Lý do: "anh ấy" là thầy Linh nên chỉ tính một người; "ít nhất 6 người" đặt min_count=6 dù mới mô tả 3 người.

Schema:
{"persons":["..."],"person_count_constraint":{"min_count":1,"max_count":null}}"""

SYSTEM_PROMPT_V2 = SYSTEM_PROMPT.replace(
    '- "chính xác N người", "chỉ có N người", "duy nhất N người", "có N người đang...", "N người đang..." => min_count=max_count=N, dù bạn chỉ liệt kê được ít hơn N người.',
    '- "chính xác N người", "chỉ có N người", "duy nhất N người" => min_count=max_count=N, dù bạn chỉ liệt kê được ít hơn N người.',
).replace(
    '- "ít nhất N người", "hơn N người", "từ N người trở lên" => min_count=N, max_count=null.',
    '- "ít nhất N người", "hơn N người", "từ N người trở lên" => min_count=N, max_count=null.\n- "N người đang...", "có N người đang..." (không có từ "chỉ", "duy nhất", "chính xác") => min_count=N, max_count=null; ảnh vẫn có thể có thêm người ngoài nhóm được mô tả.',
).replace(
    'Schema:\n{"persons":["..."],"person_count_constraint":{"min_count":1,"max_count":null}}',
    'Ví dụ 5:\nTruy vấn: "Bốn người đang đứng trò chuyện trong bếp: người áo len xám, người đeo kính, người đội mũ và người áo xanh."\nOutput: {"persons":["người áo len xám","người đeo kính","người đội mũ","người áo xanh"],"person_count_constraint":{"min_count":4,"max_count":null}}\nLý do: "Bốn người đang..." không có từ "chỉ/duy nhất/chính xác", nên vẫn cho phép ảnh có thêm người khác.\n\nSchema:\n{"persons":["..."],"person_count_constraint":{"min_count":1,"max_count":null}}',
)

PROMPTS = {"v1": SYSTEM_PROMPT, "v2": SYSTEM_PROMPT_V2}


def query_key(query: str) -> str:
    return hashlib.sha256(query.strip().encode("utf-8")).hexdigest()


def _person_tokens(text: str) -> set[str]:
    import re

    return set(re.findall(r"\w+", str(text).lower()))


def _dedup_persons(persons: list[str]) -> list[str]:
    kept: list[str] = []
    for person in persons:
        tokens = _person_tokens(person)
        dropped = False
        for i, other in enumerate(kept):
            other_tokens = _person_tokens(other)
            if not tokens or not other_tokens:
                continue
            inter = len(tokens & other_tokens)
            union = len(tokens | other_tokens)
            overlap = inter / union if union else 0.0
            if tokens <= other_tokens or (overlap >= 0.82 and min(len(tokens), len(other_tokens)) >= 5):
                if len(person) > len(other):
                    kept[i] = person
                dropped = True
                break
        if not dropped:
            kept.append(person)
    return kept


class LlamaServerParser:
    def __init__(self, prompt_name: str | None = None) -> None:
        self.base = f"http://{cfg.LLAMA_HOST}:{cfg.LLAMA_PORT}"
        self.system_prompt = PROMPTS.get(prompt_name or "", SYSTEM_PROMPT)
        self.proc: subprocess.Popen | None = None

    def start(self) -> None:
        if self.is_up():
            return
        cmd = [
            str(cfg.LLAMA_SERVER_EXE),
            "-m", str(cfg.PARSER_MODEL),
            "--host", cfg.LLAMA_HOST,
            "--port", str(cfg.LLAMA_PORT),
            "-c", str(cfg.LLAMA_CTX),
            "-ngl", str(cfg.LLAMA_N_GPU_LAYERS),
            "-t", str(cfg.LLAMA_THREADS),
            "-b", str(cfg.LLAMA_BATCH),
            "--jinja",
        ]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        deadline = time.time() + cfg.LLAMA_TIMEOUT
        while time.time() < deadline:
            if self.is_up():
                return
            if self.proc.poll() is not None:
                out = ""
                try:
                    out = self.proc.stdout.read()[-2000:] if self.proc.stdout else ""
                except Exception:
                    pass
                raise RuntimeError(f"llama-server exited early. Output:\n{out}")
            time.sleep(1)
        raise TimeoutError("llama-server did not become ready")

    def is_up(self) -> bool:
        try:
            return requests.get(self.base + "/health", timeout=2).status_code == 200
        except Exception:
            return False

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except Exception:
                self.proc.kill()

    def parse(self, query: str) -> dict[str, Any]:
        payload = {
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": f"Truy vấn: {query}"},
            ],
            "temperature": 0,
            "top_p": 1,
            "cache_prompt": True,
            "max_tokens": 512,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "query_parse", "schema": QUERY_SCHEMA},
            },
        }
        for attempt in range(3):
            try:
                response = requests.post(self.base + "/v1/chat/completions", json=payload, timeout=300)
                response.raise_for_status()
                content = response.json()["choices"][0]["message"]["content"]
                return self.normalize(json.loads(content))
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(2)
        raise RuntimeError("unreachable")

    @staticmethod
    def normalize(obj: dict[str, Any]) -> dict[str, Any]:
        persons = obj.get("persons") or []
        if not isinstance(persons, list):
            persons = [str(persons)]
        persons = [p.strip() for p in persons if isinstance(p, str) and p.strip()]
        persons = _dedup_persons(persons)
        if not persons:
            persons = [""]
        constraint = obj.get("person_count_constraint") or {}
        min_count = constraint.get("min_count", len(persons))
        max_count = constraint.get("max_count", None)
        try:
            min_count = int(min_count)
        except (TypeError, ValueError):
            min_count = len(persons)
        if max_count is not None:
            try:
                max_count = int(max_count)
            except (TypeError, ValueError):
                max_count = None
        min_count = max(min_count, len(persons), 0)
        if max_count is not None and max_count < min_count:
            max_count = None
        return {"persons": persons, "min_count": min_count, "max_count": max_count}


class QueryParseCache:
    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path or cfg.PARSE_CACHE)
        self.rows: dict[str, dict[str, Any]] = {}
        self.load()

    def load(self) -> None:
        if not self.path.exists():
            return
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            query = str(row.get("query") or "").strip()
            if not query:
                continue
            self.rows[query_key(query)] = row

    def get(self, query: str) -> dict[str, Any] | None:
        row = self.rows.get(query_key(query))
        if row is None:
            return None
        persons = row.get("parsed_persons_vi")
        if isinstance(persons, str):
            persons = json.loads(persons)
        if not isinstance(persons, list):
            persons = row.get("persons") or []
        if not persons:
            persons = [""]
        min_count = int(row.get("min_count") or len(persons))
        max_count = row.get("max_count")
        max_count = None if max_count in (None, "", "nan") else int(max_count)
        return LlamaServerParser.normalize({"persons": persons, "person_count_constraint": {"min_count": min_count, "max_count": max_count}})

    def put(self, query: str, parsed: dict[str, Any]) -> None:
        row = {
            "query": query,
            "persons": parsed["persons"],
            "parsed_persons_vi": json.dumps(parsed["persons"], ensure_ascii=False),
            "min_count": parsed["min_count"],
            "max_count": parsed["max_count"],
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.rows[query_key(query)] = row


def parse_cached(query: str, cache: QueryParseCache | None = None, parser: LlamaServerParser | None = None) -> dict[str, Any]:
    cache = cache or QueryParseCache()
    hit = cache.get(query)
    if hit is not None:
        return hit
    parser = parser or LlamaServerParser()
    parser.start()
    try:
        parsed = parser.parse(query)
    finally:
        parser.stop()
    cache.put(query, parsed)
    return parsed
