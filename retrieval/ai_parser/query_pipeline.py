"""
Query parser for Person-aware Retrieval (Vietnamese-only pipeline).
- Uses llama.cpp server with Qwen-4B GGUF for structured parsing.
- No translation: parsing, embedding, cosine similarity all in Vietnamese.
"""
import json
import time
import subprocess
import requests
from typing import Dict, Any, Optional
from . import config


QUERY_SCHEMA = {
    "type": "object",
    "properties": {
        "persons": {
            "type": "array",
            "items": {"type": "string"}
        },
        "person_count_constraint": {
            "type": "object",
            "properties": {
                "min_count": {"type": "integer"},
                "max_count": {"type": ["integer", "null"]}
            },
            "required": ["min_count", "max_count"],
            "additionalProperties": False
        }
    },
    "required": ["persons", "person_count_constraint"],
    "additionalProperties": False
}

SYSTEM_PROMPT = """Bạn là bộ phân tích truy vấn truy xuất ảnh tiếng Việt. Chỉ trả về JSON hợp lệ, không giải thích.

Nhiệm vụ:
1) "persons": danh sách các người riêng biệt cần tìm. Mỗi phần tử mô tả đúng 1 người, viết bằng tiếng Việt tự nhiên, gộp đầy đủ ngoại hình/trang phục/hành động/vị trí của cùng người đó vào một chuỗi. Không tách 1 người thành nhiều phần tử. Không trùng lặp cùng một người.
2) "person_count_constraint.min_count": số người tối thiểu trong ảnh. Nếu truy vấn không nêu tổng số người, đặt bằng số người riêng biệt trong "persons".
3) "person_count_constraint.max_count": số người tối đa trong ảnh, hoặc null nếu không có giới hạn trên.

Quy tắc:
- min_count >= số phần tử trong "persons".
- "chính xác N người" => min_count=max_count=N.
- "ít nhất N người" => min_count=max(N, len(persons)), max_count=null.
- "tối đa N người" => min_count=len(persons), max_count=N (nếu N>=len(persons), ngược lại max_count=null).
- "từ A đến B người" => min_count=max(A,len(persons)), max_count=B.
- Nếu truy vấn chỉ mô tả K người cụ thể nhưng KHÔNG nói "chỉ có", "chính xác", "tối đa", "duy nhất K người", thì mặc định max_count=null vì ảnh có thể có thêm người khác ngoài K người được mô tả.
- Ràng buộc mâu thuẫn: giữ min_count=max(min_count,len(persons)), đặt max_count=null.

Ví dụ:
Truy vấn: "Người đàn ông tóc đen xoăn mặc áo len xám, quần jean xanh đậm đang bê chiếc laptop bạc mở sẵn, màn hình xanh có họa tiết giống mã QR. Bên cạnh là người mặc áo sơ mi caro đỏ xanh navy cầm một vật màu trắng, và người đeo đèn trên trán mặc áo sơ mi xám đậm."
Output: {"persons":["Người đàn ông tóc đen xoăn mặc áo len xám, quần jean xanh đậm đang bê chiếc laptop bạc mở sẵn, màn hình xanh có họa tiết giống mã QR","Người mặc áo sơ mi caro đỏ xanh navy cầm một vật màu trắng","Người đeo đèn trên trán mặc áo sơ mi xám đậm"],"person_count_constraint":{"min_count":3,"max_count":null}}
Lý do: truy vấn mô tả 3 người cụ thể nhưng không giới hạn tổng số người trong ảnh; ảnh có thể có 3, 4, 5 hoặc nhiều người hơn.

Schema:
{"persons":["..."],"person_count_constraint":{"min_count":1,"max_count":null}}"""


class LlamaServerParser:
    def __init__(self):
        self.base = f"http://{config.LLAMA_HOST}:{config.LLAMA_PORT}"
        self.proc: Optional[subprocess.Popen] = None

    def start(self):
        if self.is_up():
            return
        cmd = [
            str(config.LLAMA_SERVER_EXE),
            "-m", str(config.PARSER_MODEL),
            "--host", config.LLAMA_HOST,
            "--port", str(config.LLAMA_PORT),
            "-c", str(config.LLAMA_CTX),
            "-ngl", str(config.LLAMA_N_GPU_LAYERS),
            "-t", str(config.LLAMA_THREADS),
            "-b", str(config.LLAMA_BATCH),
            "--jinja",
        ]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        deadline = time.time() + config.LLAMA_TIMEOUT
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

    def is_up(self):
        try:
            r = requests.get(self.base + "/health", timeout=2)
            return r.status_code == 200
        except Exception:
            return False

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except Exception:
                self.proc.kill()

    def parse(self, query: str) -> Dict[str, Any]:
        payload = {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Truy vấn: {query}"}
            ],
            "temperature": 0,
            "top_p": 1,
            "cache_prompt": True,
            "max_tokens": 512,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "query_parse",
                    "schema": QUERY_SCHEMA
                }
            }
        }
        for attempt in range(3):
            try:
                r = requests.post(self.base + "/v1/chat/completions", json=payload, timeout=180)
                r.raise_for_status()
                content = r.json()["choices"][0]["message"]["content"]
                obj = json.loads(content)
                return self.normalize(obj)
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(2)
        raise RuntimeError("unreachable")

    @staticmethod
    def normalize(obj: Dict[str, Any]) -> Dict[str, Any]:
        persons = obj.get("persons") or []
        if not isinstance(persons, list):
            persons = [str(persons)]
        persons = [p.strip() for p in persons if isinstance(p, str) and p.strip()]
        c = obj.get("person_count_constraint") or {}
        min_c = c.get("min_count", len(persons))
        max_c = c.get("max_count", None)
        try:
            min_c = int(min_c)
        except Exception:
            min_c = len(persons)
        if max_c is not None:
            try:
                max_c = int(max_c)
            except Exception:
                max_c = None
        min_c = max(min_c, len(persons), 0)
        if max_c is not None and max_c < min_c:
            max_c = None
        return {"persons": persons, "person_count_constraint": {"min_count": min_c, "max_count": max_c}}


# Translation removed: Vietnamese-only pipeline.
