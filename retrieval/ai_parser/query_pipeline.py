"""Phân loại các đoạn của câu truy vấn qua Qwen 4B và llama.cpp."""
import json
import subprocess
import time
from typing import Any, Dict, Optional

import requests

from . import config


_SEGMENT_IDS = {"type": "array", "items": {"type": "integer", "minimum": 1}}
QUERY_SCHEMA = {
    "type": "object",
    "properties": {
        "people": {"type": "array", "items": _SEGMENT_IDS},
        "group": {
            "anyOf": [
                {"type": "object", "properties": {
                    "segments": _SEGMENT_IDS, "n": {"type": "integer", "minimum": 1}},
                 "required": ["segments", "n"], "additionalProperties": False},
                {"type": "null"},
            ],
        },
        "scene": _SEGMENT_IDS,
        "person_count_constraint": {
            "type": "object",
            "properties": {
                "min_count": {"type": "integer", "minimum": 0},
                "max_count": {"type": ["integer", "null"], "minimum": 0},
            },
            "required": ["min_count", "max_count"],
            "additionalProperties": False,
        },
    },
    "required": ["people", "group", "scene", "person_count_constraint"],
    "additionalProperties": False,
}

SYSTEM_PROMPT = """Tách truy vấn tìm ảnh bếp từ các đoạn tiếng Việt được đánh số. Chỉ trả về JSON theo schema.
- people: mỗi mảng ID mô tả đúng một người riêng biệt. Gộp đại từ, ngoại hình, quần áo, hành động, đồ đang cầm và vị trí của cùng người vào một mảng. Chuyển sang mảng mới khi mô tả người khác. Không dùng cùng ID cho hai người.
- group: một nhóm người được mô tả chung, gồm ID các đoạn và n là số người trong nhóm. Chỉ dùng khi có mô tả chung tách biệt với people, ví dụ hai người khác đang rửa bát. Nếu không có, trả null. Nếu có thêm nhóm riêng với hành động khác, giữ các đoạn đó trong scene và tính họ trong số tối thiểu.
- scene: ID các đoạn nói về đồ vật, vị trí, trạng thái và bố cục chung. Có thể dùng lại ID từ people hoặc group nếu đoạn cũng có chi tiết cảnh. Giữ đủ chi tiết có trong đầu vào, kể cả bếp trống.
- person_count_constraint: tổng số người tối thiểu và tối đa trong ảnh. Nêu tổng chính xác thì đặt hai số bằng nhau, kể cả 0. Cộng người nhìn rõ và bị che khi đề nêu hai số. Nếu chỉ tả K người và không giới hạn tổng, max_count là null. Đồ vật có số lượng không tính vào số người.

Ví dụ:
1: Thầy Linh mặc áo len xanh.
2: Anh ấy cầm bát.
3: Hai người khác đang rửa chén.
4: Trên đảo có chảo đen.
{"people":[[1,2]],"group":{"segments":[3],"n":2},"scene":[4],"person_count_constraint":{"min_count":3,"max_count":null}}"""


def numbered_query(segments: list[str]) -> str:
    numbered = "\n".join(f"{i}: {text}" for i, text in enumerate(segments, 1))
    return f"Các đoạn của truy vấn:\n{numbered}"


class LlamaServerParser:
    def __init__(self):
        self.base = f"http://{config.LLAMA_HOST}:{config.LLAMA_PORT}"
        self.proc: Optional[subprocess.Popen] = None

    def start(self):
        if self.is_up():
            return
        for path in (config.LLAMA_SERVER_EXE, config.PARSER_MODEL):
            if not path.exists():
                raise RuntimeError(f"Thiếu file {path}. Tải theo mục Chọn cách tách đề trong README, hoặc chọn 4 (theo luật).")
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
        log_path = config.RUNTIME_DIR / "llama-server.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("wb") as log:
            # Không dùng CREATE_NO_WINDOW: Qwen phải chung cửa sổ với web để đóng cửa sổ là tắt cả hai.
            self.proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        deadline = time.time() + config.LLAMA_TIMEOUT
        while time.time() < deadline:
            if self.is_up():
                return
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server dừng khi khởi động. Xem {log_path}.")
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

    def parse(self, segments: list[str]) -> Dict[str, Any]:
        payload = {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": numbered_query(segments)}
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
                if not isinstance(obj, dict):
                    raise ValueError("Kết quả tách đề phải là một object JSON.")
                return obj
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(2)
        raise RuntimeError("unreachable")
