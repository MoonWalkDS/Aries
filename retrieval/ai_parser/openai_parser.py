"""Classify source segments with OpenAI's Responses API."""
import json
import os
from pathlib import Path

import requests
from dotenv import dotenv_values
from person_label_notes import PERSON_LABEL_PROMPT

from .metadata_rewrite import REWRITE_PROMPT, REWRITE_SCHEMA, person_label_schema
from .query_pipeline import QUERY_SCHEMA, SYSTEM_PROMPT, numbered_query

KEY_FILE = Path(__file__).resolve().parents[2] / ".env.openai"
MODEL = "gpt-6.2-sol"


class OpenAIQueryError(RuntimeError):
    """A sanitized error safe to display in the local web UI."""


def api_key() -> str:
    values = dotenv_values(KEY_FILE, encoding="utf-8-sig", interpolate=False)
    key = (values.get("OPENAI_API_KEY") or "").strip() or os.getenv("OPENAI_API_KEY", "").strip()
    if not key:
        raise OpenAIQueryError("Thiếu OPENAI_API_KEY. Sao chép .env.openai.example thành .env.openai ở gốc repo rồi điền key.")
    return key


def parse(segments: list[str], *, rewrite: bool = False, label_catalog=None) -> dict:
    schema, prompt, name = QUERY_SCHEMA, SYSTEM_PROMPT, "query_parse"
    if rewrite:
        schema = {
            **schema,
            "properties": {**schema["properties"], "metadata_query": REWRITE_SCHEMA},
            "required": [*schema["required"], "metadata_query"],
        }
        prompt += REWRITE_PROMPT
        name = "query_parse_metadata"
        if label_catalog:
            schema["properties"]["person_labels"] = person_label_schema(label_catalog)
            schema["required"].append("person_labels")
            prompt += (
                "\nĐiền person_labels cho từng người có đủ bằng chứng. Dùng chính mảng segments của người đó "
                "trong people, kèm 0-3 nhãn có sẵn phù hợp. Ưu tiên màu áo và tên nêu trong câu. "
                "Loại áo có thể bị nhầm. Khi nhiều nhãn đều có thể đúng, đừng khẳng định một người duy nhất. "
                "Danh mục nhãn người và màu áo trong chỉ mục: "
                + json.dumps(label_catalog, ensure_ascii=False)
                + PERSON_LABEL_PROMPT
            )
    try:
        response = requests.post(
            "https://api.openai.com/v1/responses",
            headers={"Authorization": f"Bearer {api_key()}"},
            json={
                "model": MODEL,
                "input": [{"role": "developer", "content": prompt},
                          {"role": "user", "content": numbered_query(segments)}],
                "text": {"format": {"type": "json_schema", "name": name,
                                    "schema": schema, "strict": True}},
                "reasoning": {"effort": "low"},
                "max_output_tokens": 2048,
                "store": False,
            },
            timeout=(5, 60),
            allow_redirects=False,
        )
        response.raise_for_status()
    except requests.HTTPError as exc:
        status = exc.response.status_code
        hint = {401: "Kiểm tra OPENAI_API_KEY.", 403: "Kiểm tra quyền truy cập model.",
                429: "Kiểm tra hạn mức hoặc số dư API."}.get(status, "Thử lại truy vấn.")
        raise OpenAIQueryError(f"OpenAI API trả lỗi {status}. {hint}") from None
    except requests.RequestException:
        raise OpenAIQueryError("Không kết nối được OpenAI API hoặc yêu cầu quá thời gian.") from None

    try:
        body = response.json()
        if body["status"] != "completed":
            raise ValueError("Incomplete response")
        parts = [item for message in body["output"] if message["type"] == "message"
                 for item in message["content"]]
        if any(item["type"] == "refusal" for item in parts):
            raise OpenAIQueryError("OpenAI từ chối tách truy vấn này.")
        result = json.loads("".join(item["text"] for item in parts if item["type"] == "output_text"))
        if not isinstance(result, dict):
            raise ValueError("Expected a JSON object")
        return result
    except (ValueError, KeyError, TypeError):
        raise OpenAIQueryError("OpenAI trả kết quả tách đề không hợp lệ hoặc chưa hoàn tất.") from None
