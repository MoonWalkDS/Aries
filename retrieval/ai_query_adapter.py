"""Adapt the parser from AI.zip to the retrieval and web query schema."""
import requests

from ai_parser.query_pipeline import LlamaServerParser
from common import find_names, split_sentences
from query_parser import detect_gender


class QueryParserError(RuntimeError):
    """The local SLM did not return a usable parse."""


def parse_ai_query(query: str, known_names: list[str]) -> dict:
    sentences = split_sentences(query)
    text = " ".join(sentences)
    parsed = {
        "sentences": sentences, "names": find_names(text, known_names),
        "count": None, "count_min": 0,
        "people": [], "group": None, "scene": list(sentences),
    }
    if not sentences:
        return parsed

    parser = LlamaServerParser()
    try:
        result = parser.parse(text)
    except (requests.RequestException, ValueError, LookupError, TypeError, AttributeError) as exc:
        raise QueryParserError(f"Lỗi parser SLM tại {parser.base}. Kiểm tra llama-server và model GGUF.") from exc

    bounds = result["person_count_constraint"]
    minimum, maximum = bounds["min_count"], bounds["max_count"]
    parsed.update(count=minimum if minimum == maximum else None, count_min=minimum)
    for description in result["persons"]:
        names = find_names(description, known_names)
        parsed["people"].append({
            "text": description, "gender": detect_gender(description),
            "name": names[0] if names else None,
        })
        parsed["names"].extend(name for name in names if name not in parsed["names"])
    return parsed
