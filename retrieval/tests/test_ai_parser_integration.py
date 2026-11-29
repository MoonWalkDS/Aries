import json

import pytest

from search_engine import SearchEngine


@pytest.mark.parametrize(("people", "minimum", "maximum", "count"), [
    (["Thầy Linh đang mở tủ lạnh"], 1, 3, None),
    ([], 0, 0, 0),
])
def test_search_uses_ai_parse_output(monkeypatch, people, minimum, maximum, count):
    query = "Bếp có một chiếc cốc trắng."
    calls = []

    def fake_post(url, json, timeout):
        import requests
        from ai_parser.query_pipeline import QUERY_SCHEMA, SYSTEM_PROMPT

        assert url.endswith("/v1/chat/completions")
        assert json["messages"][0]["content"] == SYSTEM_PROMPT
        assert json["response_format"]["json_schema"]["schema"] == QUERY_SCHEMA
        calls.append(json["messages"][1]["content"])
        response = requests.Response()
        response.status_code = 200
        response._content = body
        return response

    content = json.dumps({"persons": people, "person_count_constraint": {"min_count": minimum, "max_count": maximum}})
    body = json.dumps({"choices": [{"message": {"content": content}}]}).encode()
    monkeypatch.setattr("ai_parser.query_pipeline.requests.post", fake_post)
    engine = SearchEngine.__new__(SearchEngine)
    engine.parser_mode = "slm"
    engine.known_names = ["Linh"]
    assert engine.parse_query("   ")["sentences"] == []
    parsed = engine.parse_query(query)
    assert calls == [f"Truy vấn: {query}"]
    assert [person["text"] for person in parsed["people"]] == people
    assert parsed["count"] == count
    assert parsed["count_min"] == minimum
    assert parsed["scene"] == [query]
    if people:
        assert parsed["people"][0]["name"] == "Linh"
