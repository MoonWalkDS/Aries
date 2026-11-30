import json

import pytest
import requests

from ai_parser.query_pipeline import QUERY_SCHEMA
from ai_query_adapter import QueryParserError
from search_engine import SearchEngine


def parser_engine():
    engine = SearchEngine.__new__(SearchEngine)
    engine.parser_mode, engine.known_names = 'openai', ['Linh']
    return engine


def test_openai_mode_uses_source_schema_and_shared_adapter(monkeypatch):
    monkeypatch.setenv('OPENAI_API_KEY', 'test-only-key')
    calls = []

    def post(url, **kwargs):
        assert url == 'https://api.openai.com/v1/responses'
        assert kwargs['headers']['Authorization'] == 'Bearer test-only-key'
        body = kwargs['json']
        assert body['model'] == 'gpt-6.2-sol' and body['store'] is False
        assert body['text']['format']['schema'] == QUERY_SCHEMA and body['text']['format']['strict']
        assert body['input'][-1]['content'].endswith('2: Trên bàn có cốc trắng.')
        calls.append(body)
        result = {'people': [[1]], 'group': None, 'scene': [2],
                  'person_count_constraint': {'min_count': 1, 'max_count': None}}
        message = {'type': 'message', 'content': [{'type': 'output_text', 'text': json.dumps(result)}]}
        response = requests.Response()
        response.status_code = 200
        response._content = json.dumps({'status': 'completed', 'output': [{'type': 'reasoning'}, message]}).encode()
        return response

    monkeypatch.setattr(requests, 'post', post)
    engine = parser_engine()
    assert engine.parse_query('  ')['sentences'] == [] and not calls
    parsed = engine.parse_query('Thầy Linh cầm bát. Trên bàn có cốc trắng.')
    assert parsed['people'][0]['name'] == 'Linh'
    assert parsed['people'][0]['text'] == 'Thầy Linh cầm bát.'
    assert parsed['scene'] == ['Trên bàn có cốc trắng.']
    assert len(calls) == 1


def test_openai_missing_key_fails_before_loading_the_index(monkeypatch, tmp_path):
    import ai_parser.openai_parser as provider

    monkeypatch.delenv('OPENAI_API_KEY', raising=False)
    monkeypatch.setattr(provider, 'KEY_FILE', tmp_path / '.env.openai')
    with pytest.raises(QueryParserError, match='OPENAI_API_KEY'):
        SearchEngine(index_dir=tmp_path, parser_mode='openai')


def test_openai_reads_dedicated_key_file_and_sanitizes_api_errors(monkeypatch, tmp_path):
    import ai_parser.openai_parser as provider

    monkeypatch.delenv('OPENAI_API_KEY', raising=False)
    key_file = tmp_path / '.env.openai'
    key_file.write_text('OPENAI_API_KEY=local-test-key\n', encoding='utf-8')
    monkeypatch.setattr(provider, 'KEY_FILE', key_file)

    def fail(url, **kwargs):
        assert kwargs['headers']['Authorization'] == 'Bearer local-test-key'
        response = requests.Response()
        response.status_code = 401
        response.reason = 'service returned local-test-key'
        return response

    monkeypatch.setattr(requests, 'post', fail)
    with pytest.raises(QueryParserError, match='401') as exc:
        parser_engine().parse_query('Bếp có một chiếc cốc trắng.')
    assert 'local-test-key' not in str(exc.value)
