import json
from types import SimpleNamespace

import pytest
import requests

from ai_parser import openai_parser
from ai_parser.query_pipeline import QUERY_SCHEMA
from ai_query_adapter import QueryParserError
from crop_metadata import MetadataConstraints
from search_engine import SearchEngine


def parser_engine():
    engine = SearchEngine.__new__(SearchEngine)
    engine.parser_mode, engine.known_names = 'openai', ['Linh']
    engine.reranker = None
    return engine


def test_openai_mode_uses_source_schema_and_shared_adapter(monkeypatch, tmp_path):
    monkeypatch.setattr(openai_parser, 'KEY_FILE', tmp_path / '.env.openai')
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


def test_openai_get_search_requires_json_post(monkeypatch):
    import web_app

    monkeypatch.setattr(web_app, 'SEARCH', SimpleNamespace(parser_mode='openai'), raising=False)
    monkeypatch.setattr(web_app, 'run_search', lambda *args: pytest.fail('GET must not call OpenAI'))
    handler = SimpleNamespace(path='/api/search?q=test', _json=lambda data, code=200: code)
    assert web_app.Handler.do_GET(handler) == 405


def test_openai_rewrite_uses_one_request_and_preserves_source(monkeypatch, tmp_path):
    monkeypatch.setattr(openai_parser, 'KEY_FILE', tmp_path / '.env.openai')
    monkeypatch.setenv('OPENAI_API_KEY', 'fake-key-for-test')
    calls = []

    def post(url, **kwargs):
        body = kwargs['json']
        calls.append(body)
        assert 'metadata_query' in body['text']['format']['schema']['required']
        assert 'person_labels' in body['text']['format']['schema']['required']
        assert 'counter_left' in body['input'][0]['content']
        result = {
            'people': [[1]], 'group': None, 'scene': [2, 3],
            'person_count_constraint': {'min_count': 1, 'max_count': None},
            'person_labels': [{'segments': [1], 'labels': ['Sơ mi xanh', 'Caro đỏ']},
                              {'segments': [99], 'labels': ['Tên sai']}],
            'metadata_query': {
                'phrases': [{'segments': [2], 'text': 'thớt trên đảo bếp'},
                            {'segments': [3], 'text': 'chảo trên đảo bếp'}],
                'object_zones': [{'segments': [2], 'object': 'cutting board', 'zone': 'island'},
                                 {'segments': [3], 'object': 'pan', 'zone': 'island'},
                                 {'segments': [99], 'object': 'cup', 'zone': 'sink'}],
                'person_zones': [{'segments': [1], 'color': 'blue', 'zone': 'sink'},
                                 {'segments': [2], 'color': 'invalid', 'zone': 'sink'}],
            },
        }
        message = {'type': 'message', 'content': [{'type': 'output_text', 'text': json.dumps(result)}]}
        response = requests.Response()
        response.status_code = 200
        response._content = json.dumps({'status': 'completed', 'output': [message]}).encode()
        return response

    monkeypatch.setattr(requests, 'post', post)
    engine = parser_engine()
    engine.query_rewrite = True
    engine.rewrite_metadata = SimpleNamespace(label_catalog={'Sơ mi xanh': ['blue'], 'Caro đỏ': ['red']})
    query = 'Một người áo xanh dương đứng cạnh chậu rửa. Trên đảo bếp có thớt. Không có chảo trên đảo bếp.'
    parsed = engine.parse_query(query)
    assert len(calls) == 1
    assert ' '.join(parsed['sentences']) == query
    assert parsed['count'] is None and parsed['count_min'] == 1
    assert parsed['people'][0]['label_hints'] == ['Sơ mi xanh']
    assert parsed['metadata_query'] == {
        'phrases': [{'segments': [2], 'text': 'thớt trên đảo bếp'}],
        'object_zones': [{'segments': [2], 'object': 'cutting board', 'zone': 'island'}],
        'person_zones': [{'segments': [1], 'color': 'blue', 'zone': 'sink'}],
    }


def test_metadata_cues_preserve_person_and_zone_association(tmp_path):
    records = {
        '08_1.jpg': {'nguoi': [{'vung': 'sink', 'ngoai_hinh': {'top_color': 'blue'}}]},
        '08_2.jpg': {'nguoi': [{'vung': 'island', 'ngoai_hinh': {'top_color': 'blue'}},
                             {'vung': 'sink', 'ngoai_hinh': {'top_color': 'red'}}]},
    }
    path = tmp_path / 'metadata.json'
    path.write_text(json.dumps(records), encoding='utf-8')
    index = MetadataConstraints(path)
    parsed = {'sentences': [], 'metadata_query': {
        'person_zones': [{'segments': [1], 'zone': 'sink', 'color': 'blue'}],
    }}
    assert index.score_rewrite(parsed, ['08_1', '08_2', '08_3']).tolist() == [1.0, 0.0, 0.0]


def test_openai_manual_edits_use_source_sentences_without_another_request(monkeypatch):
    class ReachedRanker(Exception):
        pass

    engine = parser_engine()
    query = 'Thầy Linh cầm bát. Trên bàn có cốc trắng.'

    def encode(parsed):
        assert parsed['sentences'] == ['Thầy Linh cầm bát.', 'Trên bàn có cốc trắng.']
        assert parsed['scene'] == ['cốc trắng'] and parsed['edited'] is True
        raise ReachedRanker

    monkeypatch.setattr(engine, 'parse_query', lambda *_: pytest.fail('Edited search must not call OpenAI'))
    monkeypatch.setattr(engine, '_encode_query', encode)
    with pytest.raises(ReachedRanker):
        engine.search(query, edits={'scene': ['cốc trắng']})
