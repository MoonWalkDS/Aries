import json

import pytest
import requests

from ai_parser.query_pipeline import QUERY_SCHEMA, SYSTEM_PROMPT
from ai_query_adapter import parse_ai_query
from query_parser import apply_edits, parse_query
from search_engine import SearchEngine


def mock_slm(monkeypatch, result):
    calls = []

    def fake_post(url, json, timeout):
        assert url.endswith('/v1/chat/completions')
        assert json['messages'][0]['content'] == SYSTEM_PROMPT
        assert json['response_format']['json_schema']['schema'] == QUERY_SCHEMA
        calls.append(json['messages'][1]['content'])
        response = requests.Response()
        response.status_code = 200
        response._content = body
        return response

    body = json.dumps({'choices': [{'message': {'content': json.dumps(result)}}]}).encode()
    monkeypatch.setattr('ai_parser.query_pipeline.requests.post', fake_post)
    return calls


def payload(people=(), group=None, scene=(), minimum=0, maximum=None):
    return {'people': [list(ids) for ids in people], 'group': group, 'scene': list(scene),
            'person_count_constraint': {'min_count': minimum, 'max_count': maximum}}


def test_search_parser_keeps_source_fragments_group_scene_and_name(monkeypatch):
    query = 'Thầy Linh mặc áo len xanh. Anh ấy cầm bát. Hai người khác đang rửa chén. Trên đảo có chảo đen.'
    calls = mock_slm(monkeypatch, payload(people=((1, 2),), group={'segments': [3], 'n': 2}, scene=(4,), minimum=3))
    engine = SearchEngine.__new__(SearchEngine)
    engine.parser_mode, engine.known_names = 'slm', ['Linh']
    assert engine.parse_query('   ')['sentences'] == [] and not calls
    result = engine.parse_query(query)
    assert len(calls) == 1 and '2: Anh ấy cầm bát.' in calls[0]
    assert result['sentences'] == parse_query(query, ['Linh'])['sentences']
    assert result['people'] == [{'text': 'Thầy Linh mặc áo len xanh. Anh ấy cầm bát.', 'gender': 'male', 'name': 'Linh'}]
    assert result['group'] == {'text': 'Hai người khác đang rửa chén.', 'n': 2}
    assert result['scene'] == ['Trên đảo có chảo đen.']
    assert result['count'] is None and result['count_min'] == 3
    assert apply_edits(result, {'count': 0, 'scene': ['cốc trắng']}, ['Linh'])['scene'] == ['cốc trắng']


@pytest.mark.parametrize(('query', 'expected'), [
    ('Ảnh bếp có 0 người. Trên bàn có cốc trắng.', 0),
    ('Ảnh bếp có 3 người rõ và 2 người bị che. Trên bàn có cốc trắng.', 5),
])
def test_explicit_rule_count_survives_slm_output(monkeypatch, query, expected):
    mock_slm(monkeypatch, payload(scene=(2,), minimum=1, maximum=1))
    result = parse_ai_query(query, [])
    assert result['count'] == expected
    assert any('cốc trắng' in scene for scene in result['scene'])
    if expected == 0:
        assert not result['people'] and result['group'] is None


@pytest.mark.parametrize('people', [(), ((99,),), ((1,), (1,))])
def test_missing_or_invalid_person_uses_rules_and_preserves_scene(monkeypatch, people):
    query = 'Một người đàn ông cầm laptop. Trên bàn có cốc trắng.'
    mock_slm(monkeypatch, payload(people=people, scene=(2,)))
    result = parse_ai_query(query, [])
    assert result['people'] == parse_query(query, [])['people']
    assert 'Trên bàn có cốc trắng.' in result['scene']
    assert result['parser_fallback']


def test_server_error_falls_back_without_dropping_query(monkeypatch):
    def fail(*args, **kwargs):
        raise requests.ConnectionError('offline')

    monkeypatch.setattr('ai_query_adapter.LlamaServerParser.parse', fail)
    query = 'Một người đàn ông mở tủ lạnh.'
    result = parse_ai_query(query, [])
    assert result['people'] == parse_query(query, [])['people']
    assert result['parser_fallback'] == ['server']


def test_split_adjacent_people_and_keep_unassigned_object_detail(monkeypatch):
    query = 'Một người bê laptop bạc, bên cạnh là người áo caro và người đeo đèn. Trên bàn có cốc trắng.'
    mock_slm(monkeypatch, payload(people=((1,), (2,), (3,)), minimum=3))
    result = parse_ai_query(query, [])
    assert len(result['people']) == 3
    assert 'đeo đèn' in result['people'][2]['text']
    assert result['scene'] == ['Trên bàn có cốc trắng.']


def test_opening_group_does_not_cap_total_and_locative_gender_survives(monkeypatch):
    query = 'Hai người đàn ông đang nấu ăn. Bên phải là người phụ nữ mặc áo đỏ. Trên bàn có cốc trắng.'
    mock_slm(monkeypatch, payload(people=((2,),), group={'segments': [1], 'n': 2}, scene=(3,), minimum=3))
    result = parse_ai_query(query, [])
    assert result['count'] is None and result['count_min'] == 3
    assert result['group']['n'] == 2
    assert result['people'][0]['gender'] == 'female'


def test_only_two_people_is_an_explicit_total(monkeypatch):
    query = 'Chỉ có hai người đàn ông đang nấu ăn. Trên bàn có cốc trắng.'
    mock_slm(monkeypatch, payload(group={'segments': [1], 'n': 2}, scene=(2,), minimum=2))
    result = parse_ai_query(query, [])
    assert result['count'] == result['count_min'] == result['count_max'] == 2
