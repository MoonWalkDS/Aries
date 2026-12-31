import pytest

from query_parser import parse_query


def test_archived_parser_profiles_preserve_the_two_count_rules():
    detail = "Ở bồn rửa là một phụ nữ."
    assert parse_query(detail, [])["count_min"] == 1
    assert parse_query(detail, [], profile="archive")["count_min"] == 0
    hidden = "Ảnh bếp có 3 người rõ và 2 người bị che."
    assert parse_query(hidden, [], profile="archive")["count"] == 5
    assert parse_query(hidden, [], profile="legacy")["count"] == 3
    with pytest.raises(ValueError):
        parse_query(hidden, [], profile="typo")
