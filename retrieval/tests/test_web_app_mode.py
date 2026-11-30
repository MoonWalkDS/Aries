"""Chọn chế độ lọc trước khi nạp model: cờ dòng lệnh thắng biến môi trường."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from web_app import resolve_filter_mode  # noqa: E402


def test_defaults_to_hard():
    assert resolve_filter_mode([], {}) == "hard"


@pytest.mark.parametrize("value", ["soft", " HARD ", "SoFt"])
def test_environment_mode(value):
    assert resolve_filter_mode([], {"ARIES_FILTER_MODE": value}) == value.strip().lower()


@pytest.mark.parametrize("flag, expected", [("--soft", "soft"), ("--hard", "hard"), ("--SOFT", "soft")])
def test_flag_overrides_environment(flag, expected):
    assert resolve_filter_mode(["--no-browser", flag], {"ARIES_FILTER_MODE": "hard"}) == expected


def test_last_mode_flag_wins():
    assert resolve_filter_mode(["--soft", "--hard"], {}) == "hard"


@pytest.mark.parametrize("value", ["both", "1", "soft-ish"])
def test_invalid_environment_rejected(value):
    with pytest.raises(ValueError, match="ARIES_FILTER_MODE"):
        resolve_filter_mode([], {"ARIES_FILTER_MODE": value})
