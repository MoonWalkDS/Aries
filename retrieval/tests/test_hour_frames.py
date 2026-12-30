from types import SimpleNamespace

import pytest

pytest.importorskip("requests")

import web_app  # noqa: E402


def test_hour_frames_sorts_by_number_within_the_hour(monkeypatch):
    ids = ["09_10", "09_2", "10_1", "09_1"]
    monkeypatch.setattr(web_app, "SEARCH", SimpleNamespace(image_ids=ids), raising=False)
    assert web_app.hour_frames("09_2") == ["09_1", "09_2", "09_10"]
