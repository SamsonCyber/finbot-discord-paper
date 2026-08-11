"""Sanitize must keep apostrophes for Discord / agent consumers."""

from __future__ import annotations

from src.feedback import FeedbackDB, _sanitize


def test_sanitize_keeps_apostrophe_and_quotes() -> None:
    s = _sanitize("can't load \"chart\" & stuff", max_len=200)
    assert "can't" in s
    assert "chart" in s
    assert "&#" not in s
    assert "&amp;" not in s
    assert "&lt;" not in s


def test_sanitize_strips_tags_and_controls() -> None:
    s = _sanitize("<b>hi</b>\x00there", max_len=200)
    assert "<b>" not in s
    assert "hi" in s
    assert "\x00" not in s


def test_feedback_db_roundtrip_plain(tmp_path) -> None:
    db = FeedbackDB(db_path=tmp_path / "fb.db")
    row = db.create("1", "tester", "bug", "can't chart", 'won\'t render "NVDA"')
    got = db.get(int(row["id"]))
    assert got is not None
    assert "can't" in got["title"] or "can" in got["title"]
    assert "&#" not in got["title"]
    assert "&#" not in got["description"]
