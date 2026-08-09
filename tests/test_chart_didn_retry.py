"""Regression: "The chart didn't pull" must re-fire sticky, never invent DIDN.

2026-07-28 incident: Discord curly apostrophe (U+2019) in didn't → extract
DIDN → 150s essay about a fake ticker instead of re-charting ATXRF.
"""

from __future__ import annotations

from src.agent.intent import _CHART_RETRY_RE, CHART, classify_intent
from src.agent.safe_ticker import extract_tickers, normalize_user_text


def test_normalize_curly_apostrophe():
    raw = "The chart didn\u2019t pull"
    assert "'" in normalize_user_text(raw)
    assert "\u2019" not in normalize_user_text(raw)


def test_extract_tickers_never_didn_from_didnt():
    samples = [
        "The chart didn't pull",
        "The chart didn\u2019t pull",
        "The chart didn\u2018t pull",
        "chart didn't attach",
        "didn't pull",
    ]
    for s in samples:
        found = extract_tickers(s)
        assert "DIDN" not in found, f"{s!r} -> {found}"
        assert "DIDNT" not in found, f"{s!r} -> {found}"


def test_chart_retry_regex_ascii_and_curly():
    assert _CHART_RETRY_RE.search("The chart didn't pull")
    assert _CHART_RETRY_RE.search("The chart didn\u2019t pull")
    assert _CHART_RETRY_RE.search("still no chart")
    assert _CHART_RETRY_RE.search("chart failed")


def test_chart_retry_uses_sticky_not_didn():
    for text in (
        "The chart didn't pull",
        "The chart didn\u2019t pull",
        "The chart didnt pull",
    ):
        i = classify_intent(text, active_ticker="ATXRF")
        assert i.kind == CHART, text
        assert i.tickers == ["ATXRF"], (text, i.tickers)
        assert "DIDN" not in i.tickers
        assert i.max_tool_rounds >= 4
        assert i.max_tokens >= 3000
        assert "CHART RETRY" in (i.hint or "") or "sticky" in (i.hint or "").lower()


def test_chart_budget_has_tool_room():
    i = classify_intent("chart AAPL")
    assert i.kind == CHART
    assert i.max_tool_rounds >= 4
    assert i.max_tokens >= 3000


def test_bare_didn_not_sticky():
    # Explicit typed DIDN is stop-listed; sticky should win on casual bare
    i = classify_intent("DIDN", active_ticker="ATXRF")
    assert "DIDN" not in i.tickers
