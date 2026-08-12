"""Conversational subject: sticky owns follow-ups; no English free-mint.

Incident: "its not overbought?" free-minted subject ITS (empty dossier, no RSI).
Fix is structural (ticker-first extract only) + sticky follow-up, not word lists.
Agent decides tools (get_technicals vs chart vs dossier) from the ask.
"""

from __future__ import annotations

import pytest

from src.agent.intent import CASUAL, CHART, classify_intent
from src.agent.safe_ticker import extract_tickers


# ── extract: conversational English stays empty (structure, not denylist) ─


@pytest.mark.parametrize(
    "text",
    [
        "its not overbought?",
        "ITS not overbought?",
        "wtf its not overbought?",
        "it's not overbought",
        "it\u2019s not overbought",
        "is it overbought?",
        "is this oversold?",
        "looks extended to me",
        "seems stretched",
        "rsi overbought?",
        "whats the rsi",
        "what is the rsi on this",
        "macd cross?",
        "pretty hot on rsi",
        "not overbought?",
        "overbought?",
    ],
)
def test_conversational_followup_extract_empty(text: str):
    found = extract_tickers(text)
    assert found == [], f"{text!r} -> {found} (must not free-mint English)"


def test_ticker_first_still_extracts():
    assert extract_tickers("NVDA") == ["NVDA"]
    assert extract_tickers("NVDA short interest") == ["NVDA"]
    assert extract_tickers("OPEN earnings") == ["OPEN"]
    assert extract_tickers("nvda thoughts?") == ["NVDA"]
    assert extract_tickers("chart AAPL") == ["AAPL"]
    assert extract_tickers("$OPEN") == ["OPEN"]
    assert extract_tickers("is AAPL overbought?") == ["AAPL"]
    assert extract_tickers("tbh SPY feels mid") == ["SPY"]


# ── intent: sticky + agent tool surface ────────────────────────────────


@pytest.mark.parametrize(
    "text",
    [
        "its not overbought?",
        "wtf its not overbought?",
        "is it overbought?",
        "overbought?",
        "is this extended?",
        "whats the rsi",
        "looks extended",
        "yeah but volume?",
    ],
)
def test_sticky_followup_is_conversational(text: str):
    intent = classify_intent(text, active_ticker="NVDA")
    assert intent.tickers == ["NVDA"], f"{text!r} -> {intent.tickers}"
    assert intent.kind == CASUAL
    allow = intent.tool_allowlist or set()
    assert "get_technicals" in allow, f"agent needs technicals for {text!r}"
    assert "chart" in allow
    # Hint should hand tool choice to the agent, not hard-route one path
    assert "FOLLOW-UP" in (intent.hint or "") or "sticky" in (intent.hint or "").lower()


def test_followup_without_sticky_does_not_invent_ticker():
    intent = classify_intent("its not overbought?", active_ticker=None)
    assert intent.tickers == []
    assert "ITS" not in (intent.tickers or [])


def test_explicit_ticker_wins_over_sticky():
    intent = classify_intent("is AAPL overbought?", active_ticker="NVDA")
    assert intent.tickers == ["AAPL"]


def test_chart_path_still_has_technicals():
    intent = classify_intent("chart NVDA")
    assert intent.kind == CHART
    assert "get_technicals" in (intent.tool_allowlist or set())
