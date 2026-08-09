"""Hybrid high-precision ticker extract: no free mid-sentence ALL-CAPS mint.

Incident: English FIRST (and friends) became research subjects because
extract_tickers minted every bare \\b([A-Z]{2,5})\\b token.
"""

from __future__ import annotations

import pytest

from src.agent.intent import BANTER, classify_intent
from src.agent.safe_ticker import extract_tickers, is_stop_ticker


# ── negatives: English ALL-CAPS must not become tickers ───────────────


@pytest.mark.parametrize(
    "text",
    [
        "someone just used agent and it searched ticker FIRST please fix this",
        "first time using this",
        "pull FIRST then wait",
        "The chart didn't pull",
        "The chart didn\u2019t pull",
    ],
)
def test_english_allcaps_not_extracted(text: str):
    found = extract_tickers(text)
    assert "FIRST" not in found, f"{text!r} -> {found}"
    assert "DIDN" not in found, f"{text!r} -> {found}"
    assert "DIDNT" not in found, f"{text!r} -> {found}"


def test_first_look_at_nvda_only_real_subject():
    found = extract_tickers("FIRST look at NVDA")
    assert "FIRST" not in found
    assert found == ["NVDA"]


def test_pull_first_then_amd_only_amd():
    found = extract_tickers("pull FIRST then AMD")
    assert "FIRST" not in found
    assert "AMD" in found
    assert found == ["AMD"]


# ── positives: cashtag / lone / phrase ────────────────────────────────


@pytest.mark.parametrize(
    "text,expected",
    [
        ("$NVDA please", ["NVDA"]),
        ("NVDA", ["NVDA"]),
        ("nvda", ["NVDA"]),
        ("nvda?", ["NVDA"]),
        ("chart AAPL", ["AAPL"]),
        ("what about TSLA earnings", ["TSLA"]),
        ("on NVDA", ["NVDA"]),
        ("AAPL chart", ["AAPL"]),
        ("NVDA thoughts?", ["NVDA"]),
        ("AAPL quick take", ["AAPL"]),
        ("What about KOSPI", ["KOSPI"]),
        ("dig into ONDS", ["ONDS"]),
    ],
)
def test_high_precision_paths(text: str, expected: list[str]):
    assert extract_tickers(text) == expected


def test_compare_pair_forms():
    both = set(extract_tickers("compare NVDA and AMD"))
    assert both == {"NVDA", "AMD"}
    both2 = set(extract_tickers("AMD vs NVDA"))
    assert both2 == {"AMD", "NVDA"}


# ── stop / sticky belt ────────────────────────────────────────────────


def test_first_is_stop_ticker():
    assert is_stop_ticker("FIRST") is True
    assert is_stop_ticker("NEXT") is True
    assert is_stop_ticker("NVDA") is False


def test_banter_still_empty():
    for s in ("yo", "gm", "sup", "hey", "hello", "HELLO", "hello?"):
        assert extract_tickers(s) == [], s


# ── intent consumes extract (no FIRST research subject) ───────────────


def test_intent_does_not_promote_first_false_positive():
    text = "someone just used agent and it searched ticker FIRST please fix this"
    intent = classify_intent(text)
    assert "FIRST" not in (intent.tickers or [])


def test_intent_first_look_at_nvda():
    intent = classify_intent("FIRST look at NVDA")
    assert "FIRST" not in intent.tickers
    assert intent.tickers == ["NVDA"]


def test_intent_banter_yo_ignores_sticky_ticker():
    intent = classify_intent("yo", active_ticker="NVDA")
    assert intent.kind == BANTER
    assert intent.tickers == []


def test_intent_chart_aapl():
    intent = classify_intent("chart AAPL")
    assert intent.tickers == ["AAPL"]


def test_mid_sentence_uppercase_is_stop_gated():
    """Mid-sentence ALL-CAPS may mint real tickers but never stop English."""
    assert extract_tickers("tbh FIRST feels mid") == []
    assert extract_tickers("tbh SPY feels mid") == ["SPY"]
    assert "DIDN" not in extract_tickers("chart DIDN pull")
    assert "NEXT" not in extract_tickers("try NEXT best")
