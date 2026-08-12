"""Scope-first subject resolution: no sticky on market, sticky on name TA."""

from __future__ import annotations

from src.agent.intent import SCAN, classify_intent
from src.agent.subject_resolve import resolve_subject


def test_market_scope_never_binds_sticky():
    r = resolve_subject("whats oversold rn", active_ticker="NVDA")
    assert r.scope == "market"
    assert r.sticky_bound is False
    assert r.tickers == ()
    i = classify_intent("whats oversold rn", active_ticker="ITS")
    assert i.kind == SCAN
    assert i.tickers == []


def test_name_anaphora_binds_valid_sticky():
    r = resolve_subject("its not overbought?", active_ticker="NVDA")
    assert r.scope == "name"
    assert r.sticky_bound is True
    assert r.tickers == ("NVDA",)
    i = classify_intent("its not overbought?", active_ticker="NVDA")
    assert i.tickers == ["NVDA"]
    assert "ITS" not in i.tickers


def test_poisoned_its_sticky_ignored():
    r = resolve_subject("its not overbought?", active_ticker="ITS")
    assert r.sticky_bound is False
    assert "ITS" not in r.tickers
    i = classify_intent("whats oversold rn", active_ticker="ITS")
    assert i.kind == SCAN and i.tickers == []


def test_explicit_ticker_wins_over_sticky():
    r = resolve_subject("is AAPL oversold?", active_ticker="NVDA")
    assert r.scope == "name"
    assert r.sticky_bound is False
    assert r.tickers == ("AAPL",)


def test_short_ta_with_sticky():
    r = resolve_subject("overbought?", active_ticker="MSFT")
    assert r.scope == "name"
    assert r.sticky_bound is True
    assert r.tickers == ("MSFT",)


def test_banter_no_subject():
    r = resolve_subject("yo", active_ticker="NVDA")
    assert r.scope == "banter"
    assert r.tickers == ()
