"""LLM adjudicator behind SubjectResolution — same entry point, rules first."""

from __future__ import annotations

import json

import pytest

from src.agent.intent import SCAN, classify_intent
from src.agent.subject_resolve import (
    adjudicator_call_count,
    needs_adjudicator,
    parse_adjudicator_payload,
    reset_adjudicator_stats,
    resolve_subject,
    sanitize_resolution,
    set_adjudicator_fn,
)


@pytest.fixture(autouse=True)
def _reset_adj():
    reset_adjudicator_stats()
    set_adjudicator_fn(None)
    yield
    set_adjudicator_fn(None)
    reset_adjudicator_stats()


def test_high_confidence_market_never_calls_adjudicator():
    calls = {"n": 0}

    def boom(text, sticky):
        calls["n"] += 1
        raise AssertionError("adjudicator must not run on market scope")

    set_adjudicator_fn(boom)
    r = resolve_subject("whats oversold rn", active_ticker="ITS", allow_llm=True)
    assert r.scope == "market"
    assert r.tickers == ()
    assert calls["n"] == 0
    assert adjudicator_call_count() == 0
    i = classify_intent("whats oversold rn", active_ticker="ITS")
    assert i.kind == SCAN and i.tickers == []


def test_high_confidence_extract_never_calls_adjudicator():
    def boom(text, sticky):
        raise AssertionError("no LLM on explicit ticker")

    set_adjudicator_fn(boom)
    r = resolve_subject("NVDA thoughts?", active_ticker="AAPL", allow_llm=True)
    assert r.scope == "name"
    assert r.tickers == ("NVDA",)
    assert r.sticky_bound is False
    assert adjudicator_call_count() == 0


def test_sticky_anaphora_never_calls_adjudicator():
    def boom(text, sticky):
        raise AssertionError("no LLM on clear anaphora")

    set_adjudicator_fn(boom)
    r = resolve_subject("its not overbought?", active_ticker="NVDA", allow_llm=True)
    assert r.scope == "name" and r.tickers == ("NVDA",) and r.sticky_bound
    assert adjudicator_call_count() == 0


def test_parse_adjudicator_payload_valid():
    raw = json.dumps(
        {
            "scope": "name",
            "tickers": ["MSFT"],
            "sticky_bound": False,
            "reason": "explicit",
        }
    )
    r = parse_adjudicator_payload(raw, sticky="NVDA")
    assert r is not None
    assert r.scope == "name"
    assert r.tickers == ("MSFT",)
    assert r.sticky_bound is False


def test_parse_rejects_english_tickers_and_market_sticky():
    raw = json.dumps(
        {
            "scope": "market",
            "tickers": ["ITS", "NVDA"],
            "sticky_bound": True,
            "reason": "bad",
        }
    )
    r = parse_adjudicator_payload(raw, sticky="ITS")
    assert r is not None
    assert r.scope == "market"
    assert r.sticky_bound is False
    assert r.tickers == ()  # market scrubbed


def test_sanitize_name_sticky_bound_requires_valid_sticky():
    r = sanitize_resolution("name", [], True, "x", sticky=None)
    assert r.scope == "none"
    assert r.sticky_bound is False


def test_invalid_payload_returns_none():
    assert parse_adjudicator_payload("not json", sticky="NVDA") is None
    assert parse_adjudicator_payload('{"scope":"planet"}', sticky=None) is None


def test_ambiguous_path_uses_adjudicator_schema():
    def fake(text, sticky):
        return json.dumps(
            {
                "scope": "name",
                "tickers": [],
                "sticky_bound": True,
                "reason": "continue sticky",
            }
        )

    set_adjudicator_fn(fake)
    # Ambiguous-ish with sticky: rules → none for this phrasing
    r = resolve_subject(
        "how does the thesis look after that print",
        active_ticker="NVDA",
        allow_llm=True,
    )
    assert adjudicator_call_count() == 1
    assert r.scope == "name"
    assert r.sticky_bound is True
    assert r.tickers == ("NVDA",)
    assert r.reason.startswith("llm_adjudicate")


def test_adjudicator_failure_falls_back_safe_no_its():
    def fail(text, sticky):
        return "NOT_JSON{{{{"

    set_adjudicator_fn(fail)
    r = resolve_subject(
        "how does the thesis look after that print",
        active_ticker="ITS",  # poisoned — invalid sticky scrubbed before adj
        allow_llm=True,
    )
    # ITS invalid → sticky None → may still adjudicate if long enough
    assert "ITS" not in r.tickers
    assert r.sticky_bound is False


def test_adjudicator_failure_with_valid_sticky_no_invented_name():
    def fail(text, sticky):
        return None

    set_adjudicator_fn(fail)
    r = resolve_subject(
        "how does the thesis look after that print",
        active_ticker="NVDA",
        allow_llm=True,
    )
    assert adjudicator_call_count() == 1
    assert r.scope == "none"
    assert r.tickers == ()
    assert r.reason == "adjudicator_fallback_none"


def test_needs_adjudicator_false_when_rules_decide():
    from src.agent.subject_resolve import SubjectResolution

    rule = SubjectResolution("market", (), False, "x")
    assert needs_adjudicator("whats oversold rn", sticky="NVDA", rule=rule) is False


def test_allow_llm_false_skips_adjudicator():
    def boom(text, sticky):
        raise AssertionError("disabled")

    set_adjudicator_fn(boom)
    r = resolve_subject(
        "how does the thesis look after that print",
        active_ticker="NVDA",
        allow_llm=False,
    )
    assert adjudicator_call_count() == 0
    assert r.scope == "none"
