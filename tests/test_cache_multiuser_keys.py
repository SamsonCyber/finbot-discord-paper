"""Tool cache keys: market tools share keys; user tools must not cache."""

from __future__ import annotations

import os

from src.agent import tool_cache as tc


def test_market_cache_keys_identical_across_users():
    """Same market args → same key (safe shared L2). User id must not be required."""
    k1 = tc.make_cache_key(
        "get_ohlcv", {"ticker": "AAPL", "period": "6mo", "interval": "1d"}
    )
    k2 = tc.make_cache_key(
        "get_ohlcv", {"ticker": "AAPL", "period": "6mo", "interval": "1d"}
    )
    assert k1 == k2
    k3 = tc.make_cache_key(
        "get_ohlcv", {"ticker": "MSFT", "period": "6mo", "interval": "1d"}
    )
    assert k3 != k1


def test_should_cache_market_vs_user_tools(monkeypatch):
    """Public should_cache policy: market ok, per-user tools never."""
    monkeypatch.setenv("FINBOT_CACHE_ENABLED", "1")
    # Force-enable regardless of prior env
    assert tc.should_cache("get_ohlcv") is True
    assert tc.should_cache("dossier_quick") is True
    for name in (
        "save_thesis",
        "get_thesis",
        "compile_thesis_report",
        "record_thesis_outcome",
        "set_user_pref",
        "get_user_prefs",
        "add_thesis_note",
    ):
        assert tc.should_cache(name) is False


def test_should_cache_respects_global_disable(monkeypatch):
    monkeypatch.setenv("FINBOT_CACHE_ENABLED", "0")
    assert tc.should_cache("get_ohlcv") is False
