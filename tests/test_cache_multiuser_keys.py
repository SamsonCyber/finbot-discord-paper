"""Tool cache keys are market-scoped (shared), not user-scoped — thesis stays out."""

from __future__ import annotations

from src.agent import tool_cache as tc


def test_market_cache_keys_identical_across_users():
    """Same market args → same key (safe shared L2). User id must not be required."""
    k1 = tc.make_cache_key("get_ohlcv", {"ticker": "AAPL", "period": "6mo", "interval": "1d"})
    k2 = tc.make_cache_key("get_ohlcv", {"ticker": "AAPL", "period": "6mo", "interval": "1d"})
    assert k1 == k2
    # Different ticker → different key
    k3 = tc.make_cache_key("get_ohlcv", {"ticker": "MSFT", "period": "6mo", "interval": "1d"})
    assert k3 != k1


def test_user_scoped_tools_not_cacheable():
    for name in (
        "save_thesis",
        "get_thesis",
        "compile_thesis_report",
        "record_thesis_outcome",
        "set_user_pref",
        "get_user_prefs",
        "add_thesis_note",
    ):
        assert name not in tc._CACHEABLE
        assert name in tc._NEVER or name not in tc._CACHEABLE


def test_dossier_quick_is_cacheable_market():
    assert "dossier_quick" in tc._CACHEABLE
    assert "dossier_quick" in tc._L2_TOOLS
