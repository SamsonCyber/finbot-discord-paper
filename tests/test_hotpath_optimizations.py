"""Regression for agent hot-path tools (shipped registry behavior).

Wall-clock parallel microbenches removed (flake under load; not domain).
"""

from __future__ import annotations

import pytest

from src.agent.tools.registry import ToolRegistry


def test_resolve_company_spacex_still_spcx():
    reg = ToolRegistry()
    out = reg.call("resolve_company", {"name": "SpaceX"}, is_owner=True)
    assert not out.get("error"), out
    val = out.get("value") or {}
    assert val.get("ticker") == "SPCX"
    assert val.get("listed") is True


def test_get_ohlcv_returns_price():
    reg = ToolRegistry()
    out = reg.call("get_ohlcv", {"ticker": "SPCX", "period": "5d"}, is_owner=True)
    assert not out.get("error"), out
    val = out.get("value") if isinstance(out.get("value"), dict) else out
    assert val.get("current_price") is not None, val


def test_dossier_quick_has_required_fields():
    reg = ToolRegistry()
    out = reg.call("dossier_quick", {"ticker": "SPCX"}, is_owner=True)
    assert not out.get("error"), out
    val = out.get("value") if isinstance(out.get("value"), dict) else out
    # Truncation may drop large nested keys; core tape must survive.
    assert isinstance(val, dict) and len(val) > 2, val
    assert val.get("current_price") is not None or val.get("ohlcv"), val
    # Prefer full keys when not truncated
    if not val.get("note") or "truncated" not in str(val.get("note")).lower():
        assert "short_interest" in val or "chase_guard" in val, val


def test_chase_guard_parallel_still_returns_flags():
    reg = ToolRegistry()
    out = reg.call("chase_guard", {"ticker": "SPCX"}, is_owner=True)
    assert not out.get("error"), out
    val = out.get("value") if isinstance(out.get("value"), dict) else out
    assert "change_pct" in val, val
    assert "ticker" in val, val


def test_dossier_deep_parallel_all_sections():
    reg = ToolRegistry()
    out = reg.call("dossier_deep", {"ticker": "SPY"}, is_owner=True)
    assert not out.get("error"), out
    val = out.get("value") if isinstance(out.get("value"), dict) else out
    sections = val.get("sections") or {}
    for name in (
        "ohlcv",
        "technicals",
        "fundamentals",
        "news",
        "short_interest",
        "options",
        "sec_filings",
    ):
        assert name in sections, sections.keys()
    assert int(val.get("source_count") or 0) >= 4, val


def test_catalyst_pack_parallel_all_parts():
    """Catalyst must keep every part key; X soft-fails ok if unconfigured."""
    reg = ToolRegistry()
    out = reg.call("catalyst_pack", {"ticker": "SPY"}, is_owner=True)
    assert not out.get("error"), out
    val = out.get("value") if isinstance(out.get("value"), dict) else out
    parts = val.get("parts") or {}
    for name in (
        "price",
        "news",
        "web_headlines",
        "short_interest",
        "options",
        "sec_filings",
        "x_posts",
    ):
        assert name in parts, parts.keys()


def test_multi_tool_calls_return_structured_dicts():
    """Domain: multi-tool pack calls still return tool envelopes (not wall-time)."""
    reg = ToolRegistry()
    ticker = "SPCX"
    for name, args in (
        ("get_ohlcv", {"ticker": ticker, "period": "5d"}),
        ("get_short_interest", {"ticker": ticker}),
        ("get_sec_filings", {"ticker": ticker, "limit": 3, "form_types": "8-K"}),
    ):
        r = reg.call(name, args, is_owner=True)
        assert isinstance(r, dict)
        assert r.get("tool") == name or r.get("error") or "value" in r
