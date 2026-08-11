"""get_fed_odds / fed_odds module: live path + format helpers."""

from __future__ import annotations

from src.agent.fed_odds import (
    fetch_fed_odds,
    format_fed_odds_block,
    format_fed_odds_readable,
)
from src.agent.tools.registry import ToolRegistry


def test_fetch_fed_odds_structured():
    val = fetch_fed_odds()
    assert isinstance(val, dict)
    assert "ok" in val
    assert val.get("reliability") == "PROBABLE" or not val.get("ok")
    if val.get("ok"):
        assert val.get("hold_pct") is not None
        assert val.get("cut_pct") is not None
        assert val.get("hike_pct") is not None
        s = float(val["hold_pct"]) + float(val["cut_pct"]) + float(val["hike_pct"])
        assert abs(s - 100.0) < 1.5
        assert (val.get("zq") or {}).get("implied_avg_rate_pct") is not None
        text = format_fed_odds_readable(val)
        assert "hold" in text.lower() or "Hold" in text
        block = format_fed_odds_block(val)
        assert "FED ODDS" in block


def test_get_fed_odds_via_registry():
    reg = ToolRegistry()
    assert "get_fed_odds" in reg._handlers
    out = reg.call("get_fed_odds", {}, is_owner=True)
    assert out.get("tool") == "get_fed_odds"
    # Module import path must not 500 with ModuleNotFoundError
    err = str(out.get("error") or "")
    assert "No module named" not in err
    val = out.get("value") if isinstance(out.get("value"), dict) else {}
    if not out.get("error"):
        assert val.get("ok") is True or val.get("error")


def test_compare_tickers_accepts_string_csv():
    reg = ToolRegistry()
    out = reg.call(
        "compare_tickers",
        {"tickers": "SPY,QQQ"},
        is_owner=True,
    )
    assert not out.get("error"), out
    val = out.get("value") or {}
    assert len(val.get("tickers") or []) >= 2
