"""SpaceX / company-name resolution: no stale 'private' dead-end.

Regresses the Aug 2026 agent miss: user asked SpaceX earnings, bot claimed
private / no ticker while SPCX is listed.
"""
from __future__ import annotations

from src.agent.intent import classify_intent
from src.agent.safe_ticker import (
    extract_company_tickers,
    resolve_company_alias,
)
from src.agent.tools.registry import ToolRegistry


def test_spacex_alias_static():
    assert resolve_company_alias("SpaceX") == "SPCX"
    assert resolve_company_alias("space x") == "SPCX"
    assert resolve_company_alias("Space Exploration Technologies") == "SPCX"


def test_extract_company_tickers_from_earnings_ask():
    found = extract_company_tickers(
        "how do you think upcoming spacex earnings will go"
    )
    assert "SPCX" in found


def test_classify_intent_spacex_earnings_gets_spcx():
    intent = classify_intent("how do you think upcoming spacex earnings will go")
    assert "SPCX" in (intent.tickers or [])
    # Not banter — should research path with a real ticker
    assert intent.kind != "banter"


def test_resolve_company_spacex_static_map():
    reg = ToolRegistry()
    out = reg._resolve_company("SpaceX")
    assert out.get("error") is None, out
    val = out.get("value") or {}
    assert val.get("ticker") == "SPCX"
    assert val.get("listed") is True


def test_pick_search_quote_prefers_spcx_equity_over_levered_etf():
    quotes = [
        {
            "symbol": "SPCF",
            "quoteType": "ETF",
            "shortname": "ProShares Ultra SpaceX",
            "score": 20007,
        },
        {
            "symbol": "SPCX",
            "quoteType": "EQUITY",
            "shortname": "Space Exploration Technologies",
            "longname": "Space Exploration Technologies Corp.",
            "score": 20743,
        },
        {
            "symbol": "SNK",
            "quoteType": "ETF",
            "shortname": "GraniteShares 2x Short SpaceX",
            "score": 20005,
        },
    ]
    pick = ToolRegistry._pick_search_quote(quotes, "spacex")
    assert pick is not None
    assert pick.get("symbol") == "SPCX"


def test_resolve_company_unresolved_note_not_private():
    reg = ToolRegistry()
    out = reg._resolve_company("DefinitelyNotARealCompanyXYZ123")
    val = out.get("value") or {}
    # Either unresolved note or error — never a fake ticker
    if val.get("ticker") is None:
        note = (val.get("note") or "").lower()
        assert "unresolved" in note
        assert "private" not in note or "do not invent" in note


def test_lookup_block_forbids_private_spacex_preamble():
    from src.agent.ticker_lookup import format_lookup_block

    block = format_lookup_block(
        [
            {
                "ok": True,
                "ticker": "SPCX",
                "price": 108.37,
                "change_pct": -3.41,
                "name": "Space Exploration Technologies Corp.",
                "source": "yfinance",
            }
        ]
    )
    low = block.lower()
    assert "live market check first" in low
    assert "listed=true" in low
    assert "live_quote=true" in low
    assert "private" in low  # banned in rules text
    assert "spcx" in low
