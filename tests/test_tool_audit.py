"""Unit tests for Finbot tool inventory + family honesty contracts."""

from __future__ import annotations

from src.agent.tool_audit import (
    classify_result,
    honesty_news,
    honesty_sec,
    honesty_x_social,
    inventory,
    representative_args,
)


def test_inventory_lists_registry_and_orphans():
    inv = inventory()
    assert inv["registry_count"] >= 70
    assert isinstance(inv["registry_tools"], list)
    assert "get_ohlcv" in inv["registry_tools"]
    assert "x_search" in inv["registry_tools"]
    assert "get_sec_filings" in inv["registry_tools"]
    # catalog vs registry may diverge; orphans reported not dropped
    assert "orphans" in inv
    assert isinstance(inv["orphans"], list)
    names = {o["name"] for o in inv["orphans"]}
    # known catalog-only nodes
    assert "chart" in names or "chart" in inv["catalog_tools"]
    # every orphan has a reason
    for o in inv["orphans"]:
        assert o.get("reason")
        assert o.get("side") in ("registry_only", "catalog_only")


def test_representative_args_cover_high_churn():
    for name in (
        "get_ohlcv",
        "get_sec_filings",
        "get_sec_filing_body",
        "get_news",
        "x_search",
        "x_search_ticker",
    ):
        args = representative_args(name)
        assert isinstance(args, dict)


def test_representative_args_bind_all_handlers():
    """Every registry handler must accept representative_args (no wrong kwargs)."""
    import inspect

    from src.agent.tools.registry import ToolRegistry

    reg = ToolRegistry()
    for name, handler in sorted(reg._handlers.items()):
        args = representative_args(name)
        inspect.signature(handler).bind(**args)


def test_honesty_sec_pass_and_soft_fail():
    good = {
        "tool": "get_sec_filings",
        "value": {
            "filings": [
                {
                    "form": "8-K",
                    "url": "https://www.sec.gov/Archives/edgar/data/1/2/a.htm",
                }
            ]
        },
    }
    h = honesty_sec(good)
    assert h["ok"] is True
    assert h["status"] == "pass"

    empty = {"tool": "get_sec_filings", "value": {"filings": []}}
    h2 = honesty_sec(empty)
    assert h2["status"] == "soft_fail"

    bad = {
        "tool": "get_sec_filings",
        "value": {"filings": [{"form": "8-K", "url": "https://example.com/x"}]},
    }
    h3 = honesty_sec(bad)
    assert h3["ok"] is False


def test_honesty_news_empty_not_invention():
    empty = {
        "tool": "get_news",
        "value": {"articles": [], "news_count": 0, "data_quality": "empty", "source": "none"},
    }
    h = honesty_news(empty)
    assert h["status"] == "soft_fail"

    filled = {
        "tool": "get_news",
        "value": {
            "articles": [{"title": "AAPL rises on demand", "link": "https://example.com"}],
            "news_count": 1,
            "source": "google_news_rss",
        },
    }
    h2 = honesty_news(filled)
    assert h2["status"] == "pass"


def test_honesty_x_social_backend_and_soft_fail():
    ok = {
        "tool": "x_search",
        "value": {
            "ok": True,
            "backend": "supergrok_responses",
            "posts": [{"text": "hi", "username": "u"}],
        },
    }
    h = honesty_x_social(ok)
    assert h["status"] == "pass"

    fail = {
        "tool": "x_search",
        "error": "X unavailable",
        "ops_hint": "use SuperGrok OAuth",
        "value": {"ok": False, "error": "X unavailable", "ops_hint": "use SuperGrok OAuth", "posts": []},
    }
    h2 = honesty_x_social(fail)
    assert h2["status"] == "soft_fail"

    invent = {
        "value": {
            "ok": False,
            "error": "fail",
            "ops_hint": "hint",
            "posts": [{"text": "fake"}],
        }
    }
    h3 = honesty_x_social(invent)
    assert h3["ok"] is False


def test_classify_wires_family_checks():
    r = classify_result(
        "x_search",
        {
            "value": {
                "ok": True,
                "backend": "stocktwits+google_news",
                "posts": [{"text": "a", "not_x": True}],
            }
        },
    )
    assert r["status"] == "pass"


def test_classify_nested_ok_false_is_soft_fail():
    """Board/scan style: top-level error null, value.ok=false must not pass."""
    board_miss = {
        "tool": "board_get",
        "error": None,
        "value": {"ok": False, "error": "not found: __audit_missing__"},
    }
    r = classify_result("board_get", board_miss)
    assert r["status"] == "soft_fail"
    assert any("ok=false" in n for n in r["notes"])

    crypto_fail = {
        "tool": "run_crypto_scan",
        "error": None,
        "value": {
            "ok": False,
            "rows": [],
            "error": "tvscreener not installed",
            "hint": "pip install tvscreener",
        },
    }
    r2 = classify_result("run_crypto_scan", crypto_fail)
    assert r2["status"] == "soft_fail"

    board_dup = {
        "tool": "board_add",
        "error": None,
        "value": {
            "ok": False,
            "error": "duplicate thesis",
            "duplicate": True,
            "mode": "live",
        },
    }
    r3 = classify_result("board_add", board_dup)
    assert r3["status"] == "soft_fail"


def test_classify_nested_error_synthetic_congress_soft_fail():
    """Live=false + value.error with empty trades is soft_fail, not pass."""
    congress = {
        "tool": "get_congressional_trades",
        "source": "congress:Synthetic",
        "error": None,
        "value": {
            "ticker": "AAPL",
            "trades": [],
            "count": 0,
            "source": "Synthetic",
            "live": False,
            "error": "Live data unavailable — sample/synthetic trades only",
            "note": "Synthetic/sample trades suppressed",
        },
    }
    r = classify_result("get_congressional_trades", congress)
    assert r["status"] == "soft_fail"
    assert r.get("tool_error")


def test_classify_nested_ok_false_with_fabricated_rows_hard_fail():
    """ok=false with non-empty rows/trades is invention → hard_fail."""
    bad = {
        "tool": "run_crypto_scan",
        "value": {
            "ok": False,
            "error": "backend down",
            "rows": [{"symbol": "BTCUSD", "change": 1.0}],
        },
    }
    r = classify_result("run_crypto_scan", bad)
    assert r["status"] == "hard_fail"
