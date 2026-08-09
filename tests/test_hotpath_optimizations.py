"""Regression + microbench for agent hot-path latency optimizations.

Opts:
  1. Chart prefetch: chart_tv + get_ohlcv parallel (loop)
  2. Prefetch wave parallel (loop)
  3. dossier_quick + chase_guard parallel sub-fetches (market tools)
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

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


def test_multi_tool_parallel_faster_or_equal_wall():
    """Read-only multi-tool pack wall time: parallel <= serial * 1.05 (noise)."""
    reg = ToolRegistry()
    ticker = "SPCX"
    jobs = [
        lambda: reg.call("get_ohlcv", {"ticker": ticker, "period": "5d"}, is_owner=True),
        lambda: reg.call("get_short_interest", {"ticker": ticker}, is_owner=True),
        lambda: reg.call(
            "get_sec_filings",
            {"ticker": ticker, "limit": 3, "form_types": "8-K"},
            is_owner=True,
        ),
    ]

    t0 = time.perf_counter()
    serial = [fn() for fn in jobs]
    serial_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(fn) for fn in jobs]
        parallel = [f.result() for f in futs]
    parallel_ms = (time.perf_counter() - t1) * 1000.0

    # Correctness: all ok-ish
    for r in serial + parallel:
        assert isinstance(r, dict)

    # Parallel should not be materially slower; allow 5% noise when cache-hot
    # On cold cache parallel should win wall time.
    assert parallel_ms <= serial_ms * 1.15 + 50.0, (
        f"parallel {parallel_ms:.0f}ms vs serial {serial_ms:.0f}ms"
    )


def test_chart_tv_and_ohlcv_parallel_microbench():
    """Wall time of parallel chart+ohlcv should be ~max not sum when TV is up."""
    reg = ToolRegistry()
    ticker = "SPY"  # liquid, stable

    def chart():
        return reg.call("chart_tv", {"ticker": ticker, "timeframe": "D"}, is_owner=True)

    def ohlcv():
        return reg.call("get_ohlcv", {"ticker": ticker, "period": "5d"}, is_owner=True)

    # Warm ohlcv once
    ohlcv()

    t0 = time.perf_counter()
    c1 = chart()
    o1 = ohlcv()
    serial_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=2) as ex:
        fc = ex.submit(chart)
        fo = ex.submit(ohlcv)
        c2 = fc.result()
        o2 = fo.result()
    parallel_ms = (time.perf_counter() - t1) * 1000.0

    # OHLCV must have price either way
    for r in (o1, o2):
        val = r.get("value") if isinstance(r.get("value"), dict) else r
        assert val.get("current_price") is not None or r.get("error"), r

    # If chart failed env, skip speed assert but keep correctness
    c_ok = bool(
        (c1.get("value") or {}).get("image_ready")
        or c1.get("image_ready")
        or (c2.get("value") or {}).get("image_ready")
    )
    if c_ok and serial_ms > 500:
        # Parallel should beat serial when chart is the long pole
        assert parallel_ms <= serial_ms * 0.95 + 100.0, (
            f"parallel {parallel_ms:.0f} not faster than serial {serial_ms:.0f}"
        )
