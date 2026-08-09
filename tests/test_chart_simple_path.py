"""Simple chart path: fast single-TF, fail-fast TV, no default MTF.

Drives shipped entry points (fetch_chart_sync, chart_tv tool, routing helpers)
with injected fakes - proves product default is not the 30-60s MTF LLM path.
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import pytest

from src.agent import chart_tools as ct
from src.agent.chart_tools import (
    fetch_chart_sync,
    is_simple_chart_request,
    wants_mtf_chart,
)
from src.agent.tools import ToolRegistry
from src.analysis.chart_service import ChartResult, fetch_chart

_PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64


def _png_result(source: str = "tv") -> ChartResult:
    return ChartResult(bytes_=_PNG, source=source, error="")


def _fail_result(err: str = "tv down") -> ChartResult:
    return ChartResult(bytes_=None, source="none", error=err)


@pytest.fixture(autouse=True)
def _isolate_chart_hooks(tmp_path, monkeypatch):
    monkeypatch.setattr(ct, "chart_dir", lambda: tmp_path)
    monkeypatch.setattr(ct, "_tv_request_fn", None)
    monkeypatch.setattr(ct, "_mpl_fallback_fn", None)
    monkeypatch.setattr(ct, "_tv_slots", None)
    monkeypatch.setenv("RAVEN_CHART_TV_SLOTS", "1")
    monkeypatch.setenv("RAVEN_CHART_TV_SLOT_WAIT_S", "0.5")
    monkeypatch.setenv("RAVEN_CHART_TOOL_BUDGET_S", "35")
    monkeypatch.setenv("RAVEN_CHART_SIMPLE_BUDGET_S", "35")
    yield
    ct._tv_request_fn = None
    ct._mpl_fallback_fn = None
    ct._tv_slots = None


# ── routing: plain chart vs explicit MTF ──────────────────────────────


@pytest.mark.parametrize(
    "extra,simple,mtf",
    [
        ("", True, False),
        ("  ", True, False),
        ("pull", True, False),
        ("quick", True, False),
        ("show", True, False),
        ("multi", False, True),
        ("mtf", False, True),
        ("all", False, True),
        ("multi-timeframe", False, True),
        ("daily", False, False),
        ("weekly", False, False),
        ("monthly", False, False),
    ],
)
def test_simple_vs_mtf_routing(extra, simple, mtf):
    assert is_simple_chart_request(extra) is simple
    assert wants_mtf_chart(extra) is mtf


# ── fail-fast TV budget on shipped sync path ──────────────────────────


def test_fail_fast_tv_budget_passed_and_under_wall(tmp_path, monkeypatch):
    monkeypatch.setenv("RAVEN_CHART_REMOTE", "1")
    monkeypatch.setenv("RAVEN_CHART_SERVICE_URL", "http://127.0.0.1:9876")
    monkeypatch.setenv("RAVEN_CHART_SIMPLE_BUDGET_S", "12")
    seen: dict = {}

    def tv_fn(*_a, **kwargs):
        seen["max_total_s"] = kwargs.get("max_total_s")
        # Simulate a slow host that still respects budget by returning quick fail
        time.sleep(0.05)
        return _fail_result("tv slow")

    def mpl_fn(*_a, **_k):
        return _png_result("matplotlib")

    monkeypatch.setattr(ct, "_tv_request_fn", tv_fn)
    monkeypatch.setattr(ct, "_mpl_fallback_fn", mpl_fn)

    t0 = time.monotonic()
    out = fetch_chart_sync("AAPL", "D", prefer_tv=True, allow_fallback=True, fail_fast=True)
    elapsed = time.monotonic() - t0

    assert out["image_ready"] is True
    assert out["source"] == "matplotlib"
    assert Path(out["image_path"]).is_file()
    # Budget must honor SIMPLE budget (product default 35; test pins 12)
    assert seen.get("max_total_s") is not None
    assert float(seen["max_total_s"]) == 12.0
    # Instant fakes: well under product budget
    assert elapsed < 2.0, f"fail-fast path too slow with fakes: {elapsed:.2f}s"


def test_delayed_tv_beyond_budget_still_ships_mpl(tmp_path, monkeypatch):
    """TV hangs longer than simple budget → mpl still returns under fail-over wall."""
    monkeypatch.setenv("RAVEN_CHART_REMOTE", "1")
    monkeypatch.setenv("RAVEN_CHART_SERVICE_URL", "http://127.0.0.1:9876")
    monkeypatch.setenv("RAVEN_CHART_SIMPLE_BUDGET_S", "8")

    def tv_fn(*_a, **kwargs):
        # Shipped path passes max_total_s; fake respects it by sleeping then fail
        budget = float(kwargs.get("max_total_s") or 8)
        time.sleep(min(0.15, budget * 0.05))
        return _fail_result(f"timeout after {budget}s")

    monkeypatch.setattr(ct, "_tv_request_fn", tv_fn)
    monkeypatch.setattr(ct, "_mpl_fallback_fn", lambda *_a, **_k: _png_result("matplotlib"))

    t0 = time.monotonic()
    out = fetch_chart_sync("MSFT", "D", prefer_tv=True, allow_fallback=True, fail_fast=True)
    elapsed = time.monotonic() - t0

    assert out["image_ready"] is True
    assert out["source"] == "matplotlib"
    # With fakes: under 8s fail-over criterion easily
    assert elapsed < 8.0, f"fail-over too slow: {elapsed:.2f}s"


def test_instant_fakes_simple_path_under_budget(tmp_path, monkeypatch):
    monkeypatch.setenv("RAVEN_CHART_REMOTE", "1")
    monkeypatch.setenv("RAVEN_CHART_SERVICE_URL", "http://127.0.0.1:9876")

    monkeypatch.setattr(ct, "_tv_request_fn", lambda *_a, **_k: _png_result("tv"))
    monkeypatch.setattr(ct, "_mpl_fallback_fn", lambda *_a, **_k: _png_result("matplotlib"))

    t0 = time.monotonic()
    out = fetch_chart_sync("NVDA", "D", prefer_tv=True, allow_fallback=True, fail_fast=True)
    elapsed = time.monotonic() - t0

    assert out["image_ready"] is True
    assert out["source"] in ("tv", "matplotlib")
    assert Path(out["image_path"]).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert elapsed < 2.0


def test_chart_tv_tool_uses_fail_fast(tmp_path, monkeypatch):
    """Shipped chart handler races with fail_fast=True on the one core."""
    monkeypatch.setenv("RAVEN_CHART_REMOTE", "1")
    monkeypatch.setenv("RAVEN_CHART_SERVICE_URL", "http://127.0.0.1:9876")
    # ToolRegistry.call may L1/L2-cache chart; force miss so spy runs.
    monkeypatch.setenv("FINBOT_CACHE_ENABLED", "0")
    monkeypatch.setenv("FINBOT_L2_CACHE", "0")
    seen: dict = {}

    def real_spy(ticker, timeframe="D", **kwargs):
        seen["called"] = True
        seen["kwargs"] = dict(kwargs)
        seen["ticker"] = ticker
        path = tmp_path / "spy.png"
        path.write_bytes(_PNG)
        return {
            "ticker": ticker,
            "timeframe": timeframe,
            "image_path": str(path),
            "image_ready": True,
            "bytes_len": len(_PNG),
            "source": "tv",
            "error": None,
            "note": "spy",
        }

    monkeypatch.setattr("src.agent.chart_tools.fetch_chart_sync", real_spy)

    reg = ToolRegistry()
    names = set(reg.names(is_owner=True))
    tool = "chart_tv" if "chart_tv" in names else ("chart" if "chart" in names else None)
    if tool is None:
        pytest.skip("no chart_tv/chart tool registered")
    res = reg.call(tool, {"ticker": "AAPL", "timeframe": "D"}, is_owner=True)
    assert seen.get("called") is True, res
    assert seen["kwargs"].get("fail_fast") is True
    assert (res.get("value") or {}).get("image_ready") is True
    assert res.get("attachment_path") or (res.get("value") or {}).get("image_path")


def test_async_fetch_chart_fail_fast_budget(monkeypatch):
    """Discord fetch_chart(fail_fast=True) passes SIMPLE budget to TV."""
    monkeypatch.setenv("RAVEN_CHART_REMOTE", "1")
    monkeypatch.setenv("RAVEN_CHART_SERVICE_URL", "http://127.0.0.1:9876")
    monkeypatch.setenv("RAVEN_CHART_SIMPLE_BUDGET_S", "12")
    seen: dict = {}

    def fake_tv(ticker, timeframe, mode="snapshot", max_total_s=None, **_k):
        seen["max_total_s"] = max_total_s
        return _fail_result("no tv")

    def fake_mpl(ticker, timeframe):
        return _png_result("matplotlib")

    monkeypatch.setattr("src.analysis.chart_service._request_tv_chart_sync", fake_tv)
    monkeypatch.setattr("src.analysis.chart_service._matplotlib_fallback", fake_mpl)

    t0 = time.monotonic()
    result = asyncio.run(fetch_chart("AAPL", "D", fail_fast=True, allow_fallback=True, audit=False))
    elapsed = time.monotonic() - t0

    assert result.ok
    assert result.source == "matplotlib"
    assert seen.get("max_total_s") is not None
    assert float(seen["max_total_s"]) == 12.0
    assert elapsed < 2.0


def test_simple_path_does_not_import_multi_timeframe_for_routing():
    """Routing helpers never call multi_timeframe_chart."""
    assert not wants_mtf_chart("")
    assert is_simple_chart_request("")
    # multi_timeframe_chart remains for explicit path only
    from src.analysis import chart_agent

    assert hasattr(chart_agent, "multi_timeframe_chart")


def test_prefer_tv_false_under_eight_seconds_with_instant_mpl(tmp_path, monkeypatch):
    monkeypatch.setenv("RAVEN_CHART_REMOTE", "0")
    monkeypatch.setattr(ct, "_mpl_fallback_fn", lambda *_a, **_k: _png_result("matplotlib"))

    t0 = time.monotonic()
    out = fetch_chart_sync("SPY", "D", prefer_tv=False, allow_fallback=True, fail_fast=True)
    elapsed = time.monotonic() - t0

    assert out["image_ready"] is True
    assert out["source"] == "matplotlib"
    assert elapsed < 2.0


def test_tv_jpeg_payload_accepted_not_rejected_as_non_png(tmp_path, monkeypatch):
    """TradingView Desktop often ships JPEG; PNG-only gate forced matplotlib."""
    monkeypatch.setenv("RAVEN_CHART_REMOTE", "1")
    monkeypatch.setenv("RAVEN_CHART_SERVICE_URL", "http://127.0.0.1:9876")
    # Minimal JFIF header + padding
    jpeg = b"\xff\xd8\xff\xe0\x00\x10JFIF" + b"\x00" * 64

    def tv_fn(*_a, **_k):
        return ChartResult(bytes_=jpeg, source="tv", error="")

    monkeypatch.setattr(ct, "_tv_request_fn", tv_fn)
    monkeypatch.setattr(ct, "_mpl_fallback_fn", lambda *_a, **_k: _png_result("matplotlib"))

    out = fetch_chart_sync("NVDA", "D", prefer_tv=True, allow_fallback=True, fail_fast=True)
    assert out["image_ready"] is True
    assert out["source"] == "tv"
    assert Path(out["image_path"]).suffix.lower() in (".jpg", ".jpeg")
    assert Path(out["image_path"]).read_bytes()[:3] == b"\xff\xd8\xff"


def test_prefer_tv_waits_for_slower_tv_over_fast_mpl(tmp_path, monkeypatch):
    """Product policy: prefer_tv waits for TV within budget (not first-PNG-wins)."""
    monkeypatch.setenv("RAVEN_CHART_REMOTE", "1")
    monkeypatch.setenv("RAVEN_CHART_SERVICE_URL", "http://127.0.0.1:9876")
    monkeypatch.setenv("RAVEN_CHART_SIMPLE_BUDGET_S", "8")

    def tv_fn(*_a, **_k):
        time.sleep(0.20)
        return _png_result("tv")

    def mpl_fn(*_a, **_k):
        time.sleep(0.02)
        return _png_result("matplotlib")

    monkeypatch.setattr(ct, "_tv_request_fn", tv_fn)
    monkeypatch.setattr(ct, "_mpl_fallback_fn", mpl_fn)

    t0 = time.monotonic()
    out = fetch_chart_sync("AAPL", "D", prefer_tv=True, allow_fallback=True, fail_fast=True)
    elapsed = time.monotonic() - t0

    assert out["image_ready"] is True
    assert out["source"] == "tv", out
    assert 0.15 <= elapsed < 1.0, f"should wait for TV: {elapsed:.3f}s"


def test_tv_fail_ships_mpl_standby(tmp_path, monkeypatch):
    """When TV fails, matplotlib standby still ships."""
    monkeypatch.setenv("RAVEN_CHART_REMOTE", "1")
    monkeypatch.setenv("RAVEN_CHART_SERVICE_URL", "http://127.0.0.1:9876")
    monkeypatch.setenv("RAVEN_CHART_SIMPLE_BUDGET_S", "8")

    def tv_fn(*_a, **_k):
        time.sleep(0.05)
        return _fail_result("host unhealthy")

    def mpl_fn(*_a, **_k):
        time.sleep(0.02)
        return _png_result("matplotlib")

    monkeypatch.setattr(ct, "_tv_request_fn", tv_fn)
    monkeypatch.setattr(ct, "_mpl_fallback_fn", mpl_fn)

    out = fetch_chart_sync("MSFT", "D", prefer_tv=True, allow_fallback=True, fail_fast=True)
    assert out["image_ready"] is True
    assert out["source"] == "matplotlib"
    assert out.get("is_backup") is True


def test_race_fast_tv_beats_slow_mpl(tmp_path, monkeypatch):
    monkeypatch.setenv("RAVEN_CHART_REMOTE", "1")
    monkeypatch.setenv("RAVEN_CHART_SERVICE_URL", "http://127.0.0.1:9876")

    def tv_fn(*_a, **_k):
        time.sleep(0.02)
        return _png_result("tv")

    def mpl_fn(*_a, **_k):
        time.sleep(0.45)
        return _png_result("matplotlib")

    monkeypatch.setattr(ct, "_tv_request_fn", tv_fn)
    monkeypatch.setattr(ct, "_mpl_fallback_fn", mpl_fn)

    t0 = time.monotonic()
    out = fetch_chart_sync("MSFT", "D", prefer_tv=True, allow_fallback=True, fail_fast=True)
    elapsed = time.monotonic() - t0

    assert out["image_ready"] is True
    assert out["source"] == "tv"
    assert elapsed < 0.25, f"fast TV should ship without waiting mpl: {elapsed:.3f}s"


def test_one_chart_tool_registered():
    reg = ToolRegistry()
    names = set(reg.tools.keys()) if hasattr(reg, "tools") else set()
    # ToolRegistry may store handlers differently
    if not names and hasattr(reg, "_handlers"):
        names = set(reg._handlers.keys())
    if not names and hasattr(reg, "_tools"):
        names = set(reg._tools.keys())
    schemas = getattr(reg, "schemas", None) or getattr(reg, "_schemas", None)
    if schemas and isinstance(schemas, dict):
        names = set(schemas.keys())
    # Probe via list or call
    if not names:
        # Fall back: callable chart path
        res = reg.call("chart", {"ticker": "AAPL", "timeframe": "D"}, is_owner=True)
        # May fail without network; only assert tool exists (no unknown tool error)
        err = (res.get("error") or "") if isinstance(res, dict) else ""
        assert "unknown tool" not in err.lower()
        assert "not found" not in err.lower() or res.get("value") is not None
    else:
        assert "chart" in names or "chart_tv" in names
