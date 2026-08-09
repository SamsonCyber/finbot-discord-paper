"""Regression hunt: chart bugs adjacent to TV/mpl dual-path and price-rail.

Each test drives shipped fetch_chart_sync / price_grounding / deploy files.
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pytest

from src.agent import chart_tools as ct
from src.agent.chart_tools import _is_chart_image_bytes, fetch_chart_sync
from src.agent.price_grounding import enforce_price_grounding
from src.analysis.chart_service import ChartResult

_PNG = b"\x89PNG\r\n\x1a\n" + b"adj" + b"\x00" * 40
_JPEG = b"\xff\xd8\xff" + b"\xe0" + b"TV" + b"\x00" * 40
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _iso(tmp_path, monkeypatch):
    monkeypatch.setattr(ct, "chart_dir", lambda: tmp_path)
    monkeypatch.setattr(ct, "_tv_request_fn", None)
    monkeypatch.setattr(ct, "_mpl_fallback_fn", None)
    monkeypatch.setattr(ct, "_tv_slots", None)
    monkeypatch.setenv("RAVEN_CHART_REMOTE", "1")
    monkeypatch.setenv("RAVEN_CHART_SERVICE_URL", "http://127.0.0.1:9876")
    monkeypatch.setenv("RAVEN_CHART_TV_SLOTS", "1")
    # Short env default; product code must still wait up to TV budget for slot.
    monkeypatch.setenv("RAVEN_CHART_TV_SLOT_WAIT_S", "0.05")
    monkeypatch.setenv("RAVEN_CHART_SIMPLE_BUDGET_S", "8")
    monkeypatch.setenv("RAVEN_CHART_TOOL_BUDGET_S", "8")
    yield
    ct._tv_request_fn = None
    ct._mpl_fallback_fn = None
    ct._tv_slots = None


def test_concurrent_same_ticker_coalesce_prefers_tv_not_instant_mpl(tmp_path, monkeypatch):
    """Two concurrent prefer-TV fetches: second must not instantly demote to mpl.

    Prod bug: slot wait 0.5s → busy → matplotlib while first TV still running.
    """
    lock = threading.Lock()
    tv_inflight = {"n": 0}
    tv_calls = {"n": 0}
    mpl_calls = {"n": 0}

    def tv_fn(*_a, **_k):
        with lock:
            tv_calls["n"] += 1
            tv_inflight["n"] += 1
        try:
            time.sleep(0.35)  # hold slot long enough that short wait would fail
            return ChartResult(bytes_=_JPEG, source="tv", error="")
        finally:
            with lock:
                tv_inflight["n"] -= 1

    def mpl_fn(*_a, **_k):
        with lock:
            mpl_calls["n"] += 1
        return ChartResult(bytes_=_PNG, source="matplotlib", error="")

    monkeypatch.setattr(ct, "_tv_request_fn", tv_fn)
    monkeypatch.setattr(ct, "_mpl_fallback_fn", mpl_fn)

    def one() -> dict:
        return fetch_chart_sync(
            "ASTS", "D", prefer_tv=True, allow_fallback=True, fail_fast=True
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        futs = [pool.submit(one), pool.submit(one)]
        results = [f.result() for f in as_completed(futs)]

    assert all(r.get("image_ready") for r in results), results
    # At least one must be TV; ideally both TV via coalesce
    sources = {r.get("source") for r in results}
    assert "tv" in sources, results
    # If mpl appears, it must be explicit backup — not labeled tv
    for r in results:
        if r.get("source") == "matplotlib":
            assert r.get("is_backup") is True or r.get("is_fallback") is True
        if r.get("source") == "tv":
            p = Path(r["image_path"])
            assert p.is_file()
            assert p.read_bytes()[:3] == b"\xff\xd8\xff"
    # Slot wait extension should avoid both immediately taking mpl
    assert mpl_calls["n"] <= 1, mpl_calls


def test_tv_success_never_labeled_matplotlib(tmp_path, monkeypatch):
    monkeypatch.setattr(
        ct,
        "_tv_request_fn",
        lambda *_a, **_k: ChartResult(bytes_=_JPEG, source="tv", error=""),
    )
    monkeypatch.setattr(
        ct,
        "_mpl_fallback_fn",
        lambda *_a, **_k: ChartResult(bytes_=_PNG, source="matplotlib", error=""),
    )
    out = fetch_chart_sync("SPY", "D", prefer_tv=True, allow_fallback=True, fail_fast=True)
    assert out["image_ready"] is True
    assert out["source"] == "tv"
    assert out.get("is_backup") in (None, False)
    assert "TradingView" in (out.get("source_label") or "TradingView") or out["source"] == "tv"


def test_slot_busy_mpl_is_backup_not_tv(tmp_path, monkeypatch):
    """If TV never releases a slot, mpl fallback must not claim source=tv."""
    monkeypatch.setenv("RAVEN_CHART_SIMPLE_BUDGET_S", "1")
    monkeypatch.setenv("RAVEN_CHART_TOOL_BUDGET_S", "1")
    monkeypatch.setenv("RAVEN_CHART_TV_SLOT_WAIT_S", "0.05")
    held = threading.Event()
    release = threading.Event()

    def tv_hold(*_a, **_k):
        held.set()
        release.wait(timeout=5)
        return ChartResult(bytes_=_JPEG, source="tv", error="")

    monkeypatch.setattr(ct, "_tv_request_fn", tv_hold)
    monkeypatch.setattr(
        ct,
        "_mpl_fallback_fn",
        lambda *_a, **_k: ChartResult(bytes_=_PNG, source="matplotlib", error=""),
    )

    # Occupy the single slot with a background capture
    def bg():
        fetch_chart_sync("AAA", "D", prefer_tv=True, allow_fallback=True, fail_fast=True)

    t = threading.Thread(target=bg)
    t.start()
    assert held.wait(timeout=2)
    # Second ticker while slot held; short budget → slot wait may expire → mpl
    out = fetch_chart_sync(
        "BBB", "D", prefer_tv=True, allow_fallback=True, fail_fast=True
    )
    release.set()
    t.join(timeout=5)
    if out.get("source") == "matplotlib":
        assert out.get("image_ready") is True
        assert out["source"] != "tv"
        assert out.get("is_backup") is True or "matplotlib" in (out.get("note") or "").lower()
    else:
        # Long wait acquired slot after first finished — still valid product path
        assert out.get("source") == "tv"


def test_mpl_remote_engine_not_labeled_tv():
    """Remote engine names must never normalize to TradingView."""
    from src.analysis.chart_snapshot import normalize_source

    assert normalize_source("matplotlib_pve") == "matplotlib"
    assert normalize_source("matplotlib") == "matplotlib"
    assert normalize_source("tv") == "tv"
    assert normalize_source("mpl") == "matplotlib"
    assert normalize_source("matplotlib_pve") != "tv"


def test_price_rail_sec_and_chart_english_intact():
    text = (
        "SEC filings (recent 8-Ks — ALL 07):\n"
        "8-K 2026-07-30 — FORM 4 (President sold shares),\n"
        "8-K 2026-07-25 — FORM 4 (President disposed OF 12770 shares)\n"
        "**ASTS — D chart** at 63.52 (UP 7.70% today) ABOVE 60 LINE"
    )
    safe, claims = enforce_price_grounding(text, [])
    assert "price not live-pulled" not in safe, safe
    assert claims == []


def test_price_rail_chart_ohlcv_grounds_asts_dollar():
    tools = [
        {"name": "chart_tv", "arguments": {"ticker": "ASTS"}, "value": {"ticker": "ASTS"}},
        {
            "name": "get_ohlcv",
            "arguments": {"ticker": "ASTS"},
            "value": {"ticker": "ASTS", "current_price": 63.52},
        },
    ]
    safe, claims = enforce_price_grounding("ASTS @ $63.52 is the print.", tools)
    assert claims == []
    assert "$63.52" in safe


def test_registry_chart_with_tv_hook_source_tv(tmp_path, monkeypatch):
    monkeypatch.setenv("FINBOT_CACHE_ENABLED", "0")
    monkeypatch.setenv("FINBOT_L2_CACHE", "0")
    monkeypatch.setattr(
        ct,
        "_tv_request_fn",
        lambda *_a, **_k: ChartResult(bytes_=_JPEG, source="tv", error=""),
    )
    monkeypatch.setattr(
        ct,
        "_mpl_fallback_fn",
        lambda *_a, **_k: ChartResult(bytes_=_PNG, source="matplotlib", error=""),
    )
    from src.agent.tools.registry import ToolRegistry

    reg = ToolRegistry()
    names = set(reg.names(is_owner=True))
    tool = "chart_tv" if "chart_tv" in names else ("chart" if "chart" in names else None)
    if tool is None:
        pytest.skip("no chart_tv/chart tool registered")
    out = reg.call(tool, {"ticker": "SPY", "timeframe": "D"}, is_owner=True)
    val = out.get("value") if isinstance(out.get("value"), dict) else out
    assert val.get("image_ready") is True, out
    assert val.get("source") == "tv", out
    path = val.get("image_path") or out.get("attachment_path")
    assert path and Path(path).is_file()
    assert _is_chart_image_bytes(Path(path).read_bytes())
