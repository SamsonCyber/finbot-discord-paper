"""Product contract: simple snapshot, labeled source, shared RSI series.

Drives shipped entry points only (chart_snapshot, fetch_chart_sync, fetch_chart,
series_math, chart_image._rsi). No reimplemented oracles.
"""

from __future__ import annotations

import asyncio
import math
import warnings
from pathlib import Path

import numpy as np
import pytest

from src.agent import chart_tools as ct
from src.agent.chart_tools import (
    fetch_chart_sync,
    is_simple_chart_request,
    wants_mtf_chart,
)
from src.analysis.chart_service import ChartResult, fetch_chart
from src.analysis.chart_snapshot import (
    SOURCE_MATPLOTLIB,
    SOURCE_NONE,
    SOURCE_TV,
    attach_source_fields,
    coerce_source_after_fallback,
    is_fallback_source,
    normalize_source,
    render_snapshot_sync,
    snapshot_intent_is_mtf,
    snapshot_intent_is_simple,
    source_display_label,
)
from src.models.series_math import rs_ratio, rsi_series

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
    monkeypatch.setenv("RAVEN_CHART_SIMPLE_BUDGET_S", "6")
    yield
    ct._tv_request_fn = None
    ct._mpl_fallback_fn = None
    ct._tv_slots = None


# ── source labels ─────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("tv", SOURCE_TV),
        ("TradingView", SOURCE_TV),
        ("matplotlib", SOURCE_MATPLOTLIB),
        ("mpl", SOURCE_MATPLOTLIB),
        ("fallback", SOURCE_MATPLOTLIB),
        ("none", SOURCE_NONE),
        ("", SOURCE_NONE),
    ],
)
def test_normalize_source_durable_labels(raw, expected):
    assert normalize_source(raw) == expected


def test_source_display_label_never_calls_mpl_tradingview():
    assert source_display_label("tv") == "TradingView"
    assert "TradingView" not in source_display_label("matplotlib")
    assert "matplotlib" in source_display_label("matplotlib").lower()
    assert source_display_label("none") == "no image"


def test_coerce_source_after_fallback_cannot_stay_tv():
    assert (
        coerce_source_after_fallback("tv", is_backup=True, used_matplotlib_bytes=False)
        == SOURCE_MATPLOTLIB
    )
    assert (
        coerce_source_after_fallback("tv", is_backup=False, used_matplotlib_bytes=True)
        == SOURCE_MATPLOTLIB
    )
    assert coerce_source_after_fallback("tv", is_backup=False) == SOURCE_TV


def test_attach_source_fields_blocks_tv_when_backup():
    out = attach_source_fields(
        {
            "source": "tv",
            "image_ready": True,
            "is_backup": True,
            "note": "matplotlib chart ready",
        }
    )
    assert out["source"] == SOURCE_MATPLOTLIB
    assert out["is_fallback"] is True
    assert "TradingView" not in out["source_label"]


def test_chart_result_source_label_and_fallback_flags():
    tv = ChartResult(bytes_=_PNG, source="tv")
    assert tv.source == SOURCE_TV
    assert tv.source_label == "TradingView"
    assert tv.is_fallback is False
    mpl = ChartResult(bytes_=_PNG, source="mpl")  # free-form alias
    assert mpl.source == SOURCE_MATPLOTLIB
    assert mpl.is_fallback is True
    assert "TradingView" not in mpl.source_label


# ── simple routing vs multi ───────────────────────────────────────────


def test_snapshot_intent_simple_default_not_mtf():
    assert snapshot_intent_is_simple("") is True
    assert snapshot_intent_is_mtf("") is False
    assert is_simple_chart_request("") is True
    assert wants_mtf_chart("") is False
    for mode in ("multi", "mtf", "all", "multi-timeframe"):
        assert snapshot_intent_is_mtf(mode) is True
        assert snapshot_intent_is_simple(mode) is False


# ── TV fail → matplotlib labeled; TV success → tv ─────────────────────


def test_fetch_chart_sync_tv_fail_labels_matplotlib(tmp_path, monkeypatch):
    monkeypatch.setenv("RAVEN_CHART_REMOTE", "1")
    monkeypatch.setenv("RAVEN_CHART_SERVICE_URL", "http://127.0.0.1:9876")
    monkeypatch.setattr(ct, "_tv_request_fn", lambda *_a, **_k: _fail_result("tv dead"))
    monkeypatch.setattr(
        ct, "_mpl_fallback_fn", lambda *_a, **_k: _png_result("matplotlib")
    )

    out = fetch_chart_sync("AAPL", "D", prefer_tv=True, allow_fallback=True, fail_fast=True)
    assert out["image_ready"] is True
    assert out["source"] == SOURCE_MATPLOTLIB
    assert out["source"] != SOURCE_TV
    assert is_fallback_source(out["source"])
    assert out.get("source_label") == source_display_label(SOURCE_MATPLOTLIB)
    assert "TradingView" not in (out.get("source_label") or "")
    assert Path(out["image_path"]).is_file()
    assert Path(out["image_path"]).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_fetch_chart_sync_tv_success_labels_tv(tmp_path, monkeypatch):
    import time as _time

    monkeypatch.setenv("RAVEN_CHART_REMOTE", "1")
    monkeypatch.setenv("RAVEN_CHART_SERVICE_URL", "http://127.0.0.1:9876")
    monkeypatch.setattr(ct, "_tv_request_fn", lambda *_a, **_k: _png_result("tv"))

    def _slow_mpl(*_a, **_k):
        _time.sleep(0.25)  # lose race to instant TV
        return _png_result("matplotlib")

    monkeypatch.setattr(ct, "_mpl_fallback_fn", _slow_mpl)

    out = fetch_chart_sync("NVDA", "D", prefer_tv=True, allow_fallback=True, fail_fast=True)
    assert out["image_ready"] is True
    assert out["source"] == SOURCE_TV
    assert out.get("source_label") == "TradingView"
    assert out.get("is_fallback") is False


def test_render_snapshot_sync_drives_shipped_fetch(tmp_path, monkeypatch):
    monkeypatch.setenv("RAVEN_CHART_REMOTE", "1")
    monkeypatch.setenv("RAVEN_CHART_SERVICE_URL", "http://127.0.0.1:9876")
    monkeypatch.setattr(ct, "_tv_request_fn", lambda *_a, **_k: _fail_result("no"))
    monkeypatch.setattr(
        ct, "_mpl_fallback_fn", lambda *_a, **_k: _png_result("matplotlib")
    )

    out = render_snapshot_sync("MSFT", "D", fail_fast=True)
    assert out["source"] == SOURCE_MATPLOTLIB
    assert out["source_label"] == source_display_label("matplotlib")
    assert out["image_ready"] is True


def test_async_fetch_chart_tv_fail_source_not_tv(monkeypatch):
    monkeypatch.setenv("RAVEN_CHART_REMOTE", "1")
    monkeypatch.setenv("RAVEN_CHART_SERVICE_URL", "http://127.0.0.1:9876")

    def fake_tv(*_a, **_k):
        return _fail_result("tv down")

    def fake_mpl(*_a, **_k):
        return _png_result("matplotlib")

    monkeypatch.setattr("src.analysis.chart_service._request_tv_chart_sync", fake_tv)
    monkeypatch.setattr("src.analysis.chart_service._matplotlib_fallback", fake_mpl)

    result = asyncio.run(
        fetch_chart("AAPL", "D", fail_fast=True, allow_fallback=True, audit=False)
    )
    assert result.ok
    assert result.source == SOURCE_MATPLOTLIB
    assert result.is_fallback is True
    assert result.source_label == source_display_label("matplotlib")


def test_async_fetch_chart_tv_success_source_tv(monkeypatch):
    import time as _time

    monkeypatch.setenv("RAVEN_CHART_REMOTE", "1")
    monkeypatch.setenv("RAVEN_CHART_SERVICE_URL", "http://127.0.0.1:9876")

    monkeypatch.setattr(
        "src.analysis.chart_service._request_tv_chart_sync",
        lambda *_a, **_k: _png_result("tv"),
    )

    def _slow_mpl(*_a, **_k):
        _time.sleep(0.25)
        return _png_result("matplotlib")

    monkeypatch.setattr("src.analysis.chart_service._matplotlib_fallback", _slow_mpl)

    result = asyncio.run(
        fetch_chart("AAPL", "D", fail_fast=True, allow_fallback=True, audit=False)
    )
    assert result.ok
    assert result.source == SOURCE_TV
    assert result.is_fallback is False


# ── shared RSI series ─────────────────────────────────────────────────


def test_shared_rs_ratio_zero_loss_no_warning():
    gain = np.array([1.0, 2.0, 0.0, 3.0])
    loss = np.array([0.0, 0.0, 0.0, 1.0])
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        rs = rs_ratio(gain, loss)
    div0 = [
        w
        for w in rec
        if issubclass(w.category, RuntimeWarning) and "divide" in str(w.message).lower()
    ]
    assert not div0
    assert np.all(np.isfinite(rs))
    assert rs[0] == 100.0
    assert abs(rs[3] - 3.0) < 1e-9


def test_rsi_series_all_up_finite_and_high():
    closes = [100.0 + i for i in range(40)]
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        series = rsi_series(closes, period=14)
    div0 = [
        w
        for w in rec
        if issubclass(w.category, RuntimeWarning) and "divide" in str(w.message).lower()
    ]
    assert not div0
    assert len(series) == len(closes)
    last = float(series[-1])
    assert math.isfinite(last)
    assert 0.0 <= last <= 100.0
    assert last >= 70.0


def test_chart_image_rsi_uses_shared_series_math():
    """chart_image._rsi matches shared rsi_series on the same closes."""
    from src.analysis.chart_image import _rsi

    closes = np.array([100.0 + i * 0.5 for i in range(50)], dtype=float)
    a = _rsi(closes, period=14)
    b = rsi_series(closes, period=14)
    assert np.allclose(a, b)


def test_technical_indicators_rs_ratio_is_shared():
    from src.models.technical_indicators import _rs_ratio

    g = np.array([2.0, 0.0, 4.0])
    loss = np.array([1.0, 0.0, 2.0])
    assert np.allclose(_rs_ratio(g, loss), rs_ratio(g, loss))
