"""Gherkin scenarios for chart fetch — steps call shipped fetch_chart_sync."""

from __future__ import annotations

from pathlib import Path

import pytest
from pytest_bdd import given, parsers, scenarios, then, when

from src.agent import chart_tools as ct
from src.agent.chart_tools import _is_chart_image_bytes, fetch_chart_sync
from src.analysis.chart_service import ChartResult

scenarios("features/chart_fetch.feature")

_PNG = b"\x89PNG\r\n\x1a\n" + b"gherkin" + b"\x00" * 32


@pytest.fixture
def chart_ctx(tmp_path, monkeypatch):
    ctx = {"tmp": tmp_path, "result": None}
    monkeypatch.setattr(ct, "chart_dir", lambda: tmp_path)
    monkeypatch.setattr(ct, "_tv_request_fn", None)
    monkeypatch.setattr(ct, "_mpl_fallback_fn", None)
    monkeypatch.setattr(ct, "_tv_slots", None)
    monkeypatch.setenv("RAVEN_CHART_TV_SLOTS", "1")
    monkeypatch.setenv("RAVEN_CHART_TV_SLOT_WAIT_S", "0.5")
    monkeypatch.setenv("RAVEN_CHART_TOOL_BUDGET_S", "10")
    monkeypatch.setenv("RAVEN_CHART_REMOTE", "1")
    monkeypatch.setenv("RAVEN_CHART_SERVICE_URL", "http://127.0.0.1:9876")
    yield ctx
    ct._tv_request_fn = None
    ct._mpl_fallback_fn = None
    ct._tv_slots = None


@given("chart hooks are isolated to a temp directory")
def _isolated(chart_ctx):
    assert chart_ctx["tmp"].is_dir()


@given("remote TV chart service is configured for tests")
def _remote_cfg(monkeypatch):
    monkeypatch.setenv("RAVEN_CHART_REMOTE", "1")
    monkeypatch.setenv("RAVEN_CHART_SERVICE_URL", "http://127.0.0.1:9876")


@given("TV capture returns valid PNG bytes")
def _tv_ok(monkeypatch):
    monkeypatch.setattr(
        ct,
        "_tv_request_fn",
        lambda *_a, **_k: ChartResult(bytes_=_PNG, source="tv", error=""),
    )


@given(parsers.parse('TV capture fails with error "{err}"'))
def _tv_fail(monkeypatch, err):
    monkeypatch.setattr(
        ct,
        "_tv_request_fn",
        lambda *_a, **_k: ChartResult(bytes_=None, source="none", error=err),
    )


@given("matplotlib capture is available")
def _mpl_ok(monkeypatch):
    monkeypatch.setattr(
        ct,
        "_mpl_fallback_fn",
        lambda *_a, **_k: ChartResult(bytes_=_PNG, source="matplotlib", error=""),
    )


@given("matplotlib capture returns valid PNG bytes")
def _mpl_png(monkeypatch):
    monkeypatch.setattr(
        ct,
        "_mpl_fallback_fn",
        lambda *_a, **_k: ChartResult(bytes_=_PNG, source="matplotlib", error=""),
    )


@given(parsers.parse('matplotlib capture fails with error "{err}"'))
def _mpl_fail(monkeypatch, err):
    monkeypatch.setattr(
        ct,
        "_mpl_fallback_fn",
        lambda *_a, **_k: ChartResult(bytes_=None, source="none", error=err),
    )


@when(parsers.parse('I fetch a chart for ticker "{ticker}" timeframe "{tf}"'))
def _fetch(chart_ctx, ticker, tf):
    chart_ctx["result"] = fetch_chart_sync(
        ticker, tf, prefer_tv=True, allow_fallback=True
    )


@when(parsers.parse('I fetch a chart for empty ticker timeframe "{tf}"'))
def _fetch_empty(chart_ctx, tf):
    chart_ctx["result"] = fetch_chart_sync(
        "", tf, prefer_tv=True, allow_fallback=True
    )


@then("the result is image_ready")
def _ready(chart_ctx):
    assert chart_ctx["result"]["image_ready"] is True


@then("the result is not image_ready")
def _not_ready(chart_ctx):
    assert chart_ctx["result"]["image_ready"] is False


@then("the image file exists with PNG or JPEG magic")
def _magic(chart_ctx):
    path = Path(chart_ctx["result"]["image_path"])
    assert path.is_file()
    assert _is_chart_image_bytes(path.read_bytes())


@then(parsers.parse('source is "{src}" or "{src2}"'))
def _src_or(chart_ctx, src, src2):
    assert chart_ctx["result"]["source"] in (src, src2)


@then(parsers.parse('source is "{src}"'))
def _src(chart_ctx, src):
    assert chart_ctx["result"]["source"] == src


@then("is_backup is true")
def _backup(chart_ctx):
    r = chart_ctx["result"]
    assert r.get("is_backup") is True or r.get("is_fallback") is True


@then("error is present")
def _err(chart_ctx):
    assert chart_ctx["result"].get("error")


@then("image_path is empty")
def _no_path(chart_ctx):
    assert not chart_ctx["result"].get("image_path")
