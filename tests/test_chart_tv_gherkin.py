"""Gherkin: TV-only scenarios bound to shipped fetch_chart_sync(allow_fallback=False)."""

from __future__ import annotations

from pathlib import Path

import pytest
from pytest_bdd import given, parsers, scenarios, then, when

from src.agent import chart_tools as ct
from src.agent.chart_tools import _is_chart_image_bytes, fetch_chart_sync
from src.analysis.chart_service import ChartResult

scenarios("features/chart_tv_only.feature")

_PNG = b"\x89PNG\r\n\x1a\n" + b"tvgherk" + b"\x00" * 32
_MPL = b"\x89PNG\r\n\x1a\n" + b"MPLPOISON" + b"\x00" * 24


@pytest.fixture
def tv_ctx(tmp_path, monkeypatch):
    ctx = {"tmp": tmp_path, "result": None}
    monkeypatch.setattr(ct, "chart_dir", lambda: tmp_path)
    monkeypatch.setattr(ct, "_tv_request_fn", None)
    monkeypatch.setattr(ct, "_mpl_fallback_fn", None)
    monkeypatch.setattr(ct, "_tv_slots", None)
    monkeypatch.setenv("RAVEN_CHART_REMOTE", "1")
    monkeypatch.setenv("RAVEN_CHART_SERVICE_URL", "http://127.0.0.1:9876")
    monkeypatch.setenv("RAVEN_CHART_TV_SLOTS", "2")
    monkeypatch.setenv("RAVEN_CHART_TV_SLOT_WAIT_S", "0.5")
    monkeypatch.setenv("RAVEN_CHART_TOOL_BUDGET_S", "8")
    yield ctx
    ct._tv_request_fn = None
    ct._mpl_fallback_fn = None
    ct._tv_slots = None


@given("chart hooks are isolated for TV-only tests")
def _iso(tv_ctx):
    assert tv_ctx["tmp"].is_dir()


@given("remote TV chart service is configured for TV-only tests")
def _remote(monkeypatch):
    monkeypatch.setenv("RAVEN_CHART_REMOTE", "1")
    monkeypatch.setenv("RAVEN_CHART_SERVICE_URL", "http://127.0.0.1:9876")


@given("TV capture returns valid PNG bytes for TV-only")
def _tv_ok(monkeypatch):
    monkeypatch.setattr(
        ct,
        "_tv_request_fn",
        lambda *_a, **_k: ChartResult(bytes_=_PNG, source="tv", error=""),
    )


@given(parsers.parse('TV capture fails with error "{err}" for TV-only'))
def _tv_fail(monkeypatch, err):
    monkeypatch.setattr(
        ct,
        "_tv_request_fn",
        lambda *_a, **_k: ChartResult(bytes_=None, source="none", error=err),
    )


@given("matplotlib capture is poisoned for TV-only")
def _mpl_poison(monkeypatch):
    # If called, would produce different magic trailer — TV-only must not ship it.
    monkeypatch.setattr(
        ct,
        "_mpl_fallback_fn",
        lambda *_a, **_k: ChartResult(bytes_=_MPL, source="matplotlib", error=""),
    )


@when(parsers.parse('I fetch TV-only chart for ticker "{ticker}" timeframe "{tf}"'))
def _fetch(tv_ctx, ticker, tf):
    tv_ctx["result"] = fetch_chart_sync(
        ticker, tf, prefer_tv=True, allow_fallback=False, fail_fast=True
    )


@when(parsers.parse('I fetch TV-only chart for empty ticker timeframe "{tf}"'))
def _fetch_empty(tv_ctx, tf):
    tv_ctx["result"] = fetch_chart_sync(
        "", tf, prefer_tv=True, allow_fallback=False, fail_fast=True
    )


@then("the TV result is image_ready")
def _ready(tv_ctx):
    assert tv_ctx["result"]["image_ready"] is True


@then("the TV result is not image_ready")
def _not_ready(tv_ctx):
    assert tv_ctx["result"]["image_ready"] is False


@then(parsers.parse('TV source is "{src}"'))
def _src(tv_ctx, src):
    assert tv_ctx["result"]["source"] == src


@then("the TV image file exists with PNG or JPEG magic")
def _magic(tv_ctx):
    path = Path(tv_ctx["result"]["image_path"])
    assert path.is_file()
    data = path.read_bytes()
    assert _is_chart_image_bytes(data)


@then("TV error is present")
def _err(tv_ctx):
    assert tv_ctx["result"].get("error")


@then("TV image_path is empty")
def _nopath(tv_ctx):
    assert not tv_ctx["result"].get("image_path")
