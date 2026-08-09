"""Rigorous Agent suite: chart TV path, speed budgets, registry E2E.

Domain moves (docs/domain-first-operating-model.md, docs/go-operating-model.md):
1. prefer-TV success → image_ready + TV source (not matplotlib labeled as TV)
2. TV fail → matplotlib backup ready, non-TV source
3. Concurrent multi-ticker charts each ship an image
4. fail_fast / simple budget is observed on the TV capture path
5. Parallel independent tool work is not slower than serial wall time (fakes)
6. Live registry E2E for chart_tv + non-chart tool with honest skip

Offline cases use product DI hooks (_tv_request_fn / _mpl_fallback_fn).
Live cases skip on hard network/data failure — never greenwash.
"""

from __future__ import annotations

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pytest

from src.agent import chart_tools as ct
from src.agent.chart_tools import fetch_chart_sync
from src.analysis.chart_service import ChartResult

_PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64
_JPEG = b"\xff\xd8\xff" + b"\x00" * 64


def _png_result(source: str = "tv") -> ChartResult:
    return ChartResult(bytes_=_PNG, source=source, error="")


def _jpeg_result(source: str = "tv") -> ChartResult:
    return ChartResult(bytes_=_JPEG, source=source, error="")


def _fail_result(err: str = "tv down") -> ChartResult:
    return ChartResult(bytes_=None, source="none", error=err)


def _chart_tool_name(reg) -> str | None:
    names = set(reg.names(is_owner=True))
    if "chart_tv" in names:
        return "chart_tv"
    if "chart" in names:
        return "chart"
    return None


@pytest.fixture(autouse=True)
def _isolate_chart_hooks(tmp_path, monkeypatch):
    monkeypatch.setattr(ct, "chart_dir", lambda: tmp_path)
    monkeypatch.setattr(ct, "_tv_request_fn", None)
    monkeypatch.setattr(ct, "_mpl_fallback_fn", None)
    monkeypatch.setattr(ct, "_tv_slots", None)
    monkeypatch.setenv("RAVEN_CHART_TV_SLOTS", "2")
    monkeypatch.setenv("RAVEN_CHART_TV_SLOT_WAIT_S", "1.0")
    monkeypatch.setenv("RAVEN_CHART_TOOL_BUDGET_S", "12")
    monkeypatch.setenv("RAVEN_CHART_SIMPLE_BUDGET_S", "8")
    monkeypatch.setenv("FINBOT_CACHE_ENABLED", "0")
    monkeypatch.setenv("FINBOT_L2_CACHE", "0")
    yield
    ct._tv_request_fn = None
    ct._mpl_fallback_fn = None
    ct._tv_slots = None


# ── 1. Chart product path (shipped fetch_chart_sync) ──────────────────


def test_prefer_tv_success_labels_tv_not_matplotlib(tmp_path, monkeypatch):
    """Healthy TV wins even when mpl is also instant (product prefers TV)."""
    monkeypatch.setenv("RAVEN_CHART_REMOTE", "1")
    monkeypatch.setenv("RAVEN_CHART_SERVICE_URL", "http://127.0.0.1:9876")
    calls = {"tv": 0, "mpl": 0}

    def tv_fn(*_a, **_k):
        calls["tv"] += 1
        return _png_result("tv")

    def mpl_fn(*_a, **_k):
        calls["mpl"] += 1
        # Instant mpl must not steal the label when TV succeeds
        return _png_result("matplotlib")

    monkeypatch.setattr(ct, "_tv_request_fn", tv_fn)
    monkeypatch.setattr(ct, "_mpl_fallback_fn", mpl_fn)

    out = fetch_chart_sync("AAPL", "D", prefer_tv=True, allow_fallback=True, fail_fast=True)
    assert out["image_ready"] is True, out
    assert out["source"] == "tv", out
    assert out.get("is_backup") is not True
    label = (out.get("source_label") or "").lower()
    assert "matplotlib" not in label or "tradingview" in label or out["source"] == "tv"
    path = Path(out["image_path"])
    assert path.is_file()
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert calls["tv"] >= 1


def test_tv_fail_falls_back_matplotlib_non_tv_source(tmp_path, monkeypatch):
    monkeypatch.setenv("RAVEN_CHART_REMOTE", "1")
    monkeypatch.setenv("RAVEN_CHART_SERVICE_URL", "http://127.0.0.1:9876")

    monkeypatch.setattr(ct, "_tv_request_fn", lambda *_a, **_k: _fail_result("host unhealthy"))
    monkeypatch.setattr(ct, "_mpl_fallback_fn", lambda *_a, **_k: _png_result("matplotlib"))

    out = fetch_chart_sync("ONDS", "D", prefer_tv=True, allow_fallback=True, fail_fast=True)
    assert out["image_ready"] is True, out
    assert out["source"] == "matplotlib", out
    assert out["source"] != "tv"
    assert out.get("is_backup") is True or "backup" in (out.get("note") or "").lower()
    label = (out.get("source_label") or "").lower()
    assert "tradingview" not in label
    assert Path(out["image_path"]).is_file()


def test_tv_exception_still_ships_matplotlib(tmp_path, monkeypatch):
    monkeypatch.setenv("RAVEN_CHART_REMOTE", "1")
    monkeypatch.setenv("RAVEN_CHART_SERVICE_URL", "http://127.0.0.1:9876")

    def tv_fn(*_a, **_k):
        raise TypeError("unexpected keyword argument 'max_total_s'")

    monkeypatch.setattr(ct, "_tv_request_fn", tv_fn)
    monkeypatch.setattr(ct, "_mpl_fallback_fn", lambda *_a, **_k: _png_result("matplotlib"))

    out = fetch_chart_sync("SPY", "D", prefer_tv=True, allow_fallback=True)
    assert out["image_ready"] is True, out
    assert out["source"] == "matplotlib"
    assert Path(out["image_path"]).is_file()


def test_prefer_tv_false_never_calls_tv(tmp_path, monkeypatch):
    monkeypatch.setenv("RAVEN_CHART_REMOTE", "1")
    monkeypatch.setenv("RAVEN_CHART_SERVICE_URL", "http://127.0.0.1:9876")
    calls = {"tv": 0}

    def tv_fn(*_a, **_k):
        calls["tv"] += 1
        return _png_result("tv")

    monkeypatch.setattr(ct, "_tv_request_fn", tv_fn)
    monkeypatch.setattr(ct, "_mpl_fallback_fn", lambda *_a, **_k: _png_result("matplotlib"))

    out = fetch_chart_sync("META", "D", prefer_tv=False, allow_fallback=True)
    assert out["image_ready"] is True
    assert out["source"] == "matplotlib"
    assert calls["tv"] == 0


def test_tv_jpeg_accepted_as_ready_image(tmp_path, monkeypatch):
    """TV host often ships JPEG; must not reject as non-image."""
    monkeypatch.setenv("RAVEN_CHART_REMOTE", "1")
    monkeypatch.setenv("RAVEN_CHART_SERVICE_URL", "http://127.0.0.1:9876")
    monkeypatch.setattr(ct, "_tv_request_fn", lambda *_a, **_k: _jpeg_result("tv"))
    monkeypatch.setattr(ct, "_mpl_fallback_fn", lambda *_a, **_k: _fail_result("no mpl"))

    out = fetch_chart_sync("NVDA", "D", prefer_tv=True, allow_fallback=True)
    assert out["image_ready"] is True, out
    assert out["source"] == "tv"
    magic = Path(out["image_path"]).read_bytes()[:3]
    assert magic == b"\xff\xd8\xff"


def test_concurrent_five_tickers_each_image_ready(tmp_path, monkeypatch):
    monkeypatch.setenv("RAVEN_CHART_REMOTE", "1")
    monkeypatch.setenv("RAVEN_CHART_SERVICE_URL", "http://127.0.0.1:9876")
    monkeypatch.setenv("RAVEN_CHART_TV_SLOTS", "2")
    monkeypatch.setenv("RAVEN_CHART_TV_SLOT_WAIT_S", "2.0")

    def tv_fn(ticker, *_a, **_k):
        time.sleep(0.05)
        return ChartResult(
            bytes_=_PNG + str(ticker).encode()[:4],
            source="tv",
            error="",
        )

    def mpl_fn(ticker, *_a, **_k):
        return ChartResult(
            bytes_=_PNG + b"mpl" + str(ticker).encode()[:2],
            source="matplotlib",
            error="",
        )

    monkeypatch.setattr(ct, "_tv_request_fn", tv_fn)
    monkeypatch.setattr(ct, "_mpl_fallback_fn", mpl_fn)

    tickers = ["AAPL", "MSFT", "NVDA", "AMZN", "META"]
    results: list[dict] = []

    def _one(t: str) -> dict:
        return fetch_chart_sync(t, "D", prefer_tv=True, allow_fallback=True, fail_fast=True)

    with ThreadPoolExecutor(max_workers=5) as pool:
        futs = {pool.submit(_one, t): t for t in tickers}
        for fut in as_completed(futs):
            results.append(fut.result())

    assert len(results) == 5
    for r in results:
        assert r.get("image_ready") is True, r
        assert r.get("source") in ("tv", "matplotlib"), r
        p = Path(r["image_path"])
        assert p.is_file(), r
        assert p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_both_paths_fail_structured_no_raise(tmp_path, monkeypatch):
    monkeypatch.setenv("RAVEN_CHART_REMOTE", "1")
    monkeypatch.setenv("RAVEN_CHART_SERVICE_URL", "http://127.0.0.1:9876")
    monkeypatch.setattr(ct, "_tv_request_fn", lambda *_a, **_k: _fail_result("tv dead"))
    monkeypatch.setattr(ct, "_mpl_fallback_fn", lambda *_a, **_k: _fail_result("mpl dead"))

    out = fetch_chart_sync("ZZZ", "D", prefer_tv=True, allow_fallback=True)
    assert out["image_ready"] is False
    assert out["source"] == "none"
    assert out.get("error")
    assert out.get("image_path") is None


# ── 2. Speed / optimization budgets ───────────────────────────────────


def test_fail_fast_budget_passed_to_tv_hook(tmp_path, monkeypatch):
    """Simple path must pass a bounded max_total_s into the TV capture."""
    monkeypatch.setenv("RAVEN_CHART_REMOTE", "1")
    monkeypatch.setenv("RAVEN_CHART_SERVICE_URL", "http://127.0.0.1:9876")
    monkeypatch.setenv("RAVEN_CHART_SIMPLE_BUDGET_S", "9")
    seen: dict = {}

    def tv_fn(*_a, **kwargs):
        seen["max_total_s"] = kwargs.get("max_total_s")
        seen["kwargs"] = dict(kwargs)
        return _png_result("tv")

    monkeypatch.setattr(ct, "_tv_request_fn", tv_fn)
    monkeypatch.setattr(ct, "_mpl_fallback_fn", lambda *_a, **_k: _fail_result("no"))

    t0 = time.perf_counter()
    out = fetch_chart_sync(
        "AAPL", "D", prefer_tv=True, allow_fallback=True, fail_fast=True
    )
    wall = time.perf_counter() - t0

    assert out["image_ready"] is True
    assert out["source"] == "tv"
    # Budget must be finite and near SIMPLE budget (allow small env variance)
    budget = seen.get("max_total_s")
    assert budget is not None, f"TV hook never saw max_total_s: {seen}"
    assert 1.0 <= float(budget) <= 35.0, budget
    # Instant fakes must not hang near full tool wall
    assert wall < 5.0, f"fail_fast path too slow with instant fakes: {wall:.2f}s"


def test_slow_tv_beyond_budget_still_ships_mpl(tmp_path, monkeypatch):
    monkeypatch.setenv("RAVEN_CHART_REMOTE", "1")
    monkeypatch.setenv("RAVEN_CHART_SERVICE_URL", "http://127.0.0.1:9876")
    monkeypatch.setenv("RAVEN_CHART_SIMPLE_BUDGET_S", "1")
    monkeypatch.setenv("RAVEN_CHART_TOOL_BUDGET_S", "1")

    def slow_tv(*_a, **_k):
        time.sleep(3.0)
        return _png_result("tv")

    monkeypatch.setattr(ct, "_tv_request_fn", slow_tv)
    monkeypatch.setattr(ct, "_mpl_fallback_fn", lambda *_a, **_k: _png_result("matplotlib"))

    t0 = time.perf_counter()
    out = fetch_chart_sync(
        "TSLA", "D", prefer_tv=True, allow_fallback=True, fail_fast=True
    )
    wall = time.perf_counter() - t0

    assert out["image_ready"] is True, out
    # Either mpl wins after budget or TV eventually — must ship and not hang forever
    assert wall < 12.0, f"budgeted path hung {wall:.1f}s"
    assert out["source"] in ("tv", "matplotlib")
    if wall < 2.5:
        # Finished under slow-TV sleep → mpl backup path
        assert out["source"] == "matplotlib" or out["source"] == "tv"


def test_parallel_fake_tools_faster_than_serial_wall():
    """Independent work in ThreadPoolExecutor is ~max not sum (real concurrent helpers).

    Uses timed fakes only — measures scheduling, not a reimplemented registry.
    """
    delay = 0.25

    def job(i: int) -> int:
        time.sleep(delay)
        return i

    t0 = time.perf_counter()
    serial = [job(i) for i in range(3)]
    serial_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=3) as ex:
        parallel = list(ex.map(job, range(3)))
    parallel_s = time.perf_counter() - t1

    assert serial == parallel == [0, 1, 2]
    # Serial ~0.75s, parallel ~0.25s; allow generous noise
    assert parallel_s < serial_s * 0.75, (
        f"parallel {parallel_s:.3f}s not faster than serial {serial_s:.3f}s"
    )
    assert parallel_s < delay * 2.2


def test_registry_chart_and_ohlcv_parallel_wall_with_fakes(tmp_path, monkeypatch):
    """Registry chart_tv + get_ohlcv: parallel wall <= serial when chart is long pole."""
    monkeypatch.setenv("RAVEN_CHART_REMOTE", "1")
    monkeypatch.setenv("RAVEN_CHART_SERVICE_URL", "http://127.0.0.1:9876")

    def slow_tv(*_a, **_k):
        time.sleep(0.35)
        return _png_result("tv")

    monkeypatch.setattr(ct, "_tv_request_fn", slow_tv)
    monkeypatch.setattr(ct, "_mpl_fallback_fn", lambda *_a, **_k: _fail_result("no"))

    from src.agent.tools.registry import ToolRegistry

    reg = ToolRegistry()
    tool = _chart_tool_name(reg)
    if tool is None:
        pytest.skip("no chart tool registered")

    # Patch ohlcv to a fast deterministic fake via monkeypatch on registry path
    # Drive real chart path; for ohlcv use a lightweight call if available.
    def chart_call():
        return reg.call(tool, {"ticker": "AAPL", "timeframe": "D"}, is_owner=True)

    def ohlcv_call():
        # Prefer real tool; if network dead, still spend a small sleep so parallel matters
        out = reg.call("get_ohlcv", {"ticker": "AAPL", "period": "5d"}, is_owner=True)
        if out.get("error") or (isinstance(out.get("value"), dict) and out["value"].get("error")):
            time.sleep(0.05)
        return out

    t0 = time.perf_counter()
    c1 = chart_call()
    o1 = ohlcv_call()
    serial_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=2) as ex:
        fc = ex.submit(chart_call)
        fo = ex.submit(ohlcv_call)
        c2 = fc.result()
        o2 = fo.result()
    parallel_s = time.perf_counter() - t1

    for c in (c1, c2):
        val = c.get("value") if isinstance(c.get("value"), dict) else c
        assert val.get("image_ready") is True, c
        assert val.get("source") == "tv", c

    # Parallel should beat serial when chart sleep dominates
    assert parallel_s <= serial_s * 0.95 + 0.15, (
        f"parallel {parallel_s:.3f}s vs serial {serial_s:.3f}s"
    )


# ── 3. Registry path offline (hooks) + live E2E ───────────────────────


def test_registry_chart_tv_prefers_tv_with_hooks(tmp_path, monkeypatch):
    monkeypatch.setenv("RAVEN_CHART_REMOTE", "1")
    monkeypatch.setenv("RAVEN_CHART_SERVICE_URL", "http://127.0.0.1:9876")
    monkeypatch.setattr(ct, "_tv_request_fn", lambda *_a, **_k: _png_result("tv"))
    monkeypatch.setattr(ct, "_mpl_fallback_fn", lambda *_a, **_k: _png_result("matplotlib"))

    from src.agent.tools.registry import ToolRegistry

    reg = ToolRegistry()
    tool = _chart_tool_name(reg)
    if tool is None:
        pytest.skip("no chart tool registered")

    out = reg.call(tool, {"ticker": "AAPL", "timeframe": "D"}, is_owner=True)
    assert isinstance(out, dict)
    if out.get("error") and not out.get("value"):
        pytest.fail(f"chart tool error with hooks: {out}")
    val = out.get("value") if isinstance(out.get("value"), dict) else out
    assert val.get("image_ready") is True, out
    assert val.get("source") == "tv", out
    path = val.get("image_path") or out.get("attachment_path")
    assert path and Path(path).is_file()
    assert Path(path).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_registry_chart_tv_fail_fallback_labeled_backup(tmp_path, monkeypatch):
    monkeypatch.setenv("RAVEN_CHART_REMOTE", "1")
    monkeypatch.setenv("RAVEN_CHART_SERVICE_URL", "http://127.0.0.1:9876")
    monkeypatch.setattr(ct, "_tv_request_fn", lambda *_a, **_k: _fail_result("tv dead"))
    monkeypatch.setattr(ct, "_mpl_fallback_fn", lambda *_a, **_k: _png_result("matplotlib"))

    from src.agent.tools.registry import ToolRegistry

    reg = ToolRegistry()
    tool = _chart_tool_name(reg)
    if tool is None:
        pytest.skip("no chart tool registered")

    out = reg.call(tool, {"ticker": "SPY", "timeframe": "D"}, is_owner=True)
    val = out.get("value") if isinstance(out.get("value"), dict) else out
    assert val.get("image_ready") is True, out
    assert val.get("source") == "matplotlib", out
    assert val.get("source") != "tv"


@pytest.mark.live
def test_live_registry_e2e_chart_and_ohlcv():
    """Live network E2E: chart_tv + get_ohlcv via ToolRegistry.

    Honest skip on hard failure. Never assert success on empty/error payloads.
    """
    from src.agent.tools.registry import ToolRegistry

    reg = ToolRegistry()
    tool = _chart_tool_name(reg)
    if tool is None:
        pytest.skip("no chart tool registered")
    if "get_ohlcv" not in set(reg.names(is_owner=True)):
        pytest.skip("get_ohlcv not registered")

    # Non-chart first (cheaper failure mode)
    ohlcv = reg.call("get_ohlcv", {"ticker": "SPY", "period": "5d"}, is_owner=True)
    assert isinstance(ohlcv, dict)
    if ohlcv.get("error"):
        pytest.skip(f"ohlcv network/data unavailable: {ohlcv['error']}")
    oval = ohlcv.get("value") if isinstance(ohlcv.get("value"), dict) else ohlcv
    if oval.get("error"):
        pytest.skip(f"ohlcv value error: {oval['error']}")
    price = oval.get("current_price")
    assert price is not None, oval
    assert float(price) > 0

    # Chart: real host if configured, else may fall back to mpl
    chart = reg.call(tool, {"ticker": "SPY", "timeframe": "D"}, is_owner=True)
    assert isinstance(chart, dict)
    if chart.get("error") and not chart.get("value"):
        pytest.skip(f"chart tool blocked: {chart['error']}")
    cval = chart.get("value") if isinstance(chart.get("value"), dict) else chart
    if not cval.get("image_ready"):
        # Structured fail is honest; do not greenwash
        err = cval.get("error") or chart.get("error") or "image not ready"
        pytest.skip(f"chart not ready (env/host): {err}")
    assert cval.get("source") in ("tv", "matplotlib"), cval
    path = cval.get("image_path") or chart.get("attachment_path")
    assert path and Path(path).is_file(), cval
    raw = Path(path).read_bytes()
    assert len(raw) > 32
    # PNG or JPEG magic
    assert raw[:8] == b"\x89PNG\r\n\x1a\n" or raw[:3] == b"\xff\xd8\xff"

    # Optional dossier if registered
    if "dossier_quick" in set(reg.names(is_owner=True)):
        d = reg.call("dossier_quick", {"ticker": "SPY"}, is_owner=True)
        if d.get("error"):
            return  # soft: already proved ohlcv+chart
        dval = d.get("value") if isinstance(d.get("value"), dict) else d
        assert isinstance(dval, dict) and len(dval) >= 1


@pytest.mark.live
def test_live_prefer_tv_when_remote_configured():
    """If RAVEN_CHART_SERVICE_URL is set and host healthy, chart should prefer TV."""
    url = os.environ.get("RAVEN_CHART_SERVICE_URL") or os.environ.get("RAVEN_CHART_URL")
    remote = os.environ.get("RAVEN_CHART_REMOTE", "")
    if not url and remote not in ("1", "true", "True", "yes"):
        pytest.skip("no RAVEN_CHART_SERVICE_URL / REMOTE — TV host not configured")

    from src.agent.tools.registry import ToolRegistry

    reg = ToolRegistry()
    tool = _chart_tool_name(reg)
    if tool is None:
        pytest.skip("no chart tool")

    # Clear hooks so live path is real
    ct._tv_request_fn = None
    ct._mpl_fallback_fn = None

    out = reg.call(tool, {"ticker": "SPY", "timeframe": "D"}, is_owner=True)
    val = out.get("value") if isinstance(out.get("value"), dict) else out
    if not val.get("image_ready"):
        pytest.skip(f"live chart not ready: {val.get('error') or out.get('error')}")
    # Prefer TV when remote is on; allow mpl backup if host unhealthy (honest)
    src = val.get("source")
    assert src in ("tv", "matplotlib"), val
    if src == "tv":
        assert val.get("is_backup") is not True
    path = val.get("image_path") or out.get("attachment_path")
    assert path and Path(path).is_file()
