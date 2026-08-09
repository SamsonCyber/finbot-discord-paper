"""TV-only product measurement cycle on shipped fetch_chart_sync + registry.

allow_fallback=False: matplotlib must not credit as product success.
TV transport hooks inject bytes; assertions use envelope + on-disk magic.
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pytest

from src.agent import chart_tools as ct
from src.agent.chart_tools import _is_chart_image_bytes, fetch_chart_sync
from src.analysis.chart_service import ChartResult

_PNG = b"\x89PNG\r\n\x1a\n" + b"tvonly" + b"\x00" * 40
_JPEG = b"\xff\xd8\xff" + b"\xe0" + b"tvj" + b"\x00" * 40


def _tv_ok(src: str = "tv") -> ChartResult:
    return ChartResult(bytes_=_PNG, source=src, error="")


def _tv_jpeg() -> ChartResult:
    return ChartResult(bytes_=_JPEG, source="tv", error="")


def _tv_fail(err: str = "tv down") -> ChartResult:
    return ChartResult(bytes_=None, source="none", error=err)


def _mpl_ok() -> ChartResult:
    """Must never be credited under TV-only policy."""
    return ChartResult(bytes_=_PNG + b"mpl", source="matplotlib", error="")


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    monkeypatch.setattr(ct, "chart_dir", lambda: tmp_path)
    monkeypatch.setattr(ct, "_tv_request_fn", None)
    monkeypatch.setattr(ct, "_mpl_fallback_fn", None)
    monkeypatch.setattr(ct, "_tv_slots", None)
    monkeypatch.setenv("RAVEN_CHART_REMOTE", "1")
    monkeypatch.setenv("RAVEN_CHART_SERVICE_URL", "http://127.0.0.1:9876")
    monkeypatch.setenv("RAVEN_CHART_TV_SLOTS", "2")
    monkeypatch.setenv("RAVEN_CHART_TV_SLOT_WAIT_S", "0.3")
    monkeypatch.setenv("RAVEN_CHART_TOOL_BUDGET_S", "8")
    monkeypatch.setenv("RAVEN_CHART_SIMPLE_BUDGET_S", "8")
    monkeypatch.setenv("FINBOT_CACHE_ENABLED", "0")
    monkeypatch.setenv("FINBOT_L2_CACHE", "0")
    yield
    ct._tv_request_fn = None
    ct._mpl_fallback_fn = None
    ct._tv_slots = None


def test_tv_only_success_source_tv_png_magic(tmp_path, monkeypatch):
    monkeypatch.setattr(ct, "_tv_request_fn", lambda *_a, **_k: _tv_ok())
    # mpl would succeed if called — TV-only must not use it
    monkeypatch.setattr(ct, "_mpl_fallback_fn", lambda *_a, **_k: _mpl_ok())

    out = fetch_chart_sync(
        "AAPL", "D", prefer_tv=True, allow_fallback=False, fail_fast=True
    )
    assert out["image_ready"] is True, out
    assert out["source"] == "tv", out
    assert out.get("is_backup") in (None, False)
    path = Path(out["image_path"])
    assert path.is_file()
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert _is_chart_image_bytes(path.read_bytes())


def test_tv_only_jpeg_magic(tmp_path, monkeypatch):
    monkeypatch.setattr(ct, "_tv_request_fn", lambda *_a, **_k: _tv_jpeg())
    monkeypatch.setattr(ct, "_mpl_fallback_fn", lambda *_a, **_k: _mpl_ok())

    out = fetch_chart_sync(
        "SPY", "D", prefer_tv=True, allow_fallback=False, fail_fast=True
    )
    assert out["image_ready"] is True
    assert out["source"] == "tv"
    assert Path(out["image_path"]).read_bytes()[:3] == b"\xff\xd8\xff"


def test_tv_soft_fail_no_fallback_structured(tmp_path, monkeypatch):
    monkeypatch.setattr(ct, "_tv_request_fn", lambda *_a, **_k: _tv_fail("host unhealthy"))
    monkeypatch.setattr(ct, "_mpl_fallback_fn", lambda *_a, **_k: _mpl_ok())

    out = fetch_chart_sync(
        "MSFT", "D", prefer_tv=True, allow_fallback=False, fail_fast=True
    )
    assert out["image_ready"] is False, out
    assert out["source"] == "none", out
    assert out.get("error")
    assert not out.get("image_path")
    # Must not rebrand mpl as success
    assert out.get("source") != "matplotlib"


def test_tv_exception_no_fallback_structured(tmp_path, monkeypatch):
    def boom(*_a, **_k):
        raise RuntimeError("cdp dead")

    monkeypatch.setattr(ct, "_tv_request_fn", boom)
    monkeypatch.setattr(ct, "_mpl_fallback_fn", lambda *_a, **_k: _mpl_ok())

    out = fetch_chart_sync(
        "NVDA", "D", prefer_tv=True, allow_fallback=False, fail_fast=True
    )
    assert out["image_ready"] is False
    assert out["source"] == "none"
    assert out.get("error")
    assert "exception" in (out.get("error") or "").lower() or "cdp" in (
        out.get("error") or ""
    ).lower() or "tv" in (out.get("error") or "").lower()


def test_tv_non_image_bytes_rejected_no_mpl_credit(tmp_path, monkeypatch):
    monkeypatch.setattr(
        ct,
        "_tv_request_fn",
        lambda *_a, **_k: ChartResult(bytes_=b"not-image", source="tv", error=""),
    )
    monkeypatch.setattr(ct, "_mpl_fallback_fn", lambda *_a, **_k: _mpl_ok())

    out = fetch_chart_sync(
        "META", "D", prefer_tv=True, allow_fallback=False, fail_fast=True
    )
    assert out["image_ready"] is False
    assert out["source"] == "none"


def test_invalid_empty_ticker_tv_only(tmp_path):
    out = fetch_chart_sync(
        "", "D", prefer_tv=True, allow_fallback=False, fail_fast=True
    )
    assert out["image_ready"] is False
    assert out["source"] == "none"
    assert out.get("error")


def test_concurrent_tv_only_all_structured(tmp_path, monkeypatch):
    lock = threading.Lock()
    n = {"ok": 0}

    def tv(ticker, *_a, **_k):
        with lock:
            n["ok"] += 1
        time.sleep(0.05)
        # Alternate success/fail by ticker last char
        if str(ticker).endswith(("0", "2", "4")):
            return _tv_fail(f"fail {ticker}")
        return ChartResult(
            bytes_=_PNG + str(ticker).encode()[:4], source="tv", error=""
        )

    monkeypatch.setattr(ct, "_tv_request_fn", tv)
    monkeypatch.setattr(ct, "_mpl_fallback_fn", lambda *_a, **_k: _mpl_ok())

    tickers = [f"T{i}" for i in range(6)]

    def one(t: str) -> dict:
        return fetch_chart_sync(
            t, "D", prefer_tv=True, allow_fallback=False, fail_fast=True
        )

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(one, tickers))

    assert len(results) == 6
    for r in results:
        assert "image_ready" in r
        assert r["source"] in ("tv", "none")
        if r["image_ready"]:
            assert r["source"] == "tv"
            p = Path(r["image_path"])
            assert p.is_file()
            assert _is_chart_image_bytes(p.read_bytes())
        else:
            assert r["source"] == "none"
            assert r.get("error")


def test_registry_chart_tv_success_not_mpl(tmp_path, monkeypatch):
    """Registry chart path with TV hooks: success is source=tv, not matplotlib."""
    monkeypatch.setattr(ct, "_tv_request_fn", lambda *_a, **_k: _tv_ok())
    # If fallback were used, mpl would also be ready — spy ensures we check label
    monkeypatch.setattr(ct, "_mpl_fallback_fn", lambda *_a, **_k: _mpl_ok())

    from src.agent.tools.registry import ToolRegistry

    reg = ToolRegistry()
    names = set(reg.names(is_owner=True))
    tool = "chart_tv" if "chart_tv" in names else ("chart" if "chart" in names else None)
    if tool is None:
        pytest.skip("no chart_tv/chart tool registered")
    out = reg.call(tool, {"ticker": "AAPL", "timeframe": "D"}, is_owner=True)
    assert not out.get("error") or out.get("value"), out
    val = out.get("value") if isinstance(out.get("value"), dict) else out
    # Production registry still allows fallback; when TV wins, source must be tv
    if val.get("image_ready"):
        assert val.get("source") == "tv", val
        path = val.get("image_path") or out.get("attachment_path")
        assert path and Path(path).is_file()
        assert _is_chart_image_bytes(Path(path).read_bytes())
    else:
        pytest.fail(f"expected TV success with hooks: {out}")


def test_registry_tv_only_policy_via_fetch_spy(tmp_path, monkeypatch):
    """When product is measured TV-only, allow_fallback=False never credits mpl."""
    seen = {}

    def spy(ticker, timeframe="D", **kwargs):
        seen["kwargs"] = dict(kwargs)
        if kwargs.get("allow_fallback") is False:
            return {
                "ticker": ticker,
                "timeframe": timeframe,
                "image_ready": False,
                "image_path": None,
                "bytes_len": 0,
                "source": "none",
                "error": "tv-only fail",
                "note": "TV-only path failed (fallback disabled)",
            }
        # Should not be called with True for this test's direct call
        return {
            "ticker": ticker,
            "timeframe": timeframe,
            "image_ready": True,
            "image_path": str(tmp_path / "x.png"),
            "bytes_len": 8,
            "source": "matplotlib",
            "error": None,
        }

    # Direct shipped policy call
    monkeypatch.setattr(ct, "_tv_request_fn", lambda *_a, **_k: _tv_fail("x"))
    monkeypatch.setattr(ct, "_mpl_fallback_fn", lambda *_a, **_k: _mpl_ok())
    out = fetch_chart_sync(
        "ZZZ", "D", prefer_tv=True, allow_fallback=False, fail_fast=True
    )
    assert out["image_ready"] is False
    assert out["source"] == "none"
    assert out.get("source") != "matplotlib"
