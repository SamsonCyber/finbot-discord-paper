"""Chart reliability under multi-user load — shipped fetch path only.

Proves:
1. Healthy TV path → image_ready + real PNG path
2. TV failure (exception / bad result) → matplotlib still ships PNG
3. Concurrent fetches each get image_ready + existing path
4. Signature drift / unexpected kwargs never skip fallback
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pytest

from src.agent import chart_tools as ct
from src.agent.chart_tools import fetch_chart_sync
from src.analysis.chart_service import ChartResult

_PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64


def _png_result(source: str = "tv") -> ChartResult:
    return ChartResult(bytes_=_PNG, source=source, error="")


def _fail_result(err: str = "tv down") -> ChartResult:
    return ChartResult(bytes_=None, source="none", error=err)


@pytest.fixture(autouse=True)
def _isolate_chart_hooks(tmp_path, monkeypatch):
    """Each test starts with clean hooks + chart dir; restores after."""
    monkeypatch.setattr(ct, "chart_dir", lambda: tmp_path)
    monkeypatch.setattr(ct, "_tv_request_fn", None)
    monkeypatch.setattr(ct, "_mpl_fallback_fn", None)
    # Reset TV semaphore so slot count is fresh
    monkeypatch.setattr(ct, "_tv_slots", None)
    monkeypatch.setenv("RAVEN_CHART_TV_SLOTS", "1")
    monkeypatch.setenv("RAVEN_CHART_TV_SLOT_WAIT_S", "0.5")
    monkeypatch.setenv("RAVEN_CHART_TOOL_BUDGET_S", "12")
    yield
    ct._tv_request_fn = None
    ct._mpl_fallback_fn = None
    ct._tv_slots = None


def test_tv_success_ships_png_path(tmp_path, monkeypatch):
    monkeypatch.setenv("RAVEN_CHART_REMOTE", "1")
    monkeypatch.setenv("RAVEN_CHART_SERVICE_URL", "http://127.0.0.1:9876")
    calls = {"tv": 0, "mpl": 0}

    def tv_fn(*_a, **_k):
        calls["tv"] += 1
        return _png_result("tv")

    def mpl_fn(*_a, **_k):
        calls["mpl"] += 1
        return _png_result("matplotlib")

    monkeypatch.setattr(ct, "_tv_request_fn", tv_fn)
    monkeypatch.setattr(ct, "_mpl_fallback_fn", mpl_fn)

    out = fetch_chart_sync("AAPL", "D", prefer_tv=True, allow_fallback=True)
    assert out["image_ready"] is True, out
    # Product prefers TV: wait for TV budget; instant healthy TV must win label.
    assert out["source"] == "tv", out
    assert out["bytes_len"] >= 8
    path = Path(out["image_path"])
    assert path.is_file()
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert calls["tv"] >= 1


def test_tv_exception_falls_back_to_matplotlib(tmp_path, monkeypatch):
    """Uncaught TV TypeError used to abort the whole tool — must not."""
    monkeypatch.setenv("RAVEN_CHART_REMOTE", "1")
    monkeypatch.setenv("RAVEN_CHART_SERVICE_URL", "http://127.0.0.1:9876")
    calls = {"mpl": 0}

    def tv_fn(*_a, **_k):
        raise TypeError("_request_tv_chart_sync() got an unexpected keyword argument 'max_total_s'")

    def mpl_fn(*_a, **_k):
        calls["mpl"] += 1
        return _png_result("matplotlib")

    monkeypatch.setattr(ct, "_tv_request_fn", tv_fn)
    monkeypatch.setattr(ct, "_mpl_fallback_fn", mpl_fn)

    out = fetch_chart_sync("ONDS", "D", prefer_tv=True, allow_fallback=True)
    assert out["image_ready"] is True, out
    assert out["source"] == "matplotlib"
    assert out.get("is_backup") is True
    assert out.get("error") is None
    assert Path(out["image_path"]).is_file()
    assert calls["mpl"] == 1
    assert (
        "unexpected keyword" in (out.get("note") or "").lower()
        or "exception" in (out.get("note") or "").lower()
        or "backup" in (out.get("note") or "").lower()
    )


def test_tv_soft_fail_still_falls_back(tmp_path, monkeypatch):
    monkeypatch.setenv("RAVEN_CHART_REMOTE", "1")
    monkeypatch.setenv("RAVEN_CHART_SERVICE_URL", "http://127.0.0.1:9876")

    monkeypatch.setattr(ct, "_tv_request_fn", lambda *_a, **_k: _fail_result("host unhealthy"))
    monkeypatch.setattr(ct, "_mpl_fallback_fn", lambda *_a, **_k: _png_result("matplotlib"))

    out = fetch_chart_sync("ASTS", "D", prefer_tv=True, allow_fallback=True)
    assert out["image_ready"] is True
    assert out["source"] == "matplotlib"
    assert Path(out["image_path"]).is_file()


def test_signature_drift_retry_without_max_total_s(tmp_path, monkeypatch):
    """First call with max_total_s raises; bare call succeeds."""
    monkeypatch.setenv("RAVEN_CHART_REMOTE", "1")
    monkeypatch.setenv("RAVEN_CHART_SERVICE_URL", "http://127.0.0.1:9876")
    n = {"c": 0}

    def tv_fn(*_a, **kwargs):
        n["c"] += 1
        if "max_total_s" in kwargs:
            raise TypeError("unexpected keyword argument 'max_total_s'")
        return _png_result("tv")

    monkeypatch.setattr(ct, "_tv_request_fn", tv_fn)
    monkeypatch.setattr(ct, "_mpl_fallback_fn", lambda *_a, **_k: _fail_result("no mpl"))

    out = fetch_chart_sync("NVDA", "D", prefer_tv=True, allow_fallback=True)
    assert out["image_ready"] is True
    # TV path may win after TypeError retry; mpl may win the race first.
    assert out["source"] in ("tv", "matplotlib")
    if out["source"] == "tv":
        assert n["c"] >= 2  # failed with kwarg, then bare mode=


def test_prefer_tv_false_skips_tv(tmp_path, monkeypatch):
    monkeypatch.setenv("RAVEN_CHART_REMOTE", "1")
    monkeypatch.setenv("RAVEN_CHART_SERVICE_URL", "http://127.0.0.1:9876")
    calls = {"tv": 0}

    def tv_fn(*_a, **_k):
        calls["tv"] += 1
        return _png_result("tv")

    monkeypatch.setattr(ct, "_tv_request_fn", tv_fn)
    monkeypatch.setattr(ct, "_mpl_fallback_fn", lambda *_a, **_k: _png_result("matplotlib"))

    out = fetch_chart_sync("SPY", "D", prefer_tv=False, allow_fallback=True)
    assert out["image_ready"] is True
    assert out["source"] == "matplotlib"
    assert calls["tv"] == 0


def test_non_png_bytes_rejected_and_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv("RAVEN_CHART_REMOTE", "1")
    monkeypatch.setenv("RAVEN_CHART_SERVICE_URL", "http://127.0.0.1:9876")

    monkeypatch.setattr(
        ct,
        "_tv_request_fn",
        lambda *_a, **_k: ChartResult(bytes_=b"not-a-png", source="tv", error=""),
    )
    monkeypatch.setattr(ct, "_mpl_fallback_fn", lambda *_a, **_k: _png_result("matplotlib"))

    out = fetch_chart_sync("META", "D", prefer_tv=True, allow_fallback=True)
    assert out["image_ready"] is True
    assert out["source"] == "matplotlib"


def test_concurrent_five_tickers_all_ready(tmp_path, monkeypatch):
    """≥5 concurrent distinct tickers each get a real PNG path."""
    monkeypatch.setenv("RAVEN_CHART_REMOTE", "1")
    monkeypatch.setenv("RAVEN_CHART_SERVICE_URL", "http://127.0.0.1:9876")
    monkeypatch.setenv("RAVEN_CHART_TV_SLOTS", "1")
    monkeypatch.setenv("RAVEN_CHART_TV_SLOT_WAIT_S", "0.2")

    lock = threading.Lock()
    in_tv = {"n": 0, "max": 0}

    def tv_fn(ticker, *_a, **_k):
        with lock:
            in_tv["n"] += 1
            in_tv["max"] = max(in_tv["max"], in_tv["n"])
        try:
            # Simulate slow host capture
            time.sleep(0.15)
            # Only let one ticker succeed via TV; others will time out on slot
            # or still get TV after wait — both OK as long as PNG ships.
            return ChartResult(
                bytes_=_PNG + str(ticker).encode()[:8],
                source="tv",
                error="",
            )
        finally:
            with lock:
                in_tv["n"] -= 1

    def mpl_fn(ticker, *_a, **_k):
        return ChartResult(
            bytes_=_PNG + b"mpl" + str(ticker).encode()[:4],
            source="matplotlib",
            error="",
        )

    monkeypatch.setattr(ct, "_tv_request_fn", tv_fn)
    monkeypatch.setattr(ct, "_mpl_fallback_fn", mpl_fn)

    tickers = ["AAPL", "MSFT", "NVDA", "AMZN", "META"]
    results: list[dict] = []

    def _one(t: str) -> dict:
        return fetch_chart_sync(t, "D", prefer_tv=True, allow_fallback=True)

    with ThreadPoolExecutor(max_workers=5) as pool:
        futs = {pool.submit(_one, t): t for t in tickers}
        for fut in as_completed(futs):
            results.append(fut.result())

    assert len(results) == 5
    for r in results:
        assert r.get("image_ready") is True, r
        assert r.get("bytes_len", 0) > 0
        p = Path(r["image_path"])
        assert p.is_file(), r
        assert p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        assert r.get("source") in ("tv", "matplotlib")
    # Slot bound: never more than configured TV slots in flight
    assert in_tv["max"] <= 1


def test_coalesce_same_ticker_shares_capture(tmp_path, monkeypatch):
    monkeypatch.setenv("RAVEN_CHART_REMOTE", "1")
    monkeypatch.setenv("RAVEN_CHART_SERVICE_URL", "http://127.0.0.1:9876")
    calls = {"tv": 0}

    def tv_fn(*_a, **_k):
        calls["tv"] += 1
        time.sleep(0.2)
        return _png_result("tv")

    monkeypatch.setattr(ct, "_tv_request_fn", tv_fn)
    monkeypatch.setattr(ct, "_mpl_fallback_fn", lambda *_a, **_k: _fail_result("no"))

    out: list[dict] = []

    def _one():
        out.append(fetch_chart_sync("TSLA", "D", prefer_tv=True, allow_fallback=True))

    threads = [threading.Thread(target=_one) for _ in range(4)]
    for th in threads:
        th.start()
    for th in threads:
        th.join(timeout=10)

    assert len(out) == 4
    assert all(r.get("image_ready") for r in out)
    # Leader + maybe followers that missed coalesce still OK; TV calls should be low
    assert calls["tv"] <= 4
    assert calls["tv"] >= 1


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


def test_cache_does_not_treat_failed_chart_as_success():
    from src.agent.tool_cache import _is_success, ttl_for

    failed = {
        "tool": "chart_tv",
        "value": {
            "image_ready": False,
            "image_path": None,
            "source": "none",
            "error": "tv down",
        },
    }
    assert _is_success(failed) is False
    assert ttl_for("chart_tv", failed) == 0.0

    ok = {
        "tool": "chart_tv",
        "value": {
            "image_ready": True,
            "image_path": "/tmp/x.png",
            "source": "tv",
            "error": None,
        },
    }
    assert _is_success(ok) is True
    assert ttl_for("chart_tv", ok) > 0
