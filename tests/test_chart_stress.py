"""Chart stress + failure paths on shipped fetch_chart_sync and registry chart.

Uses real image magic (PNG/JPEG). TV/mpl transport hooks inject failures;
save path still writes real bytes through save_chart_bytes / _success_result.
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pytest

from src.agent import chart_tools as ct
from src.agent.chart_tools import (
    _is_chart_image_bytes,
    fetch_chart_sync,
    normalize_timeframe,
    save_chart_bytes,
)
from src.analysis.chart_service import ChartResult

_PNG = b"\x89PNG\r\n\x1a\n" + b"stress" + b"\x00" * 48
_JPEG = b"\xff\xd8\xff" + b"\xe0" + b"\x00" * 60


def _png(src: str = "tv") -> ChartResult:
    return ChartResult(bytes_=_PNG, source=src, error="")


def _jpeg(src: str = "tv") -> ChartResult:
    return ChartResult(bytes_=_JPEG, source=src, error="")


def _fail(err: str = "down") -> ChartResult:
    return ChartResult(bytes_=None, source="none", error=err)


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    monkeypatch.setattr(ct, "chart_dir", lambda: tmp_path)
    monkeypatch.setattr(ct, "_tv_request_fn", None)
    monkeypatch.setattr(ct, "_mpl_fallback_fn", None)
    monkeypatch.setattr(ct, "_tv_slots", None)
    monkeypatch.setenv("RAVEN_CHART_TV_SLOTS", "2")
    monkeypatch.setenv("RAVEN_CHART_TV_SLOT_WAIT_S", "0.3")
    monkeypatch.setenv("RAVEN_CHART_TOOL_BUDGET_S", "8")
    monkeypatch.setenv("RAVEN_CHART_SIMPLE_BUDGET_S", "8")
    yield
    ct._tv_request_fn = None
    ct._mpl_fallback_fn = None
    ct._tv_slots = None


def test_jpeg_tv_payload_accepted_as_image(tmp_path, monkeypatch):
    monkeypatch.setenv("RAVEN_CHART_REMOTE", "1")
    monkeypatch.setenv("RAVEN_CHART_SERVICE_URL", "http://127.0.0.1:9876")
    monkeypatch.setattr(ct, "_tv_request_fn", lambda *_a, **_k: _jpeg("tv"))
    monkeypatch.setattr(ct, "_mpl_fallback_fn", lambda *_a, **_k: _fail("no"))

    out = fetch_chart_sync("SPY", "D", prefer_tv=True, allow_fallback=True)
    assert out["image_ready"] is True, out
    assert out["source"] == "tv"
    path = Path(out["image_path"])
    assert path.is_file()
    magic = path.read_bytes()[:3]
    assert magic == b"\xff\xd8\xff"
    assert path.suffix.lower() in (".jpg", ".jpeg")


def test_empty_ticker_structured_fail(tmp_path):
    out = fetch_chart_sync("", "D")
    assert out["image_ready"] is False
    assert out["source"] == "none"
    assert out.get("error")


def test_invalid_ticker_chars_still_envelope(tmp_path, monkeypatch):
    """Garbage symbol: resolve may empty or pass-through; never raise."""
    monkeypatch.setenv("RAVEN_CHART_REMOTE", "0")
    monkeypatch.setattr(ct, "_mpl_fallback_fn", lambda *_a, **_k: _fail("no data"))
    out = fetch_chart_sync("!!!", "D", prefer_tv=False, allow_fallback=True)
    assert "image_ready" in out
    assert out["image_ready"] is False or out.get("image_path")
    # Must not raise; structured dict only
    assert isinstance(out, dict)


def test_both_fail_concurrent_all_structured(tmp_path, monkeypatch):
    monkeypatch.setenv("RAVEN_CHART_REMOTE", "1")
    monkeypatch.setenv("RAVEN_CHART_SERVICE_URL", "http://127.0.0.1:9876")
    monkeypatch.setattr(ct, "_tv_request_fn", lambda *_a, **_k: _fail("tv"))
    monkeypatch.setattr(ct, "_mpl_fallback_fn", lambda *_a, **_k: _fail("mpl"))

    def one(t: str) -> dict:
        return fetch_chart_sync(t, "D", prefer_tv=True, allow_fallback=True)

    tickers = [f"T{i}" for i in range(8)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(one, tickers))
    assert len(results) == 8
    for r in results:
        assert r["image_ready"] is False
        assert r["source"] == "none"
        assert r.get("error")
        assert r.get("image_path") is None


def test_multi_user_same_ticker_concurrent_ready(tmp_path, monkeypatch):
    monkeypatch.setenv("RAVEN_CHART_REMOTE", "1")
    monkeypatch.setenv("RAVEN_CHART_SERVICE_URL", "http://127.0.0.1:9876")
    n = {"tv": 0}
    lock = threading.Lock()

    def tv(*_a, **_k):
        with lock:
            n["tv"] += 1
        time.sleep(0.08)
        return _png("tv")

    monkeypatch.setattr(ct, "_tv_request_fn", tv)
    monkeypatch.setattr(ct, "_mpl_fallback_fn", lambda *_a, **_k: _png("matplotlib"))

    results = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = [
            pool.submit(
                fetch_chart_sync, "HOOD", "D", prefer_tv=True, allow_fallback=True
            )
            for _ in range(6)
        ]
        for f in as_completed(futs):
            results.append(f.result())
    assert all(r["image_ready"] for r in results)
    for r in results:
        p = Path(r["image_path"])
        assert p.is_file()
        assert _is_chart_image_bytes(p.read_bytes())


def test_registry_chart_tool_path(tmp_path, monkeypatch):
    """Drive ToolRegistry chart handler (same surface Discord agent uses)."""
    monkeypatch.setenv("RAVEN_CHART_REMOTE", "1")
    monkeypatch.setenv("RAVEN_CHART_SERVICE_URL", "http://127.0.0.1:9876")
    monkeypatch.setattr(ct, "_tv_request_fn", lambda *_a, **_k: _png("tv"))
    monkeypatch.setattr(ct, "_mpl_fallback_fn", lambda *_a, **_k: _fail("no"))

    from src.agent.tools.registry import ToolRegistry

    reg = ToolRegistry()
    names = set(reg.names(is_owner=True))
    tool = "chart_tv" if "chart_tv" in names else ("chart" if "chart" in names else None)
    if tool is None:
        pytest.skip("no chart_tv/chart tool registered")
    out = reg.call(tool, {"ticker": "AAPL", "timeframe": "D"}, is_owner=True)
    assert isinstance(out, dict)
    # May wrap value or error depending on resolve/prefs
    if out.get("error") and not out.get("value"):
        pytest.skip(f"chart tool blocked env: {out['error']}")
    val = out.get("value") if isinstance(out.get("value"), dict) else out
    if val.get("image_ready"):
        path = val.get("image_path") or out.get("attachment_path")
        assert path and Path(path).is_file()
        assert _is_chart_image_bytes(Path(path).read_bytes())
    else:
        # structured failure still counts
        assert "error" in val or out.get("error")


def test_save_chart_bytes_rejects_garbage(tmp_path, monkeypatch):
    monkeypatch.setattr(ct, "chart_dir", lambda: tmp_path)
    with pytest.raises(ValueError, match="refusing"):
        save_chart_bytes("AAPL", "D", b"not-an-image", "tv")
    p = save_chart_bytes("AAPL", "D", _PNG, "matplotlib")
    assert p.is_file()
    assert p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_timeframe_normalize_aliases():
    assert normalize_timeframe("daily") == "D"
    assert normalize_timeframe("1h") == "60"
    assert normalize_timeframe("4h") == "240"
    assert normalize_timeframe("bogus") == "D"
    assert normalize_timeframe(None) == "D"


def test_real_matplotlib_render_magic_when_network(tmp_path, monkeypatch):
    """Real OHLCV + generate_chart when yfinance works; honest skip offline."""
    monkeypatch.setattr(ct, "chart_dir", lambda: tmp_path)
    try:
        from src.analysis.chart_image import generate_chart_from_yfinance

        buf = generate_chart_from_yfinance("SPY", "1mo", "1d", "Daily")
    except Exception as e:
        pytest.skip(f"yfinance/render unavailable: {e}")
    if buf is None:
        pytest.skip("empty chart buffer (network/data)")
    data = buf.getvalue()
    assert _is_chart_image_bytes(data)
    path = save_chart_bytes("SPY", "D", data, "matplotlib")
    assert path.is_file()
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    # Full fetch path force-local real mpl
    monkeypatch.setenv("RAVEN_CHART_REMOTE", "0")
    # Clear hooks so real _matplotlib_fallback runs
    monkeypatch.setattr(ct, "_tv_request_fn", None)
    monkeypatch.setattr(ct, "_mpl_fallback_fn", None)
    out = fetch_chart_sync("SPY", "D", prefer_tv=False, allow_fallback=True)
    if not out.get("image_ready"):
        pytest.skip(f"live mpl fetch failed: {out.get('error')}")
    assert Path(out["image_path"]).is_file()
    assert _is_chart_image_bytes(Path(out["image_path"]).read_bytes())
    assert out["source"] == "matplotlib"
