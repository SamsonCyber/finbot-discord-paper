"""L2 disk cache: market tools survive L1 clear / new process singleton."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.agent import tool_cache as tc


@pytest.fixture()
def l2_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db = tmp_path / "l2.sqlite"
    monkeypatch.setenv("FINBOT_CACHE_ENABLED", "1")
    monkeypatch.setenv("FINBOT_L2_CACHE", "1")
    monkeypatch.setenv("FINBOT_L2_CACHE_PATH", str(db))
    # Force fresh singletons
    tc._GLOBAL = None
    tc._L2_GLOBAL = None
    yield db
    tc._GLOBAL = None
    tc._L2_GLOBAL = None


def test_l2_hit_after_l1_clear(l2_tmp: Path):
    cache = tc.SharedToolCache(use_l2=True)
    key = tc.make_cache_key("get_ohlcv", {"ticker": "NVDA", "period": "6mo", "interval": "1d"})
    payload = {"value": {"ticker": "NVDA", "bars": 10}, "error": None}
    cache.set(key, payload, ttl_s=120.0)

    # Drop L1 only
    cache.clear()
    assert cache.stats()["entries"] == 0

    hit = cache.get(key)
    assert hit is not None
    assert hit.payload["value"]["ticker"] == "NVDA"
    assert cache.l2_hits >= 1
    assert l2_tmp.is_file()


def test_charts_not_written_to_l2(l2_tmp: Path):
    cache = tc.SharedToolCache(use_l2=True)
    key = tc.make_cache_key("chart_tv", {"ticker": "AAPL", "timeframe": "D"})
    payload = {
        "value": {"ticker": "AAPL", "image_ready": False, "source": "test"},
        "error": None,
    }
    cache.set(key, payload, ttl_s=120.0)
    # L1 has it (no image_path → no file check)
    assert cache.get(key) is not None
    # L2 disk should not store chart keys
    l2 = tc.get_l2_cache()
    assert l2.get(key) is None


def test_l2_can_disable(l2_tmp: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("FINBOT_L2_CACHE", "0")
    tc._GLOBAL = None
    tc._L2_GLOBAL = None
    cache = tc.SharedToolCache(use_l2=False)
    key = tc.make_cache_key("get_ohlcv", {"ticker": "MSFT"})
    cache.set(key, {"value": {"ok": True}, "error": None}, ttl_s=60.0)
    cache.clear()
    assert cache.get(key) is None
