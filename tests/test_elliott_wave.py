"""Gating: Elliott behind flag, low-confidence, no main-research pollution."""

from __future__ import annotations

import os

import pytest

from src.analysis.elliott_wave import (
    CONFIDENCE_LABEL,
    detect_elliott,
    elliott_enabled,
    score_impulse_five_points,
)
from src.agent.tools.registry import ToolRegistry


def test_flag_default_off(monkeypatch):
    monkeypatch.delenv("FINBOT_ELLIOTT_WAVE", raising=False)
    assert elliott_enabled() is False
    assert elliott_enabled(False) is False
    assert elliott_enabled(True) is True


def test_detect_skipped_when_flag_off(monkeypatch):
    monkeypatch.delenv("FINBOT_ELLIOTT_WAVE", raising=False)
    out = detect_elliott([100, 110, 105, 120, 115, 125, 130], enable=None)
    assert out["enabled"] is False
    assert out["skipped"] is True
    assert out["count"] is None
    assert out["confidence"] == CONFIDENCE_LABEL


def test_clean_impulse_passes_gate():
    # w1=10, w2 retrace 50%, w3=1.618*w1, w4~38% of w3, w5=w1
    scored = score_impulse_five_points(
        100.0, 110.0, 105.0, 121.18, 115.0, 125.0, direction="up"
    )
    assert scored["pass"] is True
    assert scored["confidence"] == CONFIDENCE_LABEL
    assert "low-confidence" in scored["label"]
    assert scored["count"] == "impulse_5"


def test_garbage_pattern_fails():
    # wave2 breaks start; fib garbage
    scored = score_impulse_five_points(
        100.0, 110.0, 90.0, 115.0, 112.0, 116.0, direction="up"
    )
    assert scored["pass"] is False
    assert scored["confidence"] == CONFIDENCE_LABEL

    garbage = detect_elliott([1, 2, 1.5, 1.2, 1.1, 1.0, 0.9] * 5, enable=True)
    assert garbage["enabled"] is True
    assert garbage["skipped"] is True or garbage.get("count") is None
    assert garbage["confidence"] == CONFIDENCE_LABEL


def test_registry_default_off_and_enable_arg(monkeypatch):
    monkeypatch.delenv("FINBOT_ELLIOTT_WAVE", raising=False)
    reg = ToolRegistry()
    if "elliott_wave" not in set(reg.names(is_owner=True)):
        pytest.skip("elliott_wave not registered in this build")

    off = reg.call("elliott_wave", {"ticker": "SPY"}, is_owner=True)
    assert off.get("tool") == "elliott_wave"
    val = off.get("value") or {}
    assert val.get("skipped") is True
    assert val.get("enabled") is False

    # Exact 6-point clean impulse via closes + enable → must PASS (not skip)
    on = reg.call(
        "elliott_wave",
        {
            "enable": True,
            "closes": [100.0, 110.0, 105.0, 121.18, 115.0, 125.0],
        },
        is_owner=True,
    )
    assert on.get("tool") == "elliott_wave"
    assert not on.get("error"), on
    v2 = on.get("value") or {}
    assert v2.get("confidence") == CONFIDENCE_LABEL
    assert v2.get("enabled") is True
    assert v2.get("skipped") is False
    assert v2.get("count") == "impulse_5"
    assert "low-confidence" in (v2.get("label") or "")


def test_detect_synthetic_plateau_or_direct_six():
    from src.analysis.elliott_wave import synthetic_clean_impulse_closes

    # 6-pt direct
    d6 = detect_elliott(
        [100.0, 110.0, 105.0, 121.18, 115.0, 125.0], enable=True
    )
    assert d6.get("skipped") is False
    assert d6.get("count") == "impulse_5"

    # plateau series (pivot path)
    d = detect_elliott(synthetic_clean_impulse_closes(), enable=True)
    # pivot path may pass; if not, at least enough bars for no_clean vs insufficient
    assert d.get("enabled") is True
    assert d.get("reason") != "insufficient_bars"


