"""RSI zero-loss path: no divide-by-zero warning; finite RSI in [0, 100].

Drives shipped compute_indicators / chart_image._rsi / _rs_ratio — not a reimplemented RSI.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from src.models.technical_indicators import _rs_ratio, compute_indicators


def _all_up_closes(n: int = 40, start: float = 100.0, step: float = 1.0) -> list[float]:
    """Strictly rising closes → average loss can be zero after EMA warmup."""
    return [start + i * step for i in range(n)]


def _flat_closes(n: int = 40, px: float = 50.0) -> list[float]:
    return [px] * n


def _mixed_closes(n: int = 40) -> list[float]:
    """Oscillating series so RSI is not stuck at extreme."""
    out = [100.0]
    for i in range(1, n):
        # up 2, down 1 pattern → mixed gains/losses
        out.append(out[-1] + (2.0 if i % 3 else -1.5))
    return out


def test_rs_ratio_zero_loss_no_warning():
    gain = np.array([1.0, 2.0, 0.0, 3.0])
    loss = np.array([0.0, 0.0, 0.0, 1.0])
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        rs = _rs_ratio(gain, loss)
    div0 = [
        w
        for w in rec
        if issubclass(w.category, RuntimeWarning) and "divide" in str(w.message).lower()
    ]
    assert not div0, f"unexpected divide warnings: {div0}"
    assert rs.shape == gain.shape
    assert np.all(np.isfinite(rs))
    # loss==0 → fallback 100; last bar gain/loss = 3
    assert rs[0] == 100.0
    assert rs[1] == 100.0
    assert rs[2] == 100.0
    assert abs(rs[3] - 3.0) < 1e-9


def test_rs_ratio_matches_prior_formula_when_loss_positive():
    """Normal path: same as avg_gain/avg_loss (no dual-eval np.where)."""
    rng = np.random.default_rng(0)
    gain = rng.random(50) * 5.0
    loss = rng.random(50) * 5.0 + 0.01  # always > 0
    expected = gain / loss
    got = _rs_ratio(gain, loss)
    assert np.allclose(got, expected)


def test_compute_indicators_all_up_no_div0_warning():
    closes = _all_up_closes(50)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        out = compute_indicators(closes)
    div0 = _div0_warnings(rec)
    assert not div0, f"divide-by-zero warnings: {[str(w.message) for w in div0]}"
    assert "error" not in out or out.get("error") is None
    rsi = out.get("rsi") or {}
    val = rsi.get("value")
    assert val is not None
    assert math.isfinite(val)
    assert 0.0 <= val <= 100.0
    # pure gains → RSI near top
    assert val >= 70.0


def _div0_warnings(rec) -> list:
    """RuntimeWarnings that are divide-by-zero / invalid divide (numpy)."""
    out = []
    for w in rec:
        if not issubclass(w.category, RuntimeWarning):
            continue
        msg = str(w.message).lower()
        if "divide" in msg or "zero" in msg:
            out.append(w)
    return out


def test_compute_indicators_flat_no_div0_warning():
    closes = _flat_closes(40)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        out = compute_indicators(closes)
    div0 = _div0_warnings(rec)
    assert not div0, [str(w.message) for w in div0]
    val = (out.get("rsi") or {}).get("value")
    assert val is not None
    assert math.isfinite(val)
    assert 0.0 <= val <= 100.0


def test_compute_indicators_mixed_series_sensible_rsi():
    closes = _mixed_closes(50)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        out = compute_indicators(closes)
    div0 = [
        w
        for w in rec
        if issubclass(w.category, RuntimeWarning) and "divide" in str(w.message).lower()
    ]
    assert not div0
    val = (out.get("rsi") or {}).get("value")
    assert val is not None
    assert math.isfinite(val)
    # Mixed moves: not stuck at pure extreme (unless series is pathological)
    assert 0.0 < val < 100.0


def test_chart_image_rsi_all_up_no_div0():
    from src.analysis.chart_image import _rsi

    closes = np.array(_all_up_closes(40), dtype=float)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        series = _rsi(closes, period=14)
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


