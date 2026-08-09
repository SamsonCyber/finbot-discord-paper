"""Shared series math for simple-path charts and TA.

One RSI / zero-loss path for image render and indicator packs.
No dual-eval avg_gain/avg_loss under np.where.
"""

from __future__ import annotations

import numpy as np


def ema(data: np.ndarray | list[float], period: int) -> np.ndarray:
    """Exponential moving average (seeded with first sample)."""
    arr = np.asarray(data, dtype=float)
    if arr.size == 0:
        return arr.copy()
    alpha = 2.0 / (period + 1)
    out = np.empty_like(arr, dtype=float)
    out[0] = arr[0]
    for i in range(1, len(arr)):
        out[i] = alpha * arr[i] + (1 - alpha) * out[i - 1]
    return out


def rs_ratio(avg_gain: np.ndarray | list[float], avg_loss: np.ndarray | list[float]) -> np.ndarray:
    """avg_gain / avg_loss without evaluating division when avg_loss is 0.

    When avg_loss == 0, RS is 100 (RSI near 100 for pure-gain windows).
    """
    gain = np.asarray(avg_gain, dtype=float)
    loss = np.asarray(avg_loss, dtype=float)
    out = np.full(gain.shape, 100.0, dtype=float)
    np.divide(gain, loss, out=out, where=loss > 0)
    return out


def rsi_series(closes: np.ndarray | list[float], period: int = 14) -> np.ndarray:
    """Wilder-style RSI series, length matches closes (first bar padded 50).

    Uses rs_ratio so zero avg_loss never dual-evaluates gain/loss.
    """
    c = np.asarray(closes, dtype=float)
    if c.size < 2:
        return np.full(max(c.size, 1), 50.0, dtype=float)
    delta = np.diff(c)
    gains = np.where(delta > 0, delta, 0.0)
    losses = np.where(delta < 0, -delta, 0.0)
    avg_gain = ema(gains, period)
    avg_loss = ema(losses, period)
    rs = rs_ratio(avg_gain, avg_loss)
    rsi_vals = 100.0 - (100.0 / (1.0 + rs))
    return np.concatenate([[50.0], rsi_vals])
