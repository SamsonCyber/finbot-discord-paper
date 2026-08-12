"""
R-Squared Trend Filter — Trend Purity Signal (Kakushadze & Serur 2018, Strategy 4.3)

R-squared of a linear regression of price vs time measures how "clean" a trend is.
    High R-squared (>0.8) = prices moving in a straight line = strong, clean trend
    Low R-squared (<0.3) = noisy, choppy = no clear trend

Use as a confidence multiplier for momentum signals:
    Strong momentum + high R-squared = high conviction trend trade
    Strong momentum + low R-squared = momentum is just noise, ignore it

Also useful as a standalone filter:
    High R-squared + positive slope = clean uptrend (BUY confidence boost)
    High R-squared + negative slope = clean downtrend (SELL confidence boost)
    Low R-squared = no trend, prefer mean reversion strategies
"""

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass
class TrendReading:
    r_squared: float        # 0-1, how clean the trend is
    slope: float            # price change per period (positive = up)
    slope_annualized: float # slope as annualized % return
    signal: str             # "STRONG_TREND" / "TRENDING" / "CHOPPY" / "NOISY"
    direction: str          # "UP" / "DOWN" / "FLAT"
    confidence: float       # 0-1, how much to trust momentum signals


class TrendTracker:
    def __init__(self, window: int = 20):
        self._window = window
        self._prices: deque = deque(maxlen=max(window, 50))
        self._last = TrendReading(0, 0, 0, "NOISY", "FLAT", 0.0)

    def update(self, price: float) -> TrendReading:
        self._prices.append(price)
        prices = np.array(self._prices)

        if len(prices) < 10:
            return self._last

        # Compute R-squared over the lookback window
        window = min(self._window, len(prices))
        recent = prices[-window:]

        r2, slope = self._linear_r2(recent)

        # Annualize slope: slope is per-period, ~252 trading days/year
        if recent[0] > 0:
            slope_pct = (slope / recent[0]) * 100  # per-period %
            slope_annual = slope_pct * 252
        else:
            slope_pct = 0
            slope_annual = 0

        # Direction
        if slope_pct > 0.05:
            direction = "UP"
        elif slope_pct < -0.05:
            direction = "DOWN"
        else:
            direction = "FLAT"

        # Signal classification
        if r2 > 0.80:
            signal = "STRONG_TREND"
            confidence = 1.0
        elif r2 > 0.50:
            signal = "TRENDING"
            confidence = 0.7
        elif r2 > 0.30:
            signal = "CHOPPY"
            confidence = 0.3
        else:
            signal = "NOISY"
            confidence = 0.1

        self._last = TrendReading(
            r_squared=round(r2, 4),
            slope=round(slope, 6),
            slope_annualized=round(slope_annual, 2),
            signal=signal,
            direction=direction,
            confidence=confidence,
        )
        return self._last

    def _linear_r2(self, prices: np.ndarray) -> tuple:
        """Compute R-squared and slope of linear regression of prices vs time."""
        n = len(prices)
        x = np.arange(n, dtype=float)
        y = prices.astype(float)

        x_mean = x.mean()
        y_mean = y.mean()
        ss_xx = np.sum((x - x_mean) ** 2)
        ss_yy = np.sum((y - y_mean) ** 2)
        ss_xy = np.sum((x - x_mean) * (y - y_mean))

        if ss_xx == 0 or ss_yy == 0:
            return 0.0, 0.0

        slope = ss_xy / ss_xx
        r_squared = (ss_xy ** 2) / (ss_xx * ss_yy)

        return r_squared, slope

    @property
    def current(self) -> TrendReading:
        return self._last
