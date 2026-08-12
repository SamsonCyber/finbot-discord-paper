"""
Mean Reversion Z-Score

    z = (price - moving_average) / standard_deviation

How many standard deviations the current price is from its mean.
One of the two proven "risk premia" in quantitative finance.

    z > +2.0 → overbought, expect pullback (short signal)
    z < -2.0 → oversold, expect bounce (long signal)
    |z| < 0.5 → near fair value, no signal

Uses multiple lookback windows for confirmation.
"""

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass
class MeanReversionReading:
    z_score_20: float      # 20-period z-score (fast)
    z_score_50: float      # 50-period z-score (medium)
    z_score_200: float     # 200-period z-score (slow)
    composite_z: float     # weighted average
    signal: str            # "OVERBOUGHT" / "OVERSOLD" / "NEUTRAL"
    strength: float        # 0-1, how strong the signal is


class MeanReversionTracker:
    def __init__(self):
        self._prices: deque = deque(maxlen=200)
        self._last = MeanReversionReading(0, 0, 0, 0, "NEUTRAL", 0)

    def update(self, price: float) -> MeanReversionReading:
        self._prices.append(price)
        prices = np.array(self._prices)

        z20 = self._compute_z(prices, 20)
        z50 = self._compute_z(prices, 50)
        z200 = self._compute_z(prices, 200)

        # Weighted composite: shorter windows weighted more
        composite = 0.5 * z20 + 0.3 * z50 + 0.2 * z200

        if composite > 2.0:
            signal = "OVERBOUGHT"
        elif composite < -2.0:
            signal = "OVERSOLD"
        elif composite > 1.0:
            signal = "SLIGHTLY_HIGH"
        elif composite < -1.0:
            signal = "SLIGHTLY_LOW"
        else:
            signal = "NEUTRAL"

        strength = min(abs(composite) / 3.0, 1.0)

        self._last = MeanReversionReading(
            z_score_20=z20,
            z_score_50=z50,
            z_score_200=z200,
            composite_z=composite,
            signal=signal,
            strength=strength,
        )
        return self._last

    def _compute_z(self, prices: np.ndarray, window: int) -> float:
        if len(prices) < window:
            return 0.0
        recent = prices[-window:]
        mean = np.mean(recent)
        std = np.std(recent)
        if std == 0:
            return 0.0
        return (prices[-1] - mean) / std

    @property
    def current(self) -> MeanReversionReading:
        return self._last
