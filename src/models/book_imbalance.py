"""
Book Imbalance Ratio — Strongest Short-Term Predictor

    imbalance = bid_volume / (bid_volume + ask_volume)

Computed at top N price levels of the order book.
When imbalance > 0.6, there's more resting buy interest → price likely up.
When imbalance < 0.4, more resting sell interest → price likely down.

This is backed by decades of microstructure research and is the single
most predictive feature for short-term price direction in equities.
"""

import numpy as np
from dataclasses import dataclass
from collections import deque


@dataclass
class BookImbalanceReading:
    imbalance: float       # 0-1 (0.5 = balanced)
    levels_used: int
    total_bid_vol: float
    total_ask_vol: float
    smoothed: float        # EMA-smoothed imbalance

    @property
    def signal(self) -> str:
        if self.smoothed > 0.65:
            return "STRONG_BUY"
        elif self.smoothed > 0.55:
            return "BUY"
        elif self.smoothed < 0.35:
            return "STRONG_SELL"
        elif self.smoothed < 0.45:
            return "SELL"
        return "NEUTRAL"

    @property
    def score(self) -> float:
        """Score from -1 (all ask) to +1 (all bid)."""
        return (self.smoothed - 0.5) * 2


class BookImbalanceTracker:
    def __init__(self, n_levels: int = 5, ema_alpha: float = 0.1):
        self.n_levels = n_levels
        self.ema_alpha = ema_alpha
        self._smoothed = 0.5
        self._last = BookImbalanceReading(0.5, 0, 0, 0, 0.5)

    def update(
        self,
        bid_volumes: list,
        ask_volumes: list,
    ) -> BookImbalanceReading:
        """
        Update with current book volumes.

        Args:
            bid_volumes: volumes at top N bid levels (best → deep)
            ask_volumes: volumes at top N ask levels (best → deep)
        """
        n = min(self.n_levels, len(bid_volumes), len(ask_volumes))
        if n == 0:
            return self._last

        total_bid = sum(bid_volumes[:n])
        total_ask = sum(ask_volumes[:n])
        total = total_bid + total_ask

        if total == 0:
            imbalance = 0.5
        else:
            imbalance = total_bid / total

        # EMA smoothing to reduce noise
        self._smoothed = self.ema_alpha * imbalance + (1 - self.ema_alpha) * self._smoothed

        self._last = BookImbalanceReading(
            imbalance=imbalance,
            levels_used=n,
            total_bid_vol=total_bid,
            total_ask_vol=total_ask,
            smoothed=self._smoothed,
        )
        return self._last

    @property
    def current(self) -> BookImbalanceReading:
        return self._last
