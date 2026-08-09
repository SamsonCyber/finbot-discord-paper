"""
VPIN — Volume-synchronized Probability of Informed Trading

From Easley et al. (2012): detects when informed traders are active.

    VPIN = |V_buy - V_sell| / (V_buy + V_sell)

Computed over volume buckets (not time buckets) — this is key.
Volume-synchronized means each bucket has the same total volume,
so we measure information asymmetry per unit of trading activity.

Thresholds:
    < 0.40  — healthy, normal two-sided flow
    > 0.65  — elevated, widen spread by 50%
    > 0.80  — danger, pull quotes entirely

This is the circuit breaker. In zostaff's simulation,
VPIN saved 11 sessions from informed flow running him over.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List
from collections import deque


@dataclass
class VPINReading:
    vpin: float
    n_buckets: int
    avg_bucket_imbalance: float
    alert_level: str  # "NORMAL", "ELEVATED", "DANGER"
    spread_multiplier: float  # 1.0, 1.5, or inf (pull quotes)

    @property
    def should_pull_quotes(self) -> bool:
        return self.alert_level == "DANGER"


class VPINTracker:
    """
    Rolling VPIN computation with volume-synchronized bucketing.

    Each bucket fills to `bucket_volume` total shares, then we
    compute the buy/sell imbalance for that bucket.
    """

    def __init__(
        self,
        bucket_volume: float = 1000.0,
        n_buckets: int = 50,
        warn_threshold: float = 0.50,
        danger_threshold: float = 0.70,
    ):
        self.bucket_volume = bucket_volume
        self.n_buckets = n_buckets
        self.warn_threshold = warn_threshold
        self.danger_threshold = danger_threshold

        # Current bucket accumulation
        self._current_buy = 0.0
        self._current_sell = 0.0

        # Completed buckets (rolling window)
        self._buy_buckets: deque = deque(maxlen=n_buckets)
        self._sell_buckets: deque = deque(maxlen=n_buckets)

        # Stats
        self.total_saves = 0  # times VPIN triggered quote pull
        self._last_vpin = 0.0

    def add_trade(self, volume: float, is_buy: bool):
        """
        Add a trade to the VPIN computation.
        Fills volume buckets and rolls the window.
        """
        remaining = volume

        while remaining > 0:
            current_total = self._current_buy + self._current_sell
            space = self.bucket_volume - current_total

            fill = min(remaining, space)

            if is_buy:
                self._current_buy += fill
            else:
                self._current_sell += fill

            remaining -= fill

            # Bucket full — commit it
            if self._current_buy + self._current_sell >= self.bucket_volume:
                self._buy_buckets.append(self._current_buy)
                self._sell_buckets.append(self._current_sell)
                self._current_buy = 0.0
                self._current_sell = 0.0

    def compute(self) -> VPINReading:
        """Compute current VPIN from completed buckets."""
        if len(self._buy_buckets) < 5:
            return VPINReading(
                vpin=0.0, n_buckets=len(self._buy_buckets),
                avg_bucket_imbalance=0.0,
                alert_level="NORMAL", spread_multiplier=1.0,
            )

        buy_arr = np.array(self._buy_buckets)
        sell_arr = np.array(self._sell_buckets)

        imbalances = np.abs(buy_arr - sell_arr)
        totals = buy_arr + sell_arr

        # Avoid division by zero
        total_volume = np.sum(totals)
        if total_volume <= 0:
            return VPINReading(
                vpin=0.0, n_buckets=len(buy_arr),
                avg_bucket_imbalance=0.0,
                alert_level="NORMAL", spread_multiplier=1.0,
            )

        # Correct VPIN: aggregate imbalance / aggregate volume (Easley et al. 2012)
        # NOT mean of per-bucket ratios (which double-smooths the signal)
        vpin = np.sum(imbalances) / total_volume
        self._last_vpin = vpin

        # Determine alert level
        if vpin >= self.danger_threshold:
            alert = "DANGER"
            multiplier = float('inf')  # pull quotes
            self.total_saves += 1
        elif vpin >= self.warn_threshold:
            alert = "ELEVATED"
            multiplier = 1.5 + (vpin - self.warn_threshold) * 3.0
        else:
            alert = "NORMAL"
            multiplier = 1.0

        return VPINReading(
            vpin=vpin,
            n_buckets=len(buy_arr),
            avg_bucket_imbalance=float(np.mean(imbalances)),
            alert_level=alert,
            spread_multiplier=multiplier,
        )

    @property
    def current_vpin(self) -> float:
        return self._last_vpin
