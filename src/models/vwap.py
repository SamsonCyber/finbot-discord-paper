"""
VWAP — Volume-Weighted Average Price

    VWAP = Σ(price × volume) / Σ(volume)

The institutional benchmark. Big funds measure execution quality
against VWAP — buying below VWAP is "good execution."

Price above VWAP → buyers in control
Price below VWAP → sellers in control
Touch of VWAP → often acts as support/resistance

Also computes ±1σ and ±2σ VWAP bands.
"""

import numpy as np
from dataclasses import dataclass
from collections import deque


@dataclass
class VWAPReading:
    vwap: float
    upper_1: float    # +1 std dev band
    lower_1: float    # -1 std dev band
    upper_2: float    # +2 std dev bands
    lower_2: float    # -2 std dev bands
    price_vs_vwap: str  # "ABOVE" / "BELOW" / "AT"
    distance_pct: float  # % distance from VWAP


class VWAPTracker:
    def __init__(self):
        self._cum_pv = 0.0     # cumulative price × volume
        self._cum_vol = 0.0    # cumulative volume
        self._cum_pv2 = 0.0    # for variance computation
        self._n = 0
        self._last = VWAPReading(0, 0, 0, 0, 0, "AT", 0)

    def add_trade(self, price: float, volume: float):
        self._cum_pv += price * volume
        self._cum_vol += volume
        self._cum_pv2 += price * price * volume
        self._n += 1

    def compute(self, current_price: float) -> VWAPReading:
        if self._cum_vol == 0:
            return VWAPReading(current_price, current_price, current_price,
                               current_price, current_price, "AT", 0)

        vwap = self._cum_pv / self._cum_vol

        # Variance of prices around VWAP (volume-weighted)
        variance = (self._cum_pv2 / self._cum_vol) - vwap * vwap
        std = np.sqrt(max(variance, 0))

        upper_1 = vwap + std
        lower_1 = vwap - std
        upper_2 = vwap + 2 * std
        lower_2 = vwap - 2 * std

        distance = current_price - vwap
        distance_pct = (distance / vwap) * 100 if vwap > 0 else 0

        if distance_pct > 0.05:
            position = "ABOVE"
        elif distance_pct < -0.05:
            position = "BELOW"
        else:
            position = "AT"

        self._last = VWAPReading(
            vwap=vwap,
            upper_1=upper_1,
            lower_1=lower_1,
            upper_2=upper_2,
            lower_2=lower_2,
            price_vs_vwap=position,
            distance_pct=distance_pct,
        )
        return self._last

    def reset(self):
        self._cum_pv = 0.0
        self._cum_vol = 0.0
        self._cum_pv2 = 0.0
        self._n = 0
