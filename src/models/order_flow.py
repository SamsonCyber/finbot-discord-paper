"""
Order Flow Imbalance (OFI) — Cumulative Delta

Running sum of signed volume: buy_volume - sell_volume.
Measures net buying/selling pressure over time.

Rising OFI = sustained accumulation (institutions buying)
Falling OFI = sustained distribution (institutions selling)
Flat OFI = balanced market

Also tracks per-interval OFI for momentum detection.
"""

import numpy as np
from dataclasses import dataclass
from collections import deque


@dataclass
class OFIReading:
    cumulative_delta: float     # running sum of (buy_vol - sell_vol)
    recent_delta: float         # delta over last window
    buy_volume: float           # total buy volume
    sell_volume: float          # total sell volume
    ratio: float                # buy_vol / total_vol (0-1)
    trend: str                  # "ACCUMULATING" / "DISTRIBUTING" / "BALANCED"
    intensity: float            # abs(recent_delta) / avg_volume


class OrderFlowTracker:
    def __init__(self, window_size: int = 100):
        self.window_size = window_size
        self.cumulative_delta = 0.0
        self.total_buy = 0.0
        self.total_sell = 0.0
        self._recent_deltas: deque = deque(maxlen=window_size)
        self._volumes: deque = deque(maxlen=window_size)
        self._last = OFIReading(0, 0, 0, 0, 0.5, "BALANCED", 0)

    def add_trade(self, volume: float, is_buy: bool):
        delta = volume if is_buy else -volume
        self.cumulative_delta += delta
        self._recent_deltas.append(delta)
        self._volumes.append(volume)

        if is_buy:
            self.total_buy += volume
        else:
            self.total_sell += volume

    def compute(self) -> OFIReading:
        recent_delta = sum(self._recent_deltas) if self._recent_deltas else 0
        total = self.total_buy + self.total_sell
        ratio = self.total_buy / total if total > 0 else 0.5

        # Intensity: net flow as fraction of total volume in window.
        # This measures how one-sided the flow is (0 = balanced, 1 = all one way).
        total_window_vol = sum(abs(d) for d in self._recent_deltas) if self._recent_deltas else 1.0
        intensity = abs(recent_delta) / max(total_window_vol, 1.0)

        # Trend: accumulating if net flow > 30% of total window volume
        threshold = total_window_vol * 0.3
        if recent_delta > threshold:
            trend = "ACCUMULATING"
        elif recent_delta < -threshold:
            trend = "DISTRIBUTING"
        else:
            trend = "BALANCED"

        self._last = OFIReading(
            cumulative_delta=self.cumulative_delta,
            recent_delta=recent_delta,
            buy_volume=self.total_buy,
            sell_volume=self.total_sell,
            ratio=ratio,
            trend=trend,
            intensity=intensity,
        )
        return self._last

    def reset(self):
        self.cumulative_delta = 0.0
        self.total_buy = 0.0
        self.total_sell = 0.0
        self._recent_deltas.clear()
        self._volumes.clear()
