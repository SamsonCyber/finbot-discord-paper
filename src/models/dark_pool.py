"""
Dark Pool / Large Print Detection

Detects unusually large trades that indicate institutional activity:
    - Size > 10x average trade size = "large print"
    - Cluster of large prints at same price = institutional level
    - One-sided large prints = directional institutional flow

These often happen off-exchange (dark pools) but are reported
to the consolidated tape. Detecting them gives insight into
where institutions are building positions.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List
from collections import deque


@dataclass
class LargePrint:
    timestamp: float
    price: float
    size: float
    is_buy: bool
    multiple: float  # how many x the average size


@dataclass
class DarkPoolReading:
    large_prints: List[LargePrint]
    total_large_volume: float
    large_print_count: int
    dominant_side: str       # "BUY" / "SELL" / "MIXED"
    institutional_levels: List[float]  # price levels with clustered prints
    alert: bool              # unusual activity detected


class DarkPoolTracker:
    def __init__(
        self,
        size_threshold: float = 10.0,  # multiples of avg for "large"
        cluster_distance: float = 0.10,  # price % for clustering
        window_size: int = 500,
    ):
        self.size_threshold = size_threshold
        self.cluster_distance = cluster_distance
        self._trade_sizes: deque = deque(maxlen=window_size)
        self._large_prints: List[LargePrint] = []
        self._last = DarkPoolReading([], 0, 0, "MIXED", [], False)

    def add_trade(self, timestamp: float, price: float, size: float, is_buy: bool):
        self._trade_sizes.append(size)

        avg_size = np.mean(list(self._trade_sizes)) if self._trade_sizes else size
        multiple = size / avg_size if avg_size > 0 else 1.0

        if multiple >= self.size_threshold:
            self._large_prints.append(LargePrint(
                timestamp=timestamp,
                price=price,
                size=size,
                is_buy=is_buy,
                multiple=multiple,
            ))
            # Keep last 50 large prints
            if len(self._large_prints) > 50:
                self._large_prints = self._large_prints[-50:]

    def compute(self) -> DarkPoolReading:
        prints = self._large_prints

        if not prints:
            self._last = DarkPoolReading([], 0, 0, "MIXED", [], False)
            return self._last

        total_vol = sum(p.size for p in prints)
        buy_vol = sum(p.size for p in prints if p.is_buy)
        sell_vol = total_vol - buy_vol

        if buy_vol > sell_vol * 1.5:
            side = "BUY"
        elif sell_vol > buy_vol * 1.5:
            side = "SELL"
        else:
            side = "MIXED"

        # Find price clusters (institutional levels)
        prices = [p.price for p in prints]
        levels = self._find_clusters(prices)

        # Alert if recent burst of large prints (last 60 seconds)
        now = prints[-1].timestamp if prints else 0
        recent = [p for p in prints if (now - p.timestamp) < 60]
        alert = len(recent) >= 3

        self._last = DarkPoolReading(
            large_prints=prints[-10:],  # last 10 for display
            total_large_volume=total_vol,
            large_print_count=len(prints),
            dominant_side=side,
            institutional_levels=levels,
            alert=alert,
        )
        return self._last

    def _find_clusters(self, prices: list) -> list:
        """Find price levels where large prints cluster."""
        if len(prices) < 2:
            return []

        prices = sorted(prices)
        clusters = []
        cluster_start = prices[0]
        cluster_count = 1

        for i in range(1, len(prices)):
            if cluster_start == 0 or abs(prices[i] - cluster_start) / abs(cluster_start) < self.cluster_distance:
                cluster_count += 1
            else:
                if cluster_count >= 3:
                    clusters.append(round(np.mean(prices[i - cluster_count:i]), 2))
                cluster_start = prices[i]
                cluster_count = 1

        if cluster_count >= 3:
            clusters.append(round(np.mean(prices[-cluster_count:]), 2))

        return clusters
