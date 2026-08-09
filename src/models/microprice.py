"""
Microprice — Volume-Weighted Fair Value

Better than simple mid-price. Weights by the opposing side's volume:
    microprice = (ask × bid_vol + bid × ask_vol) / (bid_vol + ask_vol)

If there's huge volume on the bid and little on the ask, the microprice
shifts toward the ask (price is likely to go up because there's more
buying pressure than selling pressure).

This is one of the strongest short-term fair value estimators in
microstructure research. Used by every HFT firm.
"""

from dataclasses import dataclass


@dataclass
class MicropriceEstimate:
    microprice: float
    mid_price: float
    premium: float       # microprice - mid (positive = bullish)
    bid_pressure: float  # 0-1, how much pressure is on bid side

    @property
    def signal(self) -> str:
        # Use bid_pressure directly instead of price-based threshold.
        # Bid pressure > 0.6 means 60%+ of resting volume is on bid side
        # = buyers outweigh sellers = bullish microprice shift.
        # This is scale-independent (works for $5 stocks and $500 stocks).
        if self.bid_pressure > 0.6:
            return "BULLISH"
        elif self.bid_pressure < 0.4:
            return "BEARISH"
        return "NEUTRAL"


class MicropriceTracker:
    def __init__(self):
        self._last = MicropriceEstimate(0, 0, 0, 0.5)

    def update(
        self,
        bid: float,
        ask: float,
        bid_volume: float,
        ask_volume: float,
    ) -> MicropriceEstimate:
        total_vol = bid_volume + ask_volume
        if total_vol == 0:
            mid = (bid + ask) / 2
            self._last = MicropriceEstimate(mid, mid, 0, 0.5)
            return self._last

        microprice = (ask * bid_volume + bid * ask_volume) / total_vol
        mid = (bid + ask) / 2
        premium = microprice - mid
        bid_pressure = bid_volume / total_vol

        self._last = MicropriceEstimate(microprice, mid, premium, bid_pressure)
        return self._last

    @property
    def current(self) -> MicropriceEstimate:
        return self._last
