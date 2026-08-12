"""
Put/Call Ratio — Options Sentiment

    P/C Ratio = put_volume / call_volume

Contrarian indicator:
    > 1.2 = extreme bearish sentiment → contrarian BULLISH
    < 0.6 = extreme bullish sentiment → contrarian BEARISH
    0.7 - 1.0 = normal range

Also tracks equity P/C vs index P/C for divergence signals.
"""

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass
class PutCallReading:
    ratio: float
    put_volume: float
    call_volume: float
    signal: str          # "CONTRARIAN_BULL" / "CONTRARIAN_BEAR" / "NEUTRAL"
    percentile: float    # where ratio sits in its history (0-1)


class PutCallTracker:
    def __init__(self, history_size: int = 100):
        self._history: deque = deque(maxlen=history_size)
        self._put_vol = 0.0
        self._call_vol = 0.0
        self._last = PutCallReading(0.8, 0, 0, "NEUTRAL", 0.5)

    def update(self, put_volume: float, call_volume: float) -> PutCallReading:
        self._put_vol = put_volume
        self._call_vol = call_volume

        ratio = put_volume / call_volume if call_volume > 0 else 1.0
        self._history.append(ratio)

        # Historical percentile
        if len(self._history) > 10:
            arr = np.array(self._history)
            percentile = np.sum(arr <= ratio) / len(arr)
        else:
            percentile = 0.5

        # Contrarian signals
        if ratio > 1.2:
            signal = "CONTRARIAN_BULL"
        elif ratio < 0.6:
            signal = "CONTRARIAN_BEAR"
        else:
            signal = "NEUTRAL"

        self._last = PutCallReading(
            ratio=ratio,
            put_volume=put_volume,
            call_volume=call_volume,
            signal=signal,
            percentile=percentile,
        )
        return self._last

    def update_from_trades(self, is_put: bool, volume: float):
        """Accumulate from individual option trades."""
        if is_put:
            self._put_vol += volume
        else:
            self._call_vol += volume

    def compute(self) -> PutCallReading:
        return self.update(self._put_vol, self._call_vol)

    @property
    def current(self) -> PutCallReading:
        return self._last
