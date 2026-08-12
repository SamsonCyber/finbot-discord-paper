"""
Low Volatility Anomaly — Contrarian Volatility Signal (Kakushadze & Serur 2018, Strategy 3.4)

Empirical finding: low-vol stocks outperform high-vol stocks.
This contradicts CAPM (higher risk should = higher return), but it's
one of the most replicated anomalies in finance.

References: Ang et al. (2006, 2009), Baker Bradley & Wurgler (2011),
           Blitz & van Vliet (2007), Clarke de Silva & Thorley (2006)

For a single stock (Raven's use case), we compare the ticker's
trailing vol to its own historical range:
    - Currently in low-vol regime -> BULLISH (anomaly says it outperforms)
    - Currently in high-vol regime -> BEARISH (anomaly says it underperforms)

Lookback: 126-252 trading days (6-12 months).
"""

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass
class LowVolReading:
    trailing_vol: float         # annualized realized vol
    vol_percentile: float       # 0-1, where current vol sits in its history
    signal: str                 # "LOW_VOL_BUY" / "MODERATE" / "HIGH_VOL_SELL"
    score: float                # -1 to +1 directional
    regime: str                 # "LOW" / "NORMAL" / "HIGH" / "EXTREME"


class LowVolTracker:
    def __init__(self, lookback: int = 252):
        self._lookback = lookback
        self._returns: deque = deque(maxlen=lookback)
        self._vol_history: deque = deque(maxlen=lookback)
        self._last_price: float = 0.0
        self._last = LowVolReading(0, 0.5, "MODERATE", 0.0, "NORMAL")

    def update(self, price: float) -> LowVolReading:
        # Track log returns
        if self._last_price > 0 and price > 0:
            ret = np.log(price / self._last_price)
            self._returns.append(ret)
        self._last_price = price

        if len(self._returns) < 20:
            return self._last

        returns = np.array(self._returns)

        # Trailing vol: use 63-day (3-month) window, annualized
        window = min(63, len(returns))
        recent_vol = np.std(returns[-window:]) * np.sqrt(252)

        # Track vol history for percentile
        self._vol_history.append(recent_vol)

        if len(self._vol_history) < 20:
            vol_pctl = 0.5
        else:
            vol_hist = np.array(self._vol_history)
            vol_pctl = float(np.sum(vol_hist <= recent_vol)) / len(vol_hist)

        # Regime classification
        if vol_pctl < 0.20:
            regime = "LOW"
        elif vol_pctl < 0.50:
            regime = "NORMAL"
        elif vol_pctl < 0.80:
            regime = "HIGH"
        else:
            regime = "EXTREME"

        # Signal: low vol anomaly says low-vol outperforms
        if vol_pctl < 0.25:
            signal = "LOW_VOL_BUY"
            score = 0.6
        elif vol_pctl < 0.40:
            signal = "MODERATE"
            score = 0.2
        elif vol_pctl > 0.80:
            signal = "HIGH_VOL_SELL"
            score = -0.6
        elif vol_pctl > 0.60:
            signal = "MODERATE"
            score = -0.2
        else:
            signal = "MODERATE"
            score = 0.0

        self._last = LowVolReading(
            trailing_vol=round(recent_vol, 4),
            vol_percentile=round(vol_pctl, 3),
            signal=signal,
            score=score,
            regime=regime,
        )
        return self._last

    @property
    def current(self) -> LowVolReading:
        return self._last
