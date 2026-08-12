"""
IV Analysis — Implied Volatility Percentile + RV/IV Spread

IV Percentile: Where is current IV relative to its 252-day range?
    IV% = (current_IV - min_IV) / (max_IV - min_IV)

    < 20th percentile → options are CHEAP (buy premium)
    > 80th percentile → options are EXPENSIVE (sell premium)

RV/IV Spread: Realized volatility vs implied volatility
    If RV < IV → options are overpriced (sell premium)
    If RV > IV → options are underpriced (buy premium)

In simulation mode, we estimate from price volatility.
In live mode, we use actual IV from options chain.
"""

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass
class IVAnalysis:
    current_iv: float          # current implied vol (annualized)
    iv_percentile: float       # 0-1, where IV sits in its range
    realized_vol: float        # realized vol (annualized)
    rv_iv_spread: float        # RV - IV (negative = options overpriced)
    iv_regime: str             # "CHEAP" / "NORMAL" / "EXPENSIVE"
    premium_signal: str        # "BUY_PREMIUM" / "SELL_PREMIUM" / "NEUTRAL"
    # IV Change Signal (Kakushadze & Serur 2018, Strategy 3.5)
    # Stocks with rising call IV outperform; rising put IV underperform
    call_iv_change: float = 0.0      # month-over-month change in call IV
    put_iv_change: float = 0.0       # month-over-month change in put IV
    iv_change_spread: float = 0.0    # call_iv_change - put_iv_change
    iv_change_signal: str = "NEUTRAL"  # "IV_BULLISH" / "IV_BEARISH" / "NEUTRAL"
    iv_change_score: float = 0.0     # -1 to +1 directional


class IVTracker:
    def __init__(self, lookback: int = 252):
        self.lookback = lookback
        self._iv_history: deque = deque(maxlen=lookback)
        self._returns: deque = deque(maxlen=lookback)
        self._last_price: float = 0.0
        self._last = IVAnalysis(0, 0.5, 0, 0, "NORMAL", "NEUTRAL")
        # IV Change tracking (Strategy 3.5)
        self._call_iv_history: deque = deque(maxlen=30)  # ~1 month of daily
        self._put_iv_history: deque = deque(maxlen=30)

    def update(self, price: float, implied_vol: float = None,
               call_iv: float = None, put_iv: float = None) -> IVAnalysis:
        """
        Update IV analysis.

        Args:
            price: current price (used for RV computation)
            implied_vol: current IV from options chain.
                         If None, estimate from realized vol.
        """
        # Track returns for realized vol
        if self._last_price > 0:
            ret = np.log(price / self._last_price)
            self._returns.append(ret)
        self._last_price = price

        # Realized vol (annualized)
        if len(self._returns) > 10:
            rv = np.std(list(self._returns)) * np.sqrt(252)
        else:
            rv = 0.0

        # If no IV provided, mark as unavailable instead of guessing.
        # A fixed multiplier (IV = RV * 1.1) is empirically wrong:
        # calm markets: IV trades 20-30% above RV; panic: IV can be below RV.
        if implied_vol is None:
            if rv > 0:
                # Use RV as a proxy but clearly mark regime as UNKNOWN
                implied_vol = rv  # no multiplier — honest about uncertainty
                iv_is_estimated = True
            else:
                # Not enough data for any estimate
                self._last = IVAnalysis(0, 0.5, 0, 0, "UNKNOWN", "NEUTRAL")
                return self._last
        else:
            iv_is_estimated = False

        self._iv_history.append(implied_vol)

        # IV percentile (use scipy-style rank for correctness)
        if len(self._iv_history) > 20:
            iv_arr = np.array(self._iv_history)
            # Percentile rank: fraction of historical values <= current
            iv_pct = float(np.sum(iv_arr <= implied_vol)) / len(iv_arr)
        else:
            iv_pct = 0.5

        # RV/IV spread — use relative difference, not absolute
        # An absolute 5% threshold doesn't scale across vol regimes
        rv_iv = rv - implied_vol
        rv_iv_relative = rv_iv / max(implied_vol, 0.01)

        # Regime classification
        if iv_is_estimated:
            regime = "ESTIMATED"  # signal to downstream: don't trust this
        elif iv_pct < 0.20:
            regime = "CHEAP"
        elif iv_pct > 0.80:
            regime = "EXPENSIVE"
        else:
            regime = "NORMAL"

        # Premium signal — use 20% relative spread instead of 5% absolute
        if rv_iv_relative < -0.20:
            premium = "SELL_PREMIUM"  # IV >> RV, options overpriced
        elif rv_iv_relative > 0.20:
            premium = "BUY_PREMIUM"   # RV >> IV, options underpriced
        else:
            premium = "NEUTRAL"

        # --- IV Change Signal (Strategy 3.5) ---
        # Track call/put IV separately for directional signal
        call_iv_chg = 0.0
        put_iv_chg = 0.0
        iv_chg_spread = 0.0
        iv_chg_signal = "NEUTRAL"
        iv_chg_score = 0.0

        if call_iv is not None:
            self._call_iv_history.append(call_iv)
        if put_iv is not None:
            self._put_iv_history.append(put_iv)

        if len(self._call_iv_history) >= 5 and len(self._put_iv_history) >= 5:
            # Month-over-month change (or as much history as we have)
            call_ivs = list(self._call_iv_history)
            put_ivs = list(self._put_iv_history)
            call_iv_chg = call_ivs[-1] - call_ivs[0]
            put_iv_chg = put_ivs[-1] - put_ivs[0]
            iv_chg_spread = call_iv_chg - put_iv_chg

            # Normalize by average IV level to get relative change
            avg_iv = max(implied_vol, 0.01)
            relative_spread = iv_chg_spread / avg_iv

            if relative_spread > 0.10:
                iv_chg_signal = "IV_BULLISH"
                iv_chg_score = min(relative_spread / 0.30, 1.0)
            elif relative_spread < -0.10:
                iv_chg_signal = "IV_BEARISH"
                iv_chg_score = max(relative_spread / 0.30, -1.0)
            else:
                iv_chg_signal = "NEUTRAL"
                iv_chg_score = 0.0

        self._last = IVAnalysis(
            current_iv=implied_vol,
            iv_percentile=iv_pct,
            realized_vol=rv,
            rv_iv_spread=rv_iv,
            iv_regime=regime,
            premium_signal=premium,
            call_iv_change=call_iv_chg,
            put_iv_change=put_iv_chg,
            iv_change_spread=iv_chg_spread,
            iv_change_signal=iv_chg_signal,
            iv_change_score=iv_chg_score,
        )
        return self._last

    @property
    def current(self) -> IVAnalysis:
        return self._last
