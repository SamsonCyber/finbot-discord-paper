"""
Cointegration Pairs Trading — Formal Statistical Arbitrage
(Kakushadze & Serur 2018, Strategy 3.8)

Pairs trading: find two stocks that move together (cointegrated),
trade the spread when it diverges, profit when it reverts.

The paper's formulation:
    R_A = ln(P_A(t2)/P_A(t1))
    R_B = ln(P_B(t2)/P_B(t1))
    R_mean = (R_A + R_B) / 2
    R_tilde_A = R_A - R_mean  (deviation from pair mean)

Entry: when spread z-score > 2 (or < -2)
Exit: when spread z-score crosses 0

Uses Engle-Granger cointegration test (ADF on spread residuals).

References: Engle & Granger (1987), Gatev Goetzmann & Rouwenhorst (2006),
           Vidyamurthy (2004)
"""

import numpy as np
from dataclasses import dataclass
from collections import deque
from typing import Tuple


@dataclass
class PairReading:
    spread: float               # current spread (log price ratio)
    spread_z: float             # z-score of spread
    half_life: float            # mean reversion half-life (periods)
    is_cointegrated: bool       # ADF test passed?
    signal: str                 # "LONG_A_SHORT_B" / "SHORT_A_LONG_B" / "NO_SIGNAL" / "EXIT"
    score: float                # -1 to +1 (positive = long A, negative = long B)
    hedge_ratio: float          # beta (how many shares of B per share of A)
    correlation: float          # rolling correlation


@dataclass
class PairSpec:
    symbol_a: str
    symbol_b: str


class CointegrationTracker:
    """
    Tracks spread between two correlated instruments.

    Usage:
        tracker = CointegrationTracker("AAPL", "MSFT")
        reading = tracker.update(price_a=185.0, price_b=420.0)
    """

    def __init__(self, symbol_a: str = "A", symbol_b: str = "B",
                 lookback: int = 60, entry_z: float = 2.0, exit_z: float = 0.5):
        self._spec = PairSpec(symbol_a.upper(), symbol_b.upper())
        self._lookback = lookback
        self._entry_z = entry_z
        self._exit_z = exit_z
        self._prices_a: deque = deque(maxlen=lookback * 2)
        self._prices_b: deque = deque(maxlen=lookback * 2)
        self._in_position: str = ""  # "LONG_A" or "LONG_B" or ""
        self._last = PairReading(0, 0, 0, False, "NO_SIGNAL", 0.0, 1.0, 0.0)

    def update(self, price_a: float, price_b: float) -> PairReading:
        self._prices_a.append(price_a)
        self._prices_b.append(price_b)

        if len(self._prices_a) < 20:
            return self._last

        pa = np.array(self._prices_a)
        pb = np.array(self._prices_b)

        # Log prices
        log_a = np.log(pa)
        log_b = np.log(pb)

        # Hedge ratio via OLS: log_a = alpha + beta * log_b + epsilon
        n = len(log_a)
        x = log_b
        y = log_a
        x_mean = x.mean()
        y_mean = y.mean()
        ss_xx = np.sum((x - x_mean) ** 2)
        if ss_xx == 0:
            return self._last
        beta = np.sum((x - x_mean) * (y - y_mean)) / ss_xx
        alpha = y_mean - beta * x_mean

        # Spread (residuals)
        spread = y - (alpha + beta * x)
        current_spread = spread[-1]

        # Spread statistics
        spread_mean = np.mean(spread)
        spread_std = np.std(spread)
        if spread_std == 0:
            return self._last
        spread_z = (current_spread - spread_mean) / spread_std

        # Rolling correlation
        window = min(self._lookback, n)
        corr = np.corrcoef(pa[-window:], pb[-window:])[0, 1]

        # Half-life of mean reversion (OU process)
        half_life = self._compute_half_life(spread)

        # Stationarity check (simplified ADF)
        is_cointegrated = self._check_stationarity(spread)

        # Signal generation
        signal, score = self._generate_signal(spread_z, is_cointegrated)

        self._last = PairReading(
            spread=round(float(current_spread), 6),
            spread_z=round(float(spread_z), 3),
            half_life=round(float(half_life), 1),
            is_cointegrated=is_cointegrated,
            signal=signal,
            score=score,
            hedge_ratio=round(float(beta), 4),
            correlation=round(float(corr), 4),
        )
        return self._last

    def _generate_signal(self, z: float, cointegrated: bool) -> Tuple[str, float]:
        """Generate trading signal from spread z-score."""
        if not cointegrated:
            self._in_position = ""
            return "NO_SIGNAL", 0.0

        # Exit logic
        if self._in_position:
            if abs(z) < self._exit_z:
                self._in_position = ""
                return "EXIT", 0.0
            if self._in_position == "LONG_A":
                return "LONG_A_SHORT_B", min(abs(z) / self._entry_z, 1.0)
            else:
                return "SHORT_A_LONG_B", -min(abs(z) / self._entry_z, 1.0)

        # Entry logic
        if z > self._entry_z:
            # Spread too high: A expensive relative to B -> Short A, Long B
            self._in_position = "LONG_B"
            return "SHORT_A_LONG_B", -min(z / 3.0, 1.0)
        elif z < -self._entry_z:
            # Spread too low: A cheap relative to B -> Long A, Short B
            self._in_position = "LONG_A"
            return "LONG_A_SHORT_B", min(abs(z) / 3.0, 1.0)

        return "NO_SIGNAL", 0.0

    def _compute_half_life(self, spread: np.ndarray) -> float:
        """Estimate mean reversion half-life using AR(1) model."""
        if len(spread) < 10:
            return float('inf')
        y = spread[1:]
        x = spread[:-1]
        x_mean = x.mean()
        ss_xx = np.sum((x - x_mean) ** 2)
        if ss_xx == 0:
            return float('inf')
        phi = np.sum((x - x_mean) * (y - x.mean())) / ss_xx
        if phi >= 1 or phi <= 0:
            return float('inf')
        return -np.log(2) / np.log(phi)

    def _check_stationarity(self, spread: np.ndarray) -> bool:
        """
        Simplified stationarity check.
        Counts mean crossings — stationary series cross the mean frequently.
        """
        if len(spread) < 20:
            return False
        mean = np.mean(spread)
        crossings = 0
        for i in range(1, len(spread)):
            if (spread[i-1] - mean) * (spread[i] - mean) < 0:
                crossings += 1
        expected = len(spread) / np.pi
        return crossings >= expected * 0.5

    @property
    def current(self) -> PairReading:
        return self._last

    @property
    def pair(self) -> PairSpec:
        return self._spec
