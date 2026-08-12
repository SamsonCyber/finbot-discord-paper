"""
Momentum Score — Rate of Change Over Multiple Windows

Momentum is one of only two proven "risk premia" in academic finance
(the other is value/mean-reversion). Stocks that went up tend to
keep going up over intermediate timeframes.

Computes rate of change over multiple lookback periods:
    ROC_n = (price - price_n_periods_ago) / price_n_periods_ago

Uses 5, 10, 20, 50 period lookbacks, weighted toward shorter windows.

Positive momentum + positive OFI = strong trend continuation signal.
"""

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass
class MomentumReading:
    roc_5: float       # 5-period rate of change (%)
    roc_10: float      # 10-period
    roc_20: float      # 20-period
    roc_50: float      # 50-period
    composite: float   # weighted composite momentum score
    signal: str        # "STRONG_UP" / "UP" / "DOWN" / "STRONG_DOWN" / "FLAT"
    acceleration: float  # is momentum increasing or decreasing?


class MomentumTracker:
    def __init__(self):
        self._prices: deque = deque(maxlen=60)
        self._composites: deque = deque(maxlen=10)  # for acceleration
        self._last = MomentumReading(0, 0, 0, 0, 0, "FLAT", 0)

    def update(self, price: float) -> MomentumReading:
        self._prices.append(price)
        prices = list(self._prices)

        roc5 = self._roc(prices, 5)
        roc10 = self._roc(prices, 10)
        roc20 = self._roc(prices, 20)
        roc50 = self._roc(prices, 50)

        # Weighted composite
        composite = 0.4 * roc5 + 0.3 * roc10 + 0.2 * roc20 + 0.1 * roc50

        self._composites.append(composite)

        # Acceleration: is momentum increasing?
        if len(self._composites) >= 3:
            recent = list(self._composites)
            acceleration = recent[-1] - recent[-3]
        else:
            acceleration = 0

        # Signal classification
        if composite > 1.0:
            signal = "STRONG_UP"
        elif composite > 0.3:
            signal = "UP"
        elif composite < -1.0:
            signal = "STRONG_DOWN"
        elif composite < -0.3:
            signal = "DOWN"
        else:
            signal = "FLAT"

        self._last = MomentumReading(
            roc_5=roc5, roc_10=roc10, roc_20=roc20, roc_50=roc50,
            composite=composite, signal=signal, acceleration=acceleration,
        )
        return self._last

    def _roc(self, prices: list, period: int) -> float:
        if len(prices) < period + 1:
            return 0.0
        old_price = prices[-(period + 1)]
        if old_price == 0:
            return 0.0
        return ((prices[-1] - old_price) / old_price) * 100

    @property
    def current(self) -> MomentumReading:
        return self._last


# ---------------------------------------------------------------------------
# Residual Momentum — strips market beta to isolate stock-specific momentum
# ---------------------------------------------------------------------------

@dataclass
class ResidualMomentumReading:
    residual_roc_5: float    # 5-period ROC on residual returns
    residual_roc_10: float   # 10-period
    residual_roc_20: float   # 20-period
    composite: float         # weighted composite
    signal: str              # "STRONG_UP" / "UP" / "DOWN" / "STRONG_DOWN" / "FLAT"
    beta: float              # estimated market beta


class ResidualMomentumTracker:
    """
    Momentum on market-model residuals.

    Raw momentum mixes stock-specific alpha with market moves. A stock
    that went up 10% while SPY went up 8% only has 2% of its own momentum.
    Residual momentum strips out beta * market_return to isolate the
    stock-specific component.

    Academically superior to raw momentum (Blitz, Huij & Martens 2011).

    Usage:
        tracker = ResidualMomentumTracker()
        reading = tracker.update(stock_price, spy_price)
    """

    def __init__(self, beta_window: int = 60):
        self._stock_prices: deque = deque(maxlen=beta_window + 1)
        self._spy_prices: deque = deque(maxlen=beta_window + 1)
        self._residuals: deque = deque(maxlen=60)
        self._composites: deque = deque(maxlen=10)
        self._beta_window = beta_window
        self._last = ResidualMomentumReading(0, 0, 0, 0, "FLAT", 1.0)

    def update(self, price: float, spy_price: float) -> ResidualMomentumReading:
        self._stock_prices.append(price)
        self._spy_prices.append(spy_price)

        # Need at least 2 prices to compute returns
        if len(self._stock_prices) < 2 or len(self._spy_prices) < 2:
            return self._last

        # Compute latest returns
        stock_ret = (price - self._stock_prices[-2]) / self._stock_prices[-2] if self._stock_prices[-2] != 0 else 0
        spy_ret = (spy_price - self._spy_prices[-2]) / self._spy_prices[-2] if self._spy_prices[-2] != 0 else 0

        # Estimate rolling beta via covariance / variance
        beta = self._estimate_beta()

        # Residual = stock return - beta * market return
        residual = stock_ret - beta * spy_ret
        self._residuals.append(residual)

        residuals = list(self._residuals)

        # ROC on cumulative residuals over windows
        roc5 = self._residual_roc(residuals, 5)
        roc10 = self._residual_roc(residuals, 10)
        roc20 = self._residual_roc(residuals, 20)

        composite = 0.4 * roc5 + 0.35 * roc10 + 0.25 * roc20
        self._composites.append(composite)

        # Signal classification (same thresholds as raw momentum)
        if composite > 1.0:
            signal = "STRONG_UP"
        elif composite > 0.3:
            signal = "UP"
        elif composite < -1.0:
            signal = "STRONG_DOWN"
        elif composite < -0.3:
            signal = "DOWN"
        else:
            signal = "FLAT"

        self._last = ResidualMomentumReading(
            residual_roc_5=roc5,
            residual_roc_10=roc10,
            residual_roc_20=roc20,
            composite=composite,
            signal=signal,
            beta=round(beta, 4),
        )
        return self._last

    def _estimate_beta(self) -> float:
        """Rolling OLS beta: cov(stock, market) / var(market)."""
        if len(self._stock_prices) < 10:
            return 1.0  # default to market beta until we have data

        stock_prices = list(self._stock_prices)
        spy_prices = list(self._spy_prices)

        # Compute return arrays
        stock_rets = []
        spy_rets = []
        for i in range(1, len(stock_prices)):
            if stock_prices[i - 1] != 0 and spy_prices[i - 1] != 0:
                stock_rets.append((stock_prices[i] - stock_prices[i - 1]) / stock_prices[i - 1])
                spy_rets.append((spy_prices[i] - spy_prices[i - 1]) / spy_prices[i - 1])

        if len(spy_rets) < 5:
            return 1.0

        stock_arr = np.array(stock_rets)
        spy_arr = np.array(spy_rets)

        var_spy = np.var(spy_arr)
        if var_spy == 0:
            return 1.0

        cov = np.cov(stock_arr, spy_arr)[0][1]
        return cov / var_spy

    def _residual_roc(self, residuals: list, period: int) -> float:
        """Sum of residuals over the last `period` bars, as percentage."""
        if len(residuals) < period:
            return 0.0
        return sum(residuals[-period:]) * 100

    @property
    def current(self) -> ResidualMomentumReading:
        return self._last


# ---------------------------------------------------------------------------
# MA Crossover — dual moving average crossover signal
# ---------------------------------------------------------------------------

@dataclass
class MACrossoverReading:
    ma_short: float          # short MA value (10-period)
    ma_long: float           # long MA value (50-period)
    crossover_type: str      # "GOLDEN_CROSS" / "DEATH_CROSS" / "NONE"
    bars_since_cross: int    # bars since last crossover
    signal: str              # "BUY" / "SELL" / "HOLD"


class MACrossoverTracker:
    """
    Classic dual moving average crossover.

    Golden cross: short MA crosses above long MA → BUY
    Death cross: short MA crosses below long MA → SELL

    Distinct from ROC momentum — this is a trend-following regime
    detector, not a rate-of-change measure. Works best in trending
    markets; whipsaws in range-bound conditions.

    Usage:
        tracker = MACrossoverTracker()  # default 10/50
        reading = tracker.update(price)
    """

    def __init__(self, short_window: int = 10, long_window: int = 50):
        self._short_window = short_window
        self._long_window = long_window
        self._prices: deque = deque(maxlen=long_window + 1)
        self._prev_short_above: bool | None = None
        self._bars_since_cross: int = 0
        self._last_cross_type: str = "NONE"
        self._last = MACrossoverReading(0, 0, "NONE", 0, "HOLD")

    def update(self, price: float) -> MACrossoverReading:
        self._prices.append(price)
        prices = list(self._prices)

        if len(prices) < self._long_window:
            return self._last

        ma_short = np.mean(prices[-self._short_window:])
        ma_long = np.mean(prices[-self._long_window:])

        short_above = ma_short > ma_long

        # Detect crossover
        crossover_type = "NONE"
        if self._prev_short_above is not None:
            if short_above and not self._prev_short_above:
                crossover_type = "GOLDEN_CROSS"
                self._last_cross_type = "GOLDEN_CROSS"
                self._bars_since_cross = 0
            elif not short_above and self._prev_short_above:
                crossover_type = "DEATH_CROSS"
                self._last_cross_type = "DEATH_CROSS"
                self._bars_since_cross = 0

        self._prev_short_above = short_above
        self._bars_since_cross += 1

        # Signal: based on most recent cross + current position
        if self._last_cross_type == "GOLDEN_CROSS":
            signal = "BUY"
        elif self._last_cross_type == "DEATH_CROSS":
            signal = "SELL"
        else:
            signal = "HOLD"

        self._last = MACrossoverReading(
            ma_short=round(float(ma_short), 4),
            ma_long=round(float(ma_long), 4),
            crossover_type=crossover_type,
            bars_since_cross=self._bars_since_cross,
            signal=signal,
        )
        return self._last

    @property
    def current(self) -> MACrossoverReading:
        return self._last
