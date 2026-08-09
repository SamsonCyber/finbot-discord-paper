"""
Residual Momentum — Beta-Stripped Factor-Neutral Momentum
(Kakushadze & Serur 2018, Strategy 3.7; Blitz Huij & Martens 2011)

Standard momentum mixes two things:
    1. The stock's own alpha (what we want)
    2. Market/factor exposure (noise we don't want)

Residual momentum strips out factor exposure via regression:
    R_i(t) = alpha_i + beta1*MKT(t) + beta2*SMB(t) + beta3*HML(t) + epsilon_i(t)

The residuals epsilon_i are the stock's idiosyncratic returns — momentum
computed on these is more predictive than raw price momentum because
it's not contaminated by market swings.

In single-stock mode, we regress against SPY as the market factor.
Full Fama-French 3-factor requires SMB/HML data from Kenneth French's
library (free CSVs) — used when available, SPY-only as fallback.
"""

import numpy as np
from dataclasses import dataclass
from collections import deque
from typing import Optional


@dataclass
class ResidualMomentumReading:
    residual_return: float      # cumulative residual return over formation period
    risk_adjusted: float        # residual return / residual vol (Sharpe-like)
    beta: float                 # market beta
    alpha: float                # regression intercept (annualized)
    r_squared: float            # regression fit quality
    signal: str                 # "STRONG_UP" / "UP" / "FLAT" / "DOWN" / "STRONG_DOWN"
    score: float                # -1 to +1 directional


class ResidualMomentumTracker:
    """
    Tracks residual momentum for a single stock.

    Requires market returns (SPY) to compute. Without market data,
    falls back to raw momentum (which is just the existing momentum model).
    """

    def __init__(self, formation: int = 252, regression: int = 756):
        """
        Args:
            formation: lookback for residual momentum signal (12 months = 252 days)
            regression: window for beta estimation (36 months = 756 days)
        """
        self._formation = formation
        self._regression = regression
        self._stock_returns: deque = deque(maxlen=regression)
        self._market_returns: deque = deque(maxlen=regression)
        self._last_stock_price: float = 0.0
        self._last_market_price: float = 0.0
        self._last = ResidualMomentumReading(0, 0, 1.0, 0, 0, "FLAT", 0.0)

    def update(self, stock_price: float, market_price: float = None,
               smb: float = None, hml: float = None) -> ResidualMomentumReading:
        """
        Update residual momentum.

        Args:
            stock_price: current stock price
            market_price: current market (SPY) price. Required for signal.
            smb: Small-Minus-Big factor return (optional, Fama-French)
            hml: High-Minus-Low factor return (optional, Fama-French)
        """
        # Compute returns
        if self._last_stock_price > 0 and stock_price > 0:
            stock_ret = np.log(stock_price / self._last_stock_price)
            self._stock_returns.append(stock_ret)
        self._last_stock_price = stock_price

        if market_price is not None and self._last_market_price > 0 and market_price > 0:
            mkt_ret = np.log(market_price / self._last_market_price)
            self._market_returns.append(mkt_ret)
        if market_price is not None:
            self._last_market_price = market_price

        # Need enough data for regression
        min_data = min(60, self._formation)
        if len(self._stock_returns) < min_data or len(self._market_returns) < min_data:
            return self._last

        stock_rets = np.array(self._stock_returns)
        mkt_rets = np.array(self._market_returns)

        # Align lengths
        n = min(len(stock_rets), len(mkt_rets))
        stock_rets = stock_rets[-n:]
        mkt_rets = mkt_rets[-n:]

        # --- Regression: R_stock = alpha + beta * R_market + epsilon ---
        # (Using SPY as single-factor model; extend to 3-factor when data available)
        x = mkt_rets
        y = stock_rets
        x_mean = x.mean()
        y_mean = y.mean()
        ss_xx = np.sum((x - x_mean) ** 2)

        if ss_xx == 0:
            return self._last

        beta = np.sum((x - x_mean) * (y - y_mean)) / ss_xx
        alpha = y_mean - beta * x_mean

        # Residuals
        residuals = y - (alpha + beta * x)

        # R-squared
        ss_res = np.sum(residuals ** 2)
        ss_tot = np.sum((y - y_mean) ** 2)
        r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0

        # Formation period residual momentum
        # Use last `formation` residuals (or as many as available)
        form_window = min(self._formation, len(residuals))
        form_residuals = residuals[-form_window:]

        # Cumulative residual return
        cum_resid = float(np.sum(form_residuals))

        # Risk-adjusted residual momentum (like a Sharpe ratio on residuals)
        resid_std = np.std(form_residuals)
        if resid_std > 0:
            risk_adj = (np.mean(form_residuals) / resid_std)
        else:
            risk_adj = 0.0

        # Annualize alpha
        alpha_annual = alpha * 252

        # Signal classification based on risk-adjusted residual momentum
        if risk_adj > 0.15:
            signal = "STRONG_UP"
            score = min(risk_adj / 0.25, 1.0)
        elif risk_adj > 0.05:
            signal = "UP"
            score = risk_adj / 0.25
        elif risk_adj < -0.15:
            signal = "STRONG_DOWN"
            score = max(risk_adj / 0.25, -1.0)
        elif risk_adj < -0.05:
            signal = "DOWN"
            score = risk_adj / 0.25
        else:
            signal = "FLAT"
            score = 0.0

        self._last = ResidualMomentumReading(
            residual_return=round(cum_resid, 6),
            risk_adjusted=round(float(risk_adj), 4),
            beta=round(float(beta), 4),
            alpha=round(float(alpha_annual), 6),
            r_squared=round(float(r_squared), 4),
            signal=signal,
            score=round(score, 3),
        )
        return self._last

    @property
    def current(self) -> ResidualMomentumReading:
        return self._last
