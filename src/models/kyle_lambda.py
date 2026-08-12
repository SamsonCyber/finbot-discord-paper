"""
Kyle's Lambda — Price Impact Estimation

From Kyle (1985): price impact is linear in signed order flow.
    Δp = λ·Q + ε

where λ = σ_v / (2·σ_u)
  σ_v = uncertainty about true value
  σ_u = noise trader volume std dev

High λ = market believes large orders carry information.
Low λ  = liquid market where big orders are just noise.

For equities: we classify trades as buys/sells using the Lee-Ready
algorithm (compare trade price to midpoint of prevailing quotes).
"""

from dataclasses import dataclass

import numpy as np

# Lazy scipy import — scipy.stats can hang on some Windows systems
_linregress = None
def _get_linregress():
    global _linregress
    if _linregress is None:
        from scipy.stats import linregress
        _linregress = linregress
    return _linregress


@dataclass
class LambdaEstimate:
    lam: float          # Kyle's lambda (price impact per unit flow)
    r_squared: float    # Regression fit quality
    std_error: float
    p_value: float
    n_observations: int
    informed_pct: float  # Estimated % of informed trading

    @property
    def interpretation(self) -> str:
        if self.lam > 0.005:
            return "HIGH informed trading — widen spread"
        elif self.lam > 0.002:
            return "ELEVATED information asymmetry"
        elif self.lam > 0.0005:
            return "Normal liquidity"
        else:
            return "Very liquid — tight spreads safe"


def classify_trades_lee_ready(
    trade_prices: np.ndarray,
    bid_prices: np.ndarray,
    ask_prices: np.ndarray,
) -> np.ndarray:
    """
    Lee-Ready algorithm: classify trades as buys (+1) or sells (-1).

    Rule: if trade price > midpoint → buy, < midpoint → sell.
    If at midpoint, use tick test (compare to previous trade).
    """
    midpoints = (bid_prices + ask_prices) / 2
    signs = np.zeros(len(trade_prices))

    for i in range(len(trade_prices)):
        if trade_prices[i] > midpoints[i]:
            signs[i] = 1  # buy
        elif trade_prices[i] < midpoints[i]:
            signs[i] = -1  # sell
        else:
            # Tick test: compare to previous trade
            if i > 0:
                if trade_prices[i] > trade_prices[i - 1]:
                    signs[i] = 1
                elif trade_prices[i] < trade_prices[i - 1]:
                    signs[i] = -1
                else:
                    signs[i] = signs[i - 1] if i > 0 else 1
            else:
                signs[i] = 1  # default first trade to buy

    return signs


def estimate_kyle_lambda(
    prices: np.ndarray,
    volumes: np.ndarray,
    signs: np.ndarray,
    min_observations: int = 100,
) -> LambdaEstimate:
    """
    Estimate Kyle's lambda via OLS regression: Δp_t = λ·Q_t + ε_t

    Args:
        prices: array of mid-prices [p_0, p_1, ..., p_T]
        volumes: trade sizes (absolute)
        signs: +1 (buy) / -1 (sell) for each trade
        min_observations: minimum trades needed for valid estimate

    Returns:
        LambdaEstimate with lambda, fit quality, and interpretation
    """
    # Align arrays: prices has N+1 elements, volumes/signs have N
    n = min(len(volumes), len(signs), len(prices) - 1)
    signed_volume = volumes[:n] * signs[:n]
    price_changes = np.diff(prices[:n + 1])

    # Keep ALL trades including zero-change ticks.
    # Dropping zeros biases lambda upward (survivorship bias).
    x = signed_volume
    y = price_changes

    if len(x) < min_observations:
        return LambdaEstimate(
            lam=0.0, r_squared=0.0, std_error=0.0,
            p_value=1.0, n_observations=len(x), informed_pct=0.0,
        )

    slope, intercept, r_value, p_value, std_err = _get_linregress()(x, y)

    # Estimate informed trading %: trades where price moved in trade direction
    # Only count non-zero price changes to avoid inflating the denominator
    nonzero_mask = y != 0
    if np.any(nonzero_mask):
        correct_direction = np.sum((y[nonzero_mask] * signs[:n][nonzero_mask]) > 0)
        informed_pct = correct_direction / np.sum(nonzero_mask)
    else:
        informed_pct = 0.0

    return LambdaEstimate(
        lam=max(slope, 0.0),  # lambda should be non-negative
        r_squared=r_value ** 2,
        std_error=std_err,
        p_value=p_value,
        n_observations=len(x),
        informed_pct=informed_pct,
    )
