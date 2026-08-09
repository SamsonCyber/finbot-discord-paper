"""
Monte Carlo Price Simulation — Geometric Brownian Motion with GEX/VPIN Adjustments

Standard GBM models stock prices as:
    dS = μ·S·dt + σ·S·dW

In discrete form (log-space to avoid negative prices):
    S(t+dt) = S(t) · exp((μ - 0.5·σ²)·dt + σ·√dt·Z)

where:
    S(t) = price at time t
    μ    = annualized drift (expected return)
    σ    = annualized volatility
    dt   = time step in years (1/252 for daily)
    Z    ~ N(0,1) standard normal random variable

The (μ - 0.5·σ²) term is the "drift correction" — it comes from Ito's lemma.
Without it, the exponential of a normal random variable has an upward bias
because E[exp(X)] > exp(E[X]) (Jensen's inequality). The -0.5·σ² corrects
for this so the expected price equals S(0)·exp(μ·t).

The GEX-adjusted version is our unique edge: we modify the volatility parameter
based on dealer positioning (GEX regime) and informed flow (VPIN). When market
makers are long gamma (positive GEX), they hedge by buying dips and selling
rallies — dampening volatility. When they're short gamma, they amplify moves.
VPIN detects informed trading that tends to cause directional moves.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
from datetime import datetime, timedelta


@dataclass
class SimulationResult:
    """Container for Monte Carlo simulation output."""
    paths: List[List[float]]              # representative price paths for charting
    percentiles: Dict[str, List[float]]   # {percentile_label: [value_at_each_day]}
    probability_above: float              # P(final price > current price)
    probability_below: float              # P(final price < current price)
    expected_range: Dict[str, float]      # {low: 5th pctl, high: 95th pctl} at final day
    expected_return: float                # median return as percentage
    max_drawdown_median: float            # median max drawdown across all paths


# ---------------------------------------------------------------------------
# Core simulation
# ---------------------------------------------------------------------------

def _generate_paths(
    current_price: float,
    annual_vol: float,
    days: int,
    n_paths: int,
    drift: float,
) -> np.ndarray:
    """
    Generate GBM price paths using vectorized numpy operations.

    We work in log-space for numerical stability and speed:
        log S(t+dt) = log S(t) + (μ - 0.5·σ²)·dt + σ·√dt·Z

    This vectorizes across all paths simultaneously — each column is a day,
    each row is a path. cumsum along axis=1 gives us the running sum of
    log-returns, then exp() converts back to prices.

    Returns:
        np.ndarray of shape (n_paths, days+1) — includes day 0 (current price)
    """
    dt = 1.0 / 252  # one trading day in years

    # Pre-compute the deterministic part (same for every path and every step)
    drift_per_step = (drift - 0.5 * annual_vol ** 2) * dt

    # Stochastic part: σ·√dt·Z for all paths and all steps at once
    # Shape: (n_paths, days) — each element is one day's log-return
    random_shocks = annual_vol * np.sqrt(dt) * np.random.standard_normal((n_paths, days))

    # Total log-return per step
    log_returns = drift_per_step + random_shocks

    # Cumulative sum gives log(S(t)/S(0)), prepend zeros for day 0
    cumulative_log_returns = np.cumsum(log_returns, axis=1)
    cumulative_log_returns = np.hstack([
        np.zeros((n_paths, 1)),
        cumulative_log_returns,
    ])

    # Convert back to prices
    paths = current_price * np.exp(cumulative_log_returns)
    return paths


def _compute_max_drawdown(path: np.ndarray) -> float:
    """
    Max drawdown: largest peak-to-trough decline as a fraction.

    For each point, we compare the current price to the running maximum.
    The drawdown at time t is: (running_max - price(t)) / running_max.
    We return the worst (largest) drawdown across the path.
    """
    running_max = np.maximum.accumulate(path)
    drawdowns = (running_max - path) / running_max
    return float(np.max(drawdowns))


def run_simulation(
    current_price: float,
    annual_vol: float,
    days: int = 5,
    n_paths: int = 1000,
    drift: float = 0.0,
) -> Dict[str, Any]:
    """
    Run a standard Monte Carlo simulation using Geometric Brownian Motion.

    Args:
        current_price: Current stock price (e.g. 185.50)
        annual_vol: Annualized volatility as decimal (e.g. 0.25 for 25%)
        days: Number of trading days to simulate (default 5 = 1 week)
        n_paths: Number of simulation paths (default 1000)
        drift: Annualized drift/expected return (default 0.0 = risk-neutral)

    Returns:
        Dict with keys: paths, percentiles, probability_above, probability_below,
        expected_range, expected_return, max_drawdown_median
    """
    paths = _generate_paths(current_price, annual_vol, days, n_paths, drift)

    # --- Percentile bands at each day ---
    # These form the "probability cone" on the chart
    percentile_keys = [5, 25, 50, 75, 95]
    percentiles = {}
    for p in percentile_keys:
        percentiles[f"p{p}"] = np.percentile(paths, p, axis=0).tolist()

    # --- Terminal distribution statistics ---
    final_prices = paths[:, -1]
    prob_above = float(np.mean(final_prices > current_price))
    prob_below = float(np.mean(final_prices < current_price))

    median_return = float((np.median(final_prices) / current_price - 1) * 100)

    expected_range = {
        "low": float(np.percentile(final_prices, 5)),
        "high": float(np.percentile(final_prices, 95)),
    }

    # --- Max drawdown (vectorized for speed) ---
    # Compute running max along each path, then drawdown fraction
    running_maxes = np.maximum.accumulate(paths, axis=1)
    drawdowns = (running_maxes - paths) / running_maxes
    max_drawdowns = np.max(drawdowns, axis=1)
    max_drawdown_median = float(np.median(max_drawdowns))

    # --- Select representative paths for visualization ---
    # Return ~50 evenly-spaced paths so the chart isn't overwhelming
    # but still shows the full distribution shape
    n_display = min(50, n_paths)
    indices = np.linspace(0, n_paths - 1, n_display, dtype=int)
    # Sort paths by final price so the displayed subset spans the range
    sort_order = np.argsort(final_prices)
    display_paths = paths[sort_order[indices]].tolist()

    return {
        "paths": display_paths,
        "percentiles": percentiles,
        "probability_above": round(prob_above, 4),
        "probability_below": round(prob_below, 4),
        "expected_range": {k: round(v, 2) for k, v in expected_range.items()},
        "expected_return": round(median_return, 4),
        "max_drawdown_median": round(max_drawdown_median, 4),
    }


# ---------------------------------------------------------------------------
# GEX/VPIN-adjusted simulation
# ---------------------------------------------------------------------------

def _adjust_volatility(
    base_vol: float,
    gex_regime: float,
    vpin: float,
) -> float:
    """
    Adjust annualized volatility based on dealer positioning and informed flow.

    The logic:
        1. GEX regime (market maker gamma exposure):
           - Positive GEX → MMs are long gamma → they buy dips, sell rallies
             → realized vol is suppressed → reduce our vol estimate by 20%
           - Negative GEX → MMs are short gamma → they chase the move
             → realized vol is amplified → increase vol by 30%
           - The asymmetry (20% vs 30%) reflects that gamma squeezes
             (negative GEX) tend to be more violent than dampening effects.

        2. VPIN (informed trading probability):
           - High VPIN (>0.6) → smart money is active, expect directional
             moves that standard vol doesn't capture → increase by 25%
           - Low VPIN (<0.3) → normal two-sided flow → safe to reduce by 10%

    These adjustments are multiplicative so they compound:
        adjusted_vol = base_vol × gex_factor × vpin_factor

    Args:
        base_vol: Annualized volatility from historical/implied data
        gex_regime: Net GEX value (positive = dampening, negative = amplifying)
        vpin: VPIN reading between 0 and 1

    Returns:
        Adjusted annualized volatility
    """
    # GEX adjustment
    if gex_regime > 0:
        gex_factor = 0.80   # positive GEX dampens vol by 20%
    elif gex_regime < 0:
        gex_factor = 1.30   # negative GEX amplifies vol by 30%
    else:
        gex_factor = 1.00

    # VPIN adjustment
    if vpin > 0.6:
        vpin_factor = 1.25  # high informed flow → more vol
    elif vpin < 0.3:
        vpin_factor = 0.90  # low informed flow → less vol
    else:
        vpin_factor = 1.00

    return base_vol * gex_factor * vpin_factor


def run_simulation_with_gex(
    current_price: float,
    annual_vol: float,
    gex_regime: float,
    vpin: float,
    days: int = 5,
    n_paths: int = 1000,
) -> Dict[str, Any]:
    """
    Enhanced Monte Carlo with GEX and VPIN volatility adjustments.

    This is our unique edge — standard Monte Carlo uses historical or implied
    vol as-is. We adjust it based on the current dealer positioning (GEX) and
    informed flow (VPIN), which gives us a more accurate forward-looking
    volatility estimate.

    Example: If SPY has 20% implied vol but GEX is deeply negative and VPIN
    is spiking, the effective vol might be 20% × 1.30 × 1.25 = 32.5%.
    That dramatically widens the probability cone and better reflects the
    actual risk environment.

    Args:
        current_price: Current stock price
        annual_vol: Base annualized volatility (before adjustments)
        gex_regime: Net GEX value (positive = dampening, negative = amplifying)
        vpin: VPIN reading between 0 and 1
        days: Trading days to simulate (default 5)
        n_paths: Number of paths (default 1000)

    Returns:
        Same dict as run_simulation, plus:
        - adjusted_vol: the volatility actually used after GEX/VPIN adjustments
        - vol_adjustment_factor: multiplier applied to base vol
    """
    adjusted_vol = _adjust_volatility(annual_vol, gex_regime, vpin)

    result = run_simulation(
        current_price=current_price,
        annual_vol=adjusted_vol,
        days=days,
        n_paths=n_paths,
        drift=0.0,  # risk-neutral — drift comes from alpha models, not MC
    )

    # Add metadata about the adjustment so the frontend can display it
    result["adjusted_vol"] = round(adjusted_vol, 6)
    result["vol_adjustment_factor"] = round(adjusted_vol / annual_vol, 4)
    result["base_vol"] = round(annual_vol, 6)
    result["gex_regime"] = gex_regime
    result["vpin"] = vpin

    return result


# ---------------------------------------------------------------------------
# Chart formatting
# ---------------------------------------------------------------------------

def format_for_chart(
    simulation_result: Dict[str, Any],
    base_time: datetime,
) -> Dict[str, Any]:
    """
    Format simulation percentiles for Lightweight Charts area series.

    Lightweight Charts expects data points as {time: unix_timestamp, value: price}.
    We create three layers for the probability cone:
        1. Outer band: 5th-95th percentile (faint fill — 90% confidence)
        2. Inner band: 25th-75th percentile (medium fill — 50% confidence)
        3. Median line: 50th percentile (solid line — expected path)

    Each band is an area series with upper/lower bounds that the frontend
    renders as a filled region.

    Args:
        simulation_result: Output from run_simulation or run_simulation_with_gex
        base_time: Starting datetime (current time) for the time axis

    Returns:
        Dict with keys: outer_band, inner_band, median_line, paths
        Each contains a list of {time, value} or {time, upper, lower} dicts.
    """
    percentiles = simulation_result["percentiles"]
    n_points = len(percentiles["p50"])

    # Generate timestamps for each trading day
    # Skip weekends by iterating and advancing past Sat/Sun
    timestamps = []
    current = base_time
    for i in range(n_points):
        if i == 0:
            timestamps.append(int(current.timestamp()))
        else:
            current += timedelta(days=1)
            # Skip weekends
            while current.weekday() >= 5:  # 5=Saturday, 6=Sunday
                current += timedelta(days=1)
            timestamps.append(int(current.timestamp()))

    # Outer band: 5th to 95th percentile
    outer_band = [
        {
            "time": timestamps[i],
            "upper": round(percentiles["p95"][i], 2),
            "lower": round(percentiles["p5"][i], 2),
        }
        for i in range(n_points)
    ]

    # Inner band: 25th to 75th percentile
    inner_band = [
        {
            "time": timestamps[i],
            "upper": round(percentiles["p75"][i], 2),
            "lower": round(percentiles["p25"][i], 2),
        }
        for i in range(n_points)
    ]

    # Median line
    median_line = [
        {
            "time": timestamps[i],
            "value": round(percentiles["p50"][i], 2),
        }
        for i in range(n_points)
    ]

    # Representative paths for spaghetti plot (optional layer)
    chart_paths = []
    for path in simulation_result["paths"]:
        chart_paths.append([
            {"time": timestamps[i], "value": round(path[i], 2)}
            for i in range(min(len(path), n_points))
        ])

    return {
        "outer_band": outer_band,
        "inner_band": inner_band,
        "median_line": median_line,
        "paths": chart_paths,
    }
