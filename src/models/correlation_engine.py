"""
Correlation Engine — Regime-aware correlation matrix with hierarchical clustering.

Goes beyond raw Pearson: uses exponentially-weighted covariance so recent
correlations matter more, detects correlation regimes (stable vs breakdown),
builds a hierarchical cluster tree for dendrogram visualization, and picks
the maximally uncorrelated subset from a universe.

Based on Dalio's All Weather principle: diversification comes from
uncorrelated risk exposures, not from holding more tickers in the same
cluster.
"""

from __future__ import annotations

import asyncio
import logging
from itertools import combinations
from typing import Any

import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster, leaves_list
from scipy.spatial.distance import squareform

log = logging.getLogger("raven.correlation-engine")


# ── Data fetching ───────────────────────────────────────────────────────

def _fetch_closes_with_dates(symbol: str, period: str) -> tuple[str, list[float], list[str]]:
    """Blocking yfinance call."""
    try:
        import yfinance as yf
        tk = yf.Ticker(symbol)
        hist = tk.history(period=period)
        if hist.empty:
            return symbol, [], []
        close = hist["Close"].dropna()
        dates = [d.strftime("%Y-%m-%d") for d in close.index]
        return symbol, close.tolist(), dates
    except Exception as e:
        log.warning("Failed to fetch %s: %s", symbol, e)
        return symbol, [], []


# ── Core computation ────────────────────────────────────────────────────

def _compute_ewm_correlation(
    returns: np.ndarray,
    span: int = 60,
) -> np.ndarray:
    """Exponentially-weighted correlation matrix.

    Recent returns get exponentially more weight. This captures
    regime shifts: if two assets just started moving together in
    the last 2 weeks, the EWM matrix reflects that immediately
    while a flat window still averages in the prior decorrelated period.

    Parameters
    ----------
    returns : (n_assets, n_days) array of daily returns
    span : EWM half-life in days (60 ~= 3 months of recency bias)
    """
    n_assets, n_days = returns.shape
    alpha = 2.0 / (span + 1)

    # EWM weights: most recent day gets highest weight
    weights = np.array([(1 - alpha) ** i for i in range(n_days - 1, -1, -1)])
    weights /= weights.sum()

    # Weighted means
    means = (returns * weights).sum(axis=1, keepdims=True)
    centered = returns - means

    # Weighted covariance
    cov = (centered * weights) @ centered.T

    # Convert to correlation
    std = np.sqrt(np.diag(cov))
    std[std == 0] = 1e-10
    corr = cov / np.outer(std, std)

    # Clamp to [-1, 1] (numerical safety)
    np.clip(corr, -1, 1, out=corr)
    np.fill_diagonal(corr, 1.0)

    return corr


def _compute_rolling_correlation_matrix(
    returns: np.ndarray,
    dates: list[str],
    window: int = 20,
) -> list[dict]:
    """Rolling average pairwise correlation over time.

    Returns a timeseries of {date, avg_correlation, min_correlation,
    max_correlation} for plotting correlation regime changes.
    """
    n_assets, n_days = returns.shape
    if n_days < window + 5 or n_assets < 2:
        return []

    series = []
    for t in range(window, n_days):
        w = returns[:, t - window:t]
        c = np.corrcoef(w)
        # Extract upper triangle (off-diagonal)
        mask = np.triu(np.ones_like(c, dtype=bool), k=1)
        vals = c[mask]
        valid = vals[~np.isnan(vals)]
        if len(valid) == 0:
            continue
        series.append({
            "date": dates[t] if t < len(dates) else "",
            "avg": round(float(np.mean(valid)), 4),
            "min": round(float(np.min(valid)), 4),
            "max": round(float(np.max(valid)), 4),
        })

    return series


def _build_dendrogram(
    symbols: list[str],
    corr: np.ndarray,
    method: str = "ward",
) -> dict[str, Any]:
    """Hierarchical clustering for dendrogram visualization.

    Returns the linkage tree in a format the frontend can render:
    each merge step has (left_idx, right_idx, distance, count).
    Leaf order is optimized for visual clarity.
    """
    n = len(symbols)
    if n < 2:
        return {"leaves": symbols, "merges": [], "order": list(range(n))}

    # Distance = 1 - |correlation| (anticorrelated assets are also "different")
    dist = 1 - np.abs(corr)
    np.fill_diagonal(dist, 0)

    # Ensure symmetry and non-negative
    dist = (dist + dist.T) / 2
    dist = np.maximum(dist, 0)

    condensed = squareform(dist, checks=False)
    Z = linkage(condensed, method=method)

    # Optimal leaf ordering
    order = leaves_list(Z).tolist()

    # Convert linkage to JSON-friendly format
    merges = []
    for row in Z:
        merges.append({
            "left": int(row[0]),
            "right": int(row[1]),
            "distance": round(float(row[2]), 4),
            "count": int(row[3]),
        })

    return {
        "leaves": [symbols[i] for i in order],
        "leaf_order": order,
        "merges": merges,
        "n_original": n,
    }


def _detect_regime(
    rolling: list[dict],
    lookback: int = 20,
) -> dict[str, Any]:
    """Detect correlation regime from rolling series.

    Regimes:
    - "convergent": avg correlation rising (assets moving together, risk-off)
    - "divergent": avg correlation falling (healthy diversification)
    - "stable": no significant trend
    - "crisis": avg correlation > 0.7 (everything correlated, danger)
    """
    if len(rolling) < lookback:
        return {"regime": "unknown", "trend": 0, "current_avg": 0}

    recent = [r["avg"] for r in rolling[-lookback:]]
    older = [r["avg"] for r in rolling[-lookback * 2:-lookback]] if len(rolling) >= lookback * 2 else recent

    current_avg = recent[-1]
    trend = np.mean(recent) - np.mean(older)

    if current_avg > 0.7:
        regime = "crisis"
    elif trend > 0.05:
        regime = "convergent"
    elif trend < -0.05:
        regime = "divergent"
    else:
        regime = "stable"

    return {
        "regime": regime,
        "trend": round(float(trend), 4),
        "current_avg": round(float(current_avg), 4),
        "recent_min": round(float(min(recent)), 4),
        "recent_max": round(float(max(recent)), 4),
    }


def _select_uncorrelated(
    symbols: list[str],
    corr: np.ndarray,
    returns: np.ndarray,
    max_assets: int = 6,
) -> list[dict[str, Any]]:
    """Pick maximally uncorrelated subset, preferring higher Sharpe.

    Uses hierarchical clustering to group correlated assets, then
    picks the best asset from each cluster (highest Sharpe ratio).
    """
    n = len(symbols)
    if n <= max_assets:
        return [{"symbol": s, "cluster": i, "reason": "universe <= max_assets"}
                for i, s in enumerate(symbols)]

    dist = 1 - np.abs(corr)
    np.fill_diagonal(dist, 0)
    dist = np.maximum((dist + dist.T) / 2, 0)
    condensed = squareform(dist, checks=False)
    Z = linkage(condensed, method="ward")
    clusters = fcluster(Z, t=max_assets, criterion="maxclust")

    # Sharpe ratio per asset
    mean_ret = np.mean(returns, axis=1)
    std_ret = np.std(returns, axis=1)
    std_ret[std_ret == 0] = 1e-10
    sharpes = mean_ret / std_ret

    picks = []
    for c in range(1, max_assets + 1):
        members = np.where(clusters == c)[0]
        if len(members) == 0:
            continue
        best_idx = members[np.argmax(sharpes[members])]
        picks.append({
            "symbol": symbols[best_idx],
            "cluster": int(c),
            "sharpe": round(float(sharpes[best_idx]) * np.sqrt(252), 3),
            "cluster_members": [symbols[i] for i in members],
        })

    return picks


# ── Pairwise detail ─────────────────────────────────────────────────────

def _compute_pairwise_rolling(
    returns: np.ndarray,
    dates: list[str],
    idx_a: int,
    idx_b: int,
    window: int = 20,
) -> list[dict]:
    """Rolling correlation between two specific assets."""
    n_days = returns.shape[1]
    series = []
    for t in range(window, n_days):
        ra = returns[idx_a, t - window:t]
        rb = returns[idx_b, t - window:t]
        if np.std(ra) == 0 or np.std(rb) == 0:
            c = 0.0
        else:
            c = float(np.corrcoef(ra, rb)[0, 1])
            if np.isnan(c):
                c = 0.0
        series.append({
            "date": dates[t] if t < len(dates) else "",
            "correlation": round(c, 4),
        })
    return series


# ── Main entry point ────────────────────────────────────────────────────

async def compute_correlation_matrix(
    symbols: list[str],
    period: str = "6mo",
    ewm_span: int = 60,
    rolling_window: int = 20,
    max_uncorrelated: int = 6,
) -> dict[str, Any]:
    """Full correlation analysis: EWM matrix, dendrogram, regime, picks.

    Parameters
    ----------
    symbols : list of tickers (2-20)
    period : yfinance period ("3mo", "6mo", "1y", "2y")
    ewm_span : half-life for exponential weighting (days)
    rolling_window : window for rolling correlation series
    max_uncorrelated : max assets to pick for uncorrelated subset
    """
    symbols = [s.upper() for s in symbols]
    if len(symbols) < 2:
        raise ValueError("Need at least 2 symbols")
    if len(symbols) > 20:
        raise ValueError("Max 20 symbols")

    # Fetch all in parallel
    tasks = [asyncio.to_thread(_fetch_closes_with_dates, sym, period)
             for sym in symbols]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    price_data: dict[str, tuple[list[float], list[str]]] = {}
    for res in results:
        if isinstance(res, Exception):
            continue
        sym, closes, dates = res
        if closes and len(closes) >= 20:
            price_data[sym] = (closes, dates)

    valid_symbols = [s for s in symbols if s in price_data]
    if len(valid_symbols) < 2:
        raise ValueError(f"Only {len(valid_symbols)} symbol(s) returned data")

    # Align to same length
    min_len = min(len(price_data[s][0]) for s in valid_symbols)
    if min_len < 10:
        raise ValueError(f"Not enough data ({min_len} days)")

    aligned_prices = np.array([price_data[s][0][-min_len:] for s in valid_symbols])
    dates = price_data[valid_symbols[0]][1][-min_len:]

    # Daily returns
    returns = np.diff(aligned_prices, axis=1) / aligned_prices[:, :-1]
    ret_dates = dates[1:]

    # 1. EWM correlation matrix
    ewm_corr = _compute_ewm_correlation(returns, span=ewm_span)

    # 2. Plain Pearson for comparison
    pearson_corr = np.corrcoef(returns)
    np.clip(pearson_corr, -1, 1, out=pearson_corr)

    # 3. Rolling average correlation
    rolling = _compute_rolling_correlation_matrix(returns, ret_dates, rolling_window)

    # 4. Regime detection
    regime = _detect_regime(rolling)

    # 5. Hierarchical clustering + dendrogram
    dendrogram = _build_dendrogram(valid_symbols, ewm_corr)

    # 6. Optimal uncorrelated picks
    picks = _select_uncorrelated(valid_symbols, ewm_corr, returns, max_uncorrelated)

    # 7. Strongest / weakest pairs
    n = len(valid_symbols)
    pairs = []
    for i, j in combinations(range(n), 2):
        pairs.append({
            "a": valid_symbols[i],
            "b": valid_symbols[j],
            "ewm": round(float(ewm_corr[i][j]), 4),
            "pearson": round(float(pearson_corr[i][j]), 4),
            "drift": round(float(ewm_corr[i][j] - pearson_corr[i][j]), 4),
        })

    pairs.sort(key=lambda p: p["ewm"], reverse=True)

    # 8. Matrix in both dict and list format
    matrix_dict = {}
    matrix_list = []
    for i, s1 in enumerate(valid_symbols):
        row = {}
        for j, s2 in enumerate(valid_symbols):
            row[s2] = round(float(ewm_corr[i][j]), 4)
        matrix_dict[s1] = row
        matrix_list.append([round(float(ewm_corr[i][j]), 4) for j in range(n)])

    # 9. Per-asset stats
    asset_stats = []
    for i, sym in enumerate(valid_symbols):
        r = returns[i]
        asset_stats.append({
            "symbol": sym,
            "annualized_return": round(float(np.mean(r) * 252 * 100), 2),
            "annualized_vol": round(float(np.std(r) * np.sqrt(252) * 100), 2),
            "sharpe": round(float(np.mean(r) / max(np.std(r), 1e-10) * np.sqrt(252)), 3),
            "avg_correlation": round(float((np.sum(np.abs(ewm_corr[i])) - 1) / max(n - 1, 1)), 4),
        })

    # Diversification score: 1 - avg|correlation|
    all_off_diag = []
    for i, j in combinations(range(n), 2):
        all_off_diag.append(abs(ewm_corr[i][j]))
    avg_abs_corr = np.mean(all_off_diag) if all_off_diag else 0
    div_score = round(1.0 - avg_abs_corr, 4)

    return {
        "symbols": valid_symbols,
        "matrix": matrix_dict,
        "matrix_ordered": [matrix_list[dendrogram["leaf_order"][i]]
                           for i in range(n)] if len(dendrogram.get("leaf_order", [])) == n else matrix_list,
        "symbols_ordered": dendrogram.get("leaves", valid_symbols),
        "dendrogram": dendrogram,
        "rolling": rolling,
        "regime": regime,
        "picks": picks,
        "pairs": pairs,
        "asset_stats": asset_stats,
        "diversification_score": div_score,
        "period": period,
        "days": min_len,
        "ewm_span": ewm_span,
        "method": "ewm",
    }
