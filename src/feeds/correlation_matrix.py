"""
Correlation Matrix — Pairwise Pearson correlation between tickers

Fetches daily close prices from yfinance, computes an NxN correlation matrix
using numpy, and returns structured results including:

- Full correlation matrix
- Strongest / weakest pairs
- Average correlation and diversification score
- Cluster detection (stocks with correlation > 0.8)

Designed for portfolio diversification analysis and pair-trading research.

Data source: yfinance (via asyncio.to_thread).
"""

from __future__ import annotations

import asyncio
import logging
from itertools import combinations
from typing import Any

import numpy as np
import yfinance as yf

log = logging.getLogger("correlation-matrix")


# ── Helpers ──────────────────────────────────────────────────────────

def _fetch_closes_with_dates(symbol: str, period: str) -> tuple[str, list[float], list[str]]:
    """Blocking yfinance call — returns (symbol, daily_closes, dates)."""
    try:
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


def _fetch_closes(symbol: str, period: str) -> tuple[str, list[float]]:
    """Blocking yfinance call — returns (symbol, daily_closes).

    Run via asyncio.to_thread.
    """
    try:
        tk = yf.Ticker(symbol)
        hist = tk.history(period=period)
        if hist.empty:
            return symbol, []
        return symbol, hist["Close"].dropna().tolist()
    except Exception as e:
        log.warning("Failed to fetch %s: %s", symbol, e)
        return symbol, []


def _build_clusters(symbols: list[str], matrix: list[list[float]], threshold: float = 0.8) -> list[list[str]]:
    """Group stocks whose pairwise correlation exceeds *threshold*.

    Uses a simple union-find approach: if A correlates with B above the
    threshold, they join the same cluster. This means clusters are
    transitive — if A~B and B~C, all three end up together even if A~C
    is below threshold. That's intentional: it surfaces indirect exposure.
    """
    n = len(symbols)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for i in range(n):
        for j in range(i + 1, n):
            if matrix[i][j] >= threshold:
                union(i, j)

    groups: dict[int, list[str]] = {}
    for i in range(n):
        root = find(i)
        groups.setdefault(root, []).append(symbols[i])

    return list(groups.values())


# ── Main function ────────────────────────────────────────────────────

async def compute_correlation(
    symbols: list[str],
    period: str = "3mo",
) -> dict[str, Any]:
    """Compute pairwise Pearson correlation for *symbols*.

    Parameters
    ----------
    symbols : list[str]
        Ticker symbols to compare (2+).
    period : str
        yfinance history period (e.g. "1mo", "3mo", "6mo", "1y").

    Returns
    -------
    dict with keys: symbols, matrix, strongest_pair, weakest_pair,
    avg_correlation, diversification_score, clusters, period.
    """
    symbols = [s.upper() for s in symbols]
    if len(symbols) < 2:
        raise ValueError("Need at least 2 symbols for correlation analysis")

    # Fetch all price histories in parallel
    tasks = [asyncio.to_thread(_fetch_closes, sym, period) for sym in symbols]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    # Collect successful fetches, preserving order
    price_data: dict[str, list[float]] = {}
    for res in results:
        if isinstance(res, Exception):
            continue
        sym, closes = res
        if closes:
            price_data[sym] = closes

    # Filter to symbols that returned data
    valid_symbols = [s for s in symbols if s in price_data]
    if len(valid_symbols) < 2:
        raise ValueError(
            f"Only {len(valid_symbols)} symbol(s) returned data — "
            "need at least 2 for correlation"
        )

    # Align series to the same length (trim to shortest)
    min_len = min(len(price_data[s]) for s in valid_symbols)
    if min_len < 5:
        raise ValueError(f"Not enough price data (only {min_len} days)")

    aligned = np.array([price_data[s][-min_len:] for s in valid_symbols])

    # Compute daily returns (pct change), then Pearson correlation
    returns = np.diff(aligned, axis=1) / aligned[:, :-1]
    corr = np.corrcoef(returns)

    # Round to 4 decimal places for readability
    corr = np.round(corr, 4)
    matrix = corr.tolist()

    # Find strongest and weakest off-diagonal pairs
    n = len(valid_symbols)
    strongest_pair: dict[str, Any] = {"pair": [], "correlation": -1.0}
    weakest_pair: dict[str, Any] = {"pair": [], "correlation": 2.0}
    off_diag_sum = 0.0
    off_diag_count = 0

    for i, j in combinations(range(n), 2):
        c = corr[i][j]
        off_diag_sum += abs(c)
        off_diag_count += 1

        if c > strongest_pair["correlation"]:
            strongest_pair = {
                "pair": [valid_symbols[i], valid_symbols[j]],
                "correlation": float(c),
            }
        if c < weakest_pair["correlation"]:
            weakest_pair = {
                "pair": [valid_symbols[i], valid_symbols[j]],
                "correlation": float(c),
            }

    avg_corr = round(off_diag_sum / off_diag_count, 4) if off_diag_count else 0.0
    diversification_score = round(1.0 - avg_corr, 4)

    clusters = _build_clusters(valid_symbols, matrix, threshold=0.8)

    return {
        "symbols":               valid_symbols,
        "matrix":                matrix,
        "strongest_pair":        strongest_pair,
        "weakest_pair":          weakest_pair,
        "avg_correlation":       avg_corr,
        "diversification_score": diversification_score,
        "clusters":              clusters,
        "period":                period,
    }


# ── Rolling correlation (for SectorCompare) ─────────────────────────

async def compute_rolling_correlation(
    sym_a: str,
    sym_b: str,
    period: str = "3mo",
    window: int = 20,
) -> dict[str, Any]:
    """Compute rolling Pearson correlation between two symbols.

    Returns overall correlation, rolling timeseries, normalized returns,
    and a correlation-break flag.
    """
    sym_a, sym_b = sym_a.upper(), sym_b.upper()

    # Fetch both in parallel
    res_a, res_b = await asyncio.gather(
        asyncio.to_thread(_fetch_closes_with_dates, sym_a, period),
        asyncio.to_thread(_fetch_closes_with_dates, sym_b, period),
    )

    _, closes_a, dates_a = res_a
    _, closes_b, dates_b = res_b

    if len(closes_a) < window + 5 or len(closes_b) < window + 5:
        raise ValueError(f"Not enough data for {sym_a}/{sym_b} (need {window + 5}+ days)")

    # Align to same length
    min_len = min(len(closes_a), len(closes_b))
    closes_a = closes_a[-min_len:]
    closes_b = closes_b[-min_len:]
    dates = dates_a[-min_len:] if len(dates_a) >= min_len else dates_b[-min_len:]

    arr_a = np.array(closes_a)
    arr_b = np.array(closes_b)

    # Daily returns
    ret_a = np.diff(arr_a) / arr_a[:-1]
    ret_b = np.diff(arr_b) / arr_b[:-1]
    ret_dates = dates[1:]

    # Overall correlation
    overall = float(np.corrcoef(ret_a, ret_b)[0, 1])
    if np.isnan(overall):
        overall = 0.0

    # Rolling correlation
    rolling: list[dict[str, Any]] = []
    for i in range(window, len(ret_a)):
        w_a = ret_a[i - window:i]
        w_b = ret_b[i - window:i]
        if np.std(w_a) == 0 or np.std(w_b) == 0:
            c = 0.0
        else:
            c = float(np.corrcoef(w_a, w_b)[0, 1])
            if np.isnan(c):
                c = 0.0
        rolling.append({"date": ret_dates[i], "correlation": round(c, 4)})

    # Correlation break detection
    recent_corr = np.mean([r["correlation"] for r in rolling[-20:]]) if len(rolling) >= 20 else overall
    correlation_break = abs(recent_corr - overall) > 0.3

    # Diversification score
    diversification_score = round(1.0 - abs(overall), 4)

    # Normalized return series (base 100)
    norm_a = (arr_a / arr_a[0] * 100).tolist()
    norm_b = (arr_b / arr_b[0] * 100).tolist()

    # Current prices and changes
    price_a = float(arr_a[-1])
    price_b = float(arr_b[-1])
    change_a = round(float(ret_a[-1]) * 100, 2) if len(ret_a) > 0 else 0
    change_b = round(float(ret_b[-1]) * 100, 2) if len(ret_b) > 0 else 0

    return {
        "symbol_a": sym_a,
        "symbol_b": sym_b,
        "overall_correlation": round(overall, 4),
        "rolling_correlation": rolling,
        "returns_a": [{"date": dates[i], "value": round(norm_a[i], 2)} for i in range(len(norm_a))],
        "returns_b": [{"date": dates[i], "value": round(norm_b[i], 2)} for i in range(len(norm_b))],
        "correlation_break": correlation_break,
        "diversification_score": diversification_score,
        "price_a": round(price_a, 2),
        "price_b": round(price_b, 2),
        "change_a": change_a,
        "change_b": change_b,
        "period": period,
    }
