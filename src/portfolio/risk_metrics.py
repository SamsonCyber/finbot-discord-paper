"""
Portfolio Risk Analytics

Computes Sharpe, Sortino, max drawdown, VaR, beta, alpha, and per-ticker
breakdowns for a set of positions. All math uses numpy; prices come from
yfinance historical data.

Annualization assumes 252 trading days. Risk-free rate defaults to 5%.
SPY is the benchmark for beta/alpha/correlation.

Usage:
    positions = [
        {"symbol": "NVDA", "shares": 50, "avg_price": 120.0},
        {"symbol": "AAPL", "shares": 100, "avg_price": 170.0},
    ]
    metrics = compute_portfolio_risk(positions, period="1y")
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

log = logging.getLogger("risk-metrics")

TRADING_DAYS = 252
RISK_FREE_RATE = 0.05
BENCHMARK = "SPY"


def _fetch_history(symbols: list[str], period: str) -> dict[str, Optional[np.ndarray]]:
    """Fetch adjusted close prices for symbols. Returns {symbol: array_of_closes}.

    Runs synchronously (caller should wrap in asyncio.to_thread if needed).
    """
    import yfinance as yf

    results: dict[str, Optional[np.ndarray]] = {}
    for sym in symbols:
        try:
            ticker = yf.Ticker(sym)
            hist = ticker.history(period=period)
            if hist.empty:
                log.warning("No history for %s", sym)
                results[sym] = None
            else:
                results[sym] = hist["Close"].values.astype(float)
        except Exception as e:
            log.warning("Failed to fetch %s: %s", sym, e)
            results[sym] = None

    return results


def _daily_returns(prices: np.ndarray) -> np.ndarray:
    """Compute simple daily returns from a price series."""
    return np.diff(prices) / prices[:-1]


def _sharpe(returns: np.ndarray, rf_daily: float) -> float:
    """Annualized Sharpe ratio."""
    excess = returns - rf_daily
    std = np.std(excess, ddof=1)
    if std == 0:
        return 0.0
    return float(np.mean(excess) / std * np.sqrt(TRADING_DAYS))


def _sortino(returns: np.ndarray, rf_daily: float) -> float:
    """Annualized Sortino ratio (downside deviation only)."""
    excess = returns - rf_daily
    downside = excess[excess < 0]
    if len(downside) == 0:
        return 0.0
    down_std = np.sqrt(np.mean(downside ** 2))
    if down_std == 0:
        return 0.0
    return float(np.mean(excess) / down_std * np.sqrt(TRADING_DAYS))


def _max_drawdown(prices: np.ndarray) -> tuple[float, int]:
    """Return (max drawdown fraction, index of trough)."""
    peak = np.maximum.accumulate(prices)
    drawdown = (prices - peak) / peak
    trough_idx = int(np.argmin(drawdown))
    return float(drawdown[trough_idx]), trough_idx


def _var(returns: np.ndarray, confidence: float) -> float:
    """Historical Value at Risk at given confidence level."""
    return float(np.percentile(returns, (1 - confidence) * 100))


def _cvar(returns: np.ndarray, confidence: float) -> float:
    """Conditional VaR (Expected Shortfall) at given confidence level."""
    var = _var(returns, confidence)
    tail = returns[returns <= var]
    return float(np.mean(tail)) if len(tail) > 0 else var


def compute_portfolio_risk(
    positions: list[dict],
    period: str = "1y",
) -> dict:
    """Compute full risk analytics for a portfolio.

    Parameters
    ----------
    positions : list of dict
        Each dict has keys: symbol (str), shares (float), avg_price (float).
    period : str
        yfinance period string (e.g. "1y", "6mo", "2y").

    Returns
    -------
    dict with sharpe_ratio, sortino_ratio, max_drawdown, VaR, beta, alpha,
    per-ticker breakdown, and more. See module docstring for full schema.
    """
    if not positions:
        return {"error": "No positions provided"}

    symbols = [p["symbol"].upper() for p in positions]

    # Always fetch SPY alongside portfolio tickers
    all_symbols = list(set(symbols + [BENCHMARK]))
    history = _fetch_history(all_symbols, period)

    # Determine the shortest common length across all valid tickers + benchmark
    benchmark_prices = history.get(BENCHMARK)
    if benchmark_prices is None:
        log.error("Could not fetch benchmark (%s) — aborting", BENCHMARK)
        return {"error": f"Failed to fetch {BENCHMARK} data"}

    # Filter to positions with valid history, trim to common length
    valid_positions = []
    min_len = len(benchmark_prices)
    for pos in positions:
        sym = pos["symbol"].upper()
        prices = history.get(sym)
        if prices is not None and len(prices) >= 20:
            valid_positions.append(pos)
            min_len = min(min_len, len(prices))
        else:
            log.warning("Skipping %s — insufficient history", sym)

    if not valid_positions:
        return {"error": "No valid position data"}

    # Trim everything to common length
    benchmark_prices = benchmark_prices[-min_len:]
    benchmark_returns = _daily_returns(benchmark_prices)

    # Build portfolio weights and per-ticker return arrays
    # Weight = current position value (shares * latest price from history)
    ticker_prices: dict[str, np.ndarray] = {}
    ticker_returns: dict[str, np.ndarray] = {}
    weights: dict[str, float] = {}

    total_value = 0.0
    for pos in valid_positions:
        sym = pos["symbol"].upper()
        prices = history[sym][-min_len:]
        ticker_prices[sym] = prices
        ticker_returns[sym] = _daily_returns(prices)
        value = pos["shares"] * prices[-1]
        weights[sym] = value
        total_value += value

    # Normalize weights
    if total_value > 0:
        for sym in weights:
            weights[sym] /= total_value

    # Compute portfolio daily returns (weighted sum)
    n_days = len(benchmark_returns)
    portfolio_returns = np.zeros(n_days)
    for sym, w in weights.items():
        rets = ticker_returns[sym]
        # Ensure same length (trim to n_days)
        portfolio_returns += w * rets[:n_days]

    # ── Portfolio-level metrics ──────────────────────────────────────

    rf_daily = RISK_FREE_RATE / TRADING_DAYS

    sharpe = _sharpe(portfolio_returns, rf_daily)
    sortino = _sortino(portfolio_returns, rf_daily)

    # Reconstruct portfolio value series for drawdown
    portfolio_values = np.cumprod(1 + portfolio_returns)
    dd, dd_idx = _max_drawdown(portfolio_values)

    # Current drawdown (distance from peak)
    peak = np.max(portfolio_values)
    current_dd = float((portfolio_values[-1] - peak) / peak) if peak > 0 else 0.0

    # Volatility (annualized)
    volatility = float(np.std(portfolio_returns, ddof=1) * np.sqrt(TRADING_DAYS))

    # VaR and CVaR
    var_95 = _var(portfolio_returns, 0.95)
    var_99 = _var(portfolio_returns, 0.99)
    cvar_95 = _cvar(portfolio_returns, 0.95)

    # Beta and alpha vs SPY
    bench_rets = benchmark_returns[:n_days]
    cov_matrix = np.cov(portfolio_returns, bench_rets)
    bench_var = cov_matrix[1, 1]
    beta = float(cov_matrix[0, 1] / bench_var) if bench_var > 0 else 0.0

    # Jensen's alpha (annualized)
    portfolio_annual = float(np.mean(portfolio_returns) * TRADING_DAYS)
    bench_annual = float(np.mean(bench_rets) * TRADING_DAYS)
    alpha = portfolio_annual - (RISK_FREE_RATE + beta * (bench_annual - RISK_FREE_RATE))

    # Correlation to SPY
    corr = float(np.corrcoef(portfolio_returns, bench_rets)[0, 1])

    # Best / worst days
    best_idx = int(np.argmax(portfolio_returns))
    worst_idx = int(np.argmin(portfolio_returns))

    # Win rate
    win_rate = float(np.sum(portfolio_returns > 0) / len(portfolio_returns))

    # Total return
    total_return = float(portfolio_values[-1] / portfolio_values[0] - 1) if portfolio_values[0] > 0 else 0.0

    # Max drawdown date — map index back to trading-day offset label
    # We don't have actual dates from numpy, so use the benchmark ticker's index
    import yfinance as yf
    try:
        spy_hist = yf.Ticker(BENCHMARK).history(period=period)
        dates = spy_hist.index[-min_len:]
        dd_date = str(dates[dd_idx].date()) if dd_idx < len(dates) else "unknown"
        best_date = str(dates[best_idx + 1].date()) if best_idx + 1 < len(dates) else "unknown"
        worst_date = str(dates[worst_idx + 1].date()) if worst_idx + 1 < len(dates) else "unknown"
    except Exception:
        dd_date = "unknown"
        best_date = "unknown"
        worst_date = "unknown"

    # ── Per-ticker breakdown ─────────────────────────────────────────

    per_ticker: dict[str, dict] = {}
    for pos in valid_positions:
        sym = pos["symbol"].upper()
        rets = ticker_returns[sym][:n_days]
        prices = ticker_prices[sym]
        t_return = float(prices[-1] / prices[0] - 1) if prices[0] > 0 else 0.0

        # Per-ticker beta
        t_cov = np.cov(rets, bench_rets)
        t_beta = float(t_cov[0, 1] / bench_var) if bench_var > 0 else 0.0

        per_ticker[sym] = {
            "weight": round(weights[sym], 4),
            "return": round(t_return, 4),
            "sharpe": round(_sharpe(rets, rf_daily), 2),
            "beta": round(t_beta, 2),
        }

    return {
        "sharpe_ratio": round(sharpe, 2),
        "sortino_ratio": round(sortino, 2),
        "max_drawdown": round(dd, 4),
        "max_drawdown_date": dd_date,
        "current_drawdown": round(current_dd, 4),
        "volatility": round(volatility, 4),
        "var_95": round(var_95, 4),
        "var_99": round(var_99, 4),
        "cvar_95": round(cvar_95, 4),
        "beta": round(beta, 2),
        "alpha": round(alpha, 4),
        "correlation_to_spy": round(corr, 2),
        "best_day": {"date": best_date, "return": round(float(portfolio_returns[best_idx]), 4)},
        "worst_day": {"date": worst_date, "return": round(float(portfolio_returns[worst_idx]), 4)},
        "win_rate": round(win_rate, 2),
        "avg_daily_return": round(float(np.mean(portfolio_returns)), 6),
        "total_return": round(total_return, 4),
        "per_ticker": per_ticker,
    }
