"""Split from toolkit for maintainability. Prefer importing via toolkit facade."""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import numpy as np

from src.analysis.yf_common import (  # noqa: F401
    _dossier_parallel_enabled,
    _ema,
    _env_flag,
    _fast_info_52w_enabled,
    _fnum,
    _get_history,
    _get_ticker_info,
    _hist_cache_enabled,
    _info_cache_enabled,
    _macro_batch_enabled,
    _require_yfinance,
    _us_equity_session,
    _year_high_low,
    clear_history_cache,
    clear_info_cache,
    get_session_aware_quote,
    history_cache_stats,
    yf,
)

# ── Macro Context ────────────────────────────────────────────────────

def get_macro_context() -> dict:
    """
    Fetch broad market context — SPY, VIX, sector ETFs, treasuries.

    The macro analyst uses this to understand the environment the ticker
    is trading in. A stock can have great technicals but still get crushed
    if the macro backdrop is risk-off.

    Uses one batched yf.download (threaded) instead of 12 serial history calls.
    """
    _require_yfinance()

    tickers = {
        "SPY": "S&P 500",
        "QQQ": "Nasdaq 100",
        "IWM": "Russell 2000",
        "DIA": "Dow Jones",
        "^VIX": "VIX (Fear Index)",
        "TLT": "20+ Year Treasury",
        "GLD": "Gold",
        "UUP": "US Dollar",
        "XLE": "Energy Sector",
        "XLF": "Financial Sector",
        "XLK": "Tech Sector",
        "XLV": "Healthcare Sector",
    }

    results: dict[str, Any] = {}
    symbols = list(tickers.keys())
    df = None
    if _macro_batch_enabled():
        try:
            df = yf.download(
                symbols,
                period="5d",
                interval="1d",
                group_by="ticker",
                threads=True,
                progress=False,
                auto_adjust=True,
            )
        except Exception:
            df = None

    def _row_from_close(closes) -> dict[str, float] | None:
        try:
            if closes is None:
                return None
            series = closes.dropna()
            if series.empty:
                return None
            current = float(series.iloc[-1])
            prev = float(series.iloc[-2]) if len(series) > 1 else current
            change = ((current - prev) / prev) * 100 if prev else 0.0
            five_day_start = float(series.iloc[0])
            five_day_change = (
                ((current - five_day_start) / five_day_start) * 100
                if five_day_start
                else change
            )
            return {
                "price": round(current, 2),
                "change_1d": round(change, 2),
                "change_5d": round(five_day_change, 2),
            }
        except Exception:
            return None

    if df is not None and not getattr(df, "empty", True):
        # Multi-ticker: columns are MultiIndex (ticker, field)
        # Single-ticker edge case unlikely with our list, but guard.
        multi = hasattr(df.columns, "nlevels") and df.columns.nlevels > 1
        for symbol, name in tickers.items():
            try:
                if multi:
                    if symbol not in df.columns.get_level_values(0):
                        continue
                    closes = df[symbol]["Close"] if "Close" in df[symbol].columns else None
                else:
                    closes = df["Close"] if "Close" in df.columns else None
                row = _row_from_close(closes)
                if row:
                    results[symbol] = {"name": name, **row}
            except Exception:
                continue

    # Per-symbol path: used when batch disabled (ablation) or batch incomplete
    need_serial = (not _macro_batch_enabled()) or (len(results) < max(4, len(symbols) // 2))
    if need_serial:
        for symbol, name in tickers.items():
            if symbol in results:
                continue
            try:
                hist = _get_history(symbol, period="5d", interval="1d")
                if hist is None or hist.empty:
                    continue
                current = float(hist["Close"].iloc[-1])
                prev = float(hist["Close"].iloc[-2]) if len(hist) > 1 else current
                change = ((current - prev) / prev) * 100
                if len(hist) >= 5:
                    five_day_start = float(hist["Close"].iloc[0])
                    five_day_change = ((current - five_day_start) / five_day_start) * 100
                else:
                    five_day_change = change
                results[symbol] = {
                    "name": name,
                    "price": round(current, 2),
                    "change_1d": round(change, 2),
                    "change_5d": round(five_day_change, 2),
                }
            except Exception:
                continue

    # Determine market regime
    spy = results.get("SPY", {})
    vix = results.get("^VIX", {})

    spy_change = spy.get("change_5d", 0)
    vix_price = vix.get("price", 15)

    if vix_price > 30:
        regime = "FEAR"
    elif vix_price > 20:
        regime = "CAUTIOUS"
    elif spy_change > 2:
        regime = "RISK_ON"
    elif spy_change < -2:
        regime = "RISK_OFF"
    else:
        regime = "NEUTRAL"

    return {
        "market_regime": regime,
        "vix_level": vix_price,
        "indices": results,
        "sector_rotation": _detect_rotation(results),
    }


def _detect_rotation(data: dict) -> str:
    """Simple sector rotation signal."""
    xlk = data.get("XLK", {}).get("change_5d", 0)
    xlf = data.get("XLF", {}).get("change_5d", 0)
    xle = data.get("XLE", {}).get("change_5d", 0)
    xlv = data.get("XLV", {}).get("change_5d", 0)

    sectors = {"Tech": xlk, "Financial": xlf, "Energy": xle, "Healthcare": xlv}
    if not any(sectors.values()):
        return "UNKNOWN"

    leader = max(sectors, key=sectors.get)
    laggard = min(sectors, key=sectors.get)

    return f"{leader} leading ({sectors[leader]:+.1f}%), {laggard} lagging ({sectors[laggard]:+.1f}%)"


