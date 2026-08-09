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

# ── Options Data ─────────────────────────────────────────────────────

def get_options_summary(ticker: str) -> dict:
    """
    Fetch options chain summary — put/call ratios, unusual activity, IV.

    This feeds into the flow analyst's interpretation of institutional
    positioning. High put/call ratio + high IV = fear. Low ratio + low IV =
    complacency.
    """
    _require_yfinance()

    stock = yf.Ticker(ticker)

    try:
        expirations = stock.options
    except Exception:
        return {"ticker": ticker, "error": "No options data"}

    if not expirations:
        return {"ticker": ticker, "error": "No options expirations"}

    # Get nearest expiration
    nearest = expirations[0]
    try:
        chain = stock.option_chain(nearest)
    except Exception:
        return {"ticker": ticker, "error": "Failed to fetch chain"}

    calls = chain.calls
    puts = chain.puts

    total_call_vol = int(calls['volume'].sum()) if 'volume' in calls.columns else 0
    total_put_vol = int(puts['volume'].sum()) if 'volume' in puts.columns else 0
    total_call_oi = int(calls['openInterest'].sum()) if 'openInterest' in calls.columns else 0
    total_put_oi = int(puts['openInterest'].sum()) if 'openInterest' in puts.columns else 0

    pc_ratio_vol = round(total_put_vol / max(total_call_vol, 1), 3)
    pc_ratio_oi = round(total_put_oi / max(total_call_oi, 1), 3)

    # Average IV
    avg_call_iv = float(calls['impliedVolatility'].mean()) if 'impliedVolatility' in calls.columns else None
    avg_put_iv = float(puts['impliedVolatility'].mean()) if 'impliedVolatility' in puts.columns else None

    # Highest volume strikes (unusual activity)
    top_calls = calls.nlargest(5, 'volume')[['strike', 'volume', 'openInterest', 'impliedVolatility']].to_dict('records') if 'volume' in calls.columns and not calls.empty else []
    top_puts = puts.nlargest(5, 'volume')[['strike', 'volume', 'openInterest', 'impliedVolatility']].to_dict('records') if 'volume' in puts.columns and not puts.empty else []

    # Clean up NaN values
    for item in top_calls + top_puts:
        for k, v in item.items():
            if isinstance(v, float) and np.isnan(v):
                item[k] = 0

    return {
        "ticker": ticker,
        "nearest_expiration": nearest,
        "expirations_available": len(expirations),
        "put_call_ratio_volume": pc_ratio_vol,
        "put_call_ratio_oi": pc_ratio_oi,
        "total_call_volume": total_call_vol,
        "total_put_volume": total_put_vol,
        "total_call_oi": total_call_oi,
        "total_put_oi": total_put_oi,
        "avg_call_iv": round(avg_call_iv * 100, 1) if avg_call_iv else None,
        "avg_put_iv": round(avg_put_iv * 100, 1) if avg_put_iv else None,
        "iv_skew": round((avg_put_iv - avg_call_iv) * 100, 1) if avg_put_iv and avg_call_iv else None,
        "top_call_strikes": top_calls,
        "top_put_strikes": top_puts,
        "pc_signal": "BEARISH" if pc_ratio_vol > 1.2 else "BULLISH" if pc_ratio_vol < 0.7 else "NEUTRAL",
    }


