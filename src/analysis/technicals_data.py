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

from src.analysis.ohlcv_data import (
    _find_levels,
    get_ohlcv,
    normalize_sr_levels,
    rank_levels_nearest,
)
from src.models.mean_reversion import MeanReversionTracker
from src.models.momentum import MomentumTracker
from src.models.relative_volume import RelativeVolumeTracker
from src.models.vwap import VWAPTracker

# ── Technical Indicators ─────────────────────────────────────────────

def get_technicals(ticker: str, period: str = "6mo") -> dict:
    """
    Run Raven quant models on historical data.

    This is the bridge between yfinance data and our 17 models.
    We feed price history through the trackers and return their signals.

    Returns: momentum, mean_reversion, vwap, relative_volume readings
    plus moving averages and RSI.
    """
    _require_yfinance()

    hist = _get_history(ticker, period=period, interval="1d")

    if hist is None or hist.empty:
        return {"error": f"No data for {ticker}"}

    closes = hist['Close'].values
    volumes = hist['Volume'].values
    highs = hist['High'].values
    lows = hist['Low'].values

    # Run our quant trackers on the price series
    mom_tracker = MomentumTracker()
    mr_tracker = MeanReversionTracker()
    vwap_tracker = VWAPTracker()
    rvol_tracker = RelativeVolumeTracker()

    for i, (close, vol) in enumerate(zip(closes, volumes)):
        mom_tracker.update(float(close))
        mr_tracker.update(float(close))
        vwap_tracker.add_trade(float(close), float(vol))
        rvol_tracker.add_volume(float(vol))

    # Get final readings
    mom = mom_tracker._last
    mr = mr_tracker._last
    vwap = vwap_tracker._last
    rvol = rvol_tracker._last

    # Moving averages
    sma_20 = float(np.mean(closes[-20:])) if len(closes) >= 20 else None
    sma_50 = float(np.mean(closes[-50:])) if len(closes) >= 50 else None
    sma_200 = float(np.mean(closes[-200:])) if len(closes) >= 200 else None
    ema_12 = _ema(closes, 12)
    ema_26 = _ema(closes, 26)

    # MACD
    macd_line = ema_12 - ema_26 if ema_12 and ema_26 else None
    # RSI (inline — full TA indicators computed below via compute_indicators)
    if len(closes) >= 15:
        deltas = np.diff(closes[-15:])
        gains = np.where(deltas > 0, deltas, 0)
        losses = np.where(deltas < 0, -deltas, 0)
        avg_gain = np.mean(gains) if len(gains) else 0
        avg_loss = np.mean(losses) if len(losses) else 1e-9
        rs = avg_gain / max(avg_loss, 1e-9)
        rsi = round(100 - (100 / (1 + rs)), 2)
    else:
        rsi = None

    # Bollinger Bands
    if len(closes) >= 20:
        bb_mid = sma_20
        bb_std = float(np.std(closes[-20:]))
        bb_upper = round(bb_mid + 2 * bb_std, 2)
        bb_lower = round(bb_mid - 2 * bb_std, 2)
    else:
        bb_upper = bb_lower = bb_mid = None

    current = float(closes[-1])

    # Full TA indicators from our library
    from src.models.technical_indicators import compute_indicators
    ta_data = compute_indicators(
        closes=closes.tolist(),
        highs=highs.tolist(),
        lows=lows.tolist(),
        volumes=volumes.tolist(),
    )

    return {
        "ticker": ticker,
        # Raven quant models
        "momentum": {
            "signal": mom.signal,
            "composite": round(mom.composite, 4),
            "roc_5": round(mom.roc_5, 4),
            "roc_10": round(mom.roc_10, 4),
            "roc_20": round(mom.roc_20, 4),
            "acceleration": round(mom.acceleration, 4),
        },
        "mean_reversion": {
            "signal": mr.signal,
            "z_score": round(mr.z_score, 3) if hasattr(mr, 'z_score') else 0,
        },
        "vwap": {
            "vwap_price": round(vwap.vwap, 2) if hasattr(vwap, 'vwap') else None,
            "price_vs_vwap": vwap.price_vs_vwap if hasattr(vwap, 'price_vs_vwap') else "N/A",
        },
        "relative_volume": {
            "ratio": round(rvol.relative_volume, 2) if hasattr(rvol, 'relative_volume') else 1.0,
        },
        # Standard TA indicators (full library)
        "rsi": ta_data.get("rsi", {}),
        "macd": ta_data.get("macd", {}),
        "bollinger": ta_data.get("bollinger", {}),
        "stochastic": ta_data.get("stochastic", {}),
        "adx": ta_data.get("adx", {}),
        "atr": ta_data.get("atr", {}),
        "obv": ta_data.get("obv", {}),
        "cci": ta_data.get("cci", {}),
        "williams_r": ta_data.get("williams_r", {}),
        "moving_averages": {
            "sma_20": ta_data.get("sma_20", {}).get("value"),
            "sma_50": ta_data.get("sma_50", {}).get("value"),
            "sma_200": ta_data.get("sma_200", {}).get("value"),
            "ema_9": ta_data.get("ema_9", {}).get("value"),
            "ema_20": ta_data.get("ema_20", {}).get("value"),
            "ema_50": ta_data.get("ema_50", {}).get("value"),
            "price_vs_sma20": ta_data.get("price", {}).get("vs_sma20"),
            "price_vs_sma50": ta_data.get("price", {}).get("vs_sma50"),
            "price_vs_sma200": ta_data.get("price", {}).get("vs_sma200"),
        },
        # TA consensus
        "ta_summary": ta_data.get("summary", {}),
    }


