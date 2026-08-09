"""
Technical Indicators Library — Computed from OHLCV data.

Wraps pandas-ta (when available) with pure-numpy fallbacks for the
core indicators. This module is used by:
  1. The analysis toolkit (enriches LLM prompts with TA data)
  2. The live dashboard (computes indicators from streaming price history)
  3. The chart analysis agent (feeds indicators for pattern recognition)

All functions accept lists/arrays and return dicts — no pandas required
for the consumer. We use pandas internally only for pandas-ta compatibility.

Indicators included:
  Trend:     SMA, EMA, ADX
  Momentum:  RSI, MACD, Stochastic, CCI, Williams %R
  Volatility: Bollinger Bands, ATR, Keltner Channels
  Volume:    OBV, VWAP (already in separate module)
  Overlay:   Ichimoku Cloud
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

log = logging.getLogger("technical-indicators")

# Try pandas-ta for full indicator suite, fall back to numpy implementations
try:
    import pandas as pd
    import pandas_ta as ta
    HAS_PANDAS_TA = True
except ImportError:
    HAS_PANDAS_TA = False
    log.info("pandas-ta not installed — using numpy fallbacks (pip install pandas-ta)")


# ── Pure numpy helpers ────────────────────────────────────────────────

def _ema(data: np.ndarray, period: int) -> np.ndarray:
    """Exponential moving average — numpy implementation."""
    alpha = 2.0 / (period + 1)
    result = np.empty_like(data)
    result[0] = data[0]
    for i in range(1, len(data)):
        result[i] = alpha * data[i] + (1 - alpha) * result[i - 1]
    return result


def _sma(data: np.ndarray, period: int) -> np.ndarray:
    """Simple moving average — numpy implementation."""
    result = np.full_like(data, np.nan)
    if len(data) < period:
        return result
    cumsum = np.cumsum(data)
    result[period - 1:] = (cumsum[period - 1:] - np.concatenate([[0], cumsum[:-period]])) / period
    return result


def _rs_ratio(avg_gain: np.ndarray, avg_loss: np.ndarray) -> np.ndarray:
    """avg_gain / avg_loss without evaluating division when avg_loss is 0.

    Shared with chart image via src.models.series_math.rs_ratio.
    """
    from src.models.series_math import rs_ratio

    return rs_ratio(avg_gain, avg_loss)


def _true_range(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> np.ndarray:
    """True Range for ATR calculation."""
    prev_close = np.concatenate([[close[0]], close[:-1]])
    tr = np.maximum(high - low, np.maximum(np.abs(high - prev_close), np.abs(low - prev_close)))
    return tr


# ── Main computation function ─────────────────────────────────────────

def compute_indicators(
    closes: list[float],
    highs: list[float] | None = None,
    lows: list[float] | None = None,
    opens: list[float] | None = None,
    volumes: list[float] | None = None,
) -> dict:
    """Compute all technical indicators from OHLCV data.

    Args:
        closes: Close prices (required, minimum ~30 for meaningful results)
        highs: High prices (optional, improves some indicators)
        lows: Low prices (optional)
        opens: Open prices (optional)
        volumes: Volume data (optional, needed for OBV)

    Returns dict with all indicators. Missing data → None values.
    Each indicator has a 'value' (latest reading) and 'series' (full history).
    """
    c = np.array(closes, dtype=float)
    n = len(c)

    if n < 5:
        return {"error": "Need at least 5 data points"}

    h = np.array(highs, dtype=float) if highs else c * 1.005  # synthetic
    l = np.array(lows, dtype=float) if lows else c * 0.995
    o = np.array(opens, dtype=float) if opens else np.concatenate([[c[0]], c[:-1]])
    v = np.array(volumes, dtype=float) if volumes else np.ones(n)

    result = {}

    # ── Moving Averages ───────────────────────────────────────────
    for period in [9, 20, 50, 200]:
        if n >= period:
            sma = _sma(c, period)
            ema = _ema(c, period)
            result[f"sma_{period}"] = {"value": float(sma[-1]) if not np.isnan(sma[-1]) else None, "series": sma.tolist()}
            result[f"ema_{period}"] = {"value": float(ema[-1]), "series": ema.tolist()}
        else:
            result[f"sma_{period}"] = {"value": None, "series": []}
            result[f"ema_{period}"] = {"value": None, "series": []}

    # ── RSI (14-period) ───────────────────────────────────────────
    if n >= 15:
        delta = np.diff(c)
        gains = np.where(delta > 0, delta, 0)
        losses = np.where(delta < 0, -delta, 0)
        avg_gain = _ema(gains, 14)
        avg_loss = _ema(losses, 14)
        rs = _rs_ratio(avg_gain, avg_loss)
        rsi = 100 - (100 / (1 + rs))
        result["rsi"] = {
            "value": float(rsi[-1]),
            "series": [None] + rsi.tolist(),  # pad for alignment
            "signal": "OVERBOUGHT" if rsi[-1] > 70 else "OVERSOLD" if rsi[-1] < 30 else "NEUTRAL",
        }
    else:
        result["rsi"] = {"value": None, "series": [], "signal": "NO_DATA"}

    # ── MACD (12, 26, 9) ─────────────────────────────────────────
    if n >= 27:
        ema12 = _ema(c, 12)
        ema26 = _ema(c, 26)
        macd_line = ema12 - ema26
        signal_line = _ema(macd_line, 9)
        histogram = macd_line - signal_line
        result["macd"] = {
            "macd": float(macd_line[-1]),
            "signal": float(signal_line[-1]),
            "histogram": float(histogram[-1]),
            "macd_series": macd_line.tolist(),
            "signal_series": signal_line.tolist(),
            "histogram_series": histogram.tolist(),
            # "crossover" = just-happened signal (this bar flipped)
            "crossover": "BULLISH_CROSS" if histogram[-1] > 0 and histogram[-2] <= 0
                         else "BEARISH_CROSS" if histogram[-1] < 0 and histogram[-2] >= 0
                         else "NONE",
            # "state" = current position (what matters for the chart read)
            "state": "BULLISH" if histogram[-1] > 0 else "BEARISH",
        }
    else:
        result["macd"] = {"macd": None, "signal": None, "histogram": None,
                          "macd_series": [], "signal_series": [], "histogram_series": [],
                          "crossover": "NO_DATA"}

    # ── Bollinger Bands (20, 2) ───────────────────────────────────
    if n >= 20:
        sma20 = _sma(c, 20)
        # Rolling std
        std20 = np.full(n, np.nan)
        for i in range(19, n):
            std20[i] = np.std(c[i - 19:i + 1])
        upper = sma20 + 2 * std20
        lower = sma20 - 2 * std20
        # %B: where is price relative to bands (0 = lower, 1 = upper)
        # np.divide avoids dual-eval 0/0 on flat series (std→0 → band width 0)
        band_span = upper - lower
        bandwidth = np.full(n, 0.5, dtype=float)
        np.divide(c - lower, band_span, out=bandwidth, where=band_span > 0)
        result["bollinger"] = {
            "upper": float(upper[-1]) if not np.isnan(upper[-1]) else None,
            "middle": float(sma20[-1]) if not np.isnan(sma20[-1]) else None,
            "lower": float(lower[-1]) if not np.isnan(lower[-1]) else None,
            "pct_b": float(bandwidth[-1]) if not np.isnan(bandwidth[-1]) else None,
            "upper_series": upper.tolist(),
            "middle_series": sma20.tolist(),
            "lower_series": lower.tolist(),
            "signal": "OVERBOUGHT" if bandwidth[-1] > 1.0 else "OVERSOLD" if bandwidth[-1] < 0.0 else "NEUTRAL",
        }
    else:
        result["bollinger"] = {"upper": None, "middle": None, "lower": None, "pct_b": None,
                               "upper_series": [], "middle_series": [], "lower_series": [],
                               "signal": "NO_DATA"}

    # ── ATR (14-period) ───────────────────────────────────────────
    if n >= 15:
        tr = _true_range(h, l, c)
        atr = _ema(tr, 14)
        atr_pct = (atr[-1] / c[-1]) * 100 if c[-1] > 0 else 0
        result["atr"] = {
            "value": float(atr[-1]),
            "pct": float(atr_pct),
            "series": atr.tolist(),
            "volatility": "HIGH" if atr_pct > 3 else "LOW" if atr_pct < 1 else "NORMAL",
        }
    else:
        result["atr"] = {"value": None, "pct": None, "series": [], "volatility": "NO_DATA"}

    # ── Stochastic (14, 3) ────────────────────────────────────────
    if n >= 17:
        stoch_k = np.full(n, np.nan)
        for i in range(13, n):
            window_h = h[i - 13:i + 1]
            window_l = l[i - 13:i + 1]
            hh = np.max(window_h)
            ll = np.min(window_l)
            if hh - ll > 0:
                stoch_k[i] = ((c[i] - ll) / (hh - ll)) * 100
            else:
                stoch_k[i] = 50
        # %D = 3-period SMA of %K
        valid_k = stoch_k[~np.isnan(stoch_k)]
        stoch_d = _sma(valid_k, 3) if len(valid_k) >= 3 else valid_k
        result["stochastic"] = {
            "k": float(stoch_k[-1]) if not np.isnan(stoch_k[-1]) else None,
            "d": float(stoch_d[-1]) if len(stoch_d) > 0 and not np.isnan(stoch_d[-1]) else None,
            "signal": "OVERBOUGHT" if stoch_k[-1] > 80 else "OVERSOLD" if stoch_k[-1] < 20 else "NEUTRAL",
        }
    else:
        result["stochastic"] = {"k": None, "d": None, "signal": "NO_DATA"}

    # ── ADX (14-period) ───────────────────────────────────────────
    if n >= 28:
        tr = _true_range(h, l, c)
        plus_dm = np.maximum(h[1:] - h[:-1], 0)
        minus_dm = np.maximum(l[:-1] - l[1:], 0)
        # Zero out when other is larger
        plus_dm = np.where(plus_dm > minus_dm, plus_dm, 0)
        minus_dm = np.where(minus_dm > plus_dm[: len(minus_dm)], minus_dm, 0)

        atr14 = _ema(tr[1:], 14)
        plus_di = 100 * _ema(plus_dm, 14) / np.maximum(atr14, 1e-10)
        minus_di = 100 * _ema(minus_dm, 14) / np.maximum(atr14, 1e-10)
        dx = 100 * np.abs(plus_di - minus_di) / np.maximum(plus_di + minus_di, 1e-10)
        adx = _ema(dx, 14)

        result["adx"] = {
            "value": float(adx[-1]),
            "plus_di": float(plus_di[-1]),
            "minus_di": float(minus_di[-1]),
            "trend": "STRONG" if adx[-1] > 25 else "WEAK" if adx[-1] < 15 else "MODERATE",
            "direction": "BULLISH" if plus_di[-1] > minus_di[-1] else "BEARISH",
        }
    else:
        result["adx"] = {"value": None, "plus_di": None, "minus_di": None, "trend": "NO_DATA", "direction": "NO_DATA"}

    # ── OBV (On Balance Volume) ───────────────────────────────────
    if volumes and n >= 2:
        obv = np.zeros(n)
        obv[0] = v[0]
        for i in range(1, n):
            if c[i] > c[i - 1]:
                obv[i] = obv[i - 1] + v[i]
            elif c[i] < c[i - 1]:
                obv[i] = obv[i - 1] - v[i]
            else:
                obv[i] = obv[i - 1]
        obv_sma = _sma(obv, 20)
        result["obv"] = {
            "value": float(obv[-1]),
            "series": obv.tolist(),
            "signal": "BULLISH" if obv[-1] > obv_sma[-1] and not np.isnan(obv_sma[-1]) else "BEARISH",
        }
    else:
        result["obv"] = {"value": None, "series": [], "signal": "NO_DATA"}

    # ── CCI (Commodity Channel Index, 20-period) ──────────────────
    if n >= 20:
        tp = (h + l + c) / 3  # typical price
        tp_sma = _sma(tp, 20)
        # Mean deviation
        md = np.full(n, np.nan)
        for i in range(19, n):
            md[i] = np.mean(np.abs(tp[i - 19:i + 1] - tp_sma[i]))
        # Safe divide: flat series has md==0 (same dual-eval trap as RSI)
        cci = np.zeros(n, dtype=float)
        denom = 0.015 * md
        np.divide(tp - tp_sma, denom, out=cci, where=md > 0)
        result["cci"] = {
            "value": float(cci[-1]) if not np.isnan(cci[-1]) else None,
            "signal": "OVERBOUGHT" if cci[-1] > 100 else "OVERSOLD" if cci[-1] < -100 else "NEUTRAL",
        }
    else:
        result["cci"] = {"value": None, "signal": "NO_DATA"}

    # ── Williams %R (14-period) ───────────────────────────────────
    if n >= 14:
        willr = np.full(n, np.nan)
        for i in range(13, n):
            hh = np.max(h[i - 13:i + 1])
            ll = np.min(l[i - 13:i + 1])
            if hh - ll > 0:
                willr[i] = ((hh - c[i]) / (hh - ll)) * -100
            else:
                willr[i] = -50
        result["williams_r"] = {
            "value": float(willr[-1]) if not np.isnan(willr[-1]) else None,
            "signal": "OVERSOLD" if willr[-1] < -80 else "OVERBOUGHT" if willr[-1] > -20 else "NEUTRAL",
        }
    else:
        result["williams_r"] = {"value": None, "signal": "NO_DATA"}

    # ── Summary ───────────────────────────────────────────────────
    # Aggregate signals for a quick read
    signals = {
        "rsi": result["rsi"]["signal"],
        "macd": result["macd"].get("state", result["macd"]["crossover"]),
        "bollinger": result["bollinger"]["signal"],
        "stochastic": result["stochastic"]["signal"],
        "adx_trend": result["adx"]["trend"],
        "adx_direction": result["adx"]["direction"],
        "obv": result["obv"]["signal"],
        "cci": result["cci"]["signal"],
        "williams_r": result["williams_r"]["signal"],
        "atr_volatility": result["atr"]["volatility"],
    }

    # Count direct signals (BULLISH/BEARISH from trend indicators)
    direct_bull = sum(1 for k, s in signals.items() if s == "BULLISH" and k not in ("rsi", "stochastic", "cci", "williams_r"))
    direct_bear = sum(1 for k, s in signals.items() if s == "BEARISH" and k not in ("rsi", "stochastic", "cci", "williams_r"))
    # Count contrarian signals separately (oversold/overbought from oscillators)
    oversold = sum(1 for k, s in signals.items() if s == "OVERSOLD")
    overbought = sum(1 for k, s in signals.items() if s == "OVERBOUGHT")

    # Consensus: direct signals determine trend, contrarian signals add nuance
    total_bull = direct_bull  # don't count oversold as bullish — it's "bounce possible"
    total_bear = direct_bear
    total = len(signals)
    neutral = total - total_bull - total_bear - oversold - overbought

    if total_bull > total_bear + 1:
        consensus = "BULLISH"
    elif total_bear > total_bull + 1:
        consensus = "BEARISH"
    elif oversold >= 3:
        consensus = "OVERSOLD"  # distinct from bullish — means "beaten down, bounce possible"
    elif overbought >= 3:
        consensus = "OVERBOUGHT"  # distinct from bearish — means "extended, pullback possible"
    else:
        consensus = "MIXED"

    result["summary"] = {
        "bullish_count": direct_bull,
        "bearish_count": direct_bear,
        "oversold_count": oversold,
        "overbought_count": overbought,
        "neutral_count": neutral,
        "consensus": consensus,
        "signals": signals,
    }

    # Current price context
    result["price"] = {
        "current": float(c[-1]),
        "vs_sma20": float((c[-1] / result["sma_20"]["value"] - 1) * 100) if result["sma_20"]["value"] else None,
        "vs_sma50": float((c[-1] / result["sma_50"]["value"] - 1) * 100) if result["sma_50"]["value"] else None,
        "vs_sma200": float((c[-1] / result["sma_200"]["value"] - 1) * 100) if result["sma_200"]["value"] else None,
    }

    return result


def compute_for_chart(prices: list[float], length: int = 300) -> dict:
    """Lightweight indicator computation for the live dashboard chart.

    Returns only the overlay series needed for chart rendering:
    - EMA 9, 20, 50 lines
    - Bollinger upper/lower bands
    - RSI series (for sub-panel)
    - MACD histogram series (for sub-panel)

    All series are same length as input prices.
    """
    c = np.array(prices[-length:], dtype=float)
    n = len(c)
    result = {}

    if n >= 9:
        result["ema_9"] = _ema(c, 9).tolist()
    if n >= 20:
        result["ema_20"] = _ema(c, 20).tolist()
        sma20 = _sma(c, 20)
        std20 = np.full(n, np.nan)
        for i in range(19, n):
            std20[i] = np.std(c[i - 19:i + 1])
        result["bb_upper"] = (sma20 + 2 * std20).tolist()
        result["bb_lower"] = (sma20 - 2 * std20).tolist()
    if n >= 50:
        result["ema_50"] = _ema(c, 50).tolist()

    # RSI
    if n >= 15:
        delta = np.diff(c)
        gains = np.where(delta > 0, delta, 0)
        losses = np.where(delta < 0, -delta, 0)
        avg_gain = _ema(gains, 14)
        avg_loss = _ema(losses, 14)
        rs = _rs_ratio(avg_gain, avg_loss)
        rsi = 100 - (100 / (1 + rs))
        result["rsi"] = [None] + rsi.tolist()

    # MACD histogram
    if n >= 27:
        macd_line = _ema(c, 12) - _ema(c, 26)
        signal_line = _ema(macd_line, 9)
        result["macd_hist"] = (macd_line - signal_line).tolist()

    return result
