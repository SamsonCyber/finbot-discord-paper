"""Split from toolkit for maintainability. Prefer importing via toolkit facade."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from typing import Any

import numpy as np

from src.analysis.fundamentals_data import get_fundamentals
from src.analysis.macro_context import get_macro_context
from src.analysis.news import get_news
from src.analysis.ohlcv_data import _find_levels, get_ohlcv
from src.analysis.options_data import get_options_summary
from src.analysis.technicals_data import get_technicals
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
from src.models.mean_reversion import MeanReversionTracker
from src.models.momentum import MomentumTracker
from src.models.relative_volume import RelativeVolumeTracker
from src.models.vwap import VWAPTracker

# ── Full Data Package ────────────────────────────────────────────────

def get_analyst_ratings(ticker: str) -> dict:
    """
    Fetch analyst ratings consensus — buy/hold/sell distribution,
    price targets, and recent upgrades/downgrades.

    This is what Buffett dismisses and quants love. The consensus
    is usually wrong at extremes, but the distribution tells you
    where sentiment sits.
    """
    _require_yfinance()

    stock = yf.Ticker(ticker)
    info = _get_ticker_info(ticker)

    # Recommendation trend: monthly breakdown of buy/hold/sell
    rec_trend = []
    try:
        trend_df = stock.recommendations_summary
        if trend_df is not None and not trend_df.empty:
            for _, row in trend_df.head(4).iterrows():
                rec_trend.append({
                    "period": str(row.get("period", "")),
                    "strong_buy": int(row.get("strongBuy", 0)),
                    "buy": int(row.get("buy", 0)),
                    "hold": int(row.get("hold", 0)),
                    "sell": int(row.get("sell", 0)),
                    "strong_sell": int(row.get("strongSell", 0)),
                })
    except Exception as e:
        import logging

        logging.getLogger("equity_research.analysis").debug(
            "analyst rec_trend skipped: %s", e
        )

    # Recent upgrades/downgrades
    upgrades = []
    try:
        updown = stock.upgrades_downgrades
        if updown is not None and not updown.empty:
            recent = updown.head(10)
            for idx, row in recent.iterrows():
                upgrades.append({
                    "date": str(idx.date()) if hasattr(idx, 'date') else str(idx),
                    "firm": row.get("Firm", ""),
                    "to_grade": row.get("ToGrade", ""),
                    "from_grade": row.get("FromGrade", ""),
                    "action": row.get("Action", ""),  # up, down, init, reit
                })
    except Exception as e:
        import logging

        logging.getLogger("equity_research.analysis").debug(
            "analyst upgrades skipped: %s", e
        )

    # Summary
    total_analysts = 0
    if rec_trend:
        latest = rec_trend[0]
        total_analysts = sum([
            latest.get("strong_buy", 0), latest.get("buy", 0),
            latest.get("hold", 0), latest.get("sell", 0),
            latest.get("strong_sell", 0),
        ])

    return {
        "ticker": ticker,
        "recommendation": info.get("recommendationKey", "none"),
        "target_mean": info.get("targetMeanPrice"),
        "target_high": info.get("targetHighPrice"),
        "target_low": info.get("targetLowPrice"),
        "target_median": info.get("targetMedianPrice"),
        "number_of_analysts": info.get("numberOfAnalystOpinions", total_analysts),
        "recommendation_trend": rec_trend,
        "recent_upgrades_downgrades": upgrades,
    }


def get_full_analysis_data(ticker: str) -> dict:
    """
    Fetch ALL data for a ticker in one call.

    This is what the orchestrator calls before spawning analysts.
    Fetch once, share with all — no redundant API calls.

    Independent sections run in parallel; history cache still collapses
    duplicate OHLCV bar fetches across ohlcv/technicals.
    """
    sections = {
        "ohlcv": lambda: get_ohlcv(ticker),
        "technicals": lambda: get_technicals(ticker),
        "fundamentals": lambda: get_fundamentals(ticker),
        "news": lambda: get_news(ticker),
        "options": lambda: get_options_summary(ticker),
        "macro": get_macro_context,
        "analyst_ratings": lambda: get_analyst_ratings(ticker),
    }
    out: dict[str, Any] = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    # Warm history for ticker so ohlcv+technicals share one network hit
    try:
        _get_history(ticker, period="6mo", interval="1d")
    except Exception as e:
        import logging

        logging.getLogger("equity_research.analysis").debug(
            "history warm skipped for %s: %s", ticker, e
        )

    def _run_serial() -> None:
        for name, fn in sections.items():
            try:
                out[name] = fn()
            except Exception as e:
                out[name] = {"error": f"{type(e).__name__}: {e}"}

    if not _dossier_parallel_enabled():
        _run_serial()
        return out

    workers = min(6, max(2, len(sections)))
    try:
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="era-dossier") as ex:
            futs = {ex.submit(fn): name for name, fn in sections.items()}
            for fut in as_completed(futs):
                name = futs[fut]
                try:
                    out[name] = fut.result()
                except Exception as e:
                    out[name] = {"error": f"{type(e).__name__}: {e}"}
    except Exception:
        _run_serial()
    return out


def get_analysis_data_as_of(ticker: str, as_of_date: str) -> dict:
    """
    Reconstruct the data snapshot an analyst would have seen on a given date.

    Used by the A/B test harness. Fetches 6 months of OHLCV ending at
    as_of_date, recomputes technicals from that window, and reconstructs
    macro context from the same period.

    News, options, and analyst ratings cannot be reconstructed historically
    from yfinance, so they are omitted. The A/B test measures whether
    structured state improves directional accuracy from the same data,
    so both arms see identical inputs.

    Args:
        ticker: Stock symbol
        as_of_date: "YYYY-MM-DD" cutoff date (inclusive)
    """
    _require_yfinance()
    from datetime import datetime as dt

    end = dt.strptime(as_of_date, "%Y-%m-%d")
    start = end - timedelta(days=200)  # ~6 months of trading days

    # Fetch OHLCV up to as_of_date
    hist = yf.download(
        ticker, start=start.strftime("%Y-%m-%d"),
        end=(end + timedelta(days=1)).strftime("%Y-%m-%d"),
        interval="1d", progress=False,
    )
    if hist.empty:
        return {"error": f"No data for {ticker} as of {as_of_date}"}

    # Flatten multi-level columns if present
    if hasattr(hist.columns, 'levels') and hist.columns.nlevels > 1:
        hist.columns = hist.columns.get_level_values(0)

    current = float(hist['Close'].iloc[-1])
    prev_close = float(hist['Close'].iloc[-2]) if len(hist) > 1 else current
    change_pct = ((current - prev_close) / prev_close) * 100

    closes = hist['Close'].values.astype(float)
    highs = hist['High'].values.astype(float)
    lows = hist['Low'].values.astype(float)
    volumes = hist['Volume'].values.astype(float)

    # Recent bars
    recent = hist.tail(20)
    bars = []
    for date_idx, row in recent.iterrows():
        d = date_idx.strftime("%Y-%m-%d") if hasattr(date_idx, 'strftime') else str(date_idx)
        bars.append({
            "date": d,
            "open": round(float(row['Open']), 2),
            "high": round(float(row['High']), 2),
            "low": round(float(row['Low']), 2),
            "close": round(float(row['Close']), 2),
            "volume": int(row['Volume']),
        })

    # Compute technicals inline (same logic as get_technicals but from cached data)
    mom_tracker = MomentumTracker()
    mr_tracker = MeanReversionTracker()
    vwap_tracker = VWAPTracker()
    rvol_tracker = RelativeVolumeTracker()

    for i in range(len(closes)):
        mom_tracker.update(float(closes[i]))
        mr_tracker.update(float(closes[i]))
        vwap_tracker.add_trade(float(closes[i]), float(volumes[i]))
        rvol_tracker.add_volume(float(volumes[i]))

    mom = mom_tracker._last
    mr = mr_tracker._last

    sma_20 = float(np.mean(closes[-20:])) if len(closes) >= 20 else None
    sma_50 = float(np.mean(closes[-50:])) if len(closes) >= 50 else None
    sma_200 = float(np.mean(closes[-200:])) if len(closes) >= 200 else None
    ema_12 = _ema(closes, 12)
    ema_26 = _ema(closes, 26)
    macd_line = ema_12 - ema_26 if ema_12 and ema_26 else None

    if len(closes) >= 15:
        deltas = np.diff(closes[-15:])
        gains = np.where(deltas > 0, deltas, 0)
        losses = np.where(deltas < 0, -deltas, 0)
        avg_gain = np.mean(gains)
        avg_loss = np.mean(losses)
        rs = avg_gain / max(avg_loss, 1e-9)
        rsi = round(100 - (100 / (1 + rs)), 2)
    else:
        rsi = None

    # Bollinger
    if sma_20 and len(closes) >= 20:
        bb_std = float(np.std(closes[-20:]))
        bb_upper = round(sma_20 + 2 * bb_std, 2)
        bb_lower = round(sma_20 - 2 * bb_std, 2)
    else:
        bb_upper = bb_lower = None

    # Macro context: reconstruct from historical index data
    macro_tickers = ["SPY", "QQQ", "IWM", "^VIX"]
    macro_results = {}
    for sym in macro_tickers:
        try:
            mhist = yf.download(
                sym,
                start=(end - timedelta(days=10)).strftime("%Y-%m-%d"),
                end=(end + timedelta(days=1)).strftime("%Y-%m-%d"),
                interval="1d", progress=False,
            )
            if mhist.empty:
                continue
            if hasattr(mhist.columns, 'levels') and mhist.columns.nlevels > 1:
                mhist.columns = mhist.columns.get_level_values(0)
            mc = float(mhist['Close'].iloc[-1])
            mp = float(mhist['Close'].iloc[-2]) if len(mhist) > 1 else mc
            macro_results[sym] = {
                "price": round(mc, 2),
                "change_1d": round(((mc - mp) / mp) * 100, 2),
            }
        except Exception:
            continue

    vix_price = macro_results.get("^VIX", {}).get("price", 15)
    spy_change = macro_results.get("SPY", {}).get("change_1d", 0)
    if vix_price > 30:
        regime = "FEAR"
    elif vix_price > 20:
        regime = "CAUTIOUS"
    elif spy_change > 1:
        regime = "RISK_ON"
    elif spy_change < -1:
        regime = "RISK_OFF"
    else:
        regime = "NEUTRAL"

    return {
        "ohlcv": {
            "ticker": ticker,
            "current_price": round(current, 2),
            "change_pct": round(change_pct, 2),
            "high_52w": round(float(highs.max()), 2),
            "low_52w": round(float(lows.min()), 2),
            "volume_latest": int(volumes[-1]),
            "volume_avg_20d": int(np.mean(volumes[-20:])) if len(volumes) >= 20 else int(volumes[-1]),
            "volume_ratio": round(float(volumes[-1]) / max(float(np.mean(volumes[-20:])), 1), 2) if len(volumes) >= 20 else 1.0,
            "recent_bars": bars,
            "support_levels": _find_levels(lows, "support"),
            "resistance_levels": _find_levels(highs, "resistance"),
        },
        "technicals": {
            "ticker": ticker,
            "momentum": {
                "signal": mom.signal if mom else "N/A",
                "composite": round(mom.composite, 4) if mom else 0,
            },
            "mean_reversion": {
                "signal": mr.signal if mr else "N/A",
                "z_score": round(mr.z_score, 3) if mr and hasattr(mr, 'z_score') else 0,
            },
            "rsi": rsi,
            "macd_line": round(macd_line, 4) if macd_line else None,
            "bollinger_upper": bb_upper,
            "bollinger_lower": bb_lower,
            "sma_20": round(sma_20, 2) if sma_20 else None,
            "sma_50": round(sma_50, 2) if sma_50 else None,
            "sma_200": round(sma_200, 2) if sma_200 else None,
        },
        "macro": {
            "market_regime": regime,
            "vix_level": vix_price,
            "indices": macro_results,
        },
        "generated_at": as_of_date,
    }
