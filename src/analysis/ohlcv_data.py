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

def get_ohlcv(ticker: str, period: str = "6mo", interval: str = "1d") -> dict:
    """
    Fetch OHLCV (Open/High/Low/Close/Volume) data.

    Args:
        ticker: Stock symbol (e.g., "NVDA")
        period: Lookback period (1d, 5d, 1mo, 3mo, 6mo, 1y, 2y, 5y, max)
        interval: Bar size (1m, 5m, 15m, 1h, 1d, 1wk, 1mo)

    Returns dict with:
        - current_price, change_pct, high_52w, low_52w
        - recent_bars: last 20 OHLCV bars
        - volume_avg: 20-day average volume
        - support_resistance: key levels
    """
    _require_yfinance()

    hist = _get_history(ticker, period=period, interval=interval)

    if hist is None or hist.empty:
        return {"error": f"No data for {ticker}", "ticker": ticker}

    bar_close = float(hist['Close'].iloc[-1])
    prev_bar = float(hist['Close'].iloc[-2]) if len(hist) > 1 else bar_close
    bar_change_pct = ((bar_close - prev_bar) / prev_bar) * 100 if prev_bar else 0.0

    # Session-aware live quote (premarket / RTH / after-hours). Bars alone
    # are RTH daily closes and miss AH prints (e.g. AAPL 311 RTH vs 312.5 AH).
    quote: dict[str, Any] = {}
    try:
        quote = get_session_aware_quote(ticker)
    except Exception as _qerr:
        quote = {"error": f"{type(_qerr).__name__}: {_qerr}"}

    current = bar_close
    change_pct = bar_change_pct
    if isinstance(quote, dict) and quote.get("current_price") is not None:
        current = float(quote["current_price"])
        if quote.get("change_pct") is not None:
            change_pct = float(quote["change_pct"])
        elif quote.get("previous_close"):
            pc = float(quote["previous_close"])
            if pc > 0:
                change_pct = ((current - pc) / pc) * 100

    # Window high/low for the requested period only (do NOT call this 52w)
    window_high = float(hist['High'].max())
    window_low = float(hist['Low'].min())

    # True 52-week high/low: fast_info first (avoids multi-second stock.info)
    high_52w, low_52w, high_52w_source = _year_high_low(ticker)
    if high_52w is None or low_52w is None:
        # Last resort: window only, but label honestly
        high_52w = window_high
        low_52w = window_low
        high_52w_source = f"window_only_{period}"

    # Recent bars (last 20)
    recent = hist.tail(20)
    bars = []
    for date, row in recent.iterrows():
        bars.append({
            "date": date.strftime("%Y-%m-%d"),
            "open": round(float(row['Open']), 2),
            "high": round(float(row['High']), 2),
            "low": round(float(row['Low']), 2),
            "close": round(float(row['Close']), 2),
            "volume": int(row['Volume']),
        })

    # Volume stats
    vol_series = hist['Volume'].tail(20)
    vol_avg = int(vol_series.mean())
    vol_latest = int(hist['Volume'].iloc[-1])

    # Simple support/resistance from recent pivots
    closes = hist['Close'].values
    highs = hist['High'].values
    lows = hist['Low'].values

    resistance_levels = _find_levels(highs, kind="resistance")
    support_levels = _find_levels(lows, kind="support")

    range_span = max(high_52w - low_52w, 0.01)
    window_span = max(window_high - window_low, 0.01)

    price_session = (quote or {}).get("price_session") or "rth"
    price_label = (quote or {}).get("price_label") or "RTH"
    return {
        "ticker": ticker,
        "period": period,
        "interval": interval,
        "current_price": round(current, 2),
        "change_pct": round(change_pct, 2),
        # Session-aware pricing (after-hours / premarket)
        "price_session": price_session,
        "price_label": price_label,
        "price_source": (quote or {}).get("price_source"),
        "market_state": (quote or {}).get("market_state"),
        "session": (quote or {}).get("session"),
        "regular_market_price": (quote or {}).get("regular_market_price"),
        "previous_close": (quote or {}).get("previous_close"),
        "pre_market_price": (quote or {}).get("pre_market_price"),
        "post_market_price": (quote or {}).get("post_market_price"),
        "rth_change_pct": (quote or {}).get("rth_change_pct"),
        "pre_market_change_pct": (quote or {}).get("pre_market_change_pct"),
        "post_market_change_pct": (quote or {}).get("post_market_change_pct"),
        "extended_vs_rth_pct": (quote or {}).get("extended_vs_rth_pct"),
        "last_bar_close": round(bar_close, 2),
        "bar_change_pct": round(bar_change_pct, 2),
        "price_note": (
            f"{price_label}: live=${round(current, 2)} "
            f"(RTH regular={(quote or {}).get('regular_market_price')}, "
            f"prev_close={(quote or {}).get('previous_close')}, "
            f"pre={(quote or {}).get('pre_market_price')}, "
            f"post={(quote or {}).get('post_market_price')})"
        ),
        # True-ish 52w (see high_52w_source)
        "high_52w": round(high_52w, 2),
        "low_52w": round(low_52w, 2),
        "high_52w_source": high_52w_source,
        "range_position": round((current - low_52w) / range_span * 100, 1),
        # Window extremes for the requested period (honest labels)
        "window_high": round(window_high, 2),
        "window_low": round(window_low, 2),
        "window_range_position": round((current - window_low) / window_span * 100, 1),
        "volume_latest": vol_latest,
        "volume_avg_20d": vol_avg,
        "volume_ratio": round(vol_latest / max(vol_avg, 1), 2),
        "recent_bars": bars,
        "support_levels": support_levels,
        "resistance_levels": resistance_levels,
    }


def rank_levels_nearest(
    levels: list[float] | list,
    current: float,
    *,
    side: str = "resistance",
    n_levels: int = 3,
    prefer_within_pct: float | None = 0.35,
    hard_max_pct: float | None = None,
) -> list[float]:
    """Rank S/R candidates nearest-first relative to current price.

    Resistance: levels strictly above price, nearest first (ascending by price).
    Support: levels strictly below price, nearest first (descending by price).
    Optional prefer_within_pct: fill from the local band before far extremes.
    """
    try:
        px = float(current)
    except (TypeError, ValueError):
        return []
    if px <= 0:
        return []

    side_l = (side or "resistance").lower()
    candidates: list[float] = []
    for raw in levels or []:
        try:
            v = float(raw)
        except (TypeError, ValueError):
            continue
        if not np.isfinite(v) or v <= 0:
            continue
        if side_l == "resistance":
            if v > px:
                candidates.append(v)
        else:
            if v < px:
                candidates.append(v)

    if not candidates:
        return []

    # Dedup near-duplicates (~1.5%)
    candidates.sort()
    deduped: list[float] = []
    for v in candidates:
        if not deduped or abs(v - deduped[-1]) / max(deduped[-1], 0.01) >= 0.015:
            deduped.append(v)
        else:
            deduped[-1] = (deduped[-1] + v) / 2.0

    if hard_max_pct is not None and hard_max_pct > 0:
        band = float(hard_max_pct)
        filtered = [v for v in deduped if abs(v - px) / px <= band]
        if filtered:
            deduped = filtered

    def _dist(v: float) -> float:
        return abs(v - px)

    near: list[float] = []
    far: list[float] = []
    if prefer_within_pct is not None and prefer_within_pct > 0:
        band = float(prefer_within_pct)
        for v in deduped:
            if abs(v - px) / px <= band:
                near.append(v)
            else:
                far.append(v)
    else:
        near = list(deduped)

    near.sort(key=_dist)
    far.sort(key=_dist)
    ordered = near + far
    top = ordered[: max(1, int(n_levels))]

    # Presentation order: resistance ascending, support descending (nearest first)
    if side_l == "resistance":
        top = sorted(top)
    else:
        top = sorted(top, reverse=True)
    return [round(float(v), 2) for v in top]


def normalize_sr_levels(
    supports: list[float] | list,
    resistances: list[float] | list,
    current: float,
    *,
    n_levels: int = 3,
    prefer_within_pct: float | None = 0.35,
    hard_max_pct: float | None = None,
) -> tuple[list[float], list[float]]:
    """Normalize raw S/R lists to nearest-first product order."""
    s = rank_levels_nearest(
        supports,
        current,
        side="support",
        n_levels=n_levels,
        prefer_within_pct=prefer_within_pct,
        hard_max_pct=hard_max_pct,
    )
    r = rank_levels_nearest(
        resistances,
        current,
        side="resistance",
        n_levels=n_levels,
        prefer_within_pct=prefer_within_pct,
        hard_max_pct=hard_max_pct,
    )
    return s, r


def _find_levels(
    prices: np.ndarray,
    kind: str = "support",
    n_levels: int = 3,
    current: float | None = None,
    prefer_within_pct: float | None = 0.35,
    hard_max_pct: float | None = None,
) -> list[float]:
    """Find support/resistance levels using local min/max + nearest ranking."""
    arr = np.asarray(prices, dtype=float)
    if arr.size < 5:
        return []

    # Find local extrema
    extrema: list[float] = []
    for i in range(2, len(arr) - 2):
        if kind == "resistance":
            if arr[i] > arr[i - 1] and arr[i] > arr[i + 1]:
                extrema.append(float(arr[i]))
        else:
            if arr[i] < arr[i - 1] and arr[i] < arr[i + 1]:
                extrema.append(float(arr[i]))

    if not extrema:
        return []

    # Cluster nearby levels (within 1.5% of each other)
    extrema.sort()
    clustered: list[float] = []
    for price in extrema:
        merged = False
        for i, lvl in enumerate(clustered):
            if abs(price - lvl) / max(lvl, 0.01) < 0.015:
                clustered[i] = (lvl + price) / 2
                merged = True
                break
        if not merged:
            clustered.append(price)

    # Anchor current: prefer explicit, else last bar
    if current is None or not np.isfinite(float(current)):
        try:
            current = float(arr[-1])
        except Exception:
            current = float(np.nanmean(arr))

    return rank_levels_nearest(
        clustered,
        float(current),
        side=kind,
        n_levels=n_levels,
        prefer_within_pct=prefer_within_pct,
        hard_max_pct=hard_max_pct,
    )


