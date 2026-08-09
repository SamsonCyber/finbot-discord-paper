"""
Finance Data Toolkit — the "Bloomberg Terminal" for analyst agents.

Wraps yfinance + Raven quant models into clean data-fetching functions.
Each function returns a dict that can be serialized into an LLM prompt.

Design choice: we return plain dicts, not model objects, because the consumers
are LLM prompts that need readable text. The quant models do the math;
this module does the formatting.
"""

from __future__ import annotations

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from typing import Any

import numpy as np

# yfinance for market data
try:
    import yfinance as yf
except ImportError:
    yf = None

# Our quant models (already built into Raven)
from src.models.momentum import MomentumTracker
from src.models.mean_reversion import MeanReversionTracker
from src.models.vwap import VWAPTracker
from src.models.relative_volume import RelativeVolumeTracker


def _require_yfinance():
    if yf is None:
        raise RuntimeError("yfinance not installed — run: pip install yfinance")


def _ema(values, span: int):
    """Compute exponential moving average. Returns None if insufficient data."""
    if len(values) < span:
        return None
    alpha = 2.0 / (span + 1)
    ema = float(values[0])
    for v in values[1:]:
        ema = alpha * float(v) + (1 - alpha) * ema
    return ema


# ── Process-local yfinance history cache (single-flight per key) ─────
# get_ohlcv + get_technicals + dossier often re-fetch the same bars.
# Short TTL keeps bars fresh enough for agent turns without multi-second
# cold hits on every tool.

_HIST_LOCK = threading.RLock()
_HIST_CACHE: dict[tuple[str, str, str], tuple[float, Any]] = {}
_HIST_FLIGHT: dict[tuple[str, str, str], threading.Event] = {}
_HIST_FLIGHT_RESULT: dict[tuple[str, str, str], Any] = {}
_HIST_HITS = 0
_HIST_MISSES = 0

# Process-local stock.info cache (full quoteSummary blob is slow; reuse across
# get_fundamentals / get_analyst_ratings / dossier sections in one turn).
_INFO_LOCK = threading.RLock()
_INFO_CACHE: dict[str, tuple[float, dict]] = {}


def _env_flag(name: str, default: bool = True) -> bool:
    """Ablation flags for auto-research (0/false/off = disable opt)."""
    raw = os.environ.get(name)
    if raw is None or str(raw).strip() == "":
        return default
    return str(raw).strip().lower() not in {"0", "false", "off", "no"}


def _hist_cache_enabled() -> bool:
    return _env_flag("FINBOT_YF_HIST_CACHE", True)


def _info_cache_enabled() -> bool:
    return _env_flag("FINBOT_YF_INFO_CACHE", True)


def _fast_info_52w_enabled() -> bool:
    return _env_flag("FINBOT_YF_FAST_INFO", True)


def _macro_batch_enabled() -> bool:
    return _env_flag("FINBOT_MACRO_BATCH", True)


def _dossier_parallel_enabled() -> bool:
    return _env_flag("FINBOT_DOSSIER_PARALLEL", True)


def _hist_ttl_s() -> float:
    try:
        return max(15.0, float(os.environ.get("FINBOT_YF_HIST_TTL_S", "90")))
    except ValueError:
        return 90.0


def _hist_max_entries() -> int:
    try:
        return max(16, int(os.environ.get("FINBOT_YF_HIST_MAX", "64")))
    except ValueError:
        return 64


def clear_info_cache() -> int:
    with _INFO_LOCK:
        n = len(_INFO_CACHE)
        _INFO_CACHE.clear()
        return n


def clear_history_cache() -> int:
    """Drop cached yfinance histories + info (tests / forced refresh)."""
    global _HIST_HITS, _HIST_MISSES
    with _HIST_LOCK:
        n = len(_HIST_CACHE)
        _HIST_CACHE.clear()
        _HIST_FLIGHT.clear()
        _HIST_FLIGHT_RESULT.clear()
        _HIST_HITS = 0
        _HIST_MISSES = 0
    clear_info_cache()
    return n


def history_cache_stats() -> dict[str, Any]:
    with _HIST_LOCK:
        return {
            "entries": len(_HIST_CACHE),
            "hits": _HIST_HITS,
            "misses": _HIST_MISSES,
            "ttl_s": _hist_ttl_s(),
            "max_entries": _hist_max_entries(),
        }


def _get_history(ticker: str, period: str = "6mo", interval: str = "1d"):
    """
    Fetch OHLCV bars with process-local cache + single-flight.

    Returns a pandas DataFrame (may be empty). Callers must not mutate
    the returned frame in place without copying.

    Disable cache: FINBOT_YF_HIST_CACHE=0
    """
    global _HIST_HITS, _HIST_MISSES
    _require_yfinance()
    if not _hist_cache_enabled():
        stock = yf.Ticker(ticker)
        return stock.history(period=period, interval=interval)

    key = (str(ticker).upper().strip(), str(period).lower(), str(interval).lower())
    now = time.time()
    with _HIST_LOCK:
        ent = _HIST_CACHE.get(key)
        if ent is not None and ent[0] > now:
            _HIST_HITS += 1
            return ent[1]
        flight = _HIST_FLIGHT.get(key)
        leader = False
        if flight is None:
            flight = threading.Event()
            _HIST_FLIGHT[key] = flight
            leader = True
            _HIST_MISSES += 1

    if not leader:
        ok = flight.wait(timeout=60.0)
        with _HIST_LOCK:
            if ok and key in _HIST_FLIGHT_RESULT:
                _HIST_HITS += 1
                return _HIST_FLIGHT_RESULT[key]
            ent = _HIST_CACHE.get(key)
            if ent is not None and ent[0] > time.time():
                _HIST_HITS += 1
                return ent[1]
        # Fall through: live fetch (rare timeout path)

    try:
        stock = yf.Ticker(ticker)
        hist = stock.history(period=period, interval=interval)
        expires = time.time() + _hist_ttl_s()
        with _HIST_LOCK:
            # Evict oldest expired / overflow
            while len(_HIST_CACHE) >= _hist_max_entries():
                victim = min(_HIST_CACHE, key=lambda k: _HIST_CACHE[k][0])
                _HIST_CACHE.pop(victim, None)
            _HIST_CACHE[key] = (expires, hist)
            _HIST_FLIGHT_RESULT[key] = hist
        return hist
    finally:
        with _HIST_LOCK:
            ev = _HIST_FLIGHT.pop(key, None)
            if ev is not None:
                ev.set()
            _HIST_FLIGHT_RESULT.pop(key, None)


def _info_ttl_s() -> float:
    try:
        return max(30.0, float(os.environ.get("FINBOT_YF_INFO_TTL_S", "120")))
    except ValueError:
        return 120.0


def _get_ticker_info(ticker: str) -> dict:
    """Cached yfinance .info dict (empty dict on failure). FINBOT_YF_INFO_CACHE=0 disables."""
    _require_yfinance()
    if not _info_cache_enabled():
        try:
            info = yf.Ticker(ticker).info or {}
            return info if isinstance(info, dict) else {}
        except Exception:
            return {}
    key = str(ticker).upper().strip()
    now = time.time()
    with _INFO_LOCK:
        ent = _INFO_CACHE.get(key)
        if ent is not None and ent[0] > now:
            return ent[1]
    try:
        info = yf.Ticker(ticker).info or {}
        if not isinstance(info, dict):
            info = {}
    except Exception:
        info = {}
    with _INFO_LOCK:
        # Cap entries
        while len(_INFO_CACHE) >= 64:
            victim = min(_INFO_CACHE, key=lambda k: _INFO_CACHE[k][0])
            _INFO_CACHE.pop(victim, None)
        _INFO_CACHE[key] = (now + _info_ttl_s(), info)
    return info


def _year_high_low(ticker: str) -> tuple[float | None, float | None, str]:
    """
    52w high/low without the slow stock.info JSON blob.

    Prefer fast_info (usually cached after first touch), then 1y history.
    FINBOT_YF_FAST_INFO=0 forces legacy stock.info path (ablation).
    """
    _require_yfinance()
    if not _fast_info_52w_enabled():
        try:
            info = yf.Ticker(ticker).info or {}
            h52 = info.get("fiftyTwoWeekHigh")
            l52 = info.get("fiftyTwoWeekLow")
            if h52 is not None and l52 is not None and float(h52) > 0 and float(l52) > 0:
                return float(h52), float(l52), "yfinance_info"
        except Exception:
            pass
    else:
        try:
            stock = yf.Ticker(ticker)
            fi = stock.fast_info
            h52 = getattr(fi, "year_high", None)
            l52 = getattr(fi, "year_low", None)
            if h52 is None and hasattr(fi, "get"):
                h52 = fi.get("year_high")
                l52 = fi.get("year_low")
            if h52 is not None and l52 is not None and float(h52) > 0 and float(l52) > 0:
                return float(h52), float(l52), "yfinance_fast_info"
        except Exception:
            pass
    try:
        hist_1y = _get_history(ticker, period="1y", interval="1d")
        if hist_1y is not None and not hist_1y.empty:
            return (
                float(hist_1y["High"].max()),
                float(hist_1y["Low"].min()),
                "history_1y",
            )
    except Exception:
        pass
    return None, None, "unavailable"


# ── Price & Volume Data ──────────────────────────────────────────────


def _us_equity_session(now: datetime | None = None) -> dict[str, Any]:
    """US equity session phase in America/New_York.

    Phases: weekend | closed | premarket | rth | afterhours
    Extended hours: 04:00-09:30 premarket, 16:00-20:00 afterhours (ET).
    """
    from datetime import time
    from zoneinfo import ZoneInfo

    et = ZoneInfo("America/New_York")
    now = now or datetime.now(et)
    if now.tzinfo is None:
        now = now.replace(tzinfo=et)
    else:
        now = now.astimezone(et)
    t = now.time()
    wd = now.weekday()
    if wd >= 5:
        phase = "weekend"
        is_rth = False
        is_extended = False
    elif time(4, 0) <= t < time(9, 30):
        phase = "premarket"
        is_rth = False
        is_extended = True
    elif time(9, 30) <= t < time(16, 0):
        phase = "rth"
        is_rth = True
        is_extended = False
    elif time(16, 0) <= t < time(20, 0):
        phase = "afterhours"
        is_rth = False
        is_extended = True
    else:
        phase = "closed"
        is_rth = False
        is_extended = False
    return {
        "phase": phase,
        "is_rth": is_rth,
        "is_extended_hours": is_extended,
        "et_now": now.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "weekday": now.strftime("%A"),
        "et_date": now.strftime("%Y-%m-%d"),
    }


def _fnum(v: Any) -> float | None:
    try:
        if v is None:
            return None
        f = float(v)
        if f != f:  # NaN
            return None
        return f
    except (TypeError, ValueError):
        return None


def get_session_aware_quote(ticker: str) -> dict[str, Any]:
    """Live US equity quote with RTH + pre/post market awareness.

    Prefers yfinance .info fields (preMarketPrice / postMarketPrice /
    regularMarketPrice). Falls back to 1m prepost history for last print
    when info is stale/missing during extended hours.
    """
    _require_yfinance()
    t = (ticker or "").strip().upper()
    sess = _us_equity_session()
    phase = sess["phase"]
    info = _get_ticker_info(t) or {}

    regular = _fnum(info.get("regularMarketPrice")) or _fnum(info.get("currentPrice"))
    prev_close = _fnum(info.get("regularMarketPreviousClose")) or _fnum(
        info.get("previousClose")
    )
    pre = _fnum(info.get("preMarketPrice"))
    post = _fnum(info.get("postMarketPrice"))
    pre_chg_pct = _fnum(info.get("preMarketChangePercent"))
    post_chg_pct = _fnum(info.get("postMarketChangePercent"))
    rth_chg_pct = _fnum(info.get("regularMarketChangePercent"))
    market_state = info.get("marketState")  # PRE, REGULAR, POST, POSTPOST, CLOSED, ...

    # Optional: last extended print from 1m prepost bars if info empty mid-session
    prepost_last = None
    prepost_asof = None
    if phase in ("premarket", "afterhours") or str(market_state or "").upper() in {
        "PRE",
        "PREPRE",
        "POST",
        "POSTPOST",
    }:
        if (phase == "premarket" and pre is None) or (
            phase in ("afterhours", "closed") and post is None
        ):
            try:
                h = yf.Ticker(t).history(period="1d", interval="1m", prepost=True)
                if h is not None and not h.empty:
                    prepost_last = float(h["Close"].iloc[-1])
                    prepost_asof = str(h.index[-1])
            except Exception:
                pass

    # Pick the price the user cares about right now
    price_session = "rth"
    live = regular
    live_source = "regular_market"

    ms = str(market_state or "").upper()
    if phase == "premarket" or ms in {"PRE", "PREPRE"}:
        if pre is not None:
            live, price_session, live_source = pre, "premarket", "pre_market"
        elif prepost_last is not None:
            live, price_session, live_source = prepost_last, "premarket", "prepost_1m"
    elif phase == "afterhours" or ms in {"POST", "POSTPOST"}:
        if post is not None:
            live, price_session, live_source = post, "afterhours", "post_market"
        elif prepost_last is not None:
            live, price_session, live_source = prepost_last, "afterhours", "prepost_1m"
    elif phase == "closed" and post is not None:
        # After 20:00 ET Yahoo often still has last post print
        live, price_session, live_source = post, "afterhours", "post_market_last"
    elif phase == "weekend":
        if post is not None:
            live, price_session, live_source = post, "afterhours", "post_market_last"
        elif regular is not None:
            live, price_session, live_source = regular, "rth", "regular_market_last"

    if live is None and prepost_last is not None:
        live = prepost_last
        live_source = "prepost_1m"
        price_session = phase if phase in ("premarket", "afterhours") else "unknown"

    # change vs official previous close (AH/PM moves use same baseline)
    change_pct = None
    if live is not None and prev_close and prev_close > 0:
        change_pct = ((live - prev_close) / prev_close) * 100.0
    elif rth_chg_pct is not None and price_session == "rth":
        change_pct = rth_chg_pct

    # move from RTH close into extended (gap from regular print)
    ext_vs_rth_pct = None
    if live is not None and regular is not None and regular > 0 and price_session != "rth":
        ext_vs_rth_pct = ((live - regular) / regular) * 100.0

    # Yahoo sometimes gives pre/post change percent already
    if price_session == "premarket" and pre_chg_pct is not None and change_pct is None:
        change_pct = pre_chg_pct
    if price_session == "afterhours" and post_chg_pct is not None and change_pct is None:
        change_pct = post_chg_pct

    label = {
        "premarket": "PRE-MARKET",
        "afterhours": "AFTER-HOURS",
        "rth": "RTH",
        "weekend": "WEEKEND (last print)",
        "closed": "CLOSED (last print)",
    }.get(price_session, price_session.upper())

    return {
        "ticker": t,
        "session": sess,
        "market_state": market_state,
        "price_session": price_session,
        "price_label": label,
        "current_price": round(live, 4) if live is not None else None,
        "regular_market_price": round(regular, 4) if regular is not None else None,
        "previous_close": round(prev_close, 4) if prev_close is not None else None,
        "pre_market_price": round(pre, 4) if pre is not None else None,
        "post_market_price": round(post, 4) if post is not None else None,
        "change_pct": round(change_pct, 4) if change_pct is not None else None,
        "rth_change_pct": round(rth_chg_pct, 4) if rth_chg_pct is not None else None,
        "pre_market_change_pct": round(pre_chg_pct, 4) if pre_chg_pct is not None else None,
        "post_market_change_pct": round(post_chg_pct, 4) if post_chg_pct is not None else None,
        "extended_vs_rth_pct": round(ext_vs_rth_pct, 4) if ext_vs_rth_pct is not None else None,
        "price_source": live_source,
        "prepost_bar_asof": prepost_asof,
        "note": (
            f"{label} price is the live print for this session. "
            "regular_market_price is the last RTH print. "
            "change_pct is vs previous official close unless noted."
        ),
    }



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


# ── Fundamentals ─────────────────────────────────────────────────────


def get_customer_concentration(ticker: str) -> dict:
    """Scan latest 10-K/10-Q body text for customer concentration language.

    Soft-fails to found=False when EDGAR body is unavailable. Never invents %.
    """
    t = (ticker or "").strip().upper()
    if not t:
        return {"found": False, "hits": [], "summary": "empty ticker", "reliability": "UNSURE"}
    try:
        from src.analysis.fundamentals_pack import extract_customer_concentration
    except Exception as e:
        return {
            "found": False,
            "hits": [],
            "summary": f"extract unavailable: {type(e).__name__}",
            "reliability": "UNSURE",
        }
    # Prefer EDGAR body via research path if available; else empty scan.
    body = ""
    try:
        from src.agent.edgar_body import fetch_best_10k_or_10q_body

        raw = fetch_best_10k_or_10q_body(t)
        if isinstance(raw, dict):
            body = raw.get("text") or raw.get("body") or ""
        elif isinstance(raw, str):
            body = raw
    except Exception:
        body = ""
    if not body:
        return {
            "found": False,
            "hits": [],
            "summary": "No 10-K/10-Q body available to scan.",
            "reliability": "UNSURE",
            "ticker": t,
        }
    out = extract_customer_concentration(body)
    if isinstance(out, dict):
        out.setdefault("ticker", t)
    return out


def get_fundamentals(ticker: str) -> dict:
    """
    Fetch company fundamentals via yfinance.

    Returns: P/E, market cap, revenue, earnings, margins, analyst targets.
    This is what the fundamentals analyst uses to evaluate valuation.
    """
    _require_yfinance()

    stock = yf.Ticker(ticker)
    info = _get_ticker_info(ticker)

    # Safely extract with defaults
    def _get(key, default=None):
        return info.get(key, default)

    # Earnings history (use income_stmt instead of deprecated quarterly_earnings)
    # Skip when FINBOT_FUND_SKIP_STMTS=1 (info-only fast path for agent turns).
    recent_earnings: list = []
    latest_rec: dict = {}
    skip_stmts = os.environ.get("FINBOT_FUND_SKIP_STMTS", "0").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    if not skip_stmts:
        try:
            income = stock.quarterly_income_stmt
            if income is not None and not income.empty:
                for col in list(income.columns)[:4]:
                    rev = income.loc["Total Revenue", col] if "Total Revenue" in income.index else 0
                    ni = income.loc["Net Income", col] if "Net Income" in income.index else 0
                    recent_earnings.append({
                        "quarter": str(col.date()) if hasattr(col, 'date') else str(col),
                        "revenue": int(rev) if rev else 0,
                        "earnings": int(ni) if ni else 0,
                    })
        except Exception:
            recent_earnings = []

        # Analyst recommendations
        try:
            recs = stock.recommendations
            if recs is not None and not recs.empty:
                latest_rec = recs.tail(1).to_dict('records')[0] if len(recs) > 0 else {}
            else:
                latest_rec = {}
        except Exception:
            latest_rec = {}

    market_cap = _get("marketCap")
    revenue = _get("totalRevenue")
    pe = _get("trailingPE")
    fpe = _get("forwardPE")
    profit_margin = _get("profitMargins")
    operating_margin = _get("operatingMargins")
    price = _get("currentPrice") or _get("regularMarketPrice")

    # Sanity flags for junk yfinance rows (small-cap / one-time items)
    data_quality_flags = []
    data_quality = "ok"
    for row in recent_earnings:
        rev = abs(float(row.get("revenue") or 0))
        earn = abs(float(row.get("earnings") or 0))
        if rev > 0 and earn > 3.0 * rev:
            data_quality_flags.append(
                f"earnings_outlier:{row.get('quarter')}:earnings={row.get('earnings')}_vs_rev={row.get('revenue')}"
            )
    if pe is not None and operating_margin is not None:
        try:
            if float(pe) > 0 and float(operating_margin) < -0.2:
                data_quality_flags.append("pe_positive_while_deep_op_loss")
        except (TypeError, ValueError):
            pass
    if fpe is not None:
        try:
            if float(fpe) < 0:
                data_quality_flags.append("forward_pe_negative_meaningless")
        except (TypeError, ValueError):
            pass
    if market_cap and revenue:
        try:
            if float(revenue) > 0 and float(market_cap) / float(revenue) > 30:
                data_quality_flags.append("very_high_ps_ratio")
        except (TypeError, ValueError):
            pass
    if market_cap and price:
        try:
            shares_imp = float(market_cap) / max(float(price), 1e-9)
            if shares_imp > 5e9:
                data_quality_flags.append("implied_share_count_extreme")
        except (TypeError, ValueError):
            pass
    if data_quality_flags:
        data_quality = "suspect"

    return {
        "ticker": ticker,
        "company_name": _get("longName", ticker),
        "sector": _get("sector", "Unknown"),
        "industry": _get("industry", "Unknown"),
        "market_cap": market_cap,
        "market_cap_fmt": _format_large_number(market_cap),
        "pe_ratio": pe,
        "forward_pe": fpe,
        "peg_ratio": _get("pegRatio"),
        "price_to_book": _get("priceToBook"),
        "price_to_sales": _get("priceToSalesTrailing12Months"),
        "revenue": revenue,
        "revenue_fmt": _format_large_number(revenue),
        "revenue_growth": _get("revenueGrowth"),
        "earnings_growth": _get("earningsGrowth"),
        "profit_margin": profit_margin,
        "operating_margin": operating_margin,
        "gross_margin": _get("grossMargins"),
        "roe": _get("returnOnEquity"),
        "debt_to_equity": _get("debtToEquity"),
        "current_ratio": _get("currentRatio"),
        "free_cash_flow": _get("freeCashflow"),
        "fcf_fmt": _format_large_number(_get("freeCashflow")),
        "dividend_yield": _get("dividendYield"),
        "beta": _get("beta"),
        "analyst_target_mean": _get("targetMeanPrice"),
        "analyst_target_high": _get("targetHighPrice"),
        "analyst_target_low": _get("targetLowPrice"),
        "analyst_recommendation": _get("recommendationKey"),
        "recent_earnings": recent_earnings,
        "latest_recommendation": latest_rec,
        "short_ratio": _get("shortRatio"),
        "short_pct_float": _get("shortPercentOfFloat"),
        # Reliability metadata for agent grounding
        "data_quality": data_quality,
        "data_quality_flags": data_quality_flags,
        "reliability": "PROBABLE",  # yfinance fundamentals are not EDGAR-audited
        "source_note": "yfinance; treat SI/analysts/fund as PROBABLE unless EDGAR confirms",
    }


def _format_large_number(n) -> str:
    """Format large numbers: 1.5T, 234.5B, 12.3M"""
    if n is None:
        return "N/A"
    n = float(n)
    if abs(n) >= 1e12:
        return f"${n/1e12:.1f}T"
    elif abs(n) >= 1e9:
        return f"${n/1e9:.1f}B"
    elif abs(n) >= 1e6:
        return f"${n/1e6:.1f}M"
    else:
        return f"${n:,.0f}"


# ── News & Sentiment ─────────────────────────────────────────────────


def _url_from_news_field(val: Any) -> str:
    """Normalize yfinance link field (str or {url: ...})."""
    if isinstance(val, str) and val.strip():
        return val.strip()
    if isinstance(val, dict):
        u = val.get("url") or val.get("link") or ""
        return str(u).strip() if u else ""
    return ""


def normalize_yfinance_news_item(article: Any) -> dict[str, Any] | None:
    """Map one yfinance news row (legacy flat or nested content) to a headline dict.

    Yahoo flipped many tickers to ``{id, content: {title, provider, ...}}``.
    Older code only read top-level title/publisher/link → empty strings.
    """
    if not isinstance(article, dict):
        return None

    # Nested "content" envelope (2025+ Yahoo finance API shape)
    body = article.get("content") if isinstance(article.get("content"), dict) else None
    src = body if body else article

    title = str(src.get("title") or "").strip()
    if not title:
        return None

    publisher = ""
    prov = src.get("provider") or src.get("publisher")
    if isinstance(prov, dict):
        publisher = str(prov.get("displayName") or prov.get("name") or "").strip()
    elif prov:
        publisher = str(prov).strip()
    if not publisher:
        publisher = str(src.get("publisher") or article.get("publisher") or "").strip()

    link = (
        _url_from_news_field(src.get("clickThroughUrl"))
        or _url_from_news_field(src.get("canonicalUrl"))
        or _url_from_news_field(src.get("link"))
        or _url_from_news_field(src.get("url"))
        or _url_from_news_field(article.get("link"))
    )

    published = ""
    if src.get("pubDate"):
        published = str(src.get("pubDate")).replace("T", " ").replace("Z", "")[:16]
    elif src.get("displayTime"):
        published = str(src.get("displayTime")).replace("T", " ").replace("Z", "")[:16]
    elif article.get("providerPublishTime"):
        try:
            published = datetime.fromtimestamp(
                int(article["providerPublishTime"])
            ).strftime("%Y-%m-%d %H:%M")
        except (TypeError, ValueError, OSError):
            published = ""

    summary = str(src.get("summary") or src.get("description") or "").strip()
    atype = str(src.get("contentType") or article.get("type") or "").strip()

    return {
        "title": title,
        "publisher": publisher,
        "link": link,
        "published": published,
        "type": atype,
        "summary": summary[:500] if summary else "",
    }


def get_news(ticker: str, max_items: int = 10) -> dict:
    """
    Fetch recent news for a ticker via yfinance.

    Returns list of headlines with timestamps and publishers.
    The sentiment analyst uses these to gauge market narrative.
    """
    _require_yfinance()

    stock = yf.Ticker(ticker)

    try:
        news = stock.news or []
    except Exception:
        news = []

    items: list[dict[str, Any]] = []
    for article in news:
        if len(items) >= int(max_items):
            break
        row = normalize_yfinance_news_item(article)
        if row:
            items.append(row)

    return {
        "ticker": ticker,
        "news_count": len(items),
        "articles": items,
        "reliability": "PROBABLE",
        "source": "yfinance",
    }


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
    except Exception:
        pass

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
    except Exception:
        pass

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
    except Exception:
        pass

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
