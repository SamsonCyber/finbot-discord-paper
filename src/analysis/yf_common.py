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
        except Exception as e:
            import logging

            logging.getLogger("equity_research.analysis").debug(
                "52w info fallback skipped for %s: %s", ticker, e
            )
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
        except Exception as e:
            import logging

            logging.getLogger("equity_research.analysis").debug(
                "52w fast_info fallback skipped for %s: %s", ticker, e
            )
    try:
        hist_1y = _get_history(ticker, period="1y", interval="1d")
        if hist_1y is not None and not hist_1y.empty:
            return (
                float(hist_1y["High"].max()),
                float(hist_1y["Low"].min()),
                "history_1y",
            )
    except Exception as e:
        import logging

        logging.getLogger("equity_research.analysis").debug(
            "52w history fallback skipped for %s: %s", ticker, e
        )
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


_CIK_LIGHT: dict[str, str] = {}
_CIK_LIGHT_LOCK = threading.Lock()
_CIK_LIGHT_LOADED = False


def _resolve_cik_light(ticker: str) -> str | None:
    """Ticker → 10-digit CIK via SEC company_tickers.json (process cache)."""
    global _CIK_LIGHT_LOADED
    t = (ticker or "").strip().upper()
    if not t:
        return None
    with _CIK_LIGHT_LOCK:
        if t in _CIK_LIGHT:
            return _CIK_LIGHT[t]
        if _CIK_LIGHT_LOADED:
            return _CIK_LIGHT.get(t)
        try:
            import httpx

            url = "https://www.sec.gov/files/company_tickers.json"
            headers = {
                "User-Agent": "equity-research-agent research@local",
                "Accept": "application/json",
            }
            r = httpx.get(url, headers=headers, timeout=20.0)
            r.raise_for_status()
            data = r.json()
            for row in data.values() if isinstance(data, dict) else data:
                if not isinstance(row, dict):
                    continue
                tk = str(row.get("ticker") or "").upper()
                if not tk:
                    continue
                cik_raw = row.get("cik_str")
                if cik_raw is None:
                    continue
                _CIK_LIGHT[tk] = f"{int(cik_raw):010d}"
            _CIK_LIGHT_LOADED = True
        except Exception as e:
            import logging

            logging.getLogger("equity_research.analysis").warning(
                "CIK map load failed: %s: %s", type(e).__name__, e
            )
            return None
        return _CIK_LIGHT.get(t)


