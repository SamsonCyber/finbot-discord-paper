"""
Passive Market Data Collector — runs in background, no user action needed.

Streams 1-minute bars for all tracked symbols during market hours.
Stores to MarketCache SQLite so data is ready for backtests, calibration, and signals.

Starts at boot via lifespan. Sleeps outside market hours.
Uses Alpaca REST (not WebSocket) — lightweight, ~9 API calls per minute.
"""

import logging
import os
import threading
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

logger = logging.getLogger("raven.passive")

ET = ZoneInfo("America/New_York")

# Same symbols the scheduler tracks
SYMBOLS = ["AAPL", "SPY", "NVDA", "QQQ", "AMZN", "GOOGL", "META", "MSFT", "TSLA"]

# Poll interval in seconds (Alpaca 1-min bars need at least 60s)
POLL_INTERVAL = 60

# Market hours (ET)
MARKET_OPEN_HOUR, MARKET_OPEN_MIN = 9, 30
MARKET_CLOSE_HOUR, MARKET_CLOSE_MIN = 16, 0

# Pre-market buffer: start collecting 5 min before open to catch first bar
PRE_MARKET_BUFFER_MIN = 5

_collector_thread: threading.Thread | None = None
_stop_event = threading.Event()


def _is_market_hours() -> bool:
    """Check if we're in market hours (with pre-market buffer)."""
    now = datetime.now(ET)
    # Weekdays only
    if now.weekday() >= 5:
        return False
    market_open = now.replace(
        hour=MARKET_OPEN_HOUR, minute=MARKET_OPEN_MIN - PRE_MARKET_BUFFER_MIN,
        second=0, microsecond=0,
    )
    market_close = now.replace(
        hour=MARKET_CLOSE_HOUR, minute=MARKET_CLOSE_MIN + 5,
        second=0, microsecond=0,
    )
    return market_open <= now <= market_close


def _seconds_until_market_open() -> float:
    """Seconds until next market open (9:25 AM ET with buffer). Returns 0 if market is open."""
    now = datetime.now(ET)

    if _is_market_hours():
        return 0

    # Next weekday
    target = now.replace(
        hour=MARKET_OPEN_HOUR, minute=MARKET_OPEN_MIN - PRE_MARKET_BUFFER_MIN,
        second=0, microsecond=0,
    )

    if target <= now:
        # Already past today's open — target tomorrow
        target += timedelta(days=1)

    # Skip weekends
    while target.weekday() >= 5:
        target += timedelta(days=1)

    return max(0, (target - now).total_seconds())


def _fetch_latest_bars(client, symbol: str) -> list[dict]:
    """Fetch the most recent 1-min bars (last 5 minutes) for a symbol."""
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame

    end = datetime.now(ET)
    start = end - timedelta(minutes=5)

    try:
        request = StockBarsRequest(
            symbol_or_symbols=symbol,
            timeframe=TimeFrame.Minute,
            start=start,
            end=end,
            feed=os.environ.get("ALPACA_FEED", "sip"),
        )
        response = client.get_stock_bars(request)
        try:
            bars_data = response[symbol]
        except (KeyError, IndexError):
            return []

        return [
            {
                "timestamp": bar.timestamp.timestamp(),
                "open": float(bar.open),
                "high": float(bar.high),
                "low": float(bar.low),
                "close": float(bar.close),
                "volume": float(bar.volume),
                "vwap": float(bar.vwap) if bar.vwap else 0,
                "trade_count": int(bar.trade_count) if bar.trade_count else 0,
            }
            for bar in bars_data
        ]
    except Exception as e:
        logger.debug("Fetch failed for %s: %s", symbol, e)
        return []


def _collector_loop():
    """Main collector loop — runs in a daemon thread."""
    api_key = os.environ.get("ALPACA_API_KEY", "")
    api_secret = os.environ.get("ALPACA_API_SECRET", "")

    if not api_key or not api_secret:
        logger.warning("Passive collector: ALPACA_API_KEY not set, exiting")
        return

    from alpaca.data.historical import StockHistoricalDataClient

    from src.feeds.market_cache import MarketCache
    from src.feeds.passive_intel import get_intel

    client = StockHistoricalDataClient(api_key, api_secret)
    caches = {sym: MarketCache(sym) for sym in SYMBOLS}
    intel = get_intel()

    logger.info("Passive collector started — tracking %s", SYMBOLS)

    # Track last-seen timestamps to avoid reprocessing bars
    last_seen: dict[str, float] = {sym: 0 for sym in SYMBOLS}

    while not _stop_event.is_set():
        if not _is_market_hours():
            wait = _seconds_until_market_open()
            if wait > 0:
                # Cap sleep at 5 minutes so we re-check periodically
                sleep_time = min(wait, 300)
                logger.info(
                    "Passive collector: market closed, sleeping %.0f min (next open in %.0f min)",
                    sleep_time / 60, wait / 60,
                )
                _stop_event.wait(timeout=sleep_time)
                continue

        # Market is open — fetch bars for all symbols
        for sym in SYMBOLS:
            if _stop_event.is_set():
                break

            bars = _fetch_latest_bars(client, sym)
            if bars:
                caches[sym].store_bars(bars, "1Min")

                # Feed new bars to passive intelligence hub
                for bar in bars:
                    if bar["timestamp"] > last_seen[sym]:
                        try:
                            intel.process_bar(sym, bar)
                        except Exception as e:
                            logger.debug("Intel processing failed for %s: %s", sym, e)
                        last_seen[sym] = bar["timestamp"]

            # Brief pause between symbols to stay well under rate limit
            time.sleep(0.3)

        # Resolve pending events/predictions/cascades periodically
        try:
            intel.resolve_events()
        except Exception:
            pass
        try:
            intel.resolve_cascades()
        except Exception:
            pass

        # Wait for next poll cycle
        _stop_event.wait(timeout=POLL_INTERVAL)

    logger.info("Passive collector stopped")


def start_passive_collector():
    """Start the background data collector. Call once at app startup."""
    global _collector_thread

    if _collector_thread is not None and _collector_thread.is_alive():
        logger.warning("Passive collector already running")
        return

    _stop_event.clear()
    _collector_thread = threading.Thread(target=_collector_loop, daemon=True, name="passive-collector")
    _collector_thread.start()
    logger.info("Passive collector thread started")


def stop_passive_collector():
    """Stop the background collector. Call at app shutdown."""
    global _collector_thread
    _stop_event.set()
    if _collector_thread:
        _collector_thread.join(timeout=5)
        _collector_thread = None
    logger.info("Passive collector thread stopped")
