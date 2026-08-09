"""
Local Market Data Cache — SQLite per-ticker storage.

First fetch from Alpaca is slow. Every subsequent read is instant from local disk.
Supports incremental updates — only fetches the gap between cached data and now.

Storage: data/market_data/{SYMBOL}.db

Usage:
    cache = MarketCache("AAPL")
    bars = cache.get_bars("2026-02-01", "2026-03-20", "1Min")
    if not bars:
        # Fetch from API, then:
        cache.store_bars(bars_from_api, "1Min")
"""

import json
import os
import sqlite3
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

DATA_DIR = Path(__file__).parent.parent.parent / "data" / "market_data"

# Track background cache jobs: symbol -> {status, progress, thread}
_cache_jobs: Dict[str, Dict] = {}
_jobs_lock = threading.Lock()


class MarketCache:
    """Per-ticker SQLite cache for historical market data."""

    def __init__(self, symbol: str):
        from src.input_guard import safe_ticker
        self.symbol = safe_ticker(symbol)
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        self.db_path = DATA_DIR / f"{self.symbol}.db"
        self._init_db()

    def _get_conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def _init_db(self):
        conn = self._get_conn()
        try:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS bars (
                    timestamp REAL NOT NULL,
                    timeframe TEXT NOT NULL,
                    open REAL, high REAL, low REAL, close REAL,
                    volume REAL, vwap REAL, trade_count INTEGER,
                    PRIMARY KEY (timestamp, timeframe)
                );
                CREATE INDEX IF NOT EXISTS idx_bars_ts ON bars(timeframe, timestamp);

                CREATE TABLE IF NOT EXISTS trades (
                    timestamp REAL NOT NULL,
                    price REAL NOT NULL,
                    size REAL NOT NULL,
                    exchange TEXT,
                    PRIMARY KEY (timestamp, price, size)
                );
                CREATE INDEX IF NOT EXISTS idx_trades_ts ON trades(timestamp);

                CREATE TABLE IF NOT EXISTS meta (
                    key TEXT PRIMARY KEY,
                    value TEXT
                );
            """)
            conn.commit()
        finally:
            conn.close()

    # ── Bars ─────────────────────────────────────────────────────────

    def store_bars(self, bars: List[Dict], timeframe: str = "1Min"):
        """Store OHLCV bars. Upserts on conflict."""
        if not bars:
            return
        conn = self._get_conn()
        try:
            conn.executemany(
                "INSERT OR REPLACE INTO bars (timestamp, timeframe, open, high, low, close, volume, vwap, trade_count) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [(b['timestamp'], timeframe, b['open'], b['high'], b['low'], b['close'],
                  b.get('volume', 0), b.get('vwap', 0), b.get('trade_count', 0))
                 for b in bars]
            )
            conn.commit()
            self._update_meta(conn, f"bars_{timeframe}_newest", str(max(b['timestamp'] for b in bars)))
            self._update_meta(conn, f"bars_{timeframe}_oldest", str(min(b['timestamp'] for b in bars)))
            self._update_meta(conn, f"bars_{timeframe}_count", str(len(bars)))
        finally:
            conn.close()

    def get_bars(self, start: str, end: str, timeframe: str = "1Min") -> List[Dict]:
        """Get cached bars for a date range. Returns empty list if not cached."""
        start_ts = datetime.strptime(start, "%Y-%m-%d").timestamp()
        end_ts = (datetime.strptime(end, "%Y-%m-%d") + timedelta(days=1)).timestamp()

        conn = self._get_conn()
        try:
            rows = conn.execute(
                "SELECT timestamp, open, high, low, close, volume, vwap, trade_count "
                "FROM bars WHERE timeframe = ? AND timestamp >= ? AND timestamp < ? "
                "ORDER BY timestamp",
                (timeframe, start_ts, end_ts)
            ).fetchall()
        finally:
            conn.close()

        return [
            {'timestamp': r[0], 'open': r[1], 'high': r[2], 'low': r[3],
             'close': r[4], 'volume': r[5], 'vwap': r[6], 'trade_count': r[7]}
            for r in rows
        ]

    def has_bars(self, start: str, end: str, timeframe: str = "1Min") -> bool:
        """Check if we have bars covering this range (at least 80% coverage)."""
        start_ts = datetime.strptime(start, "%Y-%m-%d").timestamp()
        end_ts = (datetime.strptime(end, "%Y-%m-%d") + timedelta(days=1)).timestamp()

        conn = self._get_conn()
        try:
            count = conn.execute(
                "SELECT COUNT(*) FROM bars WHERE timeframe = ? AND timestamp >= ? AND timestamp < ?",
                (timeframe, start_ts, end_ts)
            ).fetchone()[0]
        finally:
            conn.close()

        # Rough estimate: ~390 bars per trading day for 1Min
        days = max(1, (datetime.strptime(end, "%Y-%m-%d") - datetime.strptime(start, "%Y-%m-%d")).days)
        trading_days = days * 5 / 7  # rough weekday estimate
        expected = trading_days * 390 if timeframe == "1Min" else trading_days * 78
        return count >= expected * 0.8

    def get_bar_range(self, timeframe: str = "1Min") -> Tuple[Optional[str], Optional[str]]:
        """Get the date range of cached bars."""
        conn = self._get_conn()
        try:
            row = conn.execute(
                "SELECT MIN(timestamp), MAX(timestamp) FROM bars WHERE timeframe = ?",
                (timeframe,)
            ).fetchone()
        finally:
            conn.close()

        if not row or row[0] is None:
            return None, None
        return (
            datetime.fromtimestamp(row[0]).strftime("%Y-%m-%d"),
            datetime.fromtimestamp(row[1]).strftime("%Y-%m-%d"),
        )

    # ── Trades ───────────────────────────────────────────────────────

    def store_trades(self, trades: List[Dict]):
        """Store individual trades."""
        if not trades:
            return
        conn = self._get_conn()
        try:
            conn.executemany(
                "INSERT OR IGNORE INTO trades (timestamp, price, size, exchange) VALUES (?, ?, ?, ?)",
                [(t['timestamp'], t['price'], t['size'], t.get('exchange', ''))
                 for t in trades]
            )
            conn.commit()
        finally:
            conn.close()

    def get_trades(self, start: str, end: str) -> List[Dict]:
        """Get cached trades for a date range."""
        start_ts = datetime.strptime(start, "%Y-%m-%d").timestamp()
        end_ts = (datetime.strptime(end, "%Y-%m-%d") + timedelta(days=1)).timestamp()

        conn = self._get_conn()
        try:
            rows = conn.execute(
                "SELECT timestamp, price, size, exchange FROM trades "
                "WHERE timestamp >= ? AND timestamp < ? ORDER BY timestamp",
                (start_ts, end_ts)
            ).fetchall()
        finally:
            conn.close()

        return [{'timestamp': r[0], 'price': r[1], 'size': r[2], 'exchange': r[3]} for r in rows]

    # ── Meta / Status ────────────────────────────────────────────────

    def _update_meta(self, conn, key: str, value: str):
        conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (key, value))
        conn.commit()

    def get_status(self) -> Dict:
        """Get cache status for this ticker."""
        conn = self._get_conn()
        try:
            bar_count = conn.execute("SELECT COUNT(*) FROM bars").fetchone()[0]
            trade_count = conn.execute("SELECT COUNT(*) FROM trades").fetchone()[0]

            oldest_bar = conn.execute("SELECT MIN(timestamp) FROM bars").fetchone()[0]
            newest_bar = conn.execute("SELECT MAX(timestamp) FROM bars").fetchone()[0]
        finally:
            conn.close()

        with _jobs_lock:
            job = _cache_jobs.get(self.symbol, {})

        return {
            "symbol": self.symbol,
            "cached": bar_count > 0,
            "bars_count": bar_count,
            "trades_count": trade_count,
            "oldest": datetime.fromtimestamp(oldest_bar).strftime("%Y-%m-%d") if oldest_bar else None,
            "newest": datetime.fromtimestamp(newest_bar).strftime("%Y-%m-%d") if newest_bar else None,
            "caching": job.get("status") == "running",
            "progress": job.get("progress", 0),
            "db_size_mb": round(self.db_path.stat().st_size / 1024 / 1024, 2) if self.db_path.exists() else 0,
        }


# ── Background Cache Jobs ────────────────────────────────────────────

def start_cache_job(symbol: str, days: int = 90):
    """Start a background job to cache historical data for a ticker."""
    symbol = symbol.upper()

    with _jobs_lock:
        existing = _cache_jobs.get(symbol, {})
        if existing.get("status") == "running":
            return  # Already caching

        _cache_jobs[symbol] = {"status": "running", "progress": 0, "started": time.time()}

    def run():
        try:
            _fetch_and_cache(symbol, days)
            with _jobs_lock:
                _cache_jobs[symbol] = {"status": "done", "progress": 100, "completed": time.time()}
        except Exception as e:
            with _jobs_lock:
                _cache_jobs[symbol] = {"status": "error", "progress": 0, "error": str(e)}

    t = threading.Thread(target=run, daemon=True)
    t.start()


def _fetch_and_cache(symbol: str, days: int = 90):
    """Fetch bars from Alpaca and store in cache. Updates progress."""
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame

    api_key = os.environ.get("ALPACA_API_KEY", "")
    api_secret = os.environ.get("ALPACA_API_SECRET", "")
    if not api_key:
        raise ValueError("ALPACA_API_KEY not set")

    client = StockHistoricalDataClient(api_key, api_secret)
    cache = MarketCache(symbol)

    # Check what we already have
    oldest_cached, newest_cached = cache.get_bar_range("1Min")
    end = datetime.now()
    start = end - timedelta(days=days)

    # If we have cached data, only fetch the gap
    if newest_cached:
        newest_dt = datetime.strptime(newest_cached, "%Y-%m-%d")
        if newest_dt >= end - timedelta(days=1):
            # Cache is fresh
            with _jobs_lock:
                _cache_jobs[symbol] = {"status": "done", "progress": 100}
            return
        start = newest_dt + timedelta(days=1)

    # Fetch in weekly chunks to show progress and avoid API timeouts
    total_days = (end - start).days
    if total_days <= 0:
        with _jobs_lock:
            _cache_jobs[symbol] = {"status": "done", "progress": 100}
        return

    chunk_days = 7
    cursor = start
    fetched_total = 0

    while cursor < end:
        chunk_end = min(cursor + timedelta(days=chunk_days), end)

        try:
            request = StockBarsRequest(
                symbol_or_symbols=symbol,
                timeframe=TimeFrame.Minute,
                start=cursor,
                end=chunk_end,
                feed="sip",
            )
            response = client.get_stock_bars(request)
            try:
                bars_data = response[symbol]
            except (KeyError, IndexError):
                bars_data = []

            bars = []
            for bar in bars_data:
                bars.append({
                    'timestamp': bar.timestamp.timestamp(),
                    'open': float(bar.open),
                    'high': float(bar.high),
                    'low': float(bar.low),
                    'close': float(bar.close),
                    'volume': float(bar.volume),
                    'vwap': float(bar.vwap) if bar.vwap else 0,
                    'trade_count': int(bar.trade_count) if bar.trade_count else 0,
                })

            if bars:
                cache.store_bars(bars, "1Min")
                fetched_total += len(bars)

        except Exception as e:
            print(f"  Cache fetch {symbol} {cursor.strftime('%Y-%m-%d')}-{chunk_end.strftime('%Y-%m-%d')}: {e}")

        # Update progress
        elapsed_days = (chunk_end - start).days
        progress = min(99, int(elapsed_days / max(total_days, 1) * 100))
        with _jobs_lock:
            _cache_jobs[symbol]["progress"] = progress

        cursor = chunk_end
        time.sleep(0.5)  # Rate limit courtesy

    print(f"  Cached {fetched_total} bars for {symbol} ({start.strftime('%Y-%m-%d')} to {end.strftime('%Y-%m-%d')})")


def get_cache_status(symbol: str = "") -> Dict:
    """Get cache status. If symbol given, return that ticker. Otherwise return all."""
    if symbol:
        cache = MarketCache(symbol.upper())
        return cache.get_status()

    # All cached tickers
    results = []
    if DATA_DIR.exists():
        for db_file in sorted(DATA_DIR.glob("*.db")):
            sym = db_file.stem.upper()
            cache = MarketCache(sym)
            results.append(cache.get_status())
    return {"tickers": results, "total": len(results)}


def get_job_status(symbol: str) -> Dict:
    """Get background cache job status."""
    with _jobs_lock:
        return dict(_cache_jobs.get(symbol.upper(), {"status": "none"}))
