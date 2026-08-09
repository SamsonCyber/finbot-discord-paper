"""
Portfolio Position Tracker — SQLite-backed with live P&L

Tracks per-user stock positions with average cost basis.
Fetches current prices via yfinance (threaded) with a 60-second cache
to avoid hammering the API on repeated calls.

Usage:
    pt = PortfolioTracker()
    pt.add_position("user1", "AAPL", 10, 185.50)
    positions = pt.get_positions("user1")
    summary = pt.get_summary("user1")

Table schema:
    positions (
        user_id   TEXT,
        symbol    TEXT,
        shares    REAL,
        avg_price REAL,
        added_at  TEXT,
        PRIMARY KEY (user_id, symbol)
    )
"""

from __future__ import annotations

import logging
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

log = logging.getLogger("portfolio-tracker")

# Shared thread pool for yfinance calls (yfinance is sync/blocking)
_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="yf")

# Price cache: symbol → (price, timestamp)
_price_cache: dict[str, tuple[float, float]] = {}
_CACHE_TTL = 60.0  # seconds


def _fetch_price_yf(symbol: str) -> Optional[float]:
    """Fetch current price via yfinance. Runs in thread pool."""
    try:
        import yfinance as yf
        ticker = yf.Ticker(symbol)
        info = ticker.fast_info
        price = getattr(info, "last_price", None)
        if price is None:
            # Fallback: try history
            hist = ticker.history(period="1d")
            if not hist.empty:
                price = float(hist["Close"].iloc[-1])
        return float(price) if price else None
    except Exception as e:
        log.debug("yfinance price fetch failed for %s: %s", symbol, e)
        return None


def _get_cached_price(symbol: str) -> Optional[float]:
    """Return cached price if fresh, else fetch and cache."""
    symbol = symbol.upper()
    now = time.time()

    cached = _price_cache.get(symbol)
    if cached and (now - cached[1]) < _CACHE_TTL:
        return cached[0]

    price = _fetch_price_yf(symbol)
    if price is not None:
        _price_cache[symbol] = (price, now)
    return price


def _get_prices_batch(symbols: list[str]) -> dict[str, Optional[float]]:
    """Fetch prices for multiple symbols, using cache where possible."""
    results: dict[str, Optional[float]] = {}
    to_fetch: list[str] = []
    now = time.time()

    for sym in symbols:
        sym = sym.upper()
        cached = _price_cache.get(sym)
        if cached and (now - cached[1]) < _CACHE_TTL:
            results[sym] = cached[0]
        else:
            to_fetch.append(sym)

    if to_fetch:
        # Fetch uncached symbols in parallel threads
        futures = {sym: _executor.submit(_fetch_price_yf, sym) for sym in to_fetch}
        for sym, fut in futures.items():
            try:
                price = fut.result(timeout=15)
                if price is not None:
                    _price_cache[sym] = (price, time.time())
                results[sym] = price
            except Exception:
                results[sym] = None

    return results


class PortfolioTracker:
    """Per-user portfolio tracker with SQLite persistence and live pricing.

    Positions are keyed on (user_id, symbol). Adding shares to an existing
    position averages the cost basis. Removing shares reduces quantity
    (or closes the position entirely if shares=None or shares >= held).
    """

    def __init__(self, db_path: str = "data/portfolio.db"):
        db = Path(db_path)
        db.parent.mkdir(parents=True, exist_ok=True)

        self.db_path = str(db)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_db()

    def _init_db(self):
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS positions (
                user_id   TEXT    NOT NULL,
                symbol    TEXT    NOT NULL,
                shares    REAL    NOT NULL,
                avg_price REAL    NOT NULL,
                added_at  TEXT    NOT NULL,
                PRIMARY KEY (user_id, symbol)
            )
        """)
        self._conn.commit()

    # ── Mutations ────────────────────────────────────────────────────────

    def add_position(self, user_id: str, symbol: str, shares: float, avg_price: float):
        """Add shares or average into an existing position.

        If the user already holds `symbol`, the new cost basis is the
        weighted average of old and new shares.
        """
        symbol = symbol.upper()
        if shares <= 0 or avg_price <= 0:
            raise ValueError("shares and avg_price must be positive")

        row = self._conn.execute(
            "SELECT shares, avg_price FROM positions WHERE user_id = ? AND symbol = ?",
            (user_id, symbol),
        ).fetchone()

        if row:
            old_shares = row["shares"]
            old_avg = row["avg_price"]
            total_shares = old_shares + shares
            new_avg = ((old_shares * old_avg) + (shares * avg_price)) / total_shares

            self._conn.execute(
                "UPDATE positions SET shares = ?, avg_price = ? WHERE user_id = ? AND symbol = ?",
                (total_shares, new_avg, user_id, symbol),
            )
        else:
            now = datetime.now(timezone.utc).isoformat()
            self._conn.execute(
                "INSERT INTO positions (user_id, symbol, shares, avg_price, added_at) VALUES (?, ?, ?, ?, ?)",
                (user_id, symbol, shares, avg_price, now),
            )

        self._conn.commit()
        log.info("Added %s x %.2f @ %.2f for user %s", symbol, shares, avg_price, user_id)

    def remove_position(self, user_id: str, symbol: str, shares: Optional[float] = None):
        """Remove shares from a position. If shares is None or >= held, close entirely."""
        symbol = symbol.upper()

        row = self._conn.execute(
            "SELECT shares FROM positions WHERE user_id = ? AND symbol = ?",
            (user_id, symbol),
        ).fetchone()

        if not row:
            log.warning("No position found for %s / %s", user_id, symbol)
            return

        held = row["shares"]

        if shares is None or shares >= held:
            self._conn.execute(
                "DELETE FROM positions WHERE user_id = ? AND symbol = ?",
                (user_id, symbol),
            )
            log.info("Closed %s position for user %s (%.2f shares)", symbol, user_id, held)
        else:
            remaining = held - shares
            self._conn.execute(
                "UPDATE positions SET shares = ? WHERE user_id = ? AND symbol = ?",
                (remaining, user_id, symbol),
            )
            log.info("Removed %.2f of %s for user %s (%.2f remaining)", shares, symbol, user_id, remaining)

        self._conn.commit()

    # ── Queries ──────────────────────────────────────────────────────────

    def get_positions(self, user_id: str) -> list[dict]:
        """Return all positions for a user with live P&L and allocation %.

        Each position dict:
            symbol, shares, avg_price, current_price, market_value,
            pnl_dollars, pnl_pct, allocation_pct, added_at
        """
        rows = self._conn.execute(
            "SELECT symbol, shares, avg_price, added_at FROM positions WHERE user_id = ?",
            (user_id,),
        ).fetchall()

        if not rows:
            return []

        symbols = [r["symbol"] for r in rows]
        prices = _get_prices_batch(symbols)

        positions = []
        total_value = 0.0

        for row in rows:
            sym = row["symbol"]
            shares = row["shares"]
            avg = row["avg_price"]
            current = prices.get(sym)
            mv = shares * current if current else 0.0
            total_value += mv

            positions.append({
                "symbol": sym,
                "shares": shares,
                "avg_price": avg,
                "current_price": current,
                "market_value": mv,
                "pnl_dollars": (current - avg) * shares if current else None,
                "pnl_pct": ((current - avg) / avg) * 100 if current and avg > 0 else None,
                "allocation_pct": 0.0,  # filled in below
                "added_at": row["added_at"],
            })

        # Compute allocation percentages
        if total_value > 0:
            for p in positions:
                p["allocation_pct"] = round((p["market_value"] / total_value) * 100, 2)

        return positions

    def get_summary(self, user_id: str) -> dict:
        """Return portfolio summary: total value, total P&L, best/worst."""
        positions = self.get_positions(user_id)

        if not positions:
            return {
                "total_value": 0.0,
                "total_pnl_dollars": 0.0,
                "total_pnl_pct": 0.0,
                "best_performer": None,
                "worst_performer": None,
                "position_count": 0,
            }

        total_value = sum(p["market_value"] for p in positions)
        total_cost = sum(p["shares"] * p["avg_price"] for p in positions)
        total_pnl = total_value - total_cost

        # Filter positions that have valid P&L for ranking
        with_pnl = [p for p in positions if p["pnl_pct"] is not None]

        best = max(with_pnl, key=lambda p: p["pnl_pct"]) if with_pnl else None
        worst = min(with_pnl, key=lambda p: p["pnl_pct"]) if with_pnl else None

        return {
            "total_value": round(total_value, 2),
            "total_pnl_dollars": round(total_pnl, 2),
            "total_pnl_pct": round((total_pnl / total_cost) * 100, 2) if total_cost > 0 else 0.0,
            "best_performer": {"symbol": best["symbol"], "pnl_pct": best["pnl_pct"]} if best else None,
            "worst_performer": {"symbol": worst["symbol"], "pnl_pct": worst["pnl_pct"]} if worst else None,
            "position_count": len(positions),
        }

    def get_all_symbols(self) -> list[str]:
        """Return unique symbols across all users (for watchlist integration)."""
        rows = self._conn.execute("SELECT DISTINCT symbol FROM positions").fetchall()
        return [r["symbol"] for r in rows]
