"""
Hit-Rate Tracker — measures whether our alerts actually work.

When an alert fires, we record the ticker, direction, and entry price.
Periodically we check: did the price move in the predicted direction?

Checks at 1h, 4h, and 1d horizons. A move of >0.3% in the predicted
direction counts as "correct." This gives us a feedback loop to know
which alert types are actually useful.

Storage: SQLite at data/alert_outcomes.db
"""

import json
import sqlite3
import time
from pathlib import Path

DB_PATH = Path(__file__).parent.parent.parent / "data" / "alert_outcomes.db"

THRESHOLD_PCT = 0.3  # percent move required to count as correct/wrong

HORIZON_1H = 3600
HORIZON_4H = 14400
HORIZON_1D = 86400


def _get_db() -> sqlite3.Connection:
    """Create/get DB at data/alert_outcomes.db."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS alert_outcomes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ticker TEXT NOT NULL,
            alert_type TEXT NOT NULL,
            direction TEXT NOT NULL,
            entry_price REAL NOT NULL,
            price_1h REAL,
            price_4h REAL,
            price_1d REAL,
            outcome_1h TEXT DEFAULT 'pending',
            outcome_4h TEXT DEFAULT 'pending',
            outcome_1d TEXT DEFAULT 'pending',
            fired_at REAL NOT NULL,
            resolved_1h_at REAL,
            resolved_4h_at REAL,
            resolved_1d_at REAL,
            metadata TEXT
        )
    """)
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_ticker_fired
        ON alert_outcomes (ticker, fired_at)
    """)
    conn.commit()
    return conn


def record_alert(
    ticker: str,
    alert_type: str,
    direction: str,
    entry_price: float,
    metadata: dict = None,
):
    """Insert a new alert outcome row."""
    conn = _get_db()
    try:
        conn.execute(
            """
            INSERT INTO alert_outcomes (ticker, alert_type, direction, entry_price, fired_at, metadata)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                ticker.upper(),
                alert_type,
                direction.upper(),
                entry_price,
                time.time(),
                json.dumps(metadata) if metadata else None,
            ),
        )
        conn.commit()
    finally:
        conn.close()


def _classify_outcome(entry_price: float, current_price: float, direction: str) -> str:
    """Classify whether the price move matches the predicted direction."""
    if entry_price == 0:
        return "flat"
    pct_move = ((current_price - entry_price) / entry_price) * 100
    if direction == "LONG":
        if pct_move > THRESHOLD_PCT:
            return "correct"
        elif pct_move < -THRESHOLD_PCT:
            return "wrong"
    elif direction == "SHORT":
        if pct_move < -THRESHOLD_PCT:
            return "correct"
        elif pct_move > THRESHOLD_PCT:
            return "wrong"
    return "flat"


def _default_price_fetcher(ticker: str) -> float | None:
    """Fetch current price via yfinance. Returns None on failure."""
    try:
        import yfinance as yf

        t = yf.Ticker(ticker)
        data = t.history(period="1d")
        if data.empty:
            return None
        return float(data["Close"].iloc[-1])
    except Exception:
        return None


def resolve_pending(price_fetcher: callable = None):
    """Find all pending outcomes whose time has elapsed and resolve them."""
    if price_fetcher is None:
        price_fetcher = _default_price_fetcher

    conn = _get_db()
    try:
        now = time.time()
        rows = conn.execute(
            """
            SELECT id, ticker, direction, entry_price, fired_at,
                   outcome_1h, outcome_4h, outcome_1d
            FROM alert_outcomes
            WHERE outcome_1h = 'pending' OR outcome_4h = 'pending' OR outcome_1d = 'pending'
            """
        ).fetchall()

        # Group by ticker to minimize price fetches
        ticker_prices: dict[str, float | None] = {}

        for row in rows:
            ticker = row["ticker"]
            fired_at = row["fired_at"]
            direction = row["direction"]
            entry_price = row["entry_price"]
            row_id = row["id"]

            updates = {}

            # Check which horizons are ready to resolve
            horizons = [
                ("1h", HORIZON_1H, row["outcome_1h"]),
                ("4h", HORIZON_4H, row["outcome_4h"]),
                ("1d", HORIZON_1D, row["outcome_1d"]),
            ]

            needs_price = False
            for suffix, seconds, current_outcome in horizons:
                if current_outcome == "pending" and now >= fired_at + seconds:
                    needs_price = True
                    break

            if not needs_price:
                continue

            # Fetch price once per ticker
            if ticker not in ticker_prices:
                ticker_prices[ticker] = price_fetcher(ticker)

            price = ticker_prices[ticker]
            if price is None:
                continue

            for suffix, seconds, current_outcome in horizons:
                if current_outcome == "pending" and now >= fired_at + seconds:
                    outcome = _classify_outcome(entry_price, price, direction)
                    updates[f"price_{suffix}"] = price
                    updates[f"outcome_{suffix}"] = outcome
                    updates[f"resolved_{suffix}_at"] = now

            if updates:
                set_clause = ", ".join(f"{k} = ?" for k in updates)
                values = list(updates.values()) + [row_id]
                conn.execute(
                    f"UPDATE alert_outcomes SET {set_clause} WHERE id = ?",
                    values,
                )

        conn.commit()
    finally:
        conn.close()


def get_hit_rate(alert_type: str = None, days: int = 30) -> dict:
    """Return hit-rate statistics for alerts within the given time window."""
    conn = _get_db()
    try:
        cutoff = time.time() - (days * 86400)
        if alert_type:
            rows = conn.execute(
                "SELECT * FROM alert_outcomes WHERE fired_at >= ? AND alert_type = ?",
                (cutoff, alert_type),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM alert_outcomes WHERE fired_at >= ?",
                (cutoff,),
            ).fetchall()

        total = len(rows)

        # Count outcomes per horizon
        accuracy = {}
        for suffix in ("1h", "4h", "1d"):
            key = f"outcome_{suffix}"
            correct = sum(1 for r in rows if r[key] == "correct")
            wrong = sum(1 for r in rows if r[key] == "wrong")
            flat = sum(1 for r in rows if r[key] == "flat")
            denom = correct + wrong
            accuracy[f"accuracy_{suffix}"] = {
                "correct": correct,
                "wrong": wrong,
                "flat": flat,
                "rate": round(correct / denom, 4) if denom > 0 else 0,
            }

        # Pending = any row with at least one pending horizon
        pending = sum(
            1 for r in rows
            if r["outcome_1h"] == "pending"
            or r["outcome_4h"] == "pending"
            or r["outcome_1d"] == "pending"
        )
        resolved = total - pending

        # Breakdown by alert type
        by_type: dict[str, dict] = {}
        type_groups: dict[str, list] = {}
        for r in rows:
            t = r["alert_type"]
            type_groups.setdefault(t, []).append(r)

        for t, group in type_groups.items():
            correct_1d = sum(1 for r in group if r["outcome_1d"] == "correct")
            wrong_1d = sum(1 for r in group if r["outcome_1d"] == "wrong")
            denom = correct_1d + wrong_1d
            by_type[t] = {
                "total": len(group),
                "rate_1d": round(correct_1d / denom, 4) if denom > 0 else 0,
            }

        return {
            "total_alerts": total,
            "resolved": resolved,
            "pending": pending,
            **accuracy,
            "by_type": by_type,
            "days_covered": days,
            "sufficient_data": resolved >= 15,
        }
    finally:
        conn.close()


def cleanup_old(days: int = 90):
    """Delete rows older than N days."""
    conn = _get_db()
    try:
        cutoff = time.time() - (days * 86400)
        conn.execute("DELETE FROM alert_outcomes WHERE fired_at < ?", (cutoff,))
        conn.commit()
    finally:
        conn.close()
