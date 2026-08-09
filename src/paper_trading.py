"""
Paper Trading Engine — Simulated execution with real market data.

Each beta tester gets an initial allocation (default $100,000). Positions are
tracked in SQLite with full P&L, entry/exit signals, and trade history.

Supports:
- Market orders (fill at current mid)
- Limit orders (fill when price crosses)
- Stop orders (trigger + fill)
- Position sizing (% of portfolio or fixed shares)
- P&L tracking (realized + unrealized)
- Portfolio summary pushed to dashboard via WebSocket

Integrates with the signal engine: positions carry the signal state at entry
so you can see "I entered because VPIN was 0.3 and signal score was 8.2"
and evaluate whether exit signals align.
"""

import json
import logging
import sqlite3
import threading
import time
from dataclasses import dataclass, field, asdict
from enum import Enum
from pathlib import Path
from typing import Optional

log = logging.getLogger("paper-trading")

DB_PATH = Path("data/paper_trading.db")
DB_PATH.parent.mkdir(parents=True, exist_ok=True)

# Beta tester initial allocation
BETA_INITIAL_BALANCE = 100_000.00

_local = threading.local()
_db_lock = threading.Lock()


def set_db_path(path) -> None:
    """Point paper trading at a temp DB (tests). Resets thread-local connection."""
    global DB_PATH
    DB_PATH = Path(path)
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(_local, "conn") and _local.conn is not None:
        try:
            _local.conn.close()
        except Exception:
            pass
        _local.conn = None
    init_db()


def _get_conn() -> sqlite3.Connection:
    if not hasattr(_local, 'conn') or _local.conn is None:
        _local.conn = sqlite3.connect(str(DB_PATH), timeout=10)
        _local.conn.execute("PRAGMA journal_mode=WAL")
        _local.conn.execute("PRAGMA synchronous=NORMAL")
        _local.conn.row_factory = sqlite3.Row
    return _local.conn


def init_db():
    conn = _get_conn()
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS portfolios (
            user_id INTEGER PRIMARY KEY,
            cash REAL NOT NULL DEFAULT 100000.0,
            initial_balance REAL NOT NULL DEFAULT 100000.0,
            created_at REAL NOT NULL
        );

        CREATE TABLE IF NOT EXISTS positions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            symbol TEXT NOT NULL,
            side TEXT NOT NULL,           -- 'long' or 'short'
            qty REAL NOT NULL,
            entry_price REAL NOT NULL,
            entry_time REAL NOT NULL,
            current_price REAL DEFAULT 0,
            unrealized_pnl REAL DEFAULT 0,
            status TEXT NOT NULL DEFAULT 'open',  -- 'open' or 'closed'
            exit_price REAL,
            exit_time REAL,
            realized_pnl REAL DEFAULT 0,
            -- Signal state at entry (for post-trade analysis)
            entry_signal_score REAL,
            entry_signal_direction TEXT,
            entry_vpin REAL,
            entry_gex_regime TEXT,
            entry_notes TEXT,
            FOREIGN KEY (user_id) REFERENCES portfolios(user_id)
        );

        CREATE TABLE IF NOT EXISTS orders (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            symbol TEXT NOT NULL,
            side TEXT NOT NULL,           -- 'buy' or 'sell'
            order_type TEXT NOT NULL,     -- 'market', 'limit', 'stop'
            qty REAL NOT NULL,
            limit_price REAL,
            stop_price REAL,
            status TEXT NOT NULL DEFAULT 'pending',  -- 'pending', 'filled', 'cancelled'
            filled_price REAL,
            filled_at REAL,
            created_at REAL NOT NULL,
            signal_snapshot TEXT,         -- JSON of signal state when order was placed
            FOREIGN KEY (user_id) REFERENCES portfolios(user_id)
        );

        CREATE TABLE IF NOT EXISTS trade_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            symbol TEXT NOT NULL,
            side TEXT NOT NULL,
            qty REAL NOT NULL,
            price REAL NOT NULL,
            pnl REAL DEFAULT 0,
            timestamp REAL NOT NULL,
            signal_score REAL,
            notes TEXT
        );

        CREATE INDEX IF NOT EXISTS idx_positions_user ON positions(user_id, status);
        CREATE INDEX IF NOT EXISTS idx_orders_user ON orders(user_id, status);
        CREATE INDEX IF NOT EXISTS idx_history_user ON trade_history(user_id);
    """)
    conn.commit()


# Call on import
init_db()


class PaperTrader:
    """Paper trading engine for a single user."""

    def __init__(self, user_id: int):
        self.user_id = user_id
        self._ensure_portfolio()

    def _ensure_portfolio(self):
        conn = _get_conn()
        row = conn.execute(
            "SELECT user_id FROM portfolios WHERE user_id = ?",
            (self.user_id,)
        ).fetchone()
        if not row:
            conn.execute(
                "INSERT INTO portfolios (user_id, cash, initial_balance, created_at) "
                "VALUES (?, ?, ?, ?)",
                (self.user_id, BETA_INITIAL_BALANCE, BETA_INITIAL_BALANCE, time.time())
            )
            conn.commit()
            log.info("Created paper portfolio for user %d: $%.2f", self.user_id, BETA_INITIAL_BALANCE)

    def get_portfolio(self) -> dict:
        conn = _get_conn()
        portfolio = conn.execute(
            "SELECT * FROM portfolios WHERE user_id = ?", (self.user_id,)
        ).fetchone()

        positions = conn.execute(
            "SELECT * FROM positions WHERE user_id = ? AND status = 'open'",
            (self.user_id,)
        ).fetchall()

        total_unrealized = sum(p["unrealized_pnl"] for p in positions)
        total_invested = sum(p["qty"] * p["entry_price"] for p in positions)

        # Realized P&L from trade history
        realized = conn.execute(
            "SELECT COALESCE(SUM(pnl), 0) as total FROM trade_history WHERE user_id = ?",
            (self.user_id,)
        ).fetchone()

        cash = portfolio["cash"]
        equity = cash + total_invested + total_unrealized

        return {
            "user_id": self.user_id,
            "cash": round(cash, 2),
            "equity": round(equity, 2),
            "initial_balance": portfolio["initial_balance"],
            "total_return_pct": round((equity / portfolio["initial_balance"] - 1) * 100, 2),
            "realized_pnl": round(realized["total"], 2),
            "unrealized_pnl": round(total_unrealized, 2),
            "positions": [dict(p) for p in positions],
            "position_count": len(positions),
        }

    def _open_qty(self, conn: sqlite3.Connection, symbol: str) -> float:
        row = conn.execute(
            "SELECT COALESCE(SUM(qty), 0) AS q FROM positions "
            "WHERE user_id = ? AND symbol = ? AND status = 'open'",
            (self.user_id, symbol),
        ).fetchone()
        return float(row["q"] if row else 0)

    def place_order(
        self,
        symbol: str,
        side: str,
        qty: float,
        order_type: str = "market",
        limit_price: float = None,
        stop_price: float = None,
        current_price: float = None,
        signal_snapshot: dict = None,
    ) -> dict:
        """Place a paper order. Market orders fill immediately."""
        with _db_lock:
            conn = _get_conn()

            symbol = symbol.upper()
            side = side.lower()
            order_type = order_type.lower()

            if side not in ("buy", "sell"):
                return {"error": "side must be 'buy' or 'sell'"}
            if qty <= 0:
                return {"error": "qty must be positive"}

            # Check buying power for buys
            if side == "buy" and order_type == "market":
                if not current_price or current_price <= 0:
                    return {"error": "current_price required for market buy"}
                portfolio = conn.execute(
                    "SELECT cash FROM portfolios WHERE user_id = ?", (self.user_id,)
                ).fetchone()
                cost = qty * float(current_price)
                if cost > portfolio["cash"] + 1e-9:
                    return {
                        "error": (
                            f"Insufficient cash: need ${cost:.2f}, "
                            f"have ${portfolio['cash']:.2f}"
                        )
                    }

            # Check total open qty across lots for sells
            if side == "sell":
                open_qty = self._open_qty(conn, symbol)
                if open_qty <= 0:
                    return {"error": f"No open position in {symbol}"}
                if qty > open_qty + 1e-9:
                    return {"error": f"Position only has {open_qty} shares"}

            signal_json = json.dumps(signal_snapshot) if signal_snapshot else None

            order_id = conn.execute(
                "INSERT INTO orders (user_id, symbol, side, order_type, qty, limit_price, stop_price, "
                "status, created_at, signal_snapshot) VALUES (?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?)",
                (self.user_id, symbol, side, order_type, qty, limit_price, stop_price,
                 time.time(), signal_json)
            ).lastrowid
            conn.commit()

            # Market orders fill immediately
            if order_type == "market" and current_price:
                return self._fill_order(
                    order_id, float(current_price), signal_snapshot, _locked=True
                )

            return {"order_id": order_id, "status": "pending", "type": order_type}

    def _fill_order(
        self,
        order_id: int,
        fill_price: float,
        signal_snapshot: dict = None,
        *,
        _locked: bool = False,
    ) -> dict:
        def _do() -> dict:
            conn = _get_conn()
            order = conn.execute("SELECT * FROM orders WHERE id = ?", (order_id,)).fetchone()
            if not order:
                return {"error": "Order not found"}
            if order["status"] == "filled":
                return {
                    "order_id": order_id,
                    "status": "filled",
                    "symbol": order["symbol"],
                    "side": order["side"],
                    "qty": order["qty"],
                    "price": order["filled_price"] or fill_price,
                }

            now = time.time()
            symbol = order["symbol"]
            side = order["side"]
            qty = float(order["qty"])
            fill_price_f = float(fill_price)
            snap = signal_snapshot or {}

            if side == "buy":
                cost = qty * fill_price_f
                portfolio = conn.execute(
                    "SELECT cash FROM portfolios WHERE user_id = ?", (self.user_id,)
                ).fetchone()
                cash = float(portfolio["cash"]) if portfolio else 0.0
                if cost > cash + 1e-9:
                    conn.execute(
                        "UPDATE orders SET status = 'cancelled' WHERE id = ?",
                        (order_id,),
                    )
                    conn.commit()
                    return {
                        "error": (
                            f"Insufficient cash at fill: need ${cost:.2f}, have ${cash:.2f}"
                        )
                    }

                conn.execute(
                    "UPDATE portfolios SET cash = cash - ? WHERE user_id = ?",
                    (cost, self.user_id),
                )
                # Merge into single open lot (avg price) when one already exists
                existing = conn.execute(
                    "SELECT * FROM positions WHERE user_id = ? AND symbol = ? "
                    "AND status = 'open' ORDER BY entry_time ASC LIMIT 1",
                    (self.user_id, symbol),
                ).fetchone()
                if existing:
                    old_qty = float(existing["qty"])
                    old_px = float(existing["entry_price"])
                    new_qty = old_qty + qty
                    avg_px = (old_qty * old_px + qty * fill_price_f) / new_qty
                    conn.execute(
                        "UPDATE positions SET qty = ?, entry_price = ?, current_price = ? "
                        "WHERE id = ?",
                        (new_qty, avg_px, fill_price_f, existing["id"]),
                    )
                else:
                    conn.execute(
                        "INSERT INTO positions (user_id, symbol, side, qty, entry_price, entry_time, "
                        "current_price, status, entry_signal_score, entry_signal_direction, "
                        "entry_vpin, entry_gex_regime) VALUES (?, ?, 'long', ?, ?, ?, ?, 'open', ?, ?, ?, ?)",
                        (
                            self.user_id,
                            symbol,
                            qty,
                            fill_price_f,
                            now,
                            fill_price_f,
                            snap.get("signal_score"),
                            snap.get("signal_direction"),
                            snap.get("vpin"),
                            snap.get("gex_regime"),
                        ),
                    )
                conn.execute(
                    "INSERT INTO trade_history (user_id, symbol, side, qty, price, pnl, timestamp, signal_score) "
                    "VALUES (?, ?, 'buy', ?, ?, 0, ?, ?)",
                    (self.user_id, symbol, qty, fill_price_f, now, snap.get("signal_score")),
                )

            elif side == "sell":
                open_qty = self._open_qty(conn, symbol)
                if qty > open_qty + 1e-9:
                    conn.execute(
                        "UPDATE orders SET status = 'cancelled' WHERE id = ?",
                        (order_id,),
                    )
                    conn.commit()
                    return {"error": f"Position only has {open_qty} shares at fill"}

                remaining = qty
                total_pnl = 0.0
                lots = conn.execute(
                    "SELECT * FROM positions WHERE user_id = ? AND symbol = ? AND status = 'open' "
                    "ORDER BY entry_time ASC",
                    (self.user_id, symbol),
                ).fetchall()
                for pos in lots:
                    if remaining <= 1e-12:
                        break
                    lot_qty = float(pos["qty"])
                    take = min(lot_qty, remaining)
                    lot_pnl = (fill_price_f - float(pos["entry_price"])) * take
                    total_pnl += lot_pnl
                    if take + 1e-12 >= lot_qty:
                        conn.execute(
                            "UPDATE positions SET status = 'closed', exit_price = ?, "
                            "exit_time = ?, realized_pnl = ?, qty = 0 WHERE id = ?",
                            (fill_price_f, now, lot_pnl, pos["id"]),
                        )
                    else:
                        conn.execute(
                            "UPDATE positions SET qty = qty - ? WHERE id = ?",
                            (take, pos["id"]),
                        )
                    remaining -= take

                proceeds = qty * fill_price_f
                conn.execute(
                    "UPDATE portfolios SET cash = cash + ? WHERE user_id = ?",
                    (proceeds, self.user_id),
                )
                conn.execute(
                    "INSERT INTO trade_history (user_id, symbol, side, qty, price, pnl, timestamp, signal_score) "
                    "VALUES (?, ?, 'sell', ?, ?, ?, ?, ?)",
                    (
                        self.user_id,
                        symbol,
                        qty,
                        fill_price_f,
                        total_pnl,
                        now,
                        snap.get("signal_score"),
                    ),
                )

            # Mark order filled
            conn.execute(
                "UPDATE orders SET status = 'filled', filled_price = ?, filled_at = ? WHERE id = ?",
                (fill_price_f, now, order_id),
            )
            conn.commit()

            return {
                "order_id": order_id,
                "status": "filled",
                "symbol": symbol,
                "side": side,
                "qty": qty,
                "price": fill_price_f,
            }

        if _locked:
            return _do()
        with _db_lock:
            return _do()

    def update_prices(self, prices: dict[str, float]):
        """Update current prices and unrealized P&L for all open positions."""
        conn = _get_conn()
        positions = conn.execute(
            "SELECT * FROM positions WHERE user_id = ? AND status = 'open'",
            (self.user_id,)
        ).fetchall()

        for pos in positions:
            symbol = pos["symbol"]
            if symbol in prices:
                current = prices[symbol]
                pnl = (current - pos["entry_price"]) * pos["qty"]
                conn.execute(
                    "UPDATE positions SET current_price = ?, unrealized_pnl = ? WHERE id = ?",
                    (current, pnl, pos["id"])
                )

        conn.commit()

    def check_pending_orders(self, prices: dict[str, float]):
        """Check if any limit/stop orders should be filled."""
        conn = _get_conn()
        orders = conn.execute(
            "SELECT * FROM orders WHERE user_id = ? AND status = 'pending'",
            (self.user_id,)
        ).fetchall()

        for order in orders:
            symbol = order["symbol"]
            if symbol not in prices:
                continue
            price = prices[symbol]

            if order["order_type"] == "limit":
                if order["side"] == "buy" and price <= order["limit_price"]:
                    self._fill_order(order["id"], price)
                elif order["side"] == "sell" and price >= order["limit_price"]:
                    self._fill_order(order["id"], price)

            elif order["order_type"] == "stop":
                if order["side"] == "sell" and price <= order["stop_price"]:
                    self._fill_order(order["id"], price)
                elif order["side"] == "buy" and price >= order["stop_price"]:
                    self._fill_order(order["id"], price)

    def get_trade_history(self, limit: int = 50) -> list[dict]:
        conn = _get_conn()
        rows = conn.execute(
            "SELECT * FROM trade_history WHERE user_id = ? ORDER BY timestamp DESC LIMIT ?",
            (self.user_id, limit)
        ).fetchall()
        return [dict(r) for r in rows]

    def cancel_order(self, order_id: int) -> dict:
        conn = _get_conn()
        conn.execute(
            "UPDATE orders SET status = 'cancelled' WHERE id = ? AND user_id = ? AND status = 'pending'",
            (order_id, self.user_id)
        )
        conn.commit()
        return {"order_id": order_id, "status": "cancelled"}

    def get_pending_orders(self) -> list[dict]:
        conn = _get_conn()
        rows = conn.execute(
            "SELECT * FROM orders WHERE user_id = ? AND status = 'pending' ORDER BY created_at DESC",
            (self.user_id,)
        ).fetchall()
        return [dict(r) for r in rows]
