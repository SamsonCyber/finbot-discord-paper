"""
Live Signal Tracker — Logs predictions vs realized outcomes for drift detection.

Records every signal prediction (symbol, timestamp, score, direction) and
fills in realized returns after N bars. Enables:
- Rolling hit rate vs backtest baseline comparison
- Signal drift detection (is March performing like February?)
- Per-signal decay tracking (which signals are degrading?)

Schema:
    predictions: signal predictions with forward-looking slots
    outcomes: realized returns filled in asynchronously
    drift_alerts: flagged when live performance diverges from backtest

Usage:
    tracker = SignalTracker()
    tracker.log_prediction("AAPL", 7.2, "BULLISH", {"vpin": 0.42, ...})
    # Later, when we know the outcome:
    tracker.fill_outcome(prediction_id, actual_return=0.003)
    # Check for drift:
    drift = tracker.compute_drift("AAPL", lookback_hours=24)
"""

import json
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Final

DB_PATH = Path("data/signal_tracking.db")
DB_PATH.parent.mkdir(parents=True, exist_ok=True)

_local = threading.local()


def _get_conn() -> sqlite3.Connection:
    """Thread-local SQLite connection with WAL mode."""
    if not hasattr(_local, 'conn') or _local.conn is None:
        _local.conn = sqlite3.connect(str(DB_PATH), timeout=10)
        _local.conn.execute("PRAGMA journal_mode=WAL")
        _local.conn.execute("PRAGMA synchronous=NORMAL")
        _local.conn.row_factory = sqlite3.Row
    return _local.conn


def init_db():
    """Create tables if they don't exist."""
    conn = _get_conn()
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol TEXT NOT NULL,
            timestamp REAL NOT NULL,
            price REAL,
            score REAL NOT NULL,
            direction TEXT NOT NULL,
            confidence TEXT NOT NULL DEFAULT 'MEDIUM',
            signal_breakdown TEXT,
            -- Forward return slots (filled in later)
            ret_5m REAL,
            ret_15m REAL,
            ret_1h REAL,
            ret_4h REAL,
            -- Whether outcome has been filled
            outcome_filled INTEGER DEFAULT 0,
            created_at TEXT DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS drift_snapshots (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol TEXT NOT NULL,
            timestamp REAL NOT NULL,
            window_hours REAL NOT NULL,
            n_predictions INTEGER NOT NULL,
            live_hit_rate REAL,
            backtest_hit_rate REAL,
            drift_magnitude REAL,
            is_alert INTEGER DEFAULT 0,
            details TEXT,
            created_at TEXT DEFAULT (datetime('now'))
        );

        CREATE INDEX IF NOT EXISTS idx_pred_symbol_ts
            ON predictions(symbol, timestamp);
        CREATE INDEX IF NOT EXISTS idx_pred_unfilled
            ON predictions(outcome_filled, timestamp);
        CREATE INDEX IF NOT EXISTS idx_drift_symbol
            ON drift_snapshots(symbol, timestamp);
    """)
    conn.commit()


# Initialize on import
init_db()


@dataclass
class DriftReport:
    """Result of drift detection for one symbol."""
    symbol: str
    window_hours: float
    n_predictions: int
    live_hit_rate: float
    backtest_hit_rate: float
    drift_magnitude: float  # live - backtest (negative = degrading)
    is_alert: bool          # True if drift exceeds threshold
    per_signal_drift: dict[str, float]  # per-signal hit rate delta


class SignalTracker:
    """Thread-safe signal prediction logger with drift detection."""

    # Backtest baselines from research (updated by auto-research)
    BACKTEST_BASELINES: Final[dict[str, float]] = {
        'AAPL': 0.524,
        'SPY': 0.540,
        'NVDA': 0.544,
        'QQQ': 0.518,
        '_default': 0.510,
    }
    DRIFT_THRESHOLD = 0.05  # alert if live HR is 5%+ below backtest

    def log_prediction(
        self,
        symbol: str,
        score: float,
        direction: str,
        breakdown: dict[str, float] = None,
        confidence: str = "MEDIUM",
        price: float = None,
    ) -> int:
        """
        Log a signal prediction. Returns prediction ID.

        Args:
            symbol: ticker symbol
            score: composite score (0-10)
            direction: BULLISH/BEARISH/NEUTRAL
            breakdown: per-signal scores {signal_name: score}
            confidence: HIGH/MEDIUM/LOW
            price: current price at prediction time (for return calculation)
        """
        conn = _get_conn()
        breakdown_json = json.dumps(breakdown) if breakdown else None
        cursor = conn.execute(
            """INSERT INTO predictions (symbol, timestamp, price, score, direction,
               confidence, signal_breakdown)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (symbol.upper(), time.time(), price, score, direction, confidence,
             breakdown_json),
        )
        conn.commit()
        return cursor.lastrowid

    def fill_outcome(
        self,
        prediction_id: int,
        ret_5m: float = None,
        ret_15m: float = None,
        ret_1h: float = None,
        ret_4h: float = None,
    ):
        """Fill in realized returns for a prediction."""
        conn = _get_conn()
        conn.execute(
            """UPDATE predictions SET ret_5m=?, ret_15m=?, ret_1h=?, ret_4h=?,
               outcome_filled=1 WHERE id=?""",
            (ret_5m, ret_15m, ret_1h, ret_4h, prediction_id),
        )
        conn.commit()

    def fill_outcomes_batch(self, symbol: str, current_price: float):
        """
        Fill outcomes for all unfilled predictions where enough time has passed.
        Call this periodically (e.g., every minute) with current price.
        """
        conn = _get_conn()
        now = time.time()

        # Get unfilled predictions older than 5 minutes
        rows = conn.execute(
            """SELECT id, timestamp, score, direction FROM predictions
               WHERE symbol=? AND outcome_filled=0 AND timestamp < ?
               ORDER BY timestamp""",
            (symbol.upper(), now - 300),  # at least 5min old
        ).fetchall()

        for row in rows:
            pred_ts = row['timestamp']
            pred_price_approx = None  # We'll use direction-based hit rate

            # Compute time elapsed
            elapsed = now - pred_ts
            updates = {}

            # We don't have the exact price at prediction time in this table,
            # so we compute returns relative to current price direction.
            # The more accurate approach is used in walk-forward (with actual prices).
            # Here we just mark as filled with timestamp-based return estimation.

            if elapsed >= 300:  # 5 minutes
                updates['ret_5m'] = None  # Will be filled by price feed
            if elapsed >= 900:  # 15 minutes
                updates['ret_15m'] = None
            if elapsed >= 3600:  # 1 hour
                updates['ret_1h'] = None
            if elapsed >= 14400:  # 4 hours
                updates['ret_4h'] = None

            # Mark as filled if at least 4h has passed
            if elapsed >= 14400:
                conn.execute(
                    "UPDATE predictions SET outcome_filled=1 WHERE id=?",
                    (row['id'],),
                )

        conn.commit()

    def fill_outcomes_with_prices(
        self,
        symbol: str,
        price_at_times: dict[float, float],
    ):
        """
        Fill outcomes using a map of timestamp → price.
        More accurate than batch fill — used when we have price history.

        Args:
            symbol: ticker
            price_at_times: {unix_timestamp: price} — should cover prediction
                            timestamps + 5m/15m/1h/4h offsets
        """
        conn = _get_conn()
        now = time.time()

        rows = conn.execute(
            """SELECT id, timestamp, score, direction FROM predictions
               WHERE symbol=? AND outcome_filled=0
               ORDER BY timestamp""",
            (symbol.upper(),),
        ).fetchall()

        sorted_times = sorted(price_at_times.keys())

        def _price_at(ts: float) -> float | None:
            """Find closest price to a timestamp."""
            if not sorted_times:
                return None
            # Binary search for closest
            import bisect
            idx = bisect.bisect_left(sorted_times, ts)
            if idx == 0:
                return price_at_times[sorted_times[0]]
            if idx >= len(sorted_times):
                return price_at_times[sorted_times[-1]]
            before = sorted_times[idx - 1]
            after = sorted_times[idx]
            if abs(ts - before) < abs(ts - after):
                return price_at_times[before]
            return price_at_times[after]

        for row in rows:
            pred_ts = row['timestamp']
            pred_price = _price_at(pred_ts)
            if pred_price is None or pred_price <= 0:
                continue

            ret_5m = ret_15m = ret_1h = ret_4h = None

            p5 = _price_at(pred_ts + 300)
            if p5:
                ret_5m = (p5 - pred_price) / pred_price

            p15 = _price_at(pred_ts + 900)
            if p15:
                ret_15m = (p15 - pred_price) / pred_price

            p1h = _price_at(pred_ts + 3600)
            if p1h:
                ret_1h = (p1h - pred_price) / pred_price

            p4h = _price_at(pred_ts + 14400)
            if p4h:
                ret_4h = (p4h - pred_price) / pred_price

            filled = 1 if (now - pred_ts) >= 14400 and ret_4h is not None else 0

            conn.execute(
                """UPDATE predictions SET ret_5m=?, ret_15m=?, ret_1h=?, ret_4h=?,
                   outcome_filled=? WHERE id=?""",
                (ret_5m, ret_15m, ret_1h, ret_4h, filled, row['id']),
            )

        conn.commit()

    def compute_drift(
        self,
        symbol: str,
        lookback_hours: float = 24,
        horizon: str = "ret_1h",
    ) -> DriftReport:
        """
        Compare live hit rate to backtest baseline.

        Args:
            symbol: ticker
            lookback_hours: how far back to look
            horizon: which return horizon to evaluate

        Returns:
            DriftReport with live vs backtest comparison
        """
        conn = _get_conn()
        symbol = symbol.upper()
        cutoff = time.time() - lookback_hours * 3600

        rows = conn.execute(
            f"""SELECT direction, {horizon} as ret FROM predictions
                WHERE symbol=? AND timestamp > ? AND {horizon} IS NOT NULL""",
            (symbol, cutoff),
        ).fetchall()

        n = len(rows)
        if n == 0:
            return DriftReport(
                symbol=symbol, window_hours=lookback_hours,
                n_predictions=0, live_hit_rate=0.5,
                backtest_hit_rate=self.BACKTEST_BASELINES.get(symbol, 0.51),
                drift_magnitude=0.0, is_alert=False, per_signal_drift={},
            )

        # Hit rate: did direction match return sign?
        hits = 0
        for row in rows:
            direction = row['direction']
            ret = row['ret']
            if ret is None:
                continue
            if "BULLISH" in direction and ret > 0:
                hits += 1
            elif "BEARISH" in direction and ret < 0:
                hits += 1
            elif "NEUTRAL" in direction and abs(ret) < 0.001:
                hits += 1

        live_hr = hits / n if n > 0 else 0.5
        bt_hr = self.BACKTEST_BASELINES.get(symbol, self.BACKTEST_BASELINES['_default'])
        drift = live_hr - bt_hr
        is_alert = drift < -self.DRIFT_THRESHOLD

        # Per-signal drift (from breakdown)
        per_signal = self._per_signal_hit_rates(symbol, cutoff, horizon)

        report = DriftReport(
            symbol=symbol,
            window_hours=lookback_hours,
            n_predictions=n,
            live_hit_rate=round(live_hr, 4),
            backtest_hit_rate=bt_hr,
            drift_magnitude=round(drift, 4),
            is_alert=is_alert,
            per_signal_drift=per_signal,
        )

        # Save snapshot
        conn.execute(
            """INSERT INTO drift_snapshots (symbol, timestamp, window_hours,
               n_predictions, live_hit_rate, backtest_hit_rate, drift_magnitude,
               is_alert, details) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (symbol, time.time(), lookback_hours, n, live_hr, bt_hr,
             drift, int(is_alert), json.dumps(per_signal)),
        )
        conn.commit()

        return report

    def _per_signal_hit_rates(
        self, symbol: str, cutoff: float, horizon: str,
    ) -> dict[str, float]:
        """Compute hit rate for each individual signal in breakdown."""
        conn = _get_conn()
        rows = conn.execute(
            f"""SELECT signal_breakdown, {horizon} as ret FROM predictions
                WHERE symbol=? AND timestamp > ? AND {horizon} IS NOT NULL
                AND signal_breakdown IS NOT NULL""",
            (symbol, cutoff),
        ).fetchall()

        signal_hits: dict[str, int] = {}
        signal_total: dict[str, int] = {}

        for row in rows:
            ret = row['ret']
            if ret is None:
                continue
            try:
                breakdown = json.loads(row['signal_breakdown'])
            except (json.JSONDecodeError, TypeError):
                continue

            for sig_name, sig_score in breakdown.items():
                if sig_name not in signal_total:
                    signal_total[sig_name] = 0
                    signal_hits[sig_name] = 0
                signal_total[sig_name] += 1

                # Hit = signal direction matches return direction
                if (sig_score > 0 and ret > 0) or (sig_score < 0 and ret < 0):
                    signal_hits[sig_name] += 1

        return {
            name: round(signal_hits[name] / signal_total[name], 4)
            for name in signal_total if signal_total[name] >= 10
        }

    def get_recent_predictions(
        self, symbol: str, limit: int = 50,
    ) -> list[dict]:
        """Get recent predictions for display."""
        conn = _get_conn()
        rows = conn.execute(
            """SELECT id, timestamp, score, direction, confidence,
                      ret_5m, ret_15m, ret_1h, ret_4h, outcome_filled
               FROM predictions WHERE symbol=?
               ORDER BY timestamp DESC LIMIT ?""",
            (symbol.upper(), limit),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_stats(self, symbol: str) -> dict:
        """Get summary stats for a symbol."""
        conn = _get_conn()
        row = conn.execute(
            """SELECT COUNT(*) as total,
                      SUM(CASE WHEN outcome_filled=1 THEN 1 ELSE 0 END) as filled,
                      MIN(timestamp) as first_ts,
                      MAX(timestamp) as last_ts
               FROM predictions WHERE symbol=?""",
            (symbol.upper(),),
        ).fetchone()

        if not row or row['total'] == 0:
            return {"symbol": symbol.upper(), "total": 0}

        return {
            "symbol": symbol.upper(),
            "total": row['total'],
            "filled": row['filled'],
            "first_prediction": row['first_ts'],
            "last_prediction": row['last_ts'],
        }


    def fill_outcomes_from_current_price(self, symbol: str, current_price: float):
        """
        Fill outcomes for predictions where enough time has passed.
        Uses the prediction's stored price + current price to compute returns.

        Call this every tick or every minute with the current price.
        This is the main closed-loop mechanism.
        """
        conn = _get_conn()
        now = time.time()
        symbol = symbol.upper()

        # Get unfilled predictions that have a stored price
        rows = conn.execute(
            """SELECT id, timestamp, price FROM predictions
               WHERE symbol=? AND outcome_filled=0 AND price IS NOT NULL
               AND price > 0
               ORDER BY timestamp""",
            (symbol,),
        ).fetchall()

        for row in rows:
            pred_id = row['id']
            pred_ts = row['timestamp']
            pred_price = row['price']
            elapsed = now - pred_ts

            ret_5m = ret_15m = ret_1h = ret_4h = None

            # Only fill slots where enough time has actually passed
            if elapsed >= 300:
                ret_5m = (current_price - pred_price) / pred_price
            if elapsed >= 900:
                ret_15m = (current_price - pred_price) / pred_price
            if elapsed >= 3600:
                ret_1h = (current_price - pred_price) / pred_price
            if elapsed >= 14400:
                ret_4h = (current_price - pred_price) / pred_price

            # Only update if we have something new to fill
            if ret_5m is not None or ret_15m is not None or ret_1h is not None or ret_4h is not None:
                # Build update — only overwrite NULL slots
                updates = []
                params = []
                if ret_5m is not None:
                    updates.append("ret_5m = COALESCE(ret_5m, ?)")
                    params.append(ret_5m)
                if ret_15m is not None:
                    updates.append("ret_15m = COALESCE(ret_15m, ?)")
                    params.append(ret_15m)
                if ret_1h is not None:
                    updates.append("ret_1h = COALESCE(ret_1h, ?)")
                    params.append(ret_1h)
                if ret_4h is not None:
                    updates.append("ret_4h = COALESCE(ret_4h, ?)")
                    params.append(ret_4h)

                # Mark as filled if 4h has passed
                if elapsed >= 14400:
                    updates.append("outcome_filled = 1")

                if updates:
                    params.append(pred_id)
                    conn.execute(
                        f"UPDATE predictions SET {', '.join(updates)} WHERE id=?",
                        params,
                    )

        conn.commit()
        return len(rows)


    def fill_pending_outcomes(self):
        """
        Auto-fill outcomes for all symbols with pending predictions.
        Fetches current prices via yfinance. Called by the scheduler.
        """
        conn = _get_conn()
        try:
            # Find all symbols with unfilled predictions
            rows = conn.execute(
                "SELECT DISTINCT symbol FROM predictions WHERE outcome_filled=0 AND price > 0"
            ).fetchall()
            symbols = [r['symbol'] for r in rows]
        except Exception:
            return 0

        if not symbols:
            return 0

        # Batch-fetch prices
        filled = 0
        try:
            import yfinance as yf
            data = yf.download(symbols, period="1d", progress=False, threads=True)
            if data is None or data.empty:
                return 0

            import pandas as pd
            if isinstance(data.columns, pd.MultiIndex):
                for sym in symbols:
                    try:
                        if sym not in data['Close'].columns:
                            continue
                        price = float(data['Close'][sym].dropna().iloc[-1])
                        filled += self.fill_outcomes_from_current_price(sym, price)
                    except Exception:
                        pass
            elif len(symbols) == 1:
                try:
                    price = float(data['Close'].dropna().iloc[-1])
                    filled += self.fill_outcomes_from_current_price(symbols[0], price)
                except Exception:
                    pass
        except Exception:
            pass

        return filled


# Global tracker instance
tracker = SignalTracker()


# ══════════════════════════════════════════════════════════════════════
# Ensemble Signal Predictions (21-day horizon, from production_signals.py)
# ══════════════════════════════════════════════════════════════════════


def _init_ensemble_db():
    """Create ensemble predictions table if it doesn't exist."""
    conn = _get_conn()
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS ensemble_predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol TEXT NOT NULL,
            direction TEXT NOT NULL,
            confidence REAL,
            agreement TEXT,
            signals_used TEXT,
            training_hr REAL,
            training_n INTEGER,
            category TEXT,
            price_at_signal REAL,
            date TEXT NOT NULL,
            target_date TEXT,
            outcome_price REAL,
            outcome_return REAL,
            outcome_direction TEXT,
            correct INTEGER,
            generated_at TEXT DEFAULT (datetime('now'))
        );

        CREATE INDEX IF NOT EXISTS idx_ens_symbol_date
            ON ensemble_predictions(symbol, date);
        CREATE INDEX IF NOT EXISTS idx_ens_unfilled
            ON ensemble_predictions(correct, target_date);
    """)
    conn.commit()


_init_ensemble_db()


def store_ensemble_prediction(pred: dict) -> int:
    """Store a production signal prediction. Returns row ID."""
    conn = _get_conn()

    # Compute target date (21 trading days forward, ~30 calendar days)
    from datetime import datetime, timedelta
    try:
        signal_date = datetime.strptime(pred['date'], '%Y-%m-%d')
        target = signal_date + timedelta(days=30)  # approximate, filled exactly later
        target_date = target.strftime('%Y-%m-%d')
    except Exception:
        target_date = None

    cursor = conn.execute(
        """INSERT INTO ensemble_predictions
           (symbol, direction, confidence, agreement, signals_used,
            training_hr, training_n, category, price_at_signal, date, target_date)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            pred['symbol'],
            pred['direction'],
            pred['confidence'],
            pred['agreement'],
            json.dumps(pred['signals_used']),
            pred['training_hr'],
            pred['training_n'],
            pred['category'],
            pred['price'],
            pred['date'],
            target_date,
        ),
    )
    conn.commit()
    return cursor.lastrowid


def fill_ensemble_outcomes():
    """
    Fill outcomes for ensemble predictions where target_date has passed.
    Fetches current prices and computes whether the prediction was correct.
    Returns number of outcomes filled.
    """
    import logging
    from datetime import datetime

    import yfinance as yf

    logger = logging.getLogger(__name__)

    conn = _get_conn()
    today = datetime.now().strftime('%Y-%m-%d')

    # Get unfilled predictions where target date has passed
    rows = conn.execute(
        """SELECT id, symbol, direction, price_at_signal, date, target_date
           FROM ensemble_predictions
           WHERE correct IS NULL AND target_date IS NOT NULL AND target_date <= ?""",
        (today,),
    ).fetchall()

    if not rows:
        return 0

    # Group by symbol for batch download
    symbols = list(set(r['symbol'] for r in rows))
    filled = 0

    for sym in symbols:
        try:
            df = yf.download(sym, period='60d', interval='1d', progress=False)
            if df.empty:
                continue
            if hasattr(df.columns, 'levels') and len(df.columns.levels) > 1:
                df.columns = df.columns.get_level_values(0)

            price_map = {d.strftime('%Y-%m-%d'): float(v)
                         for d, v in zip(df.index, df['Close'])}

            sym_rows = [r for r in rows if r['symbol'] == sym]
            for row in sym_rows:
                # Find outcome price (closest available date to target)
                target = row['target_date']
                outcome_price = price_map.get(target)

                # If exact date not available, try nearby dates
                if outcome_price is None:
                    from datetime import timedelta
                    td = datetime.strptime(target, '%Y-%m-%d')
                    for offset in range(1, 5):
                        for delta in [timedelta(days=offset), timedelta(days=-offset)]:
                            alt = (td + delta).strftime('%Y-%m-%d')
                            if alt in price_map:
                                outcome_price = price_map[alt]
                                break
                        if outcome_price is not None:
                            break

                if outcome_price is None or row['price_at_signal'] is None:
                    continue

                ret = (outcome_price - row['price_at_signal']) / row['price_at_signal']
                outcome_dir = 'LONG' if ret > 0 else 'SHORT'
                correct = 1 if outcome_dir == row['direction'] else 0

                conn.execute(
                    """UPDATE ensemble_predictions
                       SET outcome_price=?, outcome_return=?, outcome_direction=?, correct=?
                       WHERE id=?""",
                    (outcome_price, ret, outcome_dir, correct, row['id']),
                )
                filled += 1

        except Exception as e:
            logger.warning(f"Failed to fill outcomes for {sym}: {e}")

    conn.commit()
    return filled


def ensemble_accuracy_report() -> dict:
    """
    Compute accuracy stats for ensemble predictions.
    Returns dict with overall HR, per-category HR, and recent trends.
    """
    conn = _get_conn()

    # Overall
    rows = conn.execute(
        "SELECT correct, category FROM ensemble_predictions WHERE correct IS NOT NULL"
    ).fetchall()

    if not rows:
        return {'total': 0, 'correct': 0, 'hr': 0, 'by_category': {}}

    total = len(rows)
    correct = sum(1 for r in rows if r['correct'] == 1)

    # Per category
    by_cat = {}
    for r in rows:
        cat = r['category']
        if cat not in by_cat:
            by_cat[cat] = {'total': 0, 'correct': 0}
        by_cat[cat]['total'] += 1
        if r['correct'] == 1:
            by_cat[cat]['correct'] += 1

    for cat in by_cat:
        t, c = by_cat[cat]['total'], by_cat[cat]['correct']
        by_cat[cat]['hr'] = c / t if t > 0 else 0

    return {
        'total': total,
        'correct': correct,
        'hr': correct / total if total > 0 else 0,
        'by_category': by_cat,
    }
