"""
Usage Tracker — Per-user API usage metering and cost attribution.

Persists to SQLite (data/usage.db):
- Every API request counted per user per endpoint
- LLM calls tracked with token counts, model, and cost
- Daily/monthly rollups for billing visibility
- Admin endpoints for usage dashboard

Thread-safe. Writes are batched to reduce SQLite contention.
"""

import os
import time
import sqlite3
import threading
import logging
from pathlib import Path
from typing import Optional, Dict, List
from collections import defaultdict

log = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent.parent / "data"
USAGE_DB_PATH = DATA_DIR / "usage.db"

# Batch writes — accumulate in memory, flush every N seconds
_FLUSH_INTERVAL = 10  # seconds


class UsageTracker:
    """Persistent per-user usage tracking with cost attribution."""

    def __init__(self, db_path: Path = USAGE_DB_PATH):
        self.db_path = db_path
        self._lock = threading.Lock()
        # In-memory buffers (flushed periodically)
        self._api_hits: list = []       # (user_id, username, endpoint, method, timestamp)
        self._llm_calls: list = []      # (user_id, username, model, input_tok, output_tok, cost, endpoint, timestamp)
        self._last_flush = time.time()
        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=5)
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def _init_db(self):
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = self._conn()
        try:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS api_usage (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    username TEXT NOT NULL,
                    endpoint TEXT NOT NULL,
                    method TEXT NOT NULL DEFAULT 'GET',
                    timestamp REAL NOT NULL,
                    day TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS llm_usage (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    username TEXT NOT NULL,
                    model TEXT NOT NULL,
                    input_tokens INTEGER NOT NULL DEFAULT 0,
                    output_tokens INTEGER NOT NULL DEFAULT 0,
                    cost_usd REAL NOT NULL DEFAULT 0,
                    endpoint TEXT NOT NULL DEFAULT '',
                    timestamp REAL NOT NULL,
                    day TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_api_usage_user_day
                    ON api_usage(user_id, day);
                CREATE INDEX IF NOT EXISTS idx_api_usage_day
                    ON api_usage(day);
                CREATE INDEX IF NOT EXISTS idx_llm_usage_user_day
                    ON llm_usage(user_id, day);
                CREATE INDEX IF NOT EXISTS idx_llm_usage_day
                    ON llm_usage(day);
            """)
            conn.commit()
        finally:
            conn.close()

    def record_api_hit(self, user_id: int, username: str,
                       endpoint: str, method: str = "GET"):
        """Record an API request (buffered, flushed periodically)."""
        now = time.time()
        day = time.strftime("%Y-%m-%d", time.gmtime(now))
        with self._lock:
            self._api_hits.append((user_id, username, endpoint, method, now, day))
            self._maybe_flush()

    def record_llm_call(self, user_id: int, username: str, model: str,
                        input_tokens: int, output_tokens: int, cost: float,
                        endpoint: str = ""):
        """Record an LLM API call with cost (buffered)."""
        now = time.time()
        day = time.strftime("%Y-%m-%d", time.gmtime(now))
        with self._lock:
            self._llm_calls.append((
                user_id, username, model, input_tokens, output_tokens,
                cost, endpoint, now, day
            ))
            self._maybe_flush()

    def _maybe_flush(self):
        """Flush buffers if enough time has passed. Called under lock."""
        if time.time() - self._last_flush < _FLUSH_INTERVAL:
            return
        self._flush_unlocked()

    def _flush_unlocked(self):
        """Write buffered data to SQLite. Called under lock."""
        api_batch = list(self._api_hits)
        llm_batch = list(self._llm_calls)
        self._api_hits.clear()
        self._llm_calls.clear()
        self._last_flush = time.time()

        if not api_batch and not llm_batch:
            return

        try:
            conn = self._conn()
            try:
                if api_batch:
                    conn.executemany(
                        "INSERT INTO api_usage (user_id, username, endpoint, method, timestamp, day) "
                        "VALUES (?, ?, ?, ?, ?, ?)",
                        api_batch,
                    )
                if llm_batch:
                    conn.executemany(
                        "INSERT INTO llm_usage (user_id, username, model, input_tokens, output_tokens, "
                        "cost_usd, endpoint, timestamp, day) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        llm_batch,
                    )
                conn.commit()
            finally:
                conn.close()
        except Exception as e:
            log.exception("Failed to flush usage data")

    def flush(self):
        """Force flush all buffered data (call on shutdown)."""
        with self._lock:
            self._flush_unlocked()

    # ─── Query methods (for dashboard) ───

    def get_user_summary(self, user_id: Optional[int] = None,
                         days: int = 30) -> List[Dict]:
        """Per-user usage summary over the last N days."""
        self.flush()
        conn = self._conn()
        try:
            cutoff = time.strftime("%Y-%m-%d", time.gmtime(time.time() - days * 86400))

            if user_id is not None:
                where = "WHERE user_id = ? AND day >= ?"
                params: tuple = (user_id, cutoff)
            else:
                where = "WHERE day >= ?"
                params = (cutoff,)

            # API hits per user
            cursor = conn.execute(f"""
                SELECT user_id, username, COUNT(*) as api_calls, day
                FROM api_usage {where}
                GROUP BY user_id, day
                ORDER BY day DESC
            """, params)
            api_rows = cursor.fetchall()

            # LLM costs per user
            cursor = conn.execute(f"""
                SELECT user_id, username,
                       SUM(cost_usd) as total_cost,
                       SUM(input_tokens) as total_input,
                       SUM(output_tokens) as total_output,
                       COUNT(*) as llm_calls,
                       day
                FROM llm_usage {where}
                GROUP BY user_id, day
                ORDER BY day DESC
            """, params)
            llm_rows = cursor.fetchall()

            # Build per-user rollup
            users: Dict[int, dict] = {}
            for uid, uname, calls, day in api_rows:
                if uid not in users:
                    users[uid] = {
                        "user_id": uid, "username": uname,
                        "api_calls": 0, "llm_calls": 0,
                        "llm_cost_usd": 0.0, "input_tokens": 0, "output_tokens": 0,
                        "daily": {},
                    }
                users[uid]["api_calls"] += calls
                users[uid]["daily"].setdefault(day, {"api_calls": 0, "llm_calls": 0, "llm_cost": 0.0})
                users[uid]["daily"][day]["api_calls"] += calls

            for uid, uname, cost, inp, out, calls, day in llm_rows:
                if uid not in users:
                    users[uid] = {
                        "user_id": uid, "username": uname,
                        "api_calls": 0, "llm_calls": 0,
                        "llm_cost_usd": 0.0, "input_tokens": 0, "output_tokens": 0,
                        "daily": {},
                    }
                users[uid]["llm_calls"] += calls
                users[uid]["llm_cost_usd"] += cost or 0
                users[uid]["input_tokens"] += inp or 0
                users[uid]["output_tokens"] += out or 0
                users[uid]["daily"].setdefault(day, {"api_calls": 0, "llm_calls": 0, "llm_cost": 0.0})
                users[uid]["daily"][day]["llm_calls"] += calls
                users[uid]["daily"][day]["llm_cost"] += cost or 0

            # Round costs and sort by total cost descending
            result = sorted(users.values(), key=lambda u: u["llm_cost_usd"], reverse=True)
            for u in result:
                u["llm_cost_usd"] = round(u["llm_cost_usd"], 4)
                for d in u["daily"].values():
                    d["llm_cost"] = round(d["llm_cost"], 4)
            return result
        finally:
            conn.close()

    def get_global_summary(self, days: int = 30) -> Dict:
        """Global usage summary — total costs, top endpoints, top models."""
        self.flush()
        conn = self._conn()
        try:
            cutoff = time.strftime("%Y-%m-%d", time.gmtime(time.time() - days * 86400))

            # Total API hits
            cursor = conn.execute(
                "SELECT COUNT(*) FROM api_usage WHERE day >= ?", (cutoff,)
            )
            total_api = cursor.fetchone()[0]

            # Total LLM stats
            cursor = conn.execute(
                "SELECT COUNT(*), SUM(cost_usd), SUM(input_tokens), SUM(output_tokens) "
                "FROM llm_usage WHERE day >= ?", (cutoff,)
            )
            row = cursor.fetchone()
            total_llm = row[0] or 0
            total_cost = row[1] or 0
            total_input = row[2] or 0
            total_output = row[3] or 0

            # Top endpoints by hit count
            cursor = conn.execute(
                "SELECT endpoint, COUNT(*) as c FROM api_usage WHERE day >= ? "
                "GROUP BY endpoint ORDER BY c DESC LIMIT 10", (cutoff,)
            )
            top_endpoints = [{"endpoint": r[0], "calls": r[1]} for r in cursor.fetchall()]

            # Cost by model
            cursor = conn.execute(
                "SELECT model, COUNT(*), SUM(cost_usd), SUM(input_tokens), SUM(output_tokens) "
                "FROM llm_usage WHERE day >= ? GROUP BY model ORDER BY SUM(cost_usd) DESC",
                (cutoff,)
            )
            by_model = [{
                "model": r[0], "calls": r[1], "cost_usd": round(r[2] or 0, 4),
                "input_tokens": r[3] or 0, "output_tokens": r[4] or 0,
            } for r in cursor.fetchall()]

            # Daily cost trend
            cursor = conn.execute(
                "SELECT day, SUM(cost_usd), COUNT(*) FROM llm_usage WHERE day >= ? "
                "GROUP BY day ORDER BY day", (cutoff,)
            )
            daily_cost = [{"day": r[0], "cost_usd": round(r[1] or 0, 4), "calls": r[2]}
                          for r in cursor.fetchall()]

            return {
                "period_days": days,
                "total_api_calls": total_api,
                "total_llm_calls": total_llm,
                "total_cost_usd": round(total_cost, 4),
                "total_input_tokens": total_input,
                "total_output_tokens": total_output,
                "top_endpoints": top_endpoints,
                "by_model": by_model,
                "daily_cost": daily_cost,
            }
        finally:
            conn.close()

    def cleanup_old(self, keep_days: int = 90):
        """Remove usage data older than N days."""
        cutoff = time.strftime("%Y-%m-%d", time.gmtime(time.time() - keep_days * 86400))
        conn = self._conn()
        try:
            conn.execute("DELETE FROM api_usage WHERE day < ?", (cutoff,))
            conn.execute("DELETE FROM llm_usage WHERE day < ?", (cutoff,))
            conn.commit()
        finally:
            conn.close()


# ─── Singleton ───
_tracker: Optional[UsageTracker] = None


def get_usage_tracker() -> UsageTracker:
    global _tracker
    if _tracker is None:
        _tracker = UsageTracker()
    return _tracker
