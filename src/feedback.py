"""
Feedback Store — SQLite-backed bug reports and feature suggestions.

Same pattern as auth.py — single file DB in data/, auto-creates table,
thread-safe with WAL mode.

Usage:
    from src.feedback import get_feedback_db

    db = get_feedback_db()
    fb = db.create("user123", "sam", "bug", "Chart won't load", "NVDA chart blank after MTF")
    items = db.list_by_user("user123")
    db.update_status(fb["id"], "acknowledged")
"""

from __future__ import annotations

import html
import re
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

DATA_DIR = Path(__file__).parent.parent / "data"
DATA_DIR.mkdir(exist_ok=True)
DB_PATH = DATA_DIR / "feedback.db"

# Allowed values
VALID_TYPES = {"bug", "suggestion", "other"}
VALID_STATUSES = {"open", "acknowledged", "investigating", "auto-fixed", "needs-human", "done", "wont-fix"}


def _sanitize(text: str, max_len: int = 2000) -> str:
    """Strip HTML/script tags and limit length. Prevents XSS."""
    text = text.strip()
    text = re.sub(r'<[^>]+>', '', text)         # strip HTML tags
    text = html.escape(text)                      # escape remaining entities
    text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f]', '', text)  # strip control chars
    return text[:max_len]


class FeedbackDB:
    """SQLite feedback store. Thread-safe, WAL mode."""

    def __init__(self, db_path: Path = DB_PATH):
        self.db_path = db_path
        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def _init_db(self):
        with self._conn() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    username TEXT NOT NULL,
                    type TEXT NOT NULL CHECK(type IN ('bug', 'suggestion', 'other')),
                    title TEXT NOT NULL,
                    description TEXT NOT NULL,
                    status TEXT DEFAULT 'open',
                    agent_report TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_feedback_user
                ON feedback(user_id)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_feedback_status
                ON feedback(status)
            """)

    def create(self, user_id: str, username: str, fb_type: str,
               title: str, description: str) -> dict:
        """Create a new feedback submission. Returns the created record."""
        if fb_type not in VALID_TYPES:
            raise ValueError(f"Invalid type: {fb_type}. Must be one of {VALID_TYPES}")

        title = _sanitize(title, max_len=200)
        description = _sanitize(description, max_len=2000)
        username = _sanitize(username, max_len=50)

        if not title:
            raise ValueError("Title cannot be empty")
        if not description:
            raise ValueError("Description cannot be empty")

        now = datetime.now(timezone.utc).isoformat()

        with self._conn() as conn:
            cursor = conn.execute(
                """INSERT INTO feedback (user_id, username, type, title, description, status, created_at)
                   VALUES (?, ?, ?, ?, ?, 'open', ?)""",
                (user_id, username, fb_type, title, description, now),
            )
            row_id = cursor.lastrowid
            row = conn.execute("SELECT * FROM feedback WHERE id = ?", (row_id,)).fetchone()
            return dict(row) if row else {"id": row_id}

    def get(self, feedback_id: int) -> Optional[dict]:
        """Get a single feedback item by ID."""
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM feedback WHERE id = ?", (feedback_id,)
            ).fetchone()
            return dict(row) if row else None

    def list_by_user(self, user_id: str, limit: int = 50) -> list[dict]:
        """List feedback for a specific user, newest first."""
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM feedback WHERE user_id = ? ORDER BY created_at DESC LIMIT ?",
                (user_id, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    def list_all(self, status: Optional[str] = None, limit: int = 100) -> list[dict]:
        """List all feedback (admin). Optionally filter by status."""
        with self._conn() as conn:
            if status and status in VALID_STATUSES:
                rows = conn.execute(
                    "SELECT * FROM feedback WHERE status = ? ORDER BY created_at DESC LIMIT ?",
                    (status, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM feedback ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [dict(r) for r in rows]

    def list_open(self, limit: int = 50) -> list[dict]:
        """List all non-done feedback."""
        with self._conn() as conn:
            rows = conn.execute(
                """SELECT * FROM feedback
                   WHERE status NOT IN ('done', 'wont-fix')
                   ORDER BY created_at DESC LIMIT ?""",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def update_status(self, feedback_id: int, status: str) -> Optional[dict]:
        """Update the status of a feedback item."""
        if status not in VALID_STATUSES:
            raise ValueError(f"Invalid status: {status}. Must be one of {VALID_STATUSES}")

        now = datetime.now(timezone.utc).isoformat()
        with self._conn() as conn:
            conn.execute(
                "UPDATE feedback SET status = ?, updated_at = ? WHERE id = ?",
                (status, now, feedback_id),
            )
            row = conn.execute("SELECT * FROM feedback WHERE id = ?", (feedback_id,)).fetchone()
            return dict(row) if row else None

    def set_agent_report(self, feedback_id: int, report: str, status: str) -> Optional[dict]:
        """Store the auto-fix agent's report and update status."""
        if status not in VALID_STATUSES:
            raise ValueError(f"Invalid status: {status}")

        now = datetime.now(timezone.utc).isoformat()
        with self._conn() as conn:
            conn.execute(
                "UPDATE feedback SET agent_report = ?, status = ?, updated_at = ? WHERE id = ?",
                (report, status, now, feedback_id),
            )
            row = conn.execute("SELECT * FROM feedback WHERE id = ?", (feedback_id,)).fetchone()
            return dict(row) if row else None

    def count_recent(self, user_id: str, window_seconds: int = 3600) -> int:
        """Count submissions from a user in the last N seconds (rate limiting)."""
        cutoff = datetime.now(timezone.utc).timestamp() - window_seconds
        cutoff_iso = datetime.fromtimestamp(cutoff, tz=timezone.utc).isoformat()
        with self._conn() as conn:
            row = conn.execute(
                "SELECT COUNT(*) as cnt FROM feedback WHERE user_id = ? AND created_at > ?",
                (user_id, cutoff_iso),
            ).fetchone()
            return row["cnt"] if row else 0


# Singleton
_db: Optional[FeedbackDB] = None

def get_feedback_db() -> FeedbackDB:
    global _db
    if _db is None:
        _db = FeedbackDB()
    return _db
