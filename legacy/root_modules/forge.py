"""
The Forge — Algo Exchange for shared research profiles.

Users publish their optimized signal weights as "blueprints" that
others can browse and install with one click. Turns individual
research into community edge.

Storage: SQLite at data/forge.db
"""

import json
import sqlite3
import time
from pathlib import Path
from typing import Dict, List, Optional

DATA_DIR = Path(__file__).parent.parent / "data"
DB_PATH = DATA_DIR / "forge.db"


def _get_db() -> sqlite3.Connection:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS blueprints (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ticker TEXT NOT NULL,
            publisher_id INTEGER NOT NULL,
            publisher_name TEXT NOT NULL,
            description TEXT DEFAULT '',
            weights TEXT NOT NULL,
            sharpe REAL,
            hit_rate REAL,
            ic REAL,
            data_start TEXT,
            data_end TEXT,
            iterations INTEGER,
            source TEXT DEFAULT 'auto_research',
            installs INTEGER DEFAULT 0,
            published_at REAL NOT NULL,
            UNIQUE(ticker, publisher_id)
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_bp_ticker ON blueprints(ticker)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_bp_installs ON blueprints(installs DESC)")
    conn.commit()
    return conn


def publish(user_id: int, username: str, ticker: str,
            weights: Dict[str, float], description: str = "",
            metadata: Dict = None) -> Dict:
    """Publish a blueprint to the Forge. Upserts (one per ticker per user)."""
    ticker = ticker.upper()
    meta = metadata or {}

    conn = _get_db()
    try:
        conn.execute("""
            INSERT INTO blueprints (ticker, publisher_id, publisher_name, description,
                                    weights, sharpe, hit_rate, ic, data_start, data_end,
                                    iterations, source, installs, published_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
            ON CONFLICT(ticker, publisher_id) DO UPDATE SET
                description = excluded.description,
                weights = excluded.weights,
                sharpe = excluded.sharpe,
                hit_rate = excluded.hit_rate,
                ic = excluded.ic,
                data_start = excluded.data_start,
                data_end = excluded.data_end,
                iterations = excluded.iterations,
                source = excluded.source,
                published_at = excluded.published_at
        """, (
            ticker, user_id, username, description,
            json.dumps(weights),
            meta.get("sharpe"),
            meta.get("hit_rate"),
            meta.get("ic"),
            meta.get("data_start", meta.get("data_range", "").split(" to ")[0] if meta.get("data_range") else None),
            meta.get("data_end", meta.get("data_range", "").split(" to ")[-1] if meta.get("data_range") else None),
            meta.get("iterations"),
            meta.get("source", "auto_research"),
            time.time(),
        ))
        conn.commit()

        # Return the published blueprint
        row = conn.execute(
            "SELECT * FROM blueprints WHERE ticker = ? AND publisher_id = ?",
            (ticker, user_id)
        ).fetchone()
    finally:
        conn.close()

    return _row_to_dict(row) if row else {"status": "published"}


def browse(ticker: str = "", sort: str = "installs", limit: int = 50) -> List[Dict]:
    """Browse available blueprints. Returns card-level data (no full weights)."""
    conn = _get_db()
    try:
        query = "SELECT * FROM blueprints"
        params: list = []

        if ticker:
            query += " WHERE ticker = ?"
            params.append(ticker.upper())

        sort_map = {
            "installs": "installs DESC",
            "sharpe": "sharpe DESC",
            "recent": "published_at DESC",
            "hit_rate": "hit_rate DESC",
        }
        query += f" ORDER BY {sort_map.get(sort, 'installs DESC')}"
        query += " LIMIT ?"
        params.append(limit)

        rows = conn.execute(query, params).fetchall()
    finally:
        conn.close()

    results = []
    for row in rows:
        d = _row_to_card(row)
        results.append(d)
    return results


def get_blueprint(blueprint_id: int) -> Optional[Dict]:
    """Get full blueprint detail including weights."""
    conn = _get_db()
    try:
        row = conn.execute("SELECT * FROM blueprints WHERE id = ?", (blueprint_id,)).fetchone()
    finally:
        conn.close()
    return _row_to_dict(row) if row else None


def install(blueprint_id: int, user_id: int) -> Optional[Dict]:
    """Install a blueprint — copies weights to user's profile. Returns the blueprint."""
    from src.backtesting.optimized_weights import save_user_weights

    conn = _get_db()
    try:
        row = conn.execute("SELECT * FROM blueprints WHERE id = ?", (blueprint_id,)).fetchone()
        if not row:
            return None

        bp = _row_to_dict(row)

        # Don't let users install their own blueprints
        if bp["publisher_id"] == user_id:
            return bp

        # Increment install count
        conn.execute("UPDATE blueprints SET installs = installs + 1 WHERE id = ?", (blueprint_id,))
        conn.commit()
        bp["installs"] += 1
    finally:
        conn.close()

    # Save to user's profile
    save_user_weights(user_id, bp["ticker"], bp["weights"], metadata={
        "source": f"forge_blueprint_{blueprint_id}",
        "sharpe": bp.get("sharpe"),
        "hit_rate": bp.get("hit_rate"),
        "installed_from": bp["publisher_name"],
        "data_range": f"{bp.get('data_start', '')} to {bp.get('data_end', '')}",
    })

    return bp


def get_mine(user_id: int) -> List[Dict]:
    """List blueprints published by this user."""
    conn = _get_db()
    try:
        rows = conn.execute(
            "SELECT * FROM blueprints WHERE publisher_id = ? ORDER BY published_at DESC",
            (user_id,)
        ).fetchall()
    finally:
        conn.close()
    return [_row_to_dict(row) for row in rows]


def _row_to_dict(row) -> Dict:
    """Full blueprint dict including weights."""
    return {
        "id": row[0],
        "ticker": row[1],
        "publisher_id": row[2],
        "publisher_name": row[3],
        "description": row[4],
        "weights": json.loads(row[5]) if row[5] else {},
        "sharpe": row[6],
        "hit_rate": row[7],
        "ic": row[8],
        "data_start": row[9],
        "data_end": row[10],
        "iterations": row[11],
        "source": row[12],
        "installs": row[13],
        "published_at": row[14],
    }


def _row_to_card(row) -> Dict:
    """Card-level data — includes all weights for DNA strip and comparison."""
    weights = json.loads(row[5]) if row[5] else {}
    # Top weights sorted for display
    top_weights = sorted(weights.items(), key=lambda x: x[1], reverse=True)[:5]
    # All non-zero weights for DNA strip
    all_weights = {k: round(v, 4) for k, v in weights.items() if v > 0.005}

    return {
        "id": row[0],
        "ticker": row[1],
        "publisher_name": row[3],
        "description": row[4],
        "sharpe": row[6],
        "hit_rate": row[7],
        "ic": row[8],
        "data_start": row[9],
        "data_end": row[10],
        "iterations": row[11],
        "installs": row[13],
        "published_at": row[14],
        "top_weights": [{"signal": k, "weight": round(v, 3)} for k, v in top_weights if v > 0.01],
        "all_weights": all_weights,
    }
