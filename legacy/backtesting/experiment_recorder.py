"""
Experiment Recorder — Unified research artifact storage.

One SQLite table. One file. Zero ops. Same philosophy as auth.db.

Every research run (autoresearch, autoreason, walk-forward, hypothesis test,
wave tuning, etc.) gets recorded with its config and metrics in a queryable
format. Replaces the scattered JSON files in data/research/, data/optimization/,
data/experiments/, etc.

Usage:
    from src.backtesting.experiment_recorder import get_recorder

    rec = get_recorder()

    # Record a run
    run_id = rec.record(
        experiment_type="autoresearch",
        name="AAPL signal optimization",
        config={"symbol": "AAPL", "max_iterations": 10, "horizon": 20},
        metrics={"best_sharpe": 1.42, "hit_rate": 0.63, "converged": True},
        tags=["production", "credit_signal"],
    )

    # Query runs
    runs = rec.query(experiment_type="autoresearch", min_sharpe=1.0)
    best = rec.best("autoresearch", metric="best_sharpe", symbol="AAPL")

    # Get full history
    all_runs = rec.list(limit=50)
"""

import json
import logging
import sqlite3
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field

log = logging.getLogger(__name__)

DB_PATH = Path("data/experiments.db")


@dataclass
class ExperimentRun:
    """One recorded experiment run."""
    run_id: str
    experiment_type: str       # "autoresearch", "autoreason", "walk_forward", "hypothesis", "wave_tuning"
    name: str
    config: Dict[str, Any]
    metrics: Dict[str, Any]
    tags: List[str]
    created_at: str            # ISO timestamp
    duration_seconds: float
    status: str                # "completed", "failed", "interrupted"
    notes: str


class ExperimentRecorder:
    """
    SQLite-backed experiment recorder.

    Thread-safe via connection-per-call with WAL mode.
    Schema auto-creates on first use.
    """

    def __init__(self, db_path: Path = None):
        self.db_path = db_path or DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._init_schema()

    def _get_conn(self) -> sqlite3.Connection:
        if not hasattr(self._local, 'conn') or self._local.conn is None:
            self._local.conn = sqlite3.connect(
                str(self.db_path),
                check_same_thread=False,
            )
            self._local.conn.execute("PRAGMA journal_mode=WAL")
            self._local.conn.execute("PRAGMA busy_timeout=5000")
            self._local.conn.row_factory = sqlite3.Row
        return self._local.conn

    def _init_schema(self):
        conn = self._get_conn()
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS experiments (
                run_id TEXT PRIMARY KEY,
                experiment_type TEXT NOT NULL,
                name TEXT NOT NULL,
                config_json TEXT NOT NULL,
                metrics_json TEXT NOT NULL,
                tags_json TEXT NOT NULL DEFAULT '[]',
                created_at TEXT NOT NULL,
                duration_seconds REAL DEFAULT 0,
                status TEXT DEFAULT 'completed',
                notes TEXT DEFAULT ''
            );

            CREATE INDEX IF NOT EXISTS idx_exp_type
                ON experiments(experiment_type);
            CREATE INDEX IF NOT EXISTS idx_exp_created
                ON experiments(created_at);
            CREATE INDEX IF NOT EXISTS idx_exp_status
                ON experiments(status);
        """)
        conn.commit()

    def _generate_run_id(self, experiment_type: str) -> str:
        """Short unique run ID: type prefix + timestamp + random suffix."""
        import hashlib
        import os
        prefix = experiment_type[:4].upper()
        ts = int(time.time())
        rand = hashlib.sha256(os.urandom(8)).hexdigest()[:6]
        return f"{prefix}-{ts}-{rand}"

    def record(
        self,
        experiment_type: str,
        name: str,
        config: Dict[str, Any],
        metrics: Dict[str, Any],
        tags: Optional[List[str]] = None,
        duration_seconds: float = 0,
        status: str = "completed",
        notes: str = "",
        run_id: Optional[str] = None,
    ) -> str:
        """
        Record an experiment run. Returns the run_id.

        Args:
            experiment_type: Category ("autoresearch", "autoreason", "walk_forward",
                           "hypothesis", "wave_tuning", "backtest")
            name: Human-readable description
            config: Full configuration dict (serialized as JSON)
            metrics: Result metrics dict (serialized as JSON)
            tags: Optional labels for filtering
            duration_seconds: How long the run took
            status: "completed", "failed", or "interrupted"
            notes: Free-text notes
            run_id: Optional explicit run_id (auto-generated if omitted)
        """
        run_id = run_id or self._generate_run_id(experiment_type)
        created_at = time.strftime("%Y-%m-%dT%H:%M:%S+00:00")

        conn = self._get_conn()
        conn.execute(
            """INSERT INTO experiments
               (run_id, experiment_type, name, config_json, metrics_json,
                tags_json, created_at, duration_seconds, status, notes)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                run_id,
                experiment_type,
                name,
                json.dumps(config),
                json.dumps(metrics),
                json.dumps(tags or []),
                created_at,
                duration_seconds,
                status,
                notes,
            ),
        )
        conn.commit()
        log.info("Recorded experiment %s: %s (%s)", run_id, name, experiment_type)
        return run_id

    def _row_to_run(self, row: sqlite3.Row) -> ExperimentRun:
        return ExperimentRun(
            run_id=row["run_id"],
            experiment_type=row["experiment_type"],
            name=row["name"],
            config=json.loads(row["config_json"]),
            metrics=json.loads(row["metrics_json"]),
            tags=json.loads(row["tags_json"]),
            created_at=row["created_at"],
            duration_seconds=row["duration_seconds"],
            status=row["status"],
            notes=row["notes"],
        )

    def get(self, run_id: str) -> Optional[ExperimentRun]:
        """Get a single run by ID."""
        conn = self._get_conn()
        row = conn.execute(
            "SELECT * FROM experiments WHERE run_id = ?", (run_id,)
        ).fetchone()
        return self._row_to_run(row) if row else None

    def list(
        self,
        experiment_type: Optional[str] = None,
        status: Optional[str] = None,
        tag: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> List[ExperimentRun]:
        """List runs with optional filters, newest first."""
        conditions = []
        params = []

        if experiment_type:
            conditions.append("experiment_type = ?")
            params.append(experiment_type)
        if status:
            conditions.append("status = ?")
            params.append(status)
        if tag:
            conditions.append("tags_json LIKE ?")
            params.append(f'%"{tag}"%')

        where = " WHERE " + " AND ".join(conditions) if conditions else ""
        sql = f"SELECT * FROM experiments{where} ORDER BY created_at DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])

        conn = self._get_conn()
        rows = conn.execute(sql, params).fetchall()
        return [self._row_to_run(r) for r in rows]

    def query(
        self,
        experiment_type: Optional[str] = None,
        symbol: Optional[str] = None,
        min_sharpe: Optional[float] = None,
        min_hit_rate: Optional[float] = None,
        converged_only: bool = False,
        limit: int = 50,
    ) -> List[ExperimentRun]:
        """
        Query runs with metric-level filters.

        Metric filters use JSON extraction (SQLite json_extract).
        Symbol filter checks config_json for a 'symbol' key.
        """
        conditions = ["status = 'completed'"]
        params: list = []

        if experiment_type:
            conditions.append("experiment_type = ?")
            params.append(experiment_type)
        if symbol:
            conditions.append("json_extract(config_json, '$.symbol') = ?")
            params.append(symbol)
        if min_sharpe is not None:
            conditions.append(
                "CAST(json_extract(metrics_json, '$.best_sharpe') AS REAL) >= ?"
            )
            params.append(min_sharpe)
        if min_hit_rate is not None:
            conditions.append(
                "CAST(json_extract(metrics_json, '$.hit_rate') AS REAL) >= ?"
            )
            params.append(min_hit_rate)
        if converged_only:
            conditions.append(
                "json_extract(metrics_json, '$.converged') = 1"
            )

        where = " WHERE " + " AND ".join(conditions)
        sql = f"SELECT * FROM experiments{where} ORDER BY created_at DESC LIMIT ?"
        params.append(limit)

        conn = self._get_conn()
        rows = conn.execute(sql, params).fetchall()
        return [self._row_to_run(r) for r in rows]

    def best(
        self,
        experiment_type: str,
        metric: str = "best_sharpe",
        symbol: Optional[str] = None,
        limit: int = 1,
    ) -> List[ExperimentRun]:
        """
        Get the best run(s) by a specific metric.

        Args:
            experiment_type: Filter by type
            metric: JSON key in metrics_json to sort by (descending)
            symbol: Optional symbol filter
            limit: Number of top runs to return
        """
        conditions = ["status = 'completed'", "experiment_type = ?"]
        params: list = [experiment_type]

        if symbol:
            conditions.append("json_extract(config_json, '$.symbol') = ?")
            params.append(symbol)

        where = " WHERE " + " AND ".join(conditions)
        sql = (
            f"SELECT * FROM experiments{where} "
            f"ORDER BY CAST(json_extract(metrics_json, '$.{metric}') AS REAL) DESC "
            f"LIMIT ?"
        )
        params.append(limit)

        conn = self._get_conn()
        rows = conn.execute(sql, params).fetchall()
        return [self._row_to_run(r) for r in rows]

    def compare(
        self,
        run_ids: List[str],
    ) -> List[ExperimentRun]:
        """Load multiple runs for side-by-side comparison."""
        placeholders = ",".join("?" for _ in run_ids)
        sql = f"SELECT * FROM experiments WHERE run_id IN ({placeholders})"
        conn = self._get_conn()
        rows = conn.execute(sql, run_ids).fetchall()
        return [self._row_to_run(r) for r in rows]

    def update_notes(self, run_id: str, notes: str):
        """Update notes on an existing run."""
        conn = self._get_conn()
        conn.execute(
            "UPDATE experiments SET notes = ? WHERE run_id = ?",
            (notes, run_id),
        )
        conn.commit()

    def delete(self, run_id: str):
        """Delete a run."""
        conn = self._get_conn()
        conn.execute("DELETE FROM experiments WHERE run_id = ?", (run_id,))
        conn.commit()

    def stats(self) -> Dict[str, Any]:
        """Summary statistics across all experiments."""
        conn = self._get_conn()

        total = conn.execute("SELECT COUNT(*) FROM experiments").fetchone()[0]

        type_counts = {}
        rows = conn.execute(
            "SELECT experiment_type, COUNT(*) as cnt FROM experiments GROUP BY experiment_type"
        ).fetchall()
        for r in rows:
            type_counts[r["experiment_type"]] = r["cnt"]

        status_counts = {}
        rows = conn.execute(
            "SELECT status, COUNT(*) as cnt FROM experiments GROUP BY status"
        ).fetchall()
        for r in rows:
            status_counts[r["status"]] = r["cnt"]

        return {
            "total_runs": total,
            "by_type": type_counts,
            "by_status": status_counts,
        }


# ── Singleton ──────────────────────────────────────────────────────

_recorder: Optional[ExperimentRecorder] = None
_recorder_lock = threading.Lock()


def get_recorder(db_path: Path = None) -> ExperimentRecorder:
    """Get or create the global experiment recorder."""
    global _recorder
    if _recorder is None:
        with _recorder_lock:
            if _recorder is None:
                _recorder = ExperimentRecorder(db_path)
    return _recorder
