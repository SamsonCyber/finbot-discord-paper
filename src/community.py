"""
Community Intelligence — Cross-user experiment aggregation and collective learning.

Records every user's research results, computes ensemble weights, detects
regime shifts and strategy crowding, and feeds the hypothesis factory with
community-validated experiments.

Storage: SQLite at data/community.db (WAL mode for concurrent reads).
All aggregation happens on WRITE (when experiments complete), so reads are
pre-computed and fast (<3ms).
"""

import json
import math
import time
import sqlite3
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple

DATA_DIR = Path(__file__).parent.parent / "data"
DB_PATH = DATA_DIR / "community.db"

# Thresholds
MAX_USER_INFLUENCE = 0.30       # No single user > 30% of ensemble weight
CROWDING_ALERT_THRESHOLD = 0.85 # Cosine similarity above this = crowding
CROWDING_MIN_USERS = 5          # Need this many users before crowding alerts
REGIME_DIVERGENCE_THRESHOLD = 0.05  # 5pp drop in recent vs prior HR
PROMOTE_MIN_TICKERS = 3         # Hypothesis accepted on N+ tickers → promoted
ARCHIVE_MIN_TESTS = 10          # Tested N+ times with <10% acceptance → archived
ARCHIVE_MAX_RATE = 0.10


# ─── Database Setup ───────────────────────────────────────────────────

def _get_db() -> sqlite3.Connection:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=5000")

    conn.execute("""
        CREATE TABLE IF NOT EXISTS experiment_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            ticker TEXT NOT NULL,
            hypothesis TEXT NOT NULL,
            accepted BOOLEAN NOT NULL,
            delta_hr REAL,
            delta_ic REAL,
            delta_sharpe REAL,
            baseline_hr REAL,
            baseline_ic REAL,
            n_observations INTEGER,
            source TEXT DEFAULT 'hardcoded',
            logged_at REAL NOT NULL
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS weight_snapshot (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            ticker TEXT NOT NULL,
            weights TEXT NOT NULL,
            sharpe REAL,
            hit_rate REAL,
            ic REAL,
            source TEXT DEFAULT 'auto_research',
            snapped_at REAL NOT NULL
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS ticker_aggregate (
            ticker TEXT PRIMARY KEY,
            ensemble_weights TEXT,
            ensemble_sharpe REAL,
            ensemble_hr REAL,
            ensemble_ic REAL,
            n_contributors INTEGER DEFAULT 0,
            best_user_hr REAL,
            best_user_id INTEGER,
            best_horizon INTEGER,
            regime_preference TEXT,
            crowding_score REAL DEFAULT 0,
            crowding_alert BOOLEAN DEFAULT 0,
            avg_recent_hr REAL,
            avg_prior_hr REAL,
            regime_divergence REAL DEFAULT 0,
            updated_at REAL
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS hypothesis_pool (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            hypothesis TEXT UNIQUE NOT NULL,
            description TEXT,
            generator TEXT,
            spec TEXT,
            times_tested INTEGER DEFAULT 0,
            times_accepted INTEGER DEFAULT 0,
            acceptance_rate REAL DEFAULT 0,
            avg_delta_hr REAL DEFAULT 0,
            avg_delta_ic REAL DEFAULT 0,
            tickers_tested TEXT DEFAULT '[]',
            tickers_accepted TEXT DEFAULT '[]',
            promoted BOOLEAN DEFAULT 0,
            archived BOOLEAN DEFAULT 0,
            created_at REAL,
            updated_at REAL
        )
    """)

    # Indexes for fast lookups
    conn.execute("CREATE INDEX IF NOT EXISTS idx_explog_ticker ON experiment_log(ticker)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_explog_hyp ON experiment_log(hypothesis)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_explog_time ON experiment_log(logged_at)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_ws_ticker ON weight_snapshot(ticker)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_ws_user_ticker ON weight_snapshot(user_id, ticker)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_hp_promoted ON hypothesis_pool(promoted)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_hp_acceptance ON hypothesis_pool(acceptance_rate DESC)")
    conn.commit()
    return conn


# ─── Recording ────────────────────────────────────────────────────────

def log_experiments(user_id: int, ticker: str, experiments: list):
    """
    Record experiment results from a user's research run.
    Each entry in `experiments` should have: hypothesis, accepted,
    delta_hr, delta_ic, delta_sharpe, baseline_hr, baseline_ic, n_observations.
    Triggers aggregation after insert.
    """
    ticker = ticker.upper()
    now = time.time()
    conn = _get_db()
    try:
        for exp in experiments:
            source = exp.get("source", "hardcoded")
            conn.execute("""
                INSERT INTO experiment_log
                (user_id, ticker, hypothesis, accepted, delta_hr, delta_ic,
                 delta_sharpe, baseline_hr, baseline_ic, n_observations, source, logged_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                user_id, ticker,
                exp.get("hypothesis", ""),
                bool(exp.get("accepted", False)),
                exp.get("delta_hr", 0),
                exp.get("delta_ic", 0),
                exp.get("delta_sharpe", 0),
                exp.get("baseline_hr", 0),
                exp.get("baseline_ic", 0),
                exp.get("n_observations", 0),
                source, now,
            ))
            # Update hypothesis pool stats
            _update_hypothesis_stats(
                conn, exp.get("hypothesis", ""), ticker,
                bool(exp.get("accepted", False)),
                exp.get("delta_hr", 0), exp.get("delta_ic", 0),
                source=source, description=exp.get("description", ""),
            )
        conn.commit()
    finally:
        conn.close()

    # Recompute aggregates (cheap — single ticker)
    _recompute_ticker_aggregate(ticker)


def log_weights(user_id: int, ticker: str, weights: Dict[str, float],
                metrics: Dict, source: str = "auto_research"):
    """
    Record a weight snapshot from a completed research run.
    metrics should have: sharpe, hit_rate, ic.
    Triggers aggregation after insert.
    """
    ticker = ticker.upper()
    conn = _get_db()
    try:
        conn.execute("""
            INSERT INTO weight_snapshot
            (user_id, ticker, weights, sharpe, hit_rate, ic, source, snapped_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            user_id, ticker,
            json.dumps(weights),
            metrics.get("sharpe"),
            metrics.get("hit_rate"),
            metrics.get("ic"),
            source,
            time.time(),
        ))
        conn.commit()
    finally:
        conn.close()

    _recompute_ticker_aggregate(ticker)


# ─── Aggregation (write-time, per-ticker) ─────────────────────────────

def _recompute_ticker_aggregate(ticker: str):
    """
    Recompute ensemble weights, crowding score, and regime divergence
    for a single ticker. Called after every log_experiments / log_weights.
    """
    ticker = ticker.upper()
    conn = _get_db()
    try:
        # Get most recent weight snapshot per user for this ticker
        rows = conn.execute("""
            SELECT ws.user_id, ws.weights, ws.sharpe, ws.hit_rate, ws.ic
            FROM weight_snapshot ws
            INNER JOIN (
                SELECT user_id, MAX(snapped_at) as max_snap
                FROM weight_snapshot WHERE ticker = ?
                GROUP BY user_id
            ) latest ON ws.user_id = latest.user_id AND ws.snapped_at = latest.max_snap
            WHERE ws.ticker = ?
        """, (ticker, ticker)).fetchall()

        if not rows:
            conn.close()
            return

        n_contributors = len(rows)

        # Parse weight vectors and sharpe ratios
        user_weights = []
        sharpe_scores = []
        hit_rates = []
        ics = []
        best_hr = -1.0
        best_uid = None

        for uid, w_json, sharpe, hr, ic in rows:
            w = json.loads(w_json) if w_json else {}
            if not w:
                continue
            user_weights.append((uid, w))
            s = max(sharpe or 0, 0.01)  # floor at 0.01 to avoid zero weight
            sharpe_scores.append(s)
            hit_rates.append(hr or 0.5)
            ics.append(ic or 0)
            if (hr or 0) > best_hr:
                best_hr = hr or 0
                best_uid = uid

        if not user_weights:
            conn.close()
            return

        # ── Ensemble weights (sharpe-weighted average, 30% cap per user) ──
        total_sharpe = sum(sharpe_scores)
        raw_influence = [s / total_sharpe for s in sharpe_scores]

        # Cap any single user at MAX_USER_INFLUENCE
        capped = _cap_influence(raw_influence, MAX_USER_INFLUENCE)

        # Collect all signal names across users
        all_signals = set()
        for _, w in user_weights:
            all_signals.update(w.keys())

        # Weighted average per signal
        ensemble = {}
        for sig in all_signals:
            val = sum(
                capped[i] * user_weights[i][1].get(sig, 0)
                for i in range(len(user_weights))
            )
            ensemble[sig] = round(val, 6)

        # Normalize so weights sum to 1
        total = sum(abs(v) for v in ensemble.values())
        if total > 0:
            ensemble = {k: round(v / total, 6) for k, v in ensemble.items()}

        ensemble_sharpe = sum(capped[i] * sharpe_scores[i] for i in range(len(capped)))
        ensemble_hr = sum(capped[i] * hit_rates[i] for i in range(len(capped)))
        ensemble_ic = sum(capped[i] * ics[i] for i in range(len(capped)))

        # ── Crowding score (mean pairwise cosine similarity) ──
        crowding = _compute_crowding(user_weights)
        crowding_alert = (crowding > CROWDING_ALERT_THRESHOLD
                          and n_contributors >= CROWDING_MIN_USERS)

        # ── Regime divergence (recent 7d vs prior 30d hit rates) ──
        now = time.time()
        seven_days = 7 * 86400
        thirty_days = 30 * 86400

        recent_rows = conn.execute("""
            SELECT hit_rate FROM weight_snapshot
            WHERE ticker = ? AND snapped_at > ? AND hit_rate IS NOT NULL
        """, (ticker, now - seven_days)).fetchall()

        prior_rows = conn.execute("""
            SELECT hit_rate FROM weight_snapshot
            WHERE ticker = ? AND snapped_at > ? AND snapped_at <= ? AND hit_rate IS NOT NULL
        """, (ticker, now - thirty_days, now - seven_days)).fetchall()

        avg_recent = (sum(r[0] for r in recent_rows) / len(recent_rows)) if recent_rows else None
        avg_prior = (sum(r[0] for r in prior_rows) / len(prior_rows)) if prior_rows else None
        regime_div = abs(avg_recent - avg_prior) if (avg_recent is not None and avg_prior is not None) else 0

        # ── Upsert aggregate ──
        conn.execute("""
            INSERT INTO ticker_aggregate
            (ticker, ensemble_weights, ensemble_sharpe, ensemble_hr, ensemble_ic,
             n_contributors, best_user_hr, best_user_id, crowding_score, crowding_alert,
             avg_recent_hr, avg_prior_hr, regime_divergence, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(ticker) DO UPDATE SET
                ensemble_weights = excluded.ensemble_weights,
                ensemble_sharpe = excluded.ensemble_sharpe,
                ensemble_hr = excluded.ensemble_hr,
                ensemble_ic = excluded.ensemble_ic,
                n_contributors = excluded.n_contributors,
                best_user_hr = excluded.best_user_hr,
                best_user_id = excluded.best_user_id,
                crowding_score = excluded.crowding_score,
                crowding_alert = excluded.crowding_alert,
                avg_recent_hr = excluded.avg_recent_hr,
                avg_prior_hr = excluded.avg_prior_hr,
                regime_divergence = excluded.regime_divergence,
                updated_at = excluded.updated_at
        """, (
            ticker, json.dumps(ensemble), round(ensemble_sharpe, 4),
            round(ensemble_hr, 4), round(ensemble_ic, 6),
            n_contributors, best_hr, best_uid,
            round(crowding, 4), crowding_alert,
            round(avg_recent, 4) if avg_recent is not None else None,
            round(avg_prior, 4) if avg_prior is not None else None,
            round(regime_div, 4), time.time(),
        ))
        conn.commit()
    finally:
        conn.close()


def _cap_influence(weights: list, cap: float) -> list:
    """
    Cap each weight at `cap` and normalize to sum to 1.0.
    When N is small (N*cap < 1), uses 1/N as floor since the cap
    is infeasible otherwise. Iterates to convergence.
    """
    n = len(weights)
    if n == 0:
        return weights
    # Effective cap: at least 1/N (ensures feasibility)
    effective_cap = max(cap, 1.0 / n)
    capped = list(weights)
    for _ in range(20):
        capped = [min(w, effective_cap) for w in capped]
        total = sum(capped)
        if total > 0:
            capped = [c / total for c in capped]
        if all(c <= effective_cap + 1e-9 for c in capped):
            break
    return capped


def _compute_crowding(user_weights: list) -> float:
    """Mean pairwise cosine similarity of user weight vectors."""
    if len(user_weights) < 2:
        return 0.0

    # Build aligned vectors
    all_signals = set()
    for _, w in user_weights:
        all_signals.update(w.keys())
    signals = sorted(all_signals)

    vectors = []
    for _, w in user_weights:
        vec = np.array([w.get(s, 0) for s in signals], dtype=np.float64)
        norm = np.linalg.norm(vec)
        if norm > 0:
            vectors.append(vec / norm)

    if len(vectors) < 2:
        return 0.0

    # Mean pairwise cosine similarity
    sims = []
    for i in range(len(vectors)):
        for j in range(i + 1, len(vectors)):
            sims.append(float(np.dot(vectors[i], vectors[j])))

    return sum(sims) / len(sims) if sims else 0.0


def _update_hypothesis_stats(conn: sqlite3.Connection, hypothesis: str,
                             ticker: str, accepted: bool,
                             delta_hr: float, delta_ic: float,
                             source: str = "hardcoded",
                             description: str = ""):
    """Update hypothesis pool stats. Creates entry if not exists."""
    if not hypothesis:
        return

    now = time.time()
    row = conn.execute(
        "SELECT times_tested, times_accepted, avg_delta_hr, avg_delta_ic, "
        "tickers_tested, tickers_accepted FROM hypothesis_pool WHERE hypothesis = ?",
        (hypothesis,)
    ).fetchone()

    if row:
        tested = row[0] + 1
        acc = row[1] + (1 if accepted else 0)
        # Running average of deltas
        avg_hr = (row[2] * row[0] + delta_hr) / tested
        avg_ic = (row[3] * row[0] + delta_ic) / tested
        tickers_tested = set(json.loads(row[4] or "[]"))
        tickers_accepted = set(json.loads(row[5] or "[]"))
        tickers_tested.add(ticker)
        if accepted:
            tickers_accepted.add(ticker)

        rate = acc / tested if tested > 0 else 0
        promoted = len(tickers_accepted) >= PROMOTE_MIN_TICKERS
        archived = (tested >= ARCHIVE_MIN_TESTS and rate < ARCHIVE_MAX_RATE)

        conn.execute("""
            UPDATE hypothesis_pool SET
                times_tested = ?, times_accepted = ?, acceptance_rate = ?,
                avg_delta_hr = ?, avg_delta_ic = ?,
                tickers_tested = ?, tickers_accepted = ?,
                promoted = ?, archived = ?, updated_at = ?
            WHERE hypothesis = ?
        """, (
            tested, acc, round(rate, 4),
            round(avg_hr, 6), round(avg_ic, 6),
            json.dumps(sorted(tickers_tested)), json.dumps(sorted(tickers_accepted)),
            promoted, archived, now, hypothesis,
        ))
    else:
        tickers_tested = [ticker]
        tickers_accepted = [ticker] if accepted else []
        rate = 1.0 if accepted else 0.0

        conn.execute("""
            INSERT INTO hypothesis_pool
            (hypothesis, description, generator, spec, times_tested, times_accepted,
             acceptance_rate, avg_delta_hr, avg_delta_ic, tickers_tested, tickers_accepted,
             promoted, archived, created_at, updated_at)
            VALUES (?, ?, ?, ?, 1, ?, ?, ?, ?, ?, ?, 0, 0, ?, ?)
        """, (
            hypothesis, description, source, "{}",
            1 if accepted else 0, rate,
            round(delta_hr, 6), round(delta_ic, 6),
            json.dumps(tickers_tested), json.dumps(tickers_accepted),
            now, now,
        ))


# ─── Read Functions (all pre-aggregated, fast) ────────────────────────

def get_ensemble_weights(ticker: str) -> Optional[Dict[str, float]]:
    """
    Get community ensemble weights for a ticker.
    Returns None if fewer than 2 contributors (no ensemble possible).
    """
    ticker = ticker.upper()
    conn = _get_db()
    try:
        row = conn.execute(
            "SELECT ensemble_weights, n_contributors FROM ticker_aggregate WHERE ticker = ?",
            (ticker,)
        ).fetchone()
    finally:
        conn.close()

    if not row or (row[1] or 0) < 2:
        return None
    return json.loads(row[0]) if row[0] else None


def get_cold_start_weights(ticker: str) -> Optional[Dict[str, float]]:
    """
    Get the single best user's weights for a ticker (by hit rate).
    Used for cold-start when only 1 user has data.
    """
    ticker = ticker.upper()
    conn = _get_db()
    try:
        row = conn.execute("""
            SELECT ws.weights FROM weight_snapshot ws
            INNER JOIN (
                SELECT user_id, MAX(snapped_at) as max_snap
                FROM weight_snapshot WHERE ticker = ?
                GROUP BY user_id
                ORDER BY hit_rate DESC LIMIT 1
            ) best ON ws.user_id = best.user_id AND ws.snapped_at = best.max_snap
            WHERE ws.ticker = ?
        """, (ticker, ticker)).fetchone()
    finally:
        conn.close()

    if not row:
        return None
    return json.loads(row[0]) if row[0] else None


def get_community_hypotheses(ticker: str, limit: int = 200) -> List[dict]:
    """
    Get hypothesis pool entries relevant to a ticker, ordered by acceptance rate.
    Excludes archived hypotheses. Returns list of dicts with stats.
    """
    ticker = ticker.upper()
    conn = _get_db()
    try:
        rows = conn.execute("""
            SELECT hypothesis, description, generator, times_tested, times_accepted,
                   acceptance_rate, avg_delta_hr, avg_delta_ic, tickers_tested,
                   tickers_accepted, promoted
            FROM hypothesis_pool
            WHERE archived = 0
            ORDER BY acceptance_rate DESC, times_tested DESC
            LIMIT ?
        """, (limit,)).fetchall()
    finally:
        conn.close()

    results = []
    for r in rows:
        tickers_tested = json.loads(r[8] or "[]")
        tickers_accepted = json.loads(r[9] or "[]")
        results.append({
            "hypothesis": r[0],
            "description": r[1],
            "generator": r[2],
            "times_tested": r[3],
            "times_accepted": r[4],
            "acceptance_rate": r[5],
            "avg_delta_hr": r[6],
            "avg_delta_ic": r[7],
            "tickers_tested": tickers_tested,
            "tickers_accepted": tickers_accepted,
            "promoted": bool(r[10]),
            "tested_on_this_ticker": ticker in tickers_tested,
            "accepted_on_this_ticker": ticker in tickers_accepted,
        })
    return results


def get_ticker_intelligence(ticker: str) -> Optional[dict]:
    """Get full pre-aggregated intelligence for a ticker."""
    ticker = ticker.upper()
    conn = _get_db()
    try:
        row = conn.execute("SELECT * FROM ticker_aggregate WHERE ticker = ?", (ticker,)).fetchone()
        if not row:
            return None

        # Also get top experiments for this ticker
        top_exps = conn.execute("""
            SELECT hypothesis, COUNT(*) as n_tested,
                   SUM(CASE WHEN accepted THEN 1 ELSE 0 END) as n_accepted,
                   AVG(delta_hr) as avg_dhr, AVG(delta_ic) as avg_dic
            FROM experiment_log WHERE ticker = ?
            GROUP BY hypothesis
            ORDER BY n_accepted DESC, avg_dhr DESC
            LIMIT 10
        """, (ticker,)).fetchall()
    finally:
        conn.close()

    return {
        "ticker": row[0],
        "ensemble_weights": json.loads(row[1]) if row[1] else {},
        "ensemble_sharpe": row[2],
        "ensemble_hr": row[3],
        "ensemble_ic": row[4],
        "n_contributors": row[5],
        "best_user_hr": row[6],
        "best_user_id": row[7],
        "best_horizon": row[8],
        "regime_preference": row[9],
        "crowding_score": row[10],
        "crowding_alert": bool(row[11]),
        "avg_recent_hr": row[12],
        "avg_prior_hr": row[13],
        "regime_divergence": row[14],
        "top_experiments": [
            {
                "hypothesis": e[0], "times_tested": e[1],
                "times_accepted": e[2], "avg_delta_hr": round(e[3], 4),
                "avg_delta_ic": round(e[4], 6),
            }
            for e in top_exps
        ],
    }


def get_regime_alerts() -> List[dict]:
    """Get tickers with significant regime divergence (recent HR drop)."""
    conn = _get_db()
    try:
        rows = conn.execute("""
            SELECT ticker, avg_recent_hr, avg_prior_hr, regime_divergence, n_contributors
            FROM ticker_aggregate
            WHERE regime_divergence > ? AND avg_recent_hr IS NOT NULL AND avg_prior_hr IS NOT NULL
            ORDER BY regime_divergence DESC
        """, (REGIME_DIVERGENCE_THRESHOLD,)).fetchall()
    finally:
        conn.close()

    return [
        {
            "ticker": r[0],
            "recent_hr": r[1],
            "prior_hr": r[2],
            "divergence": r[3],
            "n_contributors": r[4],
            "direction": "declining" if (r[1] or 0) < (r[2] or 0) else "improving",
        }
        for r in rows
    ]


def get_crowding_alerts() -> List[dict]:
    """Get tickers where users have converged on similar strategies."""
    conn = _get_db()
    try:
        rows = conn.execute("""
            SELECT ticker, crowding_score, n_contributors, ensemble_hr
            FROM ticker_aggregate
            WHERE crowding_alert = 1
            ORDER BY crowding_score DESC
        """, ()).fetchall()
    finally:
        conn.close()

    return [
        {
            "ticker": r[0],
            "crowding_score": r[1],
            "n_contributors": r[2],
            "ensemble_hr": r[3],
        }
        for r in rows
    ]


def get_community_stats() -> dict:
    """High-level community statistics."""
    conn = _get_db()
    try:
        total_exps = conn.execute("SELECT COUNT(*) FROM experiment_log").fetchone()[0]
        total_users = conn.execute("SELECT COUNT(DISTINCT user_id) FROM weight_snapshot").fetchone()[0]
        total_tickers = conn.execute("SELECT COUNT(DISTINCT ticker) FROM weight_snapshot").fetchone()[0]
        novel_discoveries = conn.execute(
            "SELECT COUNT(*) FROM hypothesis_pool WHERE promoted = 1"
        ).fetchone()[0]
        total_hypotheses = conn.execute(
            "SELECT COUNT(*) FROM hypothesis_pool WHERE archived = 0"
        ).fetchone()[0]
    finally:
        conn.close()

    return {
        "total_experiments": total_exps,
        "total_users": total_users,
        "total_tickers": total_tickers,
        "novel_discoveries": novel_discoveries,
        "active_hypotheses": total_hypotheses,
    }
