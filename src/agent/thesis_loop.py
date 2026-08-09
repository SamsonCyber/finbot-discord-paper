"""Thesis close-loop helpers: paper research stubs + durable outcomes.

No new agent architecture. Per-user isolation via integer/string user_id keys
in paper_trading SQLite (research_stubs + thesis_outcomes tables).
"""

from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from src.agent.safe_ticker import safe_ticker

OUTCOMES = frozenset({"hit", "miss", "partial"})

_db_lock = threading.Lock()
_local = threading.local()
_DB_PATH: Path | None = None


def _default_db_path() -> Path:
    # Same default tree as paper_trading
    try:
        from src.paper_trading import DB_PATH

        return Path(DB_PATH)
    except Exception:
        return Path(__file__).resolve().parents[2] / "data" / "paper_trading.db"


def set_thesis_loop_db_path(path: Path | str) -> None:
    """Point stubs/outcomes at a temp DB (tests). Resets thread-local conn."""
    global _DB_PATH
    _DB_PATH = Path(path)
    _DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(_local, "conn") and _local.conn is not None:
        try:
            _local.conn.close()
        except Exception:
            pass
        _local.conn = None
    init_thesis_loop_db()


def _get_conn() -> sqlite3.Connection:
    path = _DB_PATH or _default_db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    if not hasattr(_local, "conn") or _local.conn is None:
        _local.conn = sqlite3.connect(str(path), timeout=10)
        _local.conn.execute("PRAGMA journal_mode=WAL")
        _local.conn.execute("PRAGMA synchronous=NORMAL")
        _local.conn.row_factory = sqlite3.Row
    return _local.conn


def init_thesis_loop_db() -> None:
    with _db_lock:
        conn = _get_conn()
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS research_stubs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                symbol TEXT NOT NULL,
                stance TEXT,
                invalidation TEXT,
                one_liner TEXT,
                as_of_price REAL,
                status TEXT NOT NULL DEFAULT 'open',
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_research_stubs_user
                ON research_stubs(user_id, symbol, status);

            CREATE TABLE IF NOT EXISTS thesis_outcomes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                symbol TEXT NOT NULL,
                outcome TEXT NOT NULL,
                reason TEXT,
                closed_at REAL NOT NULL,
                stub_id INTEGER
            );
            CREATE INDEX IF NOT EXISTS idx_thesis_outcomes_user
                ON thesis_outcomes(user_id, symbol, closed_at DESC);
            """
        )
        conn.commit()


def _uid(user_id: int | str) -> str:
    try:
        return str(int(user_id))
    except (TypeError, ValueError):
        raw = str(user_id).strip()
        if not raw or ".." in raw or "/" in raw or "\\" in raw:
            raise ValueError("invalid user_id") from None
        return raw


def create_paper_research_stub(
    user_id: int | str,
    ticker: str,
    *,
    stance: str = "",
    invalidation: str = "",
    one_liner: str = "",
    as_of_price: float | None = None,
) -> dict[str, Any]:
    """Upsert an open research stub for this user+ticker (paper research only)."""
    init_thesis_loop_db()
    uid = _uid(user_id)
    t = safe_ticker(ticker or "")
    if not t:
        return {"ok": False, "error": "invalid ticker"}
    now = time.time()
    price: float | None
    try:
        price = float(as_of_price) if as_of_price is not None and str(as_of_price) != "" else None
    except (TypeError, ValueError):
        price = None
    with _db_lock:
        conn = _get_conn()
        existing = conn.execute(
            "SELECT id FROM research_stubs WHERE user_id = ? AND symbol = ? AND status = 'open' "
            "ORDER BY id DESC LIMIT 1",
            (uid, t),
        ).fetchone()
        if existing:
            conn.execute(
                "UPDATE research_stubs SET stance = ?, invalidation = ?, one_liner = ?, "
                "as_of_price = COALESCE(?, as_of_price), updated_at = ? WHERE id = ?",
                (
                    (stance or "")[:80],
                    (invalidation or "")[:400],
                    (one_liner or "")[:400],
                    price,
                    now,
                    int(existing["id"]),
                ),
            )
            conn.commit()
            stub_id = int(existing["id"])
            created = False
        else:
            cur = conn.execute(
                "INSERT INTO research_stubs "
                "(user_id, symbol, stance, invalidation, one_liner, as_of_price, status, "
                "created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, 'open', ?, ?)",
                (
                    uid,
                    t,
                    (stance or "")[:80],
                    (invalidation or "")[:400],
                    (one_liner or "")[:400],
                    price,
                    now,
                    now,
                ),
            )
            conn.commit()
            stub_id = int(cur.lastrowid)
            created = True
    return {
        "ok": True,
        "stub_id": stub_id,
        "user_id": uid,
        "ticker": t,
        "created": created,
        "status": "open",
        "note": "paper research stub only; no live orders",
    }


def get_paper_research_stub(user_id: int | str, ticker: str) -> dict[str, Any] | None:
    init_thesis_loop_db()
    uid = _uid(user_id)
    t = safe_ticker(ticker or "")
    if not t:
        return None
    with _db_lock:
        row = (
            _get_conn()
            .execute(
                "SELECT * FROM research_stubs WHERE user_id = ? AND symbol = ? "
                "ORDER BY updated_at DESC LIMIT 1",
                (uid, t),
            )
            .fetchone()
        )
    if not row:
        return None
    return dict(row)


def list_paper_research_stubs(
    user_id: int | str, *, status: str | None = "open", limit: int = 40
) -> list[dict[str, Any]]:
    init_thesis_loop_db()
    uid = _uid(user_id)
    lim = max(1, min(int(limit), 100))
    with _db_lock:
        if status:
            rows = (
                _get_conn()
                .execute(
                    "SELECT * FROM research_stubs WHERE user_id = ? AND status = ? "
                    "ORDER BY updated_at DESC LIMIT ?",
                    (uid, status, lim),
                )
                .fetchall()
            )
        else:
            rows = (
                _get_conn()
                .execute(
                    "SELECT * FROM research_stubs WHERE user_id = ? "
                    "ORDER BY updated_at DESC LIMIT ?",
                    (uid, lim),
                )
                .fetchall()
            )
    return [dict(r) for r in rows]


def record_thesis_outcome(
    user_id: int | str,
    ticker: str,
    outcome: str,
    reason: str = "",
) -> dict[str, Any]:
    """Close loop: record hit/miss/partial for this user's thesis on ticker."""
    init_thesis_loop_db()
    uid = _uid(user_id)
    t = safe_ticker(ticker or "")
    if not t:
        return {"ok": False, "error": "invalid ticker"}
    oc = (outcome or "").strip().lower()
    if oc not in OUTCOMES:
        return {"ok": False, "error": f"outcome must be one of {sorted(OUTCOMES)}"}
    reason_s = " ".join(str(reason or "").split())[:500]
    now = time.time()
    stub_id: int | None = None
    with _db_lock:
        conn = _get_conn()
        stub = conn.execute(
            "SELECT id FROM research_stubs WHERE user_id = ? AND symbol = ? AND status = 'open' "
            "ORDER BY id DESC LIMIT 1",
            (uid, t),
        ).fetchone()
        if stub:
            stub_id = int(stub["id"])
            conn.execute(
                "UPDATE research_stubs SET status = 'closed', updated_at = ? WHERE id = ?",
                (now, stub_id),
            )
        cur = conn.execute(
            "INSERT INTO thesis_outcomes (user_id, symbol, outcome, reason, closed_at, stub_id) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (uid, t, oc, reason_s, now, stub_id),
        )
        conn.commit()
        oid = int(cur.lastrowid)
    return {
        "ok": True,
        "outcome_id": oid,
        "user_id": uid,
        "ticker": t,
        "outcome": oc,
        "reason": reason_s,
        "stub_id": stub_id,
        "closed_at": now,
    }


def list_thesis_outcomes(
    user_id: int | str,
    ticker: str | None = None,
    *,
    limit: int = 40,
) -> list[dict[str, Any]]:
    init_thesis_loop_db()
    uid = _uid(user_id)
    lim = max(1, min(int(limit), 100))
    with _db_lock:
        if ticker:
            t = safe_ticker(ticker or "")
            if not t:
                return []
            rows = (
                _get_conn()
                .execute(
                    "SELECT * FROM thesis_outcomes WHERE user_id = ? AND symbol = ? "
                    "ORDER BY closed_at DESC LIMIT ?",
                    (uid, t, lim),
                )
                .fetchall()
            )
        else:
            rows = (
                _get_conn()
                .execute(
                    "SELECT * FROM thesis_outcomes WHERE user_id = ? "
                    "ORDER BY closed_at DESC LIMIT ?",
                    (uid, lim),
                )
                .fetchall()
            )
    return [dict(r) for r in rows]


def export_thesis_markdown(
    bundle: dict[str, Any],
    *,
    user_id: int | str,
    export_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Write a local markdown artifact from compile_thesis_bundle output."""
    t = safe_ticker(str((bundle or {}).get("ticker") or ""))
    if not t:
        return {"ok": False, "error": "invalid ticker"}
    uid = _uid(user_id)
    root = (
        Path(export_dir)
        if export_dir
        else (Path(__file__).resolve().parents[2] / "data" / "thesis_exports")
    )
    out_dir = root / uid
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{t}.md"
    card = (bundle or {}).get("card") or {}
    notes = (bundle or {}).get("notes") or []
    lines = [
        f"# Thesis export · {t}",
        f"user_id={uid}",
        "",
        "## Card",
    ]
    if isinstance(card, dict) and card:
        for k in (
            "stance",
            "conviction",
            "one_liner",
            "bull",
            "bear",
            "invalidation",
            "as_of_price",
            "data_notes",
        ):
            if card.get(k) not in (None, ""):
                lines.append(f"- **{k}:** {card.get(k)}")
    else:
        lines.append("_no card_")
    lines.append("")
    lines.append("## Notes")
    if notes:
        for n in notes:
            if not isinstance(n, dict):
                continue
            lines.append(f"- [{n.get('kind') or 'note'}] {n.get('body') or ''}")
    else:
        lines.append("_no notes_")
    lines.append("")
    lines.append("_Export only. Data plane for this user. Paper research._")
    text = "\n".join(lines)
    path.write_text(text, encoding="utf-8")
    return {
        "ok": True,
        "path": str(path),
        "ticker": t,
        "user_id": uid,
        "bytes": len(text.encode("utf-8")),
        "markdown": text,
    }
