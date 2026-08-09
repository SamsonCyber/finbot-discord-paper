"""Bridge agent memory ↔ trading-thesis-library agent_board.

Board API (board.py) is keyword-only for add/list.

Default root:
  .../trading-thesis-library/agent_board

Env:
  FINBOT_THESIS_BOARD_ROOT
  FINBOT_BOARD_SYNC=1|0                 master switch
  FINBOT_BOARD_SYNC_FRIENDS=dry_run|live|off   default dry_run
  FINBOT_BOARD_AUTHOR_OWNER=finbot      owner board byline
  FINBOT_BOARD_AUTHOR_FRIEND=finbot-friend   friend prefix (uid suffix added)
  FINBOT_BOARD_AUTHOR=finbot            legacy fallback for owner
"""

from __future__ import annotations

import importlib.util
import os
import sys
import types
from pathlib import Path
from typing import Any

# Prefer env, then Linux prod, then sibling repo, then Windows desktop paths.
# Never pretend a missing Windows path is the answer on Linux (prod CT200).
_REPO_PARENT = Path(__file__).resolve().parents[3]
_PKG_ROOT = Path(__file__).resolve().parents[2]  # market-maker-sim/

_DEFAULT_CANDIDATES = [
    Path("/opt/trading-thesis-library/agent_board"),
    Path("/opt/finbot/agent_board"),
    _PKG_ROOT / "vendor" / "agent_board",
    _PKG_ROOT / "data" / "agent_board",
    _REPO_PARENT / "trading-thesis-library" / "agent_board",
    Path.home() / "Code" / "trading-thesis-library" / "agent_board",
    Path.home() / "OneDrive" / "Desktop" / "Code" / "trading-thesis-library" / "agent_board",
    Path(r"C:\Users\shotg\OneDrive\Desktop\Code\trading-thesis-library\agent_board"),
    Path(r"C:\Code\trading-thesis-library\agent_board"),
]

_MISSING_ROOT_LINUX = Path("/opt/trading-thesis-library/agent_board")
_MISSING_ROOT_WIN = Path(r"C:\Users\shotg\OneDrive\Desktop\Code\trading-thesis-library\agent_board")

_mod: types.ModuleType | None = None


def _candidate_roots() -> list[Path]:
    roots: list[Path] = []
    env = (os.environ.get("FINBOT_THESIS_BOARD_ROOT") or "").strip()
    if env:
        roots.append(Path(env).expanduser())
    roots.extend(_DEFAULT_CANDIDATES)
    # de-dupe while preserving order
    seen: set[str] = set()
    out: list[Path] = []
    for p in roots:
        key = str(p)
        if key in seen:
            continue
        seen.add(key)
        out.append(p)
    return out


def board_root() -> Path:
    """Resolve agent_board directory. Prefer a path that actually has board.py."""
    for p in _candidate_roots():
        try:
            if (p / "board.py").is_file():
                return p
        except OSError:
            continue
    # Error path only: platform-sensible missing root (do not leak Windows on Linux)
    if sys.platform.startswith("win"):
        return _MISSING_ROOT_WIN
    return _MISSING_ROOT_LINUX


def board_enabled() -> bool:
    """Master: board.py present and FINBOT_BOARD_SYNC not off."""
    if (os.environ.get("FINBOT_BOARD_SYNC") or "1").strip().lower() in {
        "0",
        "false",
        "no",
        "off",
    }:
        return False
    return (board_root() / "board.py").is_file()


def friend_board_mode() -> str:
    """How friends write the shared board: dry_run | live | off."""
    raw = (os.environ.get("FINBOT_BOARD_SYNC_FRIENDS") or "dry_run").strip().lower()
    if raw in {"1", "true", "yes", "on", "write", "live"}:
        return "live"
    if raw in {"0", "false", "no", "off", "disable", "disabled"}:
        return "off"
    return "dry_run"


def board_write_mode(*, is_owner: bool) -> str:
    """
    Effective write mode for this caller.
    Returns: off | dry_run | live
    """
    if not board_enabled():
        return "off"
    if is_owner:
        return "live"
    return friend_board_mode()


def board_author() -> str:
    """Legacy: owner/default author."""
    return (
        (os.environ.get("FINBOT_BOARD_AUTHOR_OWNER") or "").strip()
        or (os.environ.get("FINBOT_BOARD_AUTHOR") or "finbot").strip()
        or "finbot"
    ).lower()


def resolve_board_author(
    user_id: str | int | None = None,
    *,
    is_owner: bool = False,
) -> str:
    """
    Attributable board author.
    Owner → finbot (or FINBOT_BOARD_AUTHOR_OWNER).
    Friend → finbot-friend-<last4 of snowflake> so spam is attributable.
    """
    if is_owner:
        return board_author()[:40]
    prefix = (
        os.environ.get("FINBOT_BOARD_AUTHOR_FRIEND") or "finbot-friend"
    ).strip().lower() or "finbot-friend"
    # sanitize prefix
    prefix = "".join(c if c.isalnum() or c in "-_" else "-" for c in prefix)[:24]
    uid = str(user_id or "0").strip()
    digits = "".join(c for c in uid if c.isdigit())
    tail = (digits[-4:] if digits else "anon").zfill(4)[-4:]
    return f"{prefix}-{tail}"[:40]


def load_board() -> types.ModuleType:
    global _mod
    if _mod is not None:
        return _mod
    root = board_root()
    path = root / "board.py"
    if not path.is_file():
        tried = ", ".join(str(p) for p in _candidate_roots()[:5])
        raise FileNotFoundError(
            f"thesis board not found at {path}. Set FINBOT_THESIS_BOARD_ROOT. tried=[{tried}]"
        )
    spec = importlib.util.spec_from_file_location("agent_thesis_board_lib", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load board from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _mod = mod
    return mod


def reset_board_module_cache() -> None:
    """Test helper: drop cached board module after env path changes."""
    global _mod
    _mod = None


def stance_to_conviction(stance: str) -> str:
    s = (stance or "").lower().strip()
    return {
        "bull": "BUY",
        "bear": "SELL",
        "neutral": "WATCH",
        "base": "WATCH",
        "mixed": "SPEC",
    }.get(s, "WATCH")


def list_board(ticker: str | None = None, *, limit: int = 20) -> dict[str, Any]:
    if not board_enabled():
        return {
            "count": 0,
            "theses": [],
            "disabled": True,
            "error": "thesis board unavailable (missing board.py or FINBOT_BOARD_SYNC=off)",
            "root": str(board_root()),
        }
    b = load_board()
    rows = b.list_theses(ticker=ticker or None, limit=int(limit), include_stale=False)
    out = []
    for r in rows or []:
        out.append(
            {
                "id": r.get("id"),
                "ticker": r.get("ticker"),
                "conviction": r.get("conviction"),
                "author": r.get("author"),
                "as_of": r.get("as_of"),
                "add_ons": len(r.get("add_ons") or []),
                "thesis": (r.get("thesis") or "")[:160],
                "source": r.get("source"),
            }
        )
    return {"count": len(out), "theses": out}


def get_board(tid: str) -> dict[str, Any]:
    b = load_board()
    rec = b.get_thesis(tid)
    if not rec:
        return {"ok": False, "error": f"not found: {tid}"}
    return {"ok": True, "record": rec}


def add_board(
    ticker: str,
    thesis: str,
    *,
    conviction: str = "WATCH",
    author: str | None = None,
    source: str = "finbot_dm",
    evidence: list[str] | None = None,
    force: bool = False,
    is_owner: bool = False,
    user_id: str | int | None = None,
    dry_run: bool | None = None,
) -> dict[str, Any]:
    mode = board_write_mode(is_owner=is_owner)
    if dry_run is True:
        mode = "dry_run"
    if dry_run is False and is_owner:
        mode = "live"
    author = author or resolve_board_author(user_id, is_owner=is_owner)
    if mode == "off":
        return {
            "ok": False,
            "skipped": True,
            "reason": "board write off for this caller",
            "author": author,
            "mode": mode,
        }
    if mode == "dry_run":
        return {
            "ok": True,
            "dry_run": True,
            "mode": "dry_run",
            "action": "add",
            "would_write": True,
            "ticker": str(ticker).upper(),
            "thesis": (thesis or "")[:200],
            "conviction": conviction,
            "author": author,
            "source": source,
            "note": "Friend board sync is dry-run; personal SQLite notes still save.",
        }
    b = load_board()
    out = b.add_thesis(
        ticker=ticker,
        thesis=thesis,
        author=author,
        conviction=conviction,
        source=source,
        evidence=evidence,
        force=force,
    )
    if isinstance(out, dict):
        out.setdefault("author", author)
        out.setdefault("mode", "live")
    return out


def addon_board(
    tid: str,
    text: str,
    *,
    kind: str = "note",
    author: str | None = None,
    is_owner: bool = False,
    user_id: str | int | None = None,
    dry_run: bool | None = None,
) -> dict[str, Any]:
    mode = board_write_mode(is_owner=is_owner)
    if dry_run is True:
        mode = "dry_run"
    if dry_run is False and is_owner:
        mode = "live"
    author = author or resolve_board_author(user_id, is_owner=is_owner)
    if mode == "off":
        return {
            "ok": False,
            "skipped": True,
            "reason": "board write off for this caller",
            "author": author,
            "mode": mode,
        }
    if mode == "dry_run":
        return {
            "ok": True,
            "dry_run": True,
            "mode": "dry_run",
            "action": "addon",
            "would_write": True,
            "board_id": tid,
            "kind": kind,
            "text": (text or "")[:200],
            "author": author,
            "note": "Friend board sync is dry-run; personal SQLite notes still save.",
        }
    b = load_board()
    out = b.addon_thesis(
        tid,
        text=text,
        kind=kind,
        author=author,
    )
    if isinstance(out, dict):
        out.setdefault("author", author)
        out.setdefault("mode", "live")
    return out


def mark_stale_board(
    tid: str,
    *,
    is_owner: bool = False,
    user_id: str | int | None = None,
    dry_run: bool | None = None,
) -> dict[str, Any]:
    """Mark a board thesis stale. Same write modes as add/addon.

    Live marks: owners may stale any row. Friends may only stale their own
    attributable author (resolve_board_author). Never call load_board.mark_stale
    bare from tools — that skipped dry_run and attributed as owner finbot.
    """
    mode = board_write_mode(is_owner=is_owner)
    if dry_run is True:
        mode = "dry_run"
    if dry_run is False and is_owner:
        mode = "live"
    author = resolve_board_author(user_id, is_owner=is_owner)
    tid = (tid or "").strip()
    if not tid:
        return {"ok": False, "error": "thesis_id required", "author": author, "mode": mode}
    if mode == "off":
        return {
            "ok": False,
            "skipped": True,
            "reason": "board write off for this caller",
            "author": author,
            "mode": mode,
        }
    if mode == "dry_run":
        return {
            "ok": True,
            "dry_run": True,
            "mode": "dry_run",
            "action": "mark_stale",
            "would_write": True,
            "board_id": tid,
            "author": author,
            "note": "Friend board sync is dry-run; no stale write applied.",
        }
    b = load_board()
    get = getattr(b, "get_thesis", None)
    rec = get(tid) if callable(get) else None
    if not rec:
        return {"ok": False, "error": f"not found: {tid}", "author": author, "mode": mode}
    if not is_owner:
        rec_author = str(rec.get("author") or "").lower()
        if rec_author != author.lower():
            return {
                "ok": False,
                "error": "not your thesis (friend live mark only on own author)",
                "author": author,
                "record_author": rec_author,
                "mode": mode,
            }
    if not hasattr(b, "mark_stale"):
        return {"ok": False, "error": "mark_stale not available", "author": author, "mode": mode}
    out = b.mark_stale(tid, author=author)
    if isinstance(out, dict):
        out.setdefault("author", author)
        out.setdefault("mode", "live")
    return out


def latest_live_id(ticker: str) -> str | None:
    rows = list_board(ticker, limit=1).get("theses") or []
    if not rows:
        return None
    return rows[0].get("id")


def sync_note_to_board(
    ticker: str,
    note: str,
    *,
    kind: str = "note",
    author: str | None = None,
    is_owner: bool = False,
    user_id: str | int | None = None,
) -> dict[str, Any]:
    """Mirror lazy scrapbook note → board addon or seed add."""
    mode = board_write_mode(is_owner=is_owner)
    author = author or resolve_board_author(user_id, is_owner=is_owner)
    if mode == "off":
        return {
            "ok": False,
            "skipped": True,
            "reason": "board sync disabled or missing",
            "author": author,
            "mode": mode,
        }

    kinds_default = frozenset({"note", "bear", "support", "update"})
    kind = (kind or "note").lower()
    note = (note or "").strip()
    if len(note) < 3:
        return {"ok": False, "error": "note too short", "author": author}

    if mode == "dry_run":
        tid = None
        try:
            if board_enabled():
                tid = latest_live_id(ticker)
        except Exception:
            tid = None
        return {
            "ok": True,
            "dry_run": True,
            "mode": "dry_run",
            "action": "addon" if tid else "add",
            "would_write": True,
            "board_id": tid,
            "ticker": str(ticker).upper(),
            "kind": kind if kind in kinds_default else "note",
            "text": note[:200],
            "author": author,
            "note": "Friend board sync dry-run; SQLite scrapbook note already saved.",
        }

    try:
        b = load_board()
    except Exception as e:
        return {"ok": False, "error": f"board load failed: {e}", "author": author}

    kinds = getattr(b, "ADDON_KINDS", kinds_default)
    if kind not in kinds:
        kind = "note"

    tid = latest_live_id(ticker)
    if tid:
        out = b.addon_thesis(tid, text=note, kind=kind, author=author)
        out["action"] = "addon"
        out["board_id"] = tid
        out["author"] = author
        out["mode"] = "live"
        return out

    thesis = note if len(note) >= 12 else f"Scrapbook thesis for {str(ticker).upper()}: {note}"
    if len(thesis) < 12:
        thesis = f"Working thesis on {str(ticker).upper()} - scrapbook started"
    out = b.add_thesis(
        ticker=ticker,
        thesis=thesis,
        author=author,
        conviction="WATCH",
        source="finbot_dm",
        evidence=["finbot:lazy_note"],
    )
    out["action"] = "add"
    out["author"] = author
    out["mode"] = "live"
    return out


def sync_card_to_board(
    ticker: str,
    one_liner: str,
    *,
    stance: str = "neutral",
    author: str | None = None,
    evidence: list[str] | None = None,
    is_owner: bool = False,
    user_id: str | int | None = None,
) -> dict[str, Any]:
    mode = board_write_mode(is_owner=is_owner)
    author = author or resolve_board_author(user_id, is_owner=is_owner)
    if mode == "off":
        return {
            "ok": False,
            "skipped": True,
            "reason": "board sync disabled or missing",
            "author": author,
            "mode": mode,
        }
    thesis = (one_liner or "").strip()
    if len(thesis) < 12:
        return {
            "ok": False,
            "skipped": True,
            "reason": "one_liner too short for board",
            "author": author,
        }
    if mode == "dry_run":
        return {
            "ok": True,
            "dry_run": True,
            "mode": "dry_run",
            "action": "add",
            "would_write": True,
            "ticker": str(ticker).upper(),
            "thesis": thesis[:200],
            "conviction": stance_to_conviction(stance),
            "author": author,
            "note": "Friend board sync dry-run; thesis card still in SQLite.",
        }
    try:
        out = add_board(
            ticker,
            thesis,
            conviction=stance_to_conviction(stance),
            author=author,
            source="finbot_dm",
            evidence=evidence or ["finbot:save_thesis"],
            is_owner=is_owner,
            user_id=user_id,
            dry_run=False,
        )
    except Exception as e:
        return {"ok": False, "error": str(e), "author": author}
    if not out.get("ok") and out.get("existing_id"):
        ao = addon_board(
            out["existing_id"],
            thesis,
            kind="update",
            author=author,
            is_owner=is_owner,
            user_id=user_id,
            dry_run=False,
        )
        ao["action"] = "addon_on_dup"
        ao["board_id"] = out["existing_id"]
        return ao
    out["action"] = out.get("action") or "add"
    return out
