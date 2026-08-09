"""BoardToolsMixin: handler methods for ToolRegistry."""

from __future__ import annotations

from typing import Any

from .common import _now_iso, _wrap


class BoardToolsMixin:
    def _board_list(self, ticker: str = "", limit: int = 20) -> dict[str, Any]:
        try:
            from src.agent.thesis_board import list_board

            out = list_board(ticker if (ticker or "").strip() else None, limit=int(limit or 20))
        except Exception as e:
            return {"tool": "board_list", "as_of": _now_iso(), "error": str(e)[:300]}
        return _wrap("board_list", "thesis_board", out)

    def _board_add(
        self,
        ticker: str,
        thesis: str,
        conviction: str = "WATCH",
        evidence: str = "",
    ) -> dict[str, Any]:
        try:
            from src.agent.thesis_board import add_board
            from src.agent.user_prefs import bound_is_owner, bound_user_id

            ev = [e.strip() for e in (evidence or "").split(";") if e.strip()]
            out = add_board(
                ticker,
                thesis,
                conviction=conviction or "WATCH",
                evidence=ev or None,
                is_owner=bound_is_owner(),
                user_id=bound_user_id(),
            )
        except Exception as e:
            return {"tool": "board_add", "as_of": _now_iso(), "error": str(e)[:300]}
        return _wrap("board_add", "thesis_board", out)

    def _board_addon(
        self,
        thesis_id: str,
        text: str,
        kind: str = "note",
    ) -> dict[str, Any]:
        try:
            from src.agent.thesis_board import addon_board
            from src.agent.user_prefs import bound_is_owner, bound_user_id

            out = addon_board(
                thesis_id,
                text,
                kind=kind or "note",
                is_owner=bound_is_owner(),
                user_id=bound_user_id(),
            )
        except Exception as e:
            return {"tool": "board_addon", "as_of": _now_iso(), "error": str(e)[:300]}
        return _wrap("board_addon", "thesis_board", out)

    def _board_get(self, thesis_id: str) -> dict[str, Any]:
        try:
            from src.agent.thesis_board import get_board

            out = get_board(thesis_id)
        except Exception as e:
            return {"tool": "board_get", "as_of": _now_iso(), "error": str(e)[:300]}
        return _wrap("board_get", "thesis_board", out)

    def _board_stale(
        self,
        thesis_id: str = "",
        list_only: bool = True,
        older_than_days: int = 30,
        ticker: str = "",
    ) -> dict[str, Any]:
        """List WATCH theses older than N days, or mark one stale (gated write)."""
        try:
            from datetime import datetime, timedelta, timezone

            from src.agent.thesis_board import list_board, mark_stale_board
            from src.agent.user_prefs import bound_is_owner, bound_user_id

            tid = (thesis_id or "").strip()
            if tid and not list_only:
                # Must use mark_stale_board (dry_run / author gate). Bare mark_stale
                # let friends write live and attribute as owner finbot.
                out = mark_stale_board(
                    tid,
                    is_owner=bound_is_owner(),
                    user_id=bound_user_id(),
                )
                return _wrap("board_stale", "thesis_board", out)

            days = max(7, min(int(older_than_days or 30), 365))
            cutoff = datetime.now(timezone.utc) - timedelta(days=days)
            rows = (
                list_board(ticker if (ticker or "").strip() else None, limit=80).get("theses") or []
            )
            stale_cand = []
            for r in rows:
                if str(r.get("conviction") or "").upper() not in {
                    "WATCH",
                    "SPEC",
                    "UNKNOWN",
                    "",
                }:
                    continue
                as_of = r.get("as_of") or ""
                try:
                    dt = datetime.fromisoformat(str(as_of).replace("Z", "+00:00"))
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    if dt < cutoff:
                        stale_cand.append(r)
                except Exception:
                    stale_cand.append(r)
            return _wrap(
                "board_stale",
                "thesis_board",
                {
                    "older_than_days": days,
                    "count": len(stale_cand),
                    "candidates": stale_cand[:40],
                    "note": "Candidates only. Ask user before mark_stale / board_stale list_only=false.",
                },
            )
        except Exception as e:
            return {"tool": "board_stale", "as_of": _now_iso(), "error": str(e)[:300]}
