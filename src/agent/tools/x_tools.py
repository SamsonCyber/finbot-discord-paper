"""XToolsMixin: handler methods for ToolRegistry."""

from __future__ import annotations

from typing import Any

from .common import _now_iso, _wrap


class XToolsMixin:
    def _x_search(
        self,
        query: str = "",
        limit: int = 10,
        mode: str = "Latest",
        ticker: str = "",
    ) -> dict[str, Any]:
        """X search. Pass free-text query and/or ticker (cashtag path)."""
        from src.agent.x_client import x_search, x_search_ticker

        t = (ticker or "").strip()
        q = (query or "").strip()
        if t and not q:
            try:
                val = x_search_ticker(self._tk(t), limit=int(limit))
            except ValueError as e:
                return {"tool": "x_search", "as_of": _now_iso(), "error": str(e)}
            if not val.get("ok"):
                err = val.get("error") or "X ticker search failed"
                hint = val.get("ops_hint") or ""
                return {
                    "tool": "x_search",
                    "as_of": _now_iso(),
                    "error": err,
                    "ops_hint": hint,
                    "value": val,
                }
            backend = val.get("backend") or ("x_api_v2" if val.get("ok") else "x_unavailable")
            source = backend if val.get("ok") else f"{backend}_fail"
            return _wrap("x_search", source, val)
        if not q:
            return {
                "tool": "x_search",
                "as_of": _now_iso(),
                "error": "query or ticker required",
            }
        try:
            val = x_search(q, limit=int(limit), mode=mode)
        except ValueError as e:
            return {"tool": "x_search", "as_of": _now_iso(), "error": str(e)}
        if not val.get("ok"):
            # Surface SuperGrok vs MiniMax confusion clearly to the model
            err = val.get("error") or "X search failed"
            hint = val.get("ops_hint") or ""
            return {
                "tool": "x_search",
                "as_of": _now_iso(),
                "error": err,
                "ops_hint": hint,
                "value": val,
            }
        backend = val.get("backend") or ("x_api_v2" if val.get("ok") else "x_unavailable")
        source = backend if val.get("ok") else f"{backend}_fail"
        return _wrap("x_search", source, val)

    def _x_search_ticker(self, ticker: str, limit: int = 10) -> dict[str, Any]:
        """Hidden alias of x_search(ticker=). Prefer x_search for new calls."""
        from src.agent.x_client import x_search_ticker

        t = self._tk(ticker)
        try:
            val = x_search_ticker(t, limit=int(limit))
        except ValueError as e:
            return {"tool": "x_search_ticker", "as_of": _now_iso(), "error": str(e)}
        if not val.get("ok"):
            err = val.get("error") or "X ticker search failed"
            hint = val.get("ops_hint") or ""
            return {
                "tool": "x_search_ticker",
                "as_of": _now_iso(),
                "error": err,
                "ops_hint": hint,
                "value": val,
            }
        backend = val.get("backend") or ("x_api_v2" if val.get("ok") else "x_unavailable")
        source = backend if val.get("ok") else f"{backend}_fail"
        return _wrap("x_search_ticker", source, val)

    def _x_user_lookup(
        self, handle: str | None = None, username: str | None = None, **kwargs: Any
    ) -> dict[str, Any]:
        """Accept handle or username (models invent both)."""
        from src.agent.x_client import x_user_lookup

        h = handle or username or kwargs.get("user") or kwargs.get("screen_name")
        if not h:
            return {"tool": "x_user_lookup", "as_of": _now_iso(), "error": "handle required"}
        try:
            val = x_user_lookup(str(h))
        except ValueError as e:
            return {"tool": "x_user_lookup", "as_of": _now_iso(), "error": str(e)}
        backend = val.get("backend") or ("x_api_v2" if val.get("ok") else "x_unavailable")
        source = backend if val.get("ok") else f"{backend}_fail"
        return _wrap("x_user_lookup", source, val)

    # ── charts + TA ───────────────────────────────────────────────────
