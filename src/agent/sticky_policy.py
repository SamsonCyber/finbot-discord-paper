"""Session sticky ticker policy for agent turns.

Banter/scan never write sticky. First research ticker becomes session sticky.
Digressions update active_ticker only; restore_session_sticky brings sticky back.
"""

from __future__ import annotations

from typing import Any

from src.agent.intent import BANTER, SCAN
from src.agent.safe_ticker import is_hard_stop_ticker, is_stop_ticker, safe_ticker

_NO_WRITE = frozenset({BANTER, SCAN})


def _ok_subject(symbol: str | None) -> str:
    """Normalize and reject stop/hard-stop English (ITS never sticks)."""
    cand = safe_ticker(symbol or "")
    if not cand or is_stop_ticker(cand) or is_hard_stop_ticker(cand):
        return ""
    return cand


def apply_sticky_for_turn(
    memory: Any,
    user_id: int | str,
    intent: Any,
    text: str,
    *,
    active_ticker: str | None = None,
) -> str | None:
    """Apply sticky write rules for one turn; return effective active ticker."""
    del text  # policy uses classified intent only
    kind = getattr(intent, "kind", None) or ""
    if kind in _NO_WRITE:
        # Scan/banter: do not keep poisoned active_ticker as turn subject
        if hasattr(memory, "get_active_ticker"):
            got = memory.get_active_ticker(user_id)
            if got:
                return got
        return _ok_subject(active_ticker) or None

    tickers = list(getattr(intent, "tickers", None) or [])
    primary = ""
    if tickers:
        primary = _ok_subject(tickers[0])

    if not primary:
        if hasattr(memory, "get_active_ticker"):
            got = memory.get_active_ticker(user_id)
            if got:
                return got
        return _ok_subject(active_ticker) or None

    sticky = None
    if hasattr(memory, "get_session_sticky"):
        try:
            sticky = memory.get_session_sticky(user_id)
        except Exception:
            sticky = None

    if hasattr(memory, "set_active_ticker"):
        memory.set_active_ticker(user_id, primary)

    # First research symbol becomes session sticky; digressions leave it alone.
    if hasattr(memory, "set_session_sticky") and not sticky:
        memory.set_session_sticky(user_id, primary)

    return primary
