"""Pure guild-command authorization helpers (testable without Discord ctx).

Full agent mode exposes !feedback and !finbot to every guild member who can
type. These helpers centralize owner vs member rules so commands and tests
share one gate.
"""

from __future__ import annotations

import os
from collections.abc import Iterable


def owner_id_set(
    env_value: str | None = None,
    *,
    extra_ids: Iterable[int | str] | None = None,
) -> set[str]:
    """Parse DISCORD_OWNER_ID (comma-separated snowflakes) plus optional extras."""
    raw = env_value if env_value is not None else os.getenv("DISCORD_OWNER_ID", "")
    out: set[str] = set()
    for part in (raw or "").split(","):
        p = part.strip()
        if p:
            out.add(p)
    if extra_ids:
        for i in extra_ids:
            try:
                out.add(str(int(i)))
            except (TypeError, ValueError):
                s = str(i).strip()
                if s:
                    out.add(s)
    return out


def is_owner_user(
    user_id: int | str,
    *,
    owner_ids: set[str] | None = None,
    env_value: str | None = None,
) -> bool:
    """True if user_id is in the owner set (env and/or explicit set)."""
    uid = str(user_id).strip()
    if not uid:
        return False
    owners = owner_ids if owner_ids is not None else owner_id_set(env_value)
    return uid in owners


# Feedback actions that change shared state or list everyone else's items.
FEEDBACK_ADMIN_ACTIONS = frozenset(
    {
        "list",
        "ack",
        "acknowledge",
        "resolve",
        "done",
        "wontfix",
        "wont-fix",
        "investigating",
    }
)

# Watchlist mutations (shared solo_picks / named lists).
WATCHLIST_MUTATE_ACTIONS = frozenset(
    {
        "add",
        "remove",
        "rm",
        "discover",
    }
)


def feedback_action_allowed(action: str, *, is_owner: bool) -> bool:
    """Submit (bug/suggest) is open; list-all and status mutators are owner-only."""
    a = (action or "").strip().lower()
    if a in FEEDBACK_ADMIN_ACTIONS:
        return bool(is_owner)
    # bug / suggest / suggestion / other / empty help
    return True


def watchlist_mutate_allowed(action: str, *, is_owner: bool) -> bool:
    """True if this !finbot action may rewrite watchlists / run discover."""
    a = (action or "").strip().lower()
    if a in WATCHLIST_MUTATE_ACTIONS:
        return bool(is_owner)
    return True


def feedback_list_scope(*, is_owner: bool) -> str:
    """'all' for owners, 'self' for members."""
    return "all" if is_owner else "self"
