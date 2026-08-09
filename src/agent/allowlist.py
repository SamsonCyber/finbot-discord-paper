"""
DM allowlist - only Solo and listed friends may use the agentic DM chat.

Sources (merged, unique):
1. DM_CHAT_CONFIG["allowed_user_ids"]
2. Environment FINBOT_DM_ALLOWLIST (comma-separated Discord snowflakes)
3. File finbot_dm_allowlist.txt under FINBOT_SECRETS_DIR or ~/.secrets
4. REALTIME_SCANNER_CONFIG dm_user_id + DISCORD_OWNER_ID env
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from pathlib import Path


def _default_allowlist_file() -> Path:
    try:
        from src.agent.secrets_paths import resolve_or_prefer

        return resolve_or_prefer("finbot_dm_allowlist.txt")
    except Exception:
        return Path.home() / ".secrets" / "finbot_dm_allowlist.txt"


DEFAULT_ALLOWLIST_FILE = _default_allowlist_file()


def _parse_ids(raw: str | None) -> set[int]:
    out: set[int] = set()
    if not raw:
        return out
    for part in raw.replace("\n", ",").split(","):
        part = part.strip()
        if not part or part.startswith("#"):
            continue
        # allow "id  # comment" form
        part = part.split("#", 1)[0].strip()
        if not part:
            continue
        try:
            out.add(int(part))
        except ValueError:
            continue
    return out


def load_allowlist_file(path: Path | None = None) -> set[int]:
    path = path or DEFAULT_ALLOWLIST_FILE
    if not path.exists():
        return set()
    try:
        return _parse_ids(path.read_text(encoding="utf-8"))
    except OSError:
        return set()


def resolve_allowlist(
    config_ids: Iterable[int] | None = None,
    *,
    env_var: str = "FINBOT_DM_ALLOWLIST",
    allowlist_file: Path | None = None,
    include_owner: bool = True,
) -> set[int]:
    ids: set[int] = set()
    if config_ids:
        for i in config_ids:
            try:
                ids.add(int(i))
            except (TypeError, ValueError):
                continue
    ids |= _parse_ids(os.environ.get(env_var, ""))
    ids |= load_allowlist_file(allowlist_file)
    if include_owner:
        ids |= _parse_ids(os.environ.get("DISCORD_OWNER_ID", ""))
        # Solo / primary RT DM target (safe default for this install)
        ids.add(1417603639618306098)
    return ids


def is_allowed(user_id: int, allowlist: set[int] | None = None) -> bool:
    if allowlist is None:
        allowlist = resolve_allowlist()
    return int(user_id) in allowlist


def resolve_dm_identity(config: dict | None = None) -> tuple[set[int], set[int]]:
    """Return (allowlist, owners) for DM gateway / legacy dm_chat."""
    cfg = dict(config or {})
    allowlist = resolve_allowlist(
        cfg.get("allowed_user_ids") or [],
        include_owner=True,
    )
    owners = {int(x) for x in (cfg.get("owner_ids") or [1417603639618306098])}
    allowlist |= owners
    return allowlist, owners


def bootstrap_dm_gate(config: dict | None = None):
    """Allowlist + owners + SecurityGateway for gateway and legacy dm_chat.

    Returns (allowlist, owners, security). Single place for the identity+gate
    pair so the two entry paths cannot drift.
    """
    from src.agent.security import SecurityGateway

    allowlist, owners = resolve_dm_identity(config)
    security = SecurityGateway.from_config(owners, config or {})
    return allowlist, owners, security
