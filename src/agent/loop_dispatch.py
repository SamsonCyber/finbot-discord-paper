"""Tool dispatch helpers for ResearchAgent tool rounds."""
from __future__ import annotations

import json
import logging
import os
from typing import Any

log = logging.getLogger("equity_research.agent")

# Tools that mutate persisted state. Must run serially in declared order.
STATE_MUTATING_TOOLS: frozenset[str] = frozenset(
    {
        "set_user_pref",
        "save_pine_script",
        "delete_pine_script",
        "save_thesis",
        "delete_thesis",
        "add_thesis_note",
        "delete_thesis_note",
        "board_add",
        "board_addon",
        "session_return_brief",
    }
)


def dispatch_workers() -> int:
    try:
        return max(2, min(16, int(os.environ.get("FINBOT_TOOL_DISPATCH_WORKERS", "8"))))
    except ValueError:
        return 8


def parse_tool_call_args(tc: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    fn = tc.get("function") or {}
    name = fn.get("name") or "unknown"
    raw_args = fn.get("arguments") or "{}"
    try:
        parsed = (
            json.loads(raw_args)
            if isinstance(raw_args, str) and raw_args.strip().startswith(("{", "["))
            else (raw_args if isinstance(raw_args, dict) else {})
        )
        if not isinstance(parsed, dict):
            parsed = {}
    except (json.JSONDecodeError, TypeError, ValueError):
        parsed = {}
    return name, parsed


def dispatch_one(
    tools: Any,
    tc: dict[str, Any],
    *,
    is_owner: bool,
    allowed_names: set[str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return (tc, result) for one tool call."""
    name, parsed = parse_tool_call_args(tc)
    if name not in allowed_names:
        return (
            tc,
            {
                "tool": name,
                "error": "Tool not permitted",
                "as_of": None,
            },
        )
    try:
        return (tc, tools.call(name, parsed, is_owner=is_owner))
    except Exception as e:
        log.warning("tool %s raised: %s: %s", name, type(e).__name__, e)
        return (
            tc,
            {
                "tool": name,
                "error": f"{type(e).__name__}: {e}",
                "as_of": None,
            },
        )
