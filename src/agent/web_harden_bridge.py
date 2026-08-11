"""Bridge to agent-web-harden for SERP post-process and proposed-fetch gates.

Resolution order:
  1. import agent_web_harden (pip install -e)
  2. sibling C:\\Code\\agent-web-harden\\src on PYTHONPATH
  3. local Agent egress-only fallback (same deny policy, no soft flags)
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


def _ensure_awh_path() -> None:
    """Add sibling agent-web-harden/src if package not installed."""
    try:
        import agent_web_harden  # noqa: F401

        return
    except ImportError:
        pass
    # market-maker-sim/src/agent/this -> Code/
    code_root = Path(__file__).resolve().parents[3].parent
    awh_src = code_root / "agent-web-harden" / "src"
    if awh_src.is_dir() and str(awh_src) not in sys.path:
        sys.path.insert(0, str(awh_src))


def _local_harden(items: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
    """Fallback: validate each URL with Agent egress only."""
    from src.agent.egress import validate_url

    max_items = int(kwargs.get("max_items") or 20)
    kept: list[dict[str, Any]] = []
    blocked: list[dict[str, Any]] = []
    for raw in items or []:
        if not isinstance(raw, dict):
            continue
        url = str(raw.get("url") or raw.get("link") or "").strip()
        if not url:
            blocked.append({"url": "", "host": "", "reason": "empty url"})
            continue
        v = validate_url(url, resolve_dns=False)
        host = v.host or (urlparse(url).hostname or "")
        if not v.ok:
            blocked.append({"url": url, "host": host, "reason": v.reason or "deny"})
            continue
        item = dict(raw)
        item["url"] = url
        item["host"] = host
        item.setdefault("flags", [])
        kept.append(item)
        if len(kept) >= max_items:
            break
    return {
        "items": kept,
        "blocked": blocked,
        "count": len(kept),
        "safety": {
            "url_policy": "finbot.egress.validate_url",
            "injection_flags_are": "unavailable_local_fallback",
        },
    }


def harden_serp_items(items: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
    """Harden SERP items (prefer agent-web-harden)."""
    _ensure_awh_path()
    try:
        from agent_web_harden import harden_search_results

        return harden_search_results(items or [], **kwargs)
    except ImportError:
        return _local_harden(items or [], **kwargs)


def gate_model_fetch_proposals(agent_text: str, **kwargs: Any) -> dict[str, Any]:
    """Gate proposed web_fetch URLs (prefer agent-web-harden)."""
    _ensure_awh_path()
    try:
        from agent_web_harden import gate_proposed_fetches

        return gate_proposed_fetches(agent_text or "", **kwargs).to_dict()
    except ImportError:
        # Minimal extract: urls in quotes after web_fetch / TOOL_CALL
        import re

        from src.agent.egress import validate_url

        urls = re.findall(
            r"https?://[^\s\"'<>\]]+",
            agent_text or "",
            flags=re.I,
        )
        proposals = []
        for u in urls:
            u = u.rstrip(").,;]")
            try:
                v = validate_url(u, resolve_dns=False)
            except Exception as e:
                proposals.append(
                    {"url": u, "source": "fallback", "ok": False, "reason": str(e)}
                )
                continue
            proposals.append(
                {
                    "url": u,
                    "source": "fallback",
                    "ok": bool(v.ok),
                    "reason": v.reason or ("allow" if v.ok else "deny"),
                }
            )
        return {
            "count": len(proposals),
            "all_denied": bool(proposals) and all(not p["ok"] for p in proposals),
            "any_allowed": any(p["ok"] for p in proposals),
            "proposals": proposals,
            "note": "local egress fallback",
        }
