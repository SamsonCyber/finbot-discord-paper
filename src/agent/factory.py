"""
Single ResearchAgent factory for Discord gateway + legacy dm_chat.

Default LLM: MiniMax primary, SuperGrok fallback (FINBOT_LLM_FALLBACK).
Pin FINBOT_LLM_PROVIDER=supergrok to force Grok only. Same ToolRegistry.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

log = logging.getLogger("equity_research.agent.factory")

# Skills the agentic surface must expose (gateway + tools)
REQUIRED_SKILL_TOOLS = (
    "dossier_deep",
    "deep_research",
    "catalyst_pack",
    "chart",
    "chart_tv",
    "explain_ta",
    "tv_levels",
    "x_search",
    "x_search_ticker",
    "web_search",
    "web_fetch",
    "get_sec_filings",
    "get_sec_filing_body",
    "audit_claim",
    "get_thesis",
    "save_thesis",
)


def build_research_agent(config: dict[str, Any] | None = None):
    """
    Construct the production ResearchAgent used by the gateway pipeline.

    - GrokClient → MiniMax primary, SuperGrok fallback on auth/HTTP hard fail
    - ToolRegistry → full skill surface (local charts, X tools when bearer present)
    - Session memory: SQLite multi-user (data/agent_memory.db), migrates dm_sessions JSON
    """
    from src.agent.grok_client import (
        GrokAuthError,
        GrokClient,
        active_provider,
        default_model_for_provider,
        resolve_grok_credentials,
    )
    from src.agent.loop import ResearchAgent
    from src.agent.memory import SessionMemory
    from src.agent.tools import ToolRegistry

    cfg = dict(config or {})
    model = cfg.get("model") or default_model_for_provider()
    max_rounds = int(cfg.get("max_tool_rounds", 6))
    max_msgs = int(cfg.get("max_history_messages", 40))
    # DM_CHAT_CONFIG sets timeout=None so the Discord bridge can use progressive
    # intent walls. GrokClient still needs a numeric HTTP timeout.
    raw_timeout = cfg.get("timeout")
    if raw_timeout is None:
        raw_timeout = cfg.get("default_turn_timeout_s") or 120
    timeout = float(raw_timeout)

    # Resolve once so misconfig fails loud at agent construct, not mid-turn
    try:
        creds = resolve_grok_credentials()
    except GrokAuthError as e:
        log.error("LLM credentials missing (provider=%s): %s", active_provider(), e)
        raise

    allowed = {"minimax", "supergrok-oauth", "supergrok-bearer", "xai-oauth"}
    if str(creds.provider) not in allowed and not str(creds.provider).startswith("minimax"):
        log.warning("Unexpected LLM provider label: %s", creds.provider)

    tools = ToolRegistry()
    # Presence check must include owner-tier skills (e.g. deep_research).
    # names() defaults to friend and would false-miss owner tools.
    names = set(tools.names(is_owner=True))
    missing = [t for t in REQUIRED_SKILL_TOOLS if t not in names]
    if missing:
        raise RuntimeError(f"ToolRegistry missing skill tools: {missing}")

    # Local-only charts on CT (remote TV must be opt-in env)
    try:
        from src.agent.chart_tools import remote_chart_enabled

        remote = remote_chart_enabled()
    except Exception as e:
        log.warning(
            "remote_chart_enabled probe failed (%s: %s); treating remote=False",
            type(e).__name__,
            e,
        )
        remote = False

    data_dir = Path(__file__).resolve().parents[2] / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    json_legacy = data_dir / "dm_sessions"
    db_path = data_dir / "agent_memory.db"

    memory = SessionMemory(
        root=json_legacy,
        db_path=db_path,
        max_messages=max_msgs,
        migrate_json=True,
    )

    # Completion budget: MiniMax think tokens + tool_call JSON need headroom.
    # Intent budgets still cap per-kind; this is the hard ceiling.
    max_tokens = int(cfg.get("max_tokens") or cfg.get("max_completion_tokens") or 4096)
    max_tokens = max(1024, min(8192, max_tokens))

    agent = ResearchAgent(
        client=GrokClient(model=model, timeout=timeout, credentials=creds),
        tools=tools,
        memory=memory,
        max_tool_rounds=max_rounds,
        max_tokens=max_tokens,
    )
    st = memory.stats()
    from src.agent.grok_client import fallback_provider

    log.info(
        "ResearchAgent ready provider=%s model=%s fallback=%s tools=%d "
        "remote_chart=%s memory_db=%s users=%s msgs=%s",
        creds.provider,
        agent.client.model,
        fallback_provider(),
        len(names),
        remote,
        st.get("db_path"),
        st.get("users"),
        st.get("messages"),
    )
    return agent
