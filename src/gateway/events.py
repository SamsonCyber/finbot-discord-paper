"""Inbound message contract (platform-agnostic)."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class MessageEvent:
    """Normalized inbound event. Adapters only produce these."""

    platform: str
    message_id: str
    user_id: str
    chat_id: str
    chat_type: str  # "dm" | "guild" | "unknown"
    text: str
    display_name: str
    received_at: float
    is_bot: bool = False
    guild_id: str | None = None
    bot_mentioned: bool = False  # guild @agent only

    @property
    def session_key(self) -> str:
        return f"{self.platform}:dm:{self.user_id}"


@dataclass
class PipelineResult:
    """What the pipeline decided / produced."""

    consumed: bool
    stage: str = ""  # last stage name
    reply_text: str | None = None
    reply_embed_title: str | None = None
    reply_files: list[str] = field(default_factory=list)
    run_agent: bool = False
    agent_text: str | None = None
    is_owner: bool = False
    user_id: int = 0
    display_name: str = ""
    detail: dict = field(default_factory=dict)
    error: str | None = None
