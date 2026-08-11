"""
Inbound pipeline - cheap stages first, agent last.

Stages 0-8 never call Grok or tools.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from .dedup import MessageDeduplicator
from .delivery import deny_reply_text, unique_tool_names, with_tool_footer
from .events import MessageEvent, PipelineResult
from .metrics import METRICS, Metrics
from .turn_lease import TurnLeaseRegistry

log = logging.getLogger("finbot.gateway")

# Stages that are high-volume noise (bots, guild free-chat, dedup). Quiet log only.
_NOISE_DROP_STAGES = frozenset(
    {
        "bot",
        "guild",
        "guild_no_mention",
        "guild_channel",
        "dedup",
        "empty",
        "disabled",
    }
)


def is_noise_drop_stage(stage: str | None) -> bool:
    """True when this drop stage should not spam chat JSONL with message bodies."""
    s = (stage or "").strip().lower()
    if s in _NOISE_DROP_STAGES:
        return True
    # Any guild* free-chat drop is noise (prefix match for future stages)
    return s.startswith("guild")


# Substrings that mean SuperGrok/OAuth is dead (ops, not user fault).
_AUTH_DEAD_MARKERS = (
    "supergrok",
    "invalid_grant",
    "oauth bundle",
    "access jwt",
    "no usable super",
    "subscription credentials",
    "grok auth",
)


class InboundPipeline:
    """Hermes-shaped control plane for the agent DMs."""

    def __init__(
        self,
        config: dict[str, Any],
        *,
        metrics: Metrics | None = None,
        agent_factory: Callable[[], Any] | None = None,
    ):
        self.config = dict(config)
        self.metrics = metrics or METRICS
        self.dedup = MessageDeduplicator()
        self.leases = TurnLeaseRegistry()
        self._agent = None
        self._agent_factory = agent_factory
        self._allowlist: set[int] = set()
        self._owners: set[int] = set()
        self._security = None
        self._refresh_identity()
        self._init_security()

    def _refresh_identity(self) -> None:
        from src.agent.allowlist import resolve_dm_identity

        self._allowlist, self._owners = resolve_dm_identity(self.config)

    def _init_security(self) -> None:
        from src.agent.security import SecurityGateway

        self._security = SecurityGateway.from_config(self._owners, self.config)

    def get_agent(self):
        if self._agent is None:
            if self._agent_factory:
                self._agent = self._agent_factory()
            else:
                # Single factory shared with any legacy dm_chat path - SuperGrok
                # sub + full skill ToolRegistry + local charts. No desktop host.
                from src.agent.factory import build_research_agent

                self._agent = build_research_agent(self.config)
        return self._agent

    def note_grok_call(self, n: int = 1) -> None:
        self.metrics.inc("grok_http_calls", n)

    def note_tools(self, n: int) -> None:
        if n:
            self.metrics.inc("tools_called", n)

    # ── main entry ────────────────────────────────────────────────────

    def precheck(self, event: MessageEvent) -> PipelineResult:
        """
        Synchronous free stages (0-8). Never calls Grok/tools.
        Returns either a terminal result or run_agent=True.
        """
        from src.gateway.chat_log import emit as chat_emit

        self.metrics.inc("inbound_total")
        mid = event.message_id
        preview = event.text or ""

        def _drop(stage: str, user_id: int | None = None, **extra: Any) -> PipelineResult:
            quiet = is_noise_drop_stage(stage)
            chat_emit(
                "drop",
                stage=stage,
                user_id=user_id,
                message_id=mid,
                # Noise stages: no body leak into chat_jsonl (FinancialJuice spam).
                text_preview=None if quiet else preview,
                detail=extra or None,
                level=logging.DEBUG if quiet else logging.INFO,
            )
            return PipelineResult(True, stage=stage, user_id=user_id or 0)

        # 0 dedup
        if self.dedup.is_duplicate(event.message_id):
            self.metrics.inc("inbound_dropped_dedup")
            return _drop("dedup")

        # 1 bot / disabled
        if not self.config.get("enabled", True):
            chat_emit("drop", stage="disabled", message_id=mid)
            return PipelineResult(False, stage="disabled")
        if event.is_bot:
            self.metrics.inc("inbound_dropped_bot")
            return _drop("bot")

        # 2 DM always OK. Guild ONLY when the bot was @mentioned (no free chat).
        if event.chat_type != "dm":
            if event.chat_type != "guild":
                self.metrics.inc("inbound_dropped_guild")
                return _drop("guild", guild_id=event.guild_id)
            if not self.config.get("guild_mentions_enabled", True):
                self.metrics.inc("inbound_dropped_guild")
                return _drop("guild", guild_id=event.guild_id, reason="guild_mentions_off")
            if not getattr(event, "bot_mentioned", False):
                self.metrics.inc("inbound_dropped_guild")
                return _drop(
                    "guild_no_mention",
                    guild_id=event.guild_id,
                    reason="must_at_mention_bot",
                )
            # Optional channel allowlist (main only, etc.)
            allowed_chs = self.config.get("guild_mention_channel_ids") or []
            if allowed_chs:
                try:
                    cid = int(event.chat_id)
                except (TypeError, ValueError):
                    cid = None
                if cid is None or cid not in {int(x) for x in allowed_chs}:
                    self.metrics.inc("inbound_dropped_guild")
                    return _drop(
                        "guild_channel",
                        guild_id=event.guild_id,
                        reason="channel_not_allowed",
                    )
            self.metrics.inc("inbound_guild_mention")

        try:
            user_id = int(event.user_id)
        except (TypeError, ValueError):
            self.metrics.inc("inbound_dropped_auth")
            return _drop("bad_user")

        is_owner = user_id in self._owners

        # 3 authz
        if user_id not in self._allowlist:
            self.metrics.inc("inbound_dropped_auth")
            try:
                from src.agent.security import audit_log

                audit_log("denied_allowlist", user_id=user_id)
            except Exception as e:
                log.warning("audit_log denied_allowlist failed: %s", e)
            reply = deny_reply_text(self.config)
            chat_emit(
                "drop",
                stage="auth",
                user_id=user_id,
                message_id=mid,
                text_preview=preview,
                detail={"deny_reply": bool(reply)},
            )
            return PipelineResult(
                True,
                stage="auth",
                reply_text=reply,
                user_id=user_id,
            )

        text = (event.text or "").strip()
        if not text:
            self.metrics.inc("inbound_dropped_empty")
            return _drop("empty", user_id=user_id)

        # 6 local slash (before security rate so /status always works for owners)
        slash = self._local_slash(user_id, text, is_owner)
        if slash is not None:
            self.metrics.inc("local_slash")
            chat_emit(
                "slash",
                stage="slash",
                user_id=user_id,
                message_id=mid,
                text_preview=preview,
                detail={"reply_chars": len(slash or "")},
            )
            return PipelineResult(
                True,
                stage="slash",
                reply_text=slash,
                user_id=user_id,
                is_owner=is_owner,
            )

        # 7-8 security (kill / pin / rate / injection)
        assert self._security is not None
        verdict = self._security.check_message(user_id, text)
        if not verdict.ok:
            self.metrics.inc("security_blocked")
            chat_emit(
                "security_block",
                stage="security",
                user_id=user_id,
                message_id=mid,
                text_preview=preview,
                detail={"code": getattr(verdict, "code", None), "reason": verdict.reason},
                level=logging.WARNING,
            )
            return PipelineResult(
                True,
                stage="security",
                reply_text=(verdict.reason or "Blocked.")[:1500],
                user_id=user_id,
                is_owner=is_owner,
            )

        content = verdict.sanitized or text

        # 5 busy lease check (caller acquires async lock)
        if self.leases.is_busy(str(user_id)):
            self.metrics.inc("busy_ack")
            chat_emit(
                "busy",
                stage="busy",
                user_id=user_id,
                message_id=mid,
                text_preview=preview,
            )
            return PipelineResult(
                True,
                stage="busy",
                reply_text="Still working on your last ask. One sec.",
                user_id=user_id,
                is_owner=is_owner,
            )

        chat_emit(
            "ready",
            stage="ready",
            user_id=user_id,
            message_id=mid,
            text_preview=content,
            detail={"is_owner": is_owner, "chars": len(content)},
        )
        return PipelineResult(
            True,
            stage="ready",
            run_agent=True,
            agent_text=content,
            user_id=user_id,
            display_name=event.display_name,
            is_owner=is_owner,
        )

    def _local_slash(self, user_id: int, text: str, is_owner: bool) -> str | None:
        from src.agent.local_commands import handle_local_command

        return handle_local_command(
            text,
            user_id,
            is_owner=is_owner,
            security=self._security,
            allowlist_size=len(self._allowlist),
            model=self.config.get("model"),
            metrics_snapshot=self.metrics.snapshot,
            reset_session=lambda uid: self.get_agent().reset(uid),
        )

    def run_agent_sync(
        self,
        user_id: int,
        text: str,
        *,
        display_name: str,
        is_owner: bool,
        on_progress=None,
        cancel_event=None,
    ) -> PipelineResult:
        """Stage 9 - only place Grok/tools run. Sync; call via to_thread."""
        from src.agent.security import audit_log, redact_secrets, sanitize_agent_output
        from src.gateway.chat_log import TurnTimer
        from src.gateway.chat_log import emit as chat_emit

        timer = TurnTimer()
        self.metrics.inc("turns_started")
        audit_log(
            "turn_start",
            user_id=user_id,
            detail={"chars": len(text), "is_owner": is_owner},
        )
        chat_emit(
            "agent_start",
            stage="agent",
            user_id=user_id,
            text_preview=text,
            detail={"display_name": display_name, "is_owner": is_owner},
        )
        agent = self.get_agent()
        try:
            result = agent.run(
                user_id,
                text,
                user_name=display_name,
                is_owner=is_owner,
                on_progress=on_progress,
                cancel_event=cancel_event,
            )
        except Exception as e:
            self.metrics.inc("turns_error")
            chat_emit(
                "agent_exception",
                stage="agent_error",
                user_id=user_id,
                error=f"{type(e).__name__}: {e}",
                latency_ms=timer.ms(),
                level=logging.ERROR,
            )
            log.exception("agent.run crashed user=%s", user_id)
            return PipelineResult(
                True,
                stage="agent_error",
                reply_text=redact_secrets(f"{type(e).__name__}: {e}")[:800],
                reply_embed_title="agent agent error",
                user_id=user_id,
                is_owner=is_owner,
                error=str(e),
            )

        n_tools = len(result.tool_calls or [])
        self.note_tools(n_tools)
        if getattr(result, "turns", 0):
            self.note_grok_call(int(result.turns))

        tool_names = unique_tool_names(result.tool_calls)

        # Bridge wall fired: do not emit agent_ok or user-facing error spam.
        cancel_set = cancel_event is not None and getattr(
            cancel_event, "is_set", lambda: False
        )()
        cancelled = result.error == "turn_cancelled" or cancel_set
        if cancelled:
            try:
                self.metrics.inc("turns_cancelled")
            except Exception:
                log.exception("metrics.inc turns_cancelled failed")
            chat_emit(
                "agent_cancelled",
                stage="agent_cancelled",
                user_id=user_id,
                error="turn_cancelled",
                latency_ms=timer.ms(),
                tools=tool_names,
                detail={"turns": getattr(result, "turns", None)},
                level=logging.WARNING,
            )
            return PipelineResult(
                True,
                stage="agent_cancelled",
                reply_text="",
                user_id=user_id,
                is_owner=is_owner,
                error="turn_cancelled",
            )

        if result.error:
            self.metrics.inc("turns_error")
            chat_emit(
                "agent_error",
                stage="agent_error",
                user_id=user_id,
                error=result.error,
                latency_ms=timer.ms(),
                tools=tool_names,
                detail={"turns": getattr(result, "turns", None)},
                level=logging.ERROR,
            )
            return PipelineResult(
                True,
                stage="agent_error",
                reply_text=_user_error_text(result.error),
                reply_embed_title="agent agent error",
                user_id=user_id,
                is_owner=is_owner,
                error=result.error,
            )

        self.metrics.inc("turns_ok")
        raw_text = (result.text or "").strip()
        if not raw_text or raw_text in {"(empty)", "empty"}:
            raw_text = (
                "Got you — nothing useful to say back on that one. "
                "Ticker, chart, scan, or tape ask works better."
            )
        # Re-verify files on disk before Discord (stale image_ready paths die here)
        from src.agent.chart_honesty import enforce_chart_honesty, paths_with_real_files

        files = paths_with_real_files(list(getattr(result, "attachments", None) or []))
        text_out = with_tool_footer(
            sanitize_agent_output(raw_text),
            result.tool_calls,
            enabled=bool(self.config.get("show_tool_footer", False)),
        )
        text_out = enforce_chart_honesty(
            text_out,
            has_attachment=bool(files),
            force_fail_note=False,
        )
        chat_emit(
            "agent_ok",
            stage="agent_ok",
            user_id=user_id,
            text_preview=text_out,
            latency_ms=timer.ms(),
            tools=tool_names,
            detail={
                "turns": getattr(result, "turns", None),
                "reply_chars": len(text_out),
                "attachments": len(files),
                "model": getattr(result, "model", None),
            },
        )
        return PipelineResult(
            True,
            stage="agent_ok",
            reply_text=text_out,
            reply_files=files[:3],
            user_id=user_id,
            is_owner=is_owner,
            detail={"model": result.model, "tool_calls": n_tools},
        )


def _user_error_text(error: Any) -> str:
    """Map agent errors to short Discord copy. Auth death is ops, not user fault."""
    from src.agent.security import redact_secrets

    err_s = str(error or "")
    low = err_s.lower()
    if any(marker in low for marker in _AUTH_DEAD_MARKERS):
        return (
            "Grok auth is down (SuperGrok OAuth expired or refresh revoked). "
            "Solo needs to re-install the oauth bundle on CT 200. "
            "Not your message."
        )
    return redact_secrets(err_s)[:800]

