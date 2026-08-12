"""
Discord adapter bridge: Message → MessageEvent → pipeline → Discord send.

Event-driven only (discord.py Gateway). No polling.
"""

from __future__ import annotations

import asyncio
import logging
import queue
import re
import threading
import time
from typing import Any

from discord.ext import commands as discord_commands

import discord
from src.gateway.delivery import chunk_text, load_discord_files, send_chunked_message
from src.gateway.events import MessageEvent
from src.gateway.pipeline import InboundPipeline

log = logging.getLogger("finbot.gateway.discord")


def _is_scan_presets_reply(agent_text: str) -> bool:
    """True when the agent reply is the live scan-presets listing.

    Matches the catalog marker emitted by list_scan_presets so the one-tap
    preset button strip only renders under that listing, not arbitrary turns.
    """
    text = agent_text or ""
    return (
        "scan presets i have" in text.lower()
        or "hit me with a preset name" in text.lower()
        or ("one-tap presets" in text.lower())
    )


def _bot_was_mentioned(message: discord.Message) -> bool:
    """True only when this bot user is in message.mentions (real @agent)."""
    bot_user = getattr(getattr(message, "guild", None), "me", None)
    if bot_user is None:
        # Client user (DM context or before cache) — use message.mentions + client
        client = getattr(message, "_state", None)
        bot_user = getattr(getattr(client, "user", None), "id", None)
        # Prefer message.mentions matching application user via channel.guild.me
    me = None
    try:
        if message.guild is not None and message.guild.me is not None:
            me = message.guild.me
    except Exception:
        me = None
    if me is None:
        # Fallback: any mention that looks like the bot if content has our id later
        me = getattr(message, "guild", None)
    # Primary: discord.py populates message.mentions with User/Member objects
    try:
        mentions = list(message.mentions or [])
    except Exception:
        mentions = []
    if me is not None and getattr(me, "id", None):
        mid = int(me.id)
        for u in mentions:
            if getattr(u, "id", None) == mid:
                return True
        # Also accept raw content mention if mentions list empty (edge clients)
        content = message.content or ""
        if f"<@{mid}>" in content or f"<@!{mid}>" in content:
            return True
        return False
    # Last resort: if client user known on message
    try:
        client_user = message._state.user  # type: ignore[attr-defined]
        if client_user is not None:
            mid = int(client_user.id)
            for u in mentions:
                if getattr(u, "id", None) == mid:
                    return True
            content = message.content or ""
            if f"<@{mid}>" in content or f"<@!{mid}>" in content:
                return True
    except Exception:
        pass
    return False


def _strip_bot_mentions(text: str, bot_id: int | None) -> str:
    """Remove @bot tokens so the agent sees the actual question."""
    raw = text or ""
    if bot_id is not None:
        raw = raw.replace(f"<@{bot_id}>", " ").replace(f"<@!{bot_id}>", " ")
    # collapse leftover mention noise
    raw = re.sub(r"\s+", " ", raw).strip()
    return raw


def message_to_event(message: discord.Message) -> MessageEvent:
    guild = message.guild
    chat_type = "guild" if guild is not None else "dm"
    try:
        if guild is None and (
            isinstance(message.channel, discord.DMChannel)
            or getattr(message.channel, "type", None) == discord.ChannelType.private
        ):
            chat_type = "dm"
    except Exception as e:
        log.debug("chat_type probe failed: %s", e)

    bot_mentioned = False
    bot_id = None
    text = message.content or ""
    if chat_type == "guild":
        bot_mentioned = _bot_was_mentioned(message)
        try:
            if message.guild is not None and message.guild.me is not None:
                bot_id = int(message.guild.me.id)
            else:
                bot_id = int(message._state.user.id)  # type: ignore[attr-defined]
        except Exception:
            bot_id = None
        if bot_mentioned:
            text = _strip_bot_mentions(text, bot_id)

    return MessageEvent(
        platform="discord",
        message_id=str(message.id),
        user_id=str(message.author.id),
        chat_id=str(message.channel.id),
        chat_type=chat_type,
        text=text,
        display_name=message.author.display_name or str(message.author),
        received_at=time.time(),
        is_bot=bool(message.author.bot),
        guild_id=str(guild.id) if guild else None,
        bot_mentioned=bot_mentioned,
    )


def emit_inbound_event(event: MessageEvent, *, trace_id: str | None = None) -> None:
    """Log inbound message for diagnostics.

    Bot / high-volume noise: DEBUG + no text body (prevents FinancialJuice spam).
    Human DMs: INFO + text_preview for ops.
    """
    import logging

    from src.gateway.chat_log import emit as chat_emit

    is_bot = bool(getattr(event, "is_bot", False))
    chat_emit(
        "inbound",
        stage="inbound",
        user_id=getattr(event, "user_id", None),
        message_id=getattr(event, "message_id", None),
        text_preview=None if is_bot else (event.text or None),
        detail={
            "chat_type": getattr(event, "chat_type", None),
            "display_name": getattr(event, "display_name", None),
            "is_bot": is_bot,
            "guild_id": getattr(event, "guild_id", None),
        },
        level=logging.DEBUG if is_bot else logging.INFO,
        trace_id=trace_id,
    )


class DiscordGatewayBridge:
    def __init__(self, bot: discord.Client, config: dict[str, Any]):
        self.bot = bot
        self.config = config
        self.pipeline = InboundPipeline(config)

    def _resolve_turn_timeout(self, pre, message) -> tuple[float, float]:
        """Pure: resolve (hard_wall_s, warn_s) for a turn.

        Pinned config keys win; otherwise the intent-derived timeout applies.
        Wall is clamped to [90, 600]s. warn_s is a fraction of the wall,
        floored at 30s (0 when the warning is disabled).
        """
        pinned_wall = (
            self.config.get("turn_timeout_s")
            or self.config.get("timeout")
            or self.config.get("turn_timeout")
        )
        if pinned_wall is not None:
            turn_timeout = float(pinned_wall)
        else:
            from src.agent.intent import timeout_for_text

            try:
                turn_timeout = float(
                    timeout_for_text(
                        pre.agent_text or "",
                        default=int(self.config.get("default_turn_timeout_s", 300)),
                    )
                )
            except Exception:
                turn_timeout = float(
                    self.config.get("default_turn_timeout_s", 300) or 300
                )
        turn_timeout = max(90.0, min(600.0, turn_timeout))
        # "turn_timeout_warn_frac": 0 must mean "warning off", not "swallow to
        # default". The `or 0.75` form silently turns 0 into 75% (dead branch).
        if "turn_timeout_warn_frac" in self.config:
            warn_frac = float(self.config.get("turn_timeout_warn_frac"))
        else:
            warn_frac = 0.75
        warn_s = max(30.0, turn_timeout * warn_frac) if warn_frac > 0 else 0.0
        return turn_timeout, warn_s

    async def handle_discord_message(self, message: discord.Message) -> bool:
        from src.gateway.chat_log import (
            TurnTimer,
            clear_trace_id,
            new_trace_id,
            set_trace_id,
        )
        from src.gateway.chat_log import (
            emit as chat_emit,
        )

        turn = TurnTimer()
        tid = new_trace_id()
        set_trace_id(tid)
        event = message_to_event(message)
        emit_inbound_event(event, trace_id=tid)
        try:
            pre = self.pipeline.precheck(event)

            if not pre.consumed and pre.stage == "disabled":
                chat_emit(
                    "skip",
                    stage="disabled",
                    message_id=event.message_id,
                    latency_ms=turn.ms(),
                    trace_id=tid,
                )
                return False

            # Terminal free-path replies (auth deny, security, slash, busy)
            if pre.reply_text and not pre.run_agent:
                await self._send_text(
                    message.channel,
                    pre.reply_text,
                    reference=message if message.guild else None,
                )
                chat_emit(
                    "reply_fast",
                    stage=pre.stage or "fast",
                    user_id=pre.user_id,
                    message_id=event.message_id,
                    text_preview=pre.reply_text,
                    latency_ms=turn.ms(),
                    detail={"run_agent": False},
                    trace_id=tid,
                )
                return True

            if not pre.run_agent:
                # dropped (guild, dedup, bot, empty) - already logged in precheck
                return True

            # Stage 5+9: lease + agent
            user_key = str(pre.user_id)
            lock = self.pipeline.leases.lock_for(user_key)
            if lock.locked():
                self.pipeline.metrics.inc("busy_ack")
                await self._send_text(
                    message.channel,
                    "Still working on your last ask. One sec.",
                    reference=message if message.guild else None,
                )
                chat_emit(
                    "busy_lock",
                    stage="busy",
                    user_id=pre.user_id,
                    message_id=event.message_id,
                    latency_ms=turn.ms(),
                    trace_id=tid,
                )
                return True

            async with lock:
                await self._run_and_deliver(message, pre, turn_timer=turn, trace_id=tid)
            return True
        except Exception as e:
            chat_emit(
                "handler_exception",
                stage="handler",
                user_id=getattr(message.author, "id", None),
                message_id=str(getattr(message, "id", "")),
                error=f"{type(e).__name__}: {e}",
                latency_ms=turn.ms(),
                level=logging.ERROR,
                trace_id=tid,
            )
            log.exception("handle_discord_message failed")
            return True
        finally:
            clear_trace_id()

    async def _run_and_deliver(
        self,
        message: discord.Message,
        pre,
        *,
        turn_timer: Any = None,
        trace_id: str | None = None,
    ) -> None:
        from src.discord.config import BOT_FOOTER, BRAND_COLOR, DANGER_COLOR
        from src.gateway.chat_log import TurnTimer
        from src.gateway.chat_log import emit as chat_emit

        wall = turn_timer or TurnTimer()
        stop_typing = asyncio.Event()
        progress_q: queue.Queue = queue.Queue(maxsize=32)

        def _on_progress(msg: str) -> None:
            try:
                progress_q.put_nowait(str(msg or "").strip()[:200])
            except queue.Full:
                pass

        async def _typing():
            try:
                while not stop_typing.is_set():
                    async with message.channel.typing():
                        try:
                            await asyncio.wait_for(stop_typing.wait(), timeout=8.0)
                        except asyncio.TimeoutError:
                            continue
            except Exception as e:
                log.debug("typing indicator stopped: %s", e)

        # Progress lines for long chart/tool turns. Cap via progress_max_messages
        # (0 = typing only, never post status text). Do not use `or N` for max.
        try:
            max_heartbeats = int(self.config.get("progress_max_messages", 0))
        except (TypeError, ValueError):
            max_heartbeats = 0
        try:
            progress_delay_s = float(self.config.get("progress_delay_s", 12) or 0)
        except (TypeError, ValueError):
            progress_delay_s = 12.0
        try:
            progress_heartbeat_s = float(self.config.get("progress_heartbeat_s", 0) or 0)
        except (TypeError, ValueError):
            progress_heartbeat_s = 0.0

        async def _progress_loop():
            """Post a few mid-turn status lines for long captures; never spam."""
            posted = 0
            started = asyncio.get_event_loop().time()
            last_post = 0.0
            last_heartbeat = started
            saw_tool_progress = False
            try:
                while not stop_typing.is_set():
                    msg_txt = None
                    try:
                        msg_txt = progress_q.get_nowait()
                        if msg_txt:
                            saw_tool_progress = True
                    except queue.Empty:
                        pass

                    now = asyncio.get_event_loop().time()
                    elapsed = now - started

                    # Optional heartbeat only after a real tool progress event
                    # (e.g. chart pull). Never invent "chart" status on banter.
                    if (
                        msg_txt is None
                        and saw_tool_progress
                        and max_heartbeats > 0
                        and progress_heartbeat_s > 0
                        and posted < max_heartbeats
                        and elapsed >= progress_delay_s
                        and (now - last_heartbeat) >= progress_heartbeat_s
                    ):
                        msg_txt = "Still working..."
                        last_heartbeat = now

                    if msg_txt and max_heartbeats > 0 and posted < max_heartbeats:
                        # Wait for delay before first status line so banter stays clean.
                        if posted == 0 and elapsed < progress_delay_s:
                            try:
                                await asyncio.wait_for(
                                    stop_typing.wait(),
                                    timeout=max(0.1, progress_delay_s - elapsed),
                                )
                                break
                            except asyncio.TimeoutError:
                                pass
                        if stop_typing.is_set():
                            break
                        # Debounce: at least 8s between status lines.
                        if (now - last_post) < 8.0 and posted > 0:
                            msg_txt = None
                        if msg_txt:
                            try:
                                await message.channel.send(f"_{msg_txt}_")
                                posted += 1
                                last_post = asyncio.get_event_loop().time()
                            except Exception as e:
                                log.debug("progress post failed: %s", e)

                    try:
                        await asyncio.wait_for(stop_typing.wait(), timeout=2.0)
                        break
                    except asyncio.TimeoutError:
                        continue
            except Exception as e:
                log.debug("progress loop stopped: %s", e)

        # Soft warn + hard wall. Progress loop and typing share stop_typing.
        # Progressive timeout: the bridge re-classifies intent for the wall
        # when the operator has NOT pinned an explicit ceiling. If a pin is
        # set (turn_timeout_s, timeout, or turn_timeout), honor it. This
        # preserves the legacy 3-key fallback behavior of pre-2026-07-24.
        turn_timeout, warn_s = self._resolve_turn_timeout(pre, message)

        async def _timeout_watch():
            """Soft warn before hard kill; logs if the wall is hit are in the outer handler."""
            if warn_s <= 0 or warn_s >= turn_timeout:
                return
            try:
                await asyncio.wait_for(stop_typing.wait(), timeout=warn_s)
                return
            except asyncio.TimeoutError:
                pass
            if stop_typing.is_set():
                return
            # Log only - do not spam chat with status lines
            log.warning(
                "finbot_turn_slow user_id=%s elapsed_s=%.0f wall_s=%.0f msg_id=%s",
                pre.user_id,
                wall.ms() / 1000.0,
                turn_timeout,
                message.id,
            )
            chat_emit(
                "agent_turn_slow",
                stage="agent",
                user_id=pre.user_id,
                message_id=str(message.id),
                error=f"turn past {warn_s:.0f}s (warn), wall={turn_timeout:.0f}s",
                latency_ms=wall.ms(),
                level=logging.WARNING,
                trace_id=trace_id,
            )

        typer = asyncio.create_task(_typing())
        progress_task = asyncio.create_task(_progress_loop())
        warn_task = asyncio.create_task(_timeout_watch())
        # Cooperative cancel: wait_for cannot kill to_thread workers. Agent
        # checks this Event between rounds so zombie work stops after wall.
        cancel_event = threading.Event()
        result = None
        try:
            try:
                result = await asyncio.wait_for(
                    asyncio.to_thread(
                        self.pipeline.run_agent_sync,
                        pre.user_id,
                        pre.agent_text or "",
                        display_name=pre.display_name or message.author.display_name,
                        is_owner=pre.is_owner,
                        on_progress=_on_progress if max_heartbeats > 0 else None,
                        cancel_event=cancel_event,
                    ),
                    timeout=turn_timeout,
                )
            except asyncio.TimeoutError:
                from src.agent.security import audit_log

                cancel_event.set()
                uid = int(pre.user_id) if str(pre.user_id).isdigit() else 0
                elapsed_ms = wall.ms()
                detail = {
                    "timeout_s": turn_timeout,
                    "elapsed_ms": elapsed_ms,
                    "chars": len(pre.agent_text or ""),
                    "message_id": str(message.id),
                    "trace_id": trace_id,
                    "preview": (pre.agent_text or "")[:120],
                    "cancel_signaled": True,
                }
                # Loud log event for ops / journalctl
                log.error(
                    "finbot_turn_timeout user_id=%s wall_s=%.0f elapsed_ms=%.0f "
                    "msg_id=%s trace_id=%s preview=%r",
                    pre.user_id,
                    turn_timeout,
                    elapsed_ms,
                    message.id,
                    trace_id,
                    (pre.agent_text or "")[:80],
                )
                audit_log("agent_turn_timeout", user_id=uid, detail=detail)
                try:
                    self.pipeline.metrics.inc("turns_timeout")
                except Exception as e:
                    log.warning("metrics.inc turns_timeout failed: %s", e)
                chat_emit(
                    "agent_turn_timeout",
                    stage="agent",
                    user_id=pre.user_id,
                    message_id=str(message.id),
                    error=f"turn exceeded {turn_timeout:.0f}s",
                    latency_ms=elapsed_ms,
                    level=logging.ERROR,
                    detail=detail,
                    trace_id=trace_id,
                )
                try:
                    await self._send_text(
                        message.channel,
                        f"timed out after {turn_timeout:.0f}s... "
                        "that ran long enough. try a tighter ask "
                        "(e.g. x sentiment $TICK only)...",
                    )
                except Exception as e:
                    log.warning("timeout dm failed: %s", e)
                embed = discord.Embed(
                    title="agent timed out",
                    description=(
                        f"Research turn hit the {turn_timeout:.0f}s wall. "
                        "X alone can eat 15s+; multi-tool stacks stack that. "
                        "Retry narrower."
                    ),
                    color=DANGER_COLOR,
                )
                embed.set_footer(text=BOT_FOOTER)
                try:
                    await message.channel.send(embed=embed)
                except discord.HTTPException as e:
                    log.warning("timeout embed failed: %s", e)
                return
        finally:
            stop_typing.set()
            for task in (typer, progress_task, warn_task):
                try:
                    await asyncio.wait_for(task, timeout=1.0)
                except Exception:
                    task.cancel()

        if result is None:
            return

        # Cancelled mid-turn (e.g. user double-sent): still ack so the first
        # message is not a silent void.
        if result.stage == "agent_cancelled" or result.error == "turn_cancelled":
            try:
                await self._send_text(
                    message.channel,
                    "Got interrupted by your next message — send that ask again if I missed it.",
                )
            except Exception as e:
                log.warning("cancel ack failed: %s", e)
            return

        if result.reply_embed_title:
            embed = discord.Embed(
                title=result.reply_embed_title,
                description=(result.reply_text or "")[:1500],
                color=DANGER_COLOR,
            )
            embed.set_footer(text=BOT_FOOTER)
            try:
                await message.channel.send(embed=embed)
                chat_emit(
                    "send_error_embed",
                    stage=result.stage or "agent_error",
                    user_id=pre.user_id,
                    message_id=str(message.id),
                    text_preview=result.reply_text,
                    error=result.error,
                    latency_ms=wall.ms(),
                    level=logging.ERROR,
                    trace_id=trace_id,
                )
            except discord.HTTPException as e:
                log.warning("send error embed failed: %s", e)
                chat_emit(
                    "send_fail",
                    stage="discord_http",
                    user_id=pre.user_id,
                    error=str(e),
                    latency_ms=wall.ms(),
                    level=logging.ERROR,
                    trace_id=trace_id,
                )
            return

        text = result.reply_text or "(empty)"
        files = load_discord_files(result.reply_files, max_files=3)
        model = (result.detail or {}).get("model") or "grok"
        sent = await send_chunked_message(
            message.channel,
            text,
            files=files,
            max_chunks=int(self.config.get("max_output_chunks", 4)),
            as_embed=bool(self.config.get("reply_as_embed", False)),
            embed_color=BRAND_COLOR,
            embed_footer=f"{BOT_FOOTER} · {model}",
            reference=message if message.guild else None,
        )

        # Light turns: offer tool/research continue buttons under the reply.
        followup_n = 0
        if (
            result.stage == "agent_ok"
            and bool(self.config.get("followup_buttons", True))
        ):
            try:
                from src.agent.followup_actions import build_followup_for_text
                from src.agent.followup_interaction import send_followup_strip

                n_tools = int((result.detail or {}).get("tool_calls") or 0)
                comps = build_followup_for_text(
                    pre.agent_text or "",
                    int(pre.user_id),
                    tool_count=n_tools,
                    stage=result.stage,
                )
                if comps:
                    await send_followup_strip(message.channel, comps)
                    followup_n = len(comps[0].get("components") or [])
            except Exception as e:
                log.warning("followup strip failed: %s", e)

        # Scan-presets reply: render one-tap preset buttons under the listing.
        if (
            result.stage == "agent_ok"
            and pre.agent_text
            and _is_scan_presets_reply(pre.agent_text)
        ):
            try:
                from src.agent.scan_preset_interaction import send_scan_preset_strip

                await send_scan_preset_strip(message.channel, int(pre.user_id))
            except Exception as e:
                log.warning("scan preset strip failed: %s", e)

        chat_emit(
            "turn_complete",
            stage="done",
            user_id=pre.user_id,
            message_id=str(message.id),
            text_preview=text,
            latency_ms=wall.ms(),
            detail={
                "chunks_sent": sent,
                "attachments": len(files),
                "pipeline_stage": result.stage,
                "followup_buttons": followup_n,
            },
            trace_id=trace_id,
        )

    async def _send_text(self, channel, text: str, *, reference=None) -> None:
        if not text:
            return
        try:
            for i, chunk in enumerate(chunk_text(text)[:4]):
                if i == 0 and reference is not None:
                    try:
                        await reference.reply(chunk, mention_author=False)
                        continue
                    except Exception:
                        pass
                await channel.send(chunk)
        except discord.HTTPException as e:
            log.warning("send_text failed: %s", e)
            from src.gateway.chat_log import emit as chat_emit

            chat_emit(
                "send_fail",
                stage="send_text",
                error=str(e),
                level=logging.WARNING,
            )


def register_gateway(bot: discord.Client, config: dict[str, Any] | None = None):
    """Register Hermes-style gateway on the discord bot."""
    from src.discord.config import AGENTIC_ONLY, DM_CHAT_CONFIG
    from src.gateway.chat_log import setup_finbot_logging

    setup_finbot_logging()
    cfg = dict(config or DM_CHAT_CONFIG)
    bridge = DiscordGatewayBridge(bot, cfg)

    @bot.event
    async def on_message(message: discord.Message):
        handled = await bridge.handle_discord_message(message)
        if AGENTIC_ONLY:
            return
        if not handled and isinstance(bot, discord_commands.Bot):
            await bot.process_commands(message)
        elif handled:
            content = (message.content or "").strip()
            if content.startswith("!") and isinstance(bot, discord_commands.Bot):
                await bot.process_commands(message)

    # Shared component router: bug report + agent follow-up + scan preset buttons.
    # One on_interaction only (discord.py last-writer wins if split).
    try:
        from src.agent.bug_interaction import handle_bug_component
        from src.agent.followup_interaction import handle_followup_component, set_bridge
        from src.agent.scan_preset_interaction import (
            handle_scan_preset_component,
            set_scan_preset_bridge,
        )

        set_bridge(bridge)
        set_scan_preset_bridge(bridge)

        @bot.event
        async def on_interaction(interaction: discord.Interaction) -> None:
            try:
                if await handle_bug_component(interaction):
                    return
                if await handle_followup_component(interaction):
                    return
                if await handle_scan_preset_component(interaction):
                    return
            except Exception:
                log.exception("on_interaction component router crashed")

        log.info("component interactions registered (bug + followup + scan preset)")
    except Exception as e:
        log.warning("component interactions not registered: %s", e)

    return bridge
