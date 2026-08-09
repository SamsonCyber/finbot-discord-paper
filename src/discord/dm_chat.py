"""
Discord DM chatbot gateway for the Grok research agent.

Security pipeline (in order):
1. Bot/self ignore
2. DM-only (guild messages never reach the agent)
3. Allowlist (identity)
4. Kill switch / PIN / rate limit / injection / length (SecurityGateway)
5. Owner admin: /kill /unkill /lock
6. Per-user concurrency lock
7. Agent turn + secret redaction on reply
8. Audit log

Agentic-only mode never runs !commands.
Production AGENTIC_ONLY uses register_gateway; this path stays for tests/legacy.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from discord.ext import commands as discord_commands

import discord
from src.gateway.delivery import (
    chunk_text as _chunk_text,
)
from src.gateway.delivery import (
    deny_reply_text,
    load_discord_files,
    send_chunked_message,
    with_tool_footer,
)
from src.gateway.discord_bridge import is_dm_message

from .config import BOT_FOOTER, BRAND_COLOR, DANGER_COLOR, DM_CHAT_CONFIG

log = logging.getLogger("finbot.dm_chat")


class DMChatHandler:
    """Attach to the bot via on_message listener."""

    def __init__(self, bot: discord.Client, config: dict[str, Any] | None = None):
        self.bot = bot
        self.config = dict(config or DM_CHAT_CONFIG)
        self._agent = None
        self._allowlist: set[int] = set()
        self._owners: set[int] = set()
        self._locks: dict[int, asyncio.Lock] = {}
        self._security = None
        self._load_gate()

    def _load_gate(self) -> None:
        from src.agent.allowlist import bootstrap_dm_gate

        self._allowlist, self._owners, self._security = bootstrap_dm_gate(self.config)
        log.info("DM allowlist size: %d owners: %d", len(self._allowlist), len(self._owners))

    def _get_agent(self):
        # Same factory as src.gateway.pipeline.
        if self._agent is None:
            from src.agent.factory import build_research_agent

            self._agent = build_research_agent(self.config)
        return self._agent

    def _lock_for(self, user_id: int) -> asyncio.Lock:
        if user_id not in self._locks:
            self._locks[user_id] = asyncio.Lock()
        return self._locks[user_id]

    def is_dm(self, message: discord.Message) -> bool:
        return is_dm_message(message)

    async def _safe_send(self, channel, text: str) -> None:
        try:
            await channel.send(text)
        except discord.HTTPException:
            pass

    async def handle_message(self, message: discord.Message) -> bool:
        """
        Process a message if it is an allowed DM. Returns True if consumed
        (including silent deny of non-DM / non-allowlisted).
        """
        if not self.config.get("enabled", True) or message.author.bot:
            return False
        if not self.is_dm(message):
            return False

        user_id = int(message.author.id)
        from src.agent.security import audit_log

        if user_id not in self._allowlist:
            deny = deny_reply_text(self.config)
            if deny:
                await self._safe_send(message.channel, deny)
            audit_log("denied_allowlist", user_id=user_id)
            log.info("DM denied (allowlist) user=%s", user_id)
            return True

        content = (message.content or "").strip()
        if not content:
            return True

        # Owner admin + session auth (no LLM)
        if user_id in self._owners and await self._handle_admin(message, content):
            return True
        if await self._handle_auth_commands(message, content):
            return True

        assert self._security is not None
        verdict = self._security.check_message(user_id, content)
        if not verdict.ok:
            await self._safe_send(message.channel, (verdict.reason or "Blocked.")[:1500])
            return True

        content = verdict.sanitized or content
        lock = self._lock_for(user_id)
        if lock.locked():
            await self._safe_send(message.channel, "Still working on your last ask. One sec.")
            return True

        async with lock:
            await self._run_turn(message, content)
        return True

    async def _handle_admin(self, message: discord.Message, content: str) -> bool:
        from src.agent.local_commands import owner_control_reply

        reply = owner_control_reply(
            content,
            int(message.author.id),
            security=self._security,
            allowlist_size=len(self._allowlist),
            model=self.config.get("model"),
        )
        if reply is None:
            return False
        await message.channel.send(reply)
        return True

    async def _handle_auth_commands(self, message: discord.Message, content: str) -> bool:
        from src.agent.local_commands import session_control_reply

        reply = session_control_reply(
            content,
            int(message.author.id),
            security=self._security,
        )
        if reply is None:
            return False
        await message.channel.send(reply)
        return True

    async def _run_turn(self, message: discord.Message, content: str) -> None:
        from src.agent.security import audit_log, redact_secrets, sanitize_agent_output

        agent = self._get_agent()
        user_id = int(message.author.id)
        display = message.author.display_name or str(message.author)
        audit_log("turn_start", user_id=user_id, detail={"chars": len(content)})

        stop_typing = asyncio.Event()

        async def _typing_loop():
            try:
                while not stop_typing.is_set():
                    async with message.channel.typing():
                        try:
                            await asyncio.wait_for(stop_typing.wait(), timeout=8.0)
                        except asyncio.TimeoutError:
                            continue
            except Exception:
                pass

        typer = asyncio.create_task(_typing_loop())
        try:
            result = await asyncio.to_thread(
                agent.run,
                user_id,
                content,
                user_name=display,
                is_owner=user_id in self._owners,
            )
        finally:
            stop_typing.set()
            try:
                await asyncio.wait_for(typer, timeout=1.0)
            except Exception:
                typer.cancel()

        if result.error:
            err = redact_secrets(result.error)[:800]
            embed = discord.Embed(
                title="agent agent error",
                description=err,
                color=DANGER_COLOR,
            )
            embed.set_footer(text=BOT_FOOTER)
            try:
                await message.channel.send(embed=embed)
            except discord.HTTPException as e:
                log.warning("Failed to send error embed: %s", e)
            return

        text = with_tool_footer(
            sanitize_agent_output(result.text or "(empty)"),
            result.tool_calls,
            enabled=bool(self.config.get("show_tool_footer", False)),
        )
        files = load_discord_files(getattr(result, "attachments", None), max_files=3)
        await send_chunked_message(
            message.channel,
            text,
            files=files,
            max_chunks=int(self.config.get("max_output_chunks", 12)),
            as_embed=bool(self.config.get("reply_as_embed", False)),
            embed_color=BRAND_COLOR,
            embed_footer=f"{BOT_FOOTER} · {result.model or 'grok'}",
        )


def register_dm_chat(bot: discord.Client, config: dict[str, Any] | None = None) -> DMChatHandler:
    """Register the DM handler on the bot. Returns the handler for tests/debug."""
    handler = DMChatHandler(bot, config=config)

    try:
        from .config import AGENTIC_ONLY as _AGENTIC_ONLY
    except ImportError:
        # Fail closed: if config cannot be imported, never process_commands.
        _AGENTIC_ONLY = True

    @bot.event
    async def on_message(message: discord.Message):
        handled = await handler.handle_message(message)
        if _AGENTIC_ONLY or not isinstance(bot, discord_commands.Bot):
            return
        content = (message.content or "").strip()
        if handled and not content.startswith(("!", "/")):
            return
        await bot.process_commands(message)

    return handler


__all__ = ["DMChatHandler", "_chunk_text", "register_dm_chat"]
