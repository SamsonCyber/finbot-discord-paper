"""Discord text delivery helpers (chunking, deny copy, tool footers, send)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

log = logging.getLogger("finbot.gateway.delivery")

# Soft chunk target (leave headroom for footers). Discord absolute max is 2000.
DISCORD_MSG_LIMIT = 1900
DISCORD_HARD_LIMIT = 2000
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp")
DEFAULT_DENY_TEXT = "You are not on the agent research allowlist."
TRUNCATED_NOTE = "_Reply truncated for size. Ask a narrower follow-up._"


def _scrub_delivery_text(text: str) -> str:
    """Last-mile scrub: house ban on em dashes before Discord send."""
    try:
        from src.agent.security import strip_em_dashes

        return strip_em_dashes(text or "")
    except Exception:
        return text or ""


def enforce_discord_len(text: str, limit: int = DISCORD_MSG_LIMIT) -> str:
    """Cap outbound text at min(limit, DISCORD_HARD_LIMIT) after scrub."""
    cleaned = _scrub_delivery_text(text)
    hard = max(1, min(int(limit or DISCORD_MSG_LIMIT), DISCORD_HARD_LIMIT))
    if len(cleaned) <= hard:
        return cleaned
    if hard <= 1:
        return cleaned[:hard]
    return cleaned[: hard - 1].rstrip() + "…"


def chunk_text(text: str, limit: int = DISCORD_MSG_LIMIT) -> list[str]:
    text = _scrub_delivery_text(text).strip()
    if not text:
        return []
    # Never chunk above Discord's hard API limit
    limit = max(1, min(int(limit or DISCORD_MSG_LIMIT), DISCORD_HARD_LIMIT))
    if len(text) <= limit:
        return [text]
    chunks: list[str] = []
    remaining = text
    while remaining:
        if len(remaining) <= limit:
            chunks.append(remaining)
            break
        cut = _split_index(remaining, limit)
        chunks.append(remaining[:cut].rstrip())
        remaining = remaining[cut:].lstrip()
    return chunks


def _split_index(text: str, limit: int) -> int:
    """Prefer newline, then space, else hard cut at limit."""
    floor = limit // 3
    cut = text.rfind("\n", 0, limit)
    if cut < floor:
        cut = text.rfind(" ", 0, limit)
    return limit if cut < floor else cut


def deny_reply_text(config: dict[str, Any] | None) -> str | None:
    """User-facing deny string, or None when silent deny."""
    deny = (config or {}).get("deny_message")
    if not deny:
        return None
    return deny if isinstance(deny, str) else DEFAULT_DENY_TEXT


def unique_tool_names(tool_calls: list[dict[str, Any]] | None) -> list[str]:
    names: list[str] = []
    for call in tool_calls or []:
        name = call.get("name") if isinstance(call, dict) else None
        if name and name not in names:
            names.append(name)
    return names


def with_tool_footer(
    text: str,
    tool_calls: list[dict[str, Any]] | None,
    *,
    enabled: bool,
) -> str:
    if not enabled or not tool_calls:
        return text
    names = unique_tool_names(tool_calls)
    if not names:
        return text
    return f"{text}\n\n_tools: {', '.join(names[:8])}_"


def load_discord_files(paths: list[Any] | None, *, max_files: int = 3) -> list[Any]:
    """Build discord.File list from local paths (images/charts).

    Hard path jail via is_safe_attachment_path before upload.
    """
    import discord

    from src.agent.security import is_safe_attachment_path

    files: list[Any] = []
    for raw in list(paths or [])[:max_files]:
        try:
            ok, reason = is_safe_attachment_path(raw)
            if not ok:
                log.warning("load_discord_files deny path=%s reason=%s", raw, reason)
                continue
            path = Path(raw).expanduser().resolve()
            files.append(discord.File(str(path), filename=path.name))
        except Exception as e:
            log.warning("skip attachment %s: %s", raw, e)
    if paths and not files:
        log.warning(
            "load_discord_files: %d path(s) given, 0 files loaded",
            len(list(paths or [])),
        )
    return files


async def send_chunked_message(
    channel: Any,
    text: str,
    *,
    files: list[Any] | None = None,
    max_chunks: int = 4,
    as_embed: bool = False,
    embed_color: int | None = None,
    embed_footer: str | None = None,
    reference: Any | None = None,
) -> int:
    """Send text in Discord-safe chunks. Returns number of chunks sent."""
    import discord

    chunks = [enforce_discord_len(c, DISCORD_MSG_LIMIT) for c in chunk_text(text)[:max_chunks]]
    files = files or []
    sent = 0

    async def _send_one(chunk, *, attach=None, use_ref: bool = False):
        # Absolute hard cap: Discord rejects >2000 content length
        body = enforce_discord_len(chunk, DISCORD_HARD_LIMIT)
        kwargs = {}
        if attach:
            kwargs["files"] = attach if isinstance(attach, list) else [attach]
        if use_ref and reference is not None:
            try:
                return await reference.reply(body, mention_author=False, **kwargs)
            except Exception:
                pass
        return await channel.send(body, **kwargs)

    for i, chunk in enumerate(chunks):
        attach = files if i == 0 and files else None
        use_ref = i == 0
        try:
            if i == 0 and as_embed:
                embed = discord.Embed(description=chunk[:4000], color=embed_color)
                if embed_footer:
                    embed.set_footer(text=embed_footer)
                if attach:
                    fname = (attach[0].filename or "").lower()
                    if fname.endswith(IMAGE_SUFFIXES):
                        embed.set_image(url=f"attachment://{attach[0].filename}")
                    if use_ref and reference is not None:
                        try:
                            await reference.reply(embed=embed, files=attach, mention_author=False)
                        except Exception:
                            await channel.send(embed=embed, files=attach)
                    else:
                        await channel.send(embed=embed, files=attach)
                else:
                    if use_ref and reference is not None:
                        try:
                            await reference.reply(embed=embed, mention_author=False)
                        except Exception:
                            await channel.send(embed=embed)
                    else:
                        await channel.send(embed=embed)
            else:
                await _send_one(chunk, attach=attach, use_ref=use_ref)
            sent += 1
        except discord.HTTPException as e:
            log.warning("send chunk %d failed: %s", i, e)
            break

    if len(chunk_text(text)) > max_chunks:
        try:
            await channel.send(TRUNCATED_NOTE)
        except discord.HTTPException:
            pass
    return sent
