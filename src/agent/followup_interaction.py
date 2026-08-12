"""Discord button interactions for agent follow-up tool/research strips."""

from __future__ import annotations

import asyncio
import logging
import threading
from typing import Any

import discord
from src.agent.followup_actions import parse_followup_id, prompt_for_action

log = logging.getLogger("finbot.followup_interaction")

# Set by register_followup_interactions so button presses can re-run the agent.
_bridge_ref: Any = None


def set_bridge(bridge: Any) -> None:
    global _bridge_ref
    _bridge_ref = bridge


async def _edit_disable_buttons(interaction: discord.Interaction, *, note: str) -> None:
    if interaction.message is None:
        return
    content = interaction.message.content or ""
    # If this was the agent reply itself, append note; if strip-only, replace.
    if content.strip() in {"", "—", "–", "-"} or content.startswith("**Continue**"):
        new_content = f"_{note}_"[:2000]
    else:
        new_content = (content + f"\n\n_{note}_")[:2000]
    try:
        await interaction.message.edit(content=new_content, view=None)
    except Exception as e:
        log.warning("followup edit failed: %s", e)


def _components_to_view(rows: list[dict[str, Any]]) -> discord.ui.View:
    """Build a transient View from raw component dicts (for send)."""
    view = discord.ui.View(timeout=900)
    for row in rows or []:
        for comp in row.get("components") or []:
            if int(comp.get("type") or 0) != 2:
                continue
            style_n = int(comp.get("style") or 2)
            style = {
                1: discord.ButtonStyle.primary,
                2: discord.ButtonStyle.secondary,
                3: discord.ButtonStyle.success,
                4: discord.ButtonStyle.danger,
            }.get(style_n, discord.ButtonStyle.secondary)
            btn = discord.ui.Button(
                style=style,
                label=str(comp.get("label") or "Go")[:80],
                custom_id=str(comp.get("custom_id") or "")[:100],
            )
            view.add_item(btn)
    return view


async def send_followup_strip(
    channel: Any,
    components: list[dict[str, Any]],
    *,
    header: str = "**Continue** — pick a tool or research path:",
) -> None:
    """Send a short message with follow-up buttons under the agent reply."""
    if not components:
        return
    view = _components_to_view(components)
    if not view.children:
        return
    try:
        await channel.send(header[:2000], view=view)
    except Exception as e:
        log.warning("followup strip send failed: %s", e)


async def handle_followup_component(interaction: discord.Interaction) -> bool:
    """
    Handle fu:* button presses. Returns True if consumed.
    Re-runs the agent with a synthetic prompt for the chosen action.
    """
    if interaction.type != discord.InteractionType.component:
        return False
    data: dict[str, Any] = dict(interaction.data or {})
    custom_id = str(data.get("custom_id") or "")
    parsed = parse_followup_id(custom_id)
    if not parsed:
        return False

    action, owner_uid, ticker = parsed
    clicker = int(interaction.user.id)

    if clicker != owner_uid:
        try:
            await interaction.response.send_message(
                "Those buttons are locked to the person who asked.",
                ephemeral=True,
            )
        except Exception:
            pass
        return True

    bridge = _bridge_ref
    if bridge is None or getattr(bridge, "pipeline", None) is None:
        try:
            await interaction.response.send_message(
                "Follow-up runner is offline. Type the ask instead.",
                ephemeral=True,
            )
        except Exception:
            pass
        return True

    # Allowlist check (same gate as DMs)
    try:
        allow = getattr(bridge.pipeline, "_allowlist", None) or set()
        owners = getattr(bridge.pipeline, "_owners", None) or set()
        if allow and clicker not in allow and clicker not in owners:
            await interaction.response.send_message(
                "Not on the Finbot allowlist.",
                ephemeral=True,
            )
            return True
    except Exception as e:
        log.warning("followup allowlist check failed: %s", e)

    prompt = prompt_for_action(action, ticker)
    label = action if not ticker else f"{action} {ticker}"

    try:
        await interaction.response.defer(ephemeral=False, thinking=False)
    except Exception as e:
        log.warning("followup defer failed: %s", e)

    await _edit_disable_buttons(
        interaction,
        note=f"Running: {label}…",
    )

    channel = interaction.channel
    display = interaction.user.display_name or str(interaction.user)
    is_owner = clicker in (getattr(bridge.pipeline, "_owners", None) or set())

    async def _run() -> None:
        from src.discord.config import BOT_FOOTER, BRAND_COLOR
        from src.gateway.delivery import load_discord_files, send_chunked_message

        cancel_event = threading.Event()
        try:
            # Typing while tools run
            try:
                async with channel.typing():  # type: ignore[union-attr]
                    result = await asyncio.wait_for(
                        asyncio.to_thread(
                            bridge.pipeline.run_agent_sync,
                            clicker,
                            prompt,
                            display_name=display,
                            is_owner=is_owner,
                            cancel_event=cancel_event,
                        ),
                        timeout=float(
                            getattr(bridge, "config", {}).get("followup_timeout_s", 300)
                            or 300
                        ),
                    )
            except AttributeError:
                # channel.typing may fail on some channel types
                result = await asyncio.wait_for(
                    asyncio.to_thread(
                        bridge.pipeline.run_agent_sync,
                        clicker,
                        prompt,
                        display_name=display,
                        is_owner=is_owner,
                        cancel_event=cancel_event,
                    ),
                    timeout=300.0,
                )
        except asyncio.TimeoutError:
            cancel_event.set()
            try:
                await channel.send(  # type: ignore[union-attr]
                    f"Follow-up `{label}` timed out. Try a tighter ask."
                )
            except Exception:
                pass
            return
        except Exception as e:
            log.exception("followup agent failed: %s", e)
            try:
                await channel.send(  # type: ignore[union-attr]
                    f"Follow-up failed: {type(e).__name__}: {e}"[:500]
                )
            except Exception:
                pass
            return

        if result is None:
            return
        if result.stage == "agent_cancelled":
            return
        if result.reply_embed_title:
            try:
                embed = discord.Embed(
                    title=result.reply_embed_title,
                    description=(result.reply_text or "")[:1500],
                    color=0xE74C3C,
                )
                await channel.send(embed=embed)  # type: ignore[union-attr]
            except Exception as e:
                log.warning("followup error embed failed: %s", e)
            return

        text = result.reply_text or "(empty)"
        files = load_discord_files(result.reply_files, max_files=3)
        model = (result.detail or {}).get("model") or "grok"
        try:
            await send_chunked_message(
                channel,
                text,
                files=files,
                max_chunks=int(
                    getattr(bridge, "config", {}).get("max_output_chunks", 4) or 4
                ),
                as_embed=bool(
                    getattr(bridge, "config", {}).get("reply_as_embed", False)
                ),
                embed_color=BRAND_COLOR,
                embed_footer=f"{BOT_FOOTER} · {model}",
            )
        except Exception as e:
            log.warning("followup deliver failed: %s", e)
            try:
                await channel.send(text[:2000])  # type: ignore[union-attr]
            except Exception:
                pass

        # Nested follow-ups on deep/heavy results: skip (tool_count gate handles most)
        try:
            from src.agent.followup_actions import build_followup_for_text

            n_tools = int((result.detail or {}).get("tool_calls") or 0)
            comps = build_followup_for_text(
                prompt,
                clicker,
                tool_count=n_tools,
                stage=result.stage or "agent_ok",
            )
            if comps:
                await send_followup_strip(channel, comps)
        except Exception as e:
            log.debug("nested followup skip: %s", e)

    from src.agent.task_refs import spawn_bg

    spawn_bg(_run())
    return True
