"""Discord button interactions for owner bug-report DMs."""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Any

import discord

log = logging.getLogger("finbot.bug_interaction")

_BUG_BTN_RE = re.compile(r"^bug:(triage|ack|dismiss):(\d+)$")


def _is_owner(user_id: int) -> bool:
    try:
        from src.agent.allowlist import resolve_dm_identity

        _al, owners = resolve_dm_identity()
        return int(user_id) in owners
    except Exception:
        return int(user_id) == 1417603639618306098


async def _edit_message_disable_buttons(
    interaction: discord.Interaction,
    *,
    note: str,
    feedback_id: int,
) -> None:
    """Append note and strip buttons (view=None). feedback_id reserved for logs."""
    _ = feedback_id
    if interaction.message is None:
        return
    content = interaction.message.content or ""
    suffix = f"\n\n_{note}_"
    new_content = (content + suffix)[:2000]
    try:
        await interaction.message.edit(content=new_content, view=None)
    except Exception as e:
        log.warning("edit message failed: %s", e)


async def handle_bug_component(interaction: discord.Interaction) -> bool:
    """
    Handle bug:* button presses. Returns True if this interaction was consumed.
    Owner-only. Spawns Grok triage→remediate on triage button.
    """
    if interaction.type != discord.InteractionType.component:
        return False
    data: dict[str, Any] = dict(interaction.data or {})
    custom_id = str(data.get("custom_id") or "")
    m = _BUG_BTN_RE.match(custom_id)
    if not m:
        return False

    action, fid_s = m.group(1), m.group(2)
    feedback_id = int(fid_s)
    uid = int(interaction.user.id)

    if not _is_owner(uid):
        try:
            await interaction.response.send_message(
                "Owner only — bug actions are locked to Solo.",
                ephemeral=True,
            )
        except Exception:
            pass
        return True

    if action == "dismiss":
        try:
            from src.feedback import get_feedback_db

            get_feedback_db().update_status(feedback_id, "wont-fix")
        except Exception as e:
            log.warning("dismiss status update failed: %s", e)
        await interaction.response.send_message(
            f"Bug #{feedback_id} dismissed (wont-fix).",
            ephemeral=True,
        )
        await _edit_message_disable_buttons(
            interaction, note=f"Dismissed by {interaction.user.display_name}", feedback_id=feedback_id
        )
        return True

    if action == "ack":
        try:
            from src.feedback import get_feedback_db

            get_feedback_db().update_status(feedback_id, "acknowledged")
        except Exception as e:
            log.warning("ack status update failed: %s", e)
        await interaction.response.send_message(
            f"Bug #{feedback_id} acknowledged (no agent).",
            ephemeral=True,
        )
        await _edit_message_disable_buttons(
            interaction, note=f"Acked by {interaction.user.display_name}", feedback_id=feedback_id
        )
        return True

    if action == "triage":
        # Defer: Grok triage can take a while
        try:
            await interaction.response.defer(ephemeral=True, thinking=True)
        except Exception as e:
            log.warning("defer failed: %s", e)
            try:
                await interaction.response.send_message(
                    f"Starting implement+pytest for #{feedback_id}...",
                    ephemeral=True,
                )
            except Exception:
                pass

        await _edit_message_disable_buttons(
            interaction,
            note=f"Implement+pytest started by {interaction.user.display_name}",
            feedback_id=feedback_id,
        )

        async def _run() -> None:
            try:
                from src.agent.bug_triage_agent import spawn_triage_and_remediate

                report = await spawn_triage_and_remediate(feedback_id)
                # Full proof goes to owner DM only (avoid duplicate long messages).
                if report.get("skipped"):
                    note = f"Bug #{feedback_id}: already running. Wait for the result DM."
                elif report.get("ok"):
                    note = f"Bug #{feedback_id}: FIXED. Proof DM sent."
                else:
                    note = f"Bug #{feedback_id}: not green. Proof DM sent."
                try:
                    await interaction.followup.send(note, ephemeral=True)
                except Exception as e:
                    log.warning("followup send failed: %s", e)
            except Exception as e:
                log.exception("implement task failed: %s", e)
                try:
                    await interaction.followup.send(
                        f"Bug #{feedback_id} crashed: {type(e).__name__}: {e}"[:500],
                        ephemeral=True,
                    )
                except Exception:
                    pass

        from src.agent.task_refs import spawn_bg

        spawn_bg(_run())
        return True

    return False


def register_bug_interactions(bot: discord.Client) -> None:
    """No-op legacy hook.

    Component routing lives in discord_bridge.register_gateway
    (bug + follow-up share one on_interaction so neither overwrites the other).
    """
    _ = bot
    log.debug("register_bug_interactions: deferred to gateway interaction router")
