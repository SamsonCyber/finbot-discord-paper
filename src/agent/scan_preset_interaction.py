"""Discord I/O layer + orchestrator for one-tap scan presets.

Architecture (lamination):
  - pure core:      scan_preset_logic (immutable ScanPress, decide_press)
  - orchestration:  handle_scan_preset_component (no business rules, only
                    compose: parse -> decide -> delegate to adapters)
  - I/O adapters:   send_scan_preset_strip / _send_result / _edit_disabled /
                    _reply — the only code that touches Discord.

Import-boundary rule (enforced by lint_imports gate): this module may import
discord, the pure core, and delivery/config helpers. It must NOT reach into
scanner internals or agent state for business decisions.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from typing import Any

import discord
from src.agent.scan_preset_logic import (
    PRESET_ROWS,
    PressVerdict,
    ScanPress,
    count_preset_buttons,
    decide_press,
    prompt_for_preset,
)

log = logging.getLogger("finbot.scan_preset")

# Set by gateway wiring so button presses can re-run the agent.
_bridge_ref: Any = None

# Strong refs to background scan tasks so GC can't reap them mid-flight.
_bg_tasks: set[asyncio.Task] = set()


def set_bridge(bridge: Any) -> None:
    global _bridge_ref
    _bridge_ref = bridge


# Alias used by gateway wiring so both names resolve.
set_scan_preset_bridge = set_bridge


def _presets_view(owner_uid: int) -> discord.ui.View:
    """I/O adapter: build a Discord View of preset buttons (side-effect-free
    object construction; the pure core owns which presets/rows exist)."""
    view = discord.ui.View(timeout=900)
    for row in PRESET_ROWS:
        for preset, label in row:
            view.add_item(
                discord.ui.Button(
                    style=discord.ButtonStyle.secondary,
                    label=label[:80],
                    custom_id=ScanPress(preset, owner_uid).custom_id()[:100],
                )
            )
    return view


async def send_scan_preset_strip(channel: Any, owner_uid: int) -> None:
    """I/O adapter: send a short message with one-tap scan-preset buttons."""
    try:
        await channel.send(
            "**One-tap presets** — run any preset instantly:",
            view=_presets_view(owner_uid),
        )
    except Exception as e:
        log.warning("scan preset strip send failed: %s", e)


async def _reply(interaction: discord.Interaction, text: str) -> None:
    """I/O adapter: safest-path ephemeral reply; swallow per NASA R7 with log."""
    try:
        await interaction.response.send_message(text, ephemeral=True)
    except Exception as e:
        log.warning("scan preset reply failed: %s", e)


async def _edit_disabled(interaction: discord.Interaction, label: str) -> None:
    """I/O adapter: disable the buttons so they cannot be re-fired."""
    if interaction.message is None:
        return
    try:
        content = interaction.message.content or ""
        await interaction.message.edit(
            content=(content + f"\n\n_Running {label}…_\n")[:2000],
            view=None,
        )
    except Exception as e:
        log.warning("scan preset edit failed: %s", e)


async def handle_scan_preset_component(interaction: discord.Interaction) -> bool:
    """Orchestrator: parse -> decide (pure) -> delegate to adapters.

    Returns True if the interaction was consumed by a scan button press.
    Contains no business rules beyond composing the pure core.
    """
    if interaction.type != discord.InteractionType.component:
        return False
    data: dict[str, Any] = dict(interaction.data or {})
    press = ScanPress.parse(str(data.get("custom_id") or ""))
    if press is None:
        return False

    clicker = int(interaction.user.id)
    bridge = _bridge_ref
    pipeline = getattr(bridge, "pipeline", None) if bridge is not None else None
    allow = set(getattr(pipeline, "_allowlist", None) or set())
    owners = set(getattr(pipeline, "_owners", None) or set())

    verdict = decide_press(press, clicker, allow=allow, owners=owners)
    if verdict != PressVerdict.GO:
        messages = {
            PressVerdict.LOCKED: "Those buttons are locked to the person who asked.",
            PressVerdict.NOT_ALLOWED: "Not on the Finbot allowlist.",
        }
        await _reply(interaction, messages[verdict])
        return True

    await _launch_scan(interaction, clicker, press, owners)
    return True


async def _launch_scan(
    interaction: discord.Interaction,
    clicker: int,
    press: ScanPress,
    owners: set[int],
) -> None:
    """Orchestrator: defer, disable, then fire the scan as a background task."""
    bridge = _bridge_ref
    pipeline = getattr(bridge, "pipeline", None) if bridge is not None else None
    if pipeline is None:
        await _reply(interaction, "Scan runner is offline. Type the preset name instead.")
        return

    try:
        await interaction.response.defer(ephemeral=False, thinking=False)
    except Exception as e:
        log.warning("scan preset defer failed: %s", e)

    await _edit_disabled(interaction, press.preset)

    channel = interaction.channel
    display = interaction.user.display_name or str(interaction.user)
    is_owner = clicker in owners
    prompt = prompt_for_preset(press)
    timeout = float(
        getattr(bridge, "config", {}).get("followup_timeout_s", 300) or 300
    )

    async def _run() -> None:
        cancel_event = threading.Event()
        try:
            async with channel.typing():  # type: ignore[union-attr]
                result = await asyncio.wait_for(
                    asyncio.to_thread(
                        pipeline.run_agent_sync,
                        clicker,
                        prompt,
                        display_name=display,
                        is_owner=is_owner,
                        cancel_event=cancel_event,
                    ),
                    timeout=timeout,
                )
            await _send_result(channel, result)
        except asyncio.TimeoutError:
            await _safe_channel_send(channel, "Scan timed out — try again in a sec.")
        except Exception as e:
            log.warning("scan preset run failed: %s", e)
            await _safe_channel_send(channel, "Scan errored. Type the preset to retry.")

    task = asyncio.create_task(_run())
    _bg_tasks.add(task)
    task.add_done_callback(_bg_tasks.discard)


async def _safe_channel_send(channel: Any, text: str) -> None:
    """I/O adapter: best-effort channel send on the error paths."""
    try:
        await channel.send(text)
    except Exception as e:
        log.warning("scan preset channel send failed: %s", e)


async def _send_result(channel: Any, result: Any) -> None:
    """I/O adapter: ship the agent result back to the channel."""
    from src.discord.config import BOT_FOOTER, BRAND_COLOR
    from src.gateway.delivery import load_discord_files, send_chunked_message

    text = getattr(result, "reply_text", None) or getattr(result, "text", "") or "(empty)"
    files = load_discord_files(getattr(result, "reply_files", None), max_files=3)
    model = (getattr(result, "detail", None) or {}).get("model") or "grok"
    await send_chunked_message(
        channel,
        str(text),
        files=files,
        max_chunks=int(getattr(_bridge_ref, "config", {}).get("max_output_chunks", 4)),
        as_embed=bool(getattr(_bridge_ref, "config", {}).get("reply_as_embed", False)),
        embed_color=BRAND_COLOR,
        embed_footer=f"{BOT_FOOTER} · {model}",
    )


# Re-exported for tests that assert on button count without importing discord.
scan_preset_button_count = count_preset_buttons
