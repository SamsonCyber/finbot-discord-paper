"""Discord button interactions for one-tap scan presets.

Renders a compact row of high-signal scan-preset buttons under the
list_scan_presets reply, and runs the chosen preset through the agent
pipeline on click (mirrors followup_interaction.py).

Buttons carry custom_id ``scan:<preset>:<owner_uid>`` so a press is scoped
to the person who asked (same gate as follow-up buttons).
"""

from __future__ import annotations

import asyncio
import logging
import threading
from typing import Any

import discord

log = logging.getLogger("finbot.scan_preset")

# Set by gateway wiring so button presses can re-run the agent.
_bridge_ref: Any = None


def set_bridge(bridge: Any) -> None:
    global _bridge_ref
    _bridge_ref = bridge


# Alias used by gateway wiring so both names resolve.
set_scan_preset_bridge = set_bridge


# Curated, verified preset ids (subset of scanner.SCAN_MAP / MarketToolsMixin
# _SCAN_ALIASES). Capped well under Discord's 5-per-row / 25-total limit.
# One button per row slot so the strip stays a single compact View.
_PRESET_ROWS: list[tuple[tuple[str, str], ...]] = [
    (
        ("sc_breakout", "sc_breakout"),
        ("volume_surge", "volume_surge"),
        ("short_squeeze", "short_squeeze"),
        ("macro_watchlist", "macro_watchlist"),
        ("oversold", "oversold"),
    ),
    (
        ("coiling", "coiling"),
        ("momentum", "momentum"),
        ("golden_cross", "golden_cross"),
        ("gap_up", "gap_up"),
        ("big_movers_up", "big_movers_up"),
    ),
]


def make_scan_preset_id(preset: str, owner_uid: int) -> str:
    return f"scan:{preset}:{owner_uid}"


def _parse_scan_preset_id(custom_id: str) -> tuple[str, int] | None:
    parts = (custom_id or "").strip().split(":")
    if len(parts) != 3 or parts[0] != "scan":
        return None
    try:
        return parts[1], int(parts[2])
    except (TypeError, ValueError):
        return None


def _presets_view(owner_uid: int) -> discord.ui.View:
    view = discord.ui.View(timeout=900)
    for row in _PRESET_ROWS:
        for preset, label in row:
            view.add_item(
                discord.ui.Button(
                    style=discord.ButtonStyle.secondary,
                    label=label[:80],
                    custom_id=make_scan_preset_id(preset, owner_uid)[:100],
                )
            )
    return view


async def send_scan_preset_strip(channel: Any, owner_uid: int) -> None:
    """Send a short message with one-tap scan-preset buttons."""
    try:
        await channel.send(
            "**One-tap presets** — run any preset instantly:",
            view=_presets_view(owner_uid),
        )
    except Exception as e:
        log.warning("scan preset strip send failed: %s", e)


async def handle_scan_preset_component(interaction: discord.Interaction) -> bool:
    """Handle scan:<preset>:<uid> button presses. Returns True if consumed."""
    if interaction.type != discord.InteractionType.component:
        return False
    data: dict[str, Any] = dict(interaction.data or {})
    parsed = _parse_scan_preset_id(str(data.get("custom_id") or ""))
    if not parsed:
        return False

    preset, owner_uid = parsed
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
                "Scan runner is offline. Type the preset name instead.",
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
        log.warning("scan preset allowlist check failed: %s", e)

    prompt = f"run_scan {preset}"
    label = preset

    try:
        await interaction.response.defer(ephemeral=False, thinking=False)
    except Exception as e:
        log.warning("scan preset defer failed: %s", e)

    # Disable the buttons so they cannot be re-fired.
    if interaction.message is not None:
        try:
            content = interaction.message.content or ""
            await interaction.message.edit(
                content=(content + f"\n\n_Running {label}…_\n")[:2000],
                view=None,
            )
        except Exception as e:
            log.warning("scan preset edit failed: %s", e)

    channel = interaction.channel
    display = interaction.user.display_name or str(interaction.user)
    is_owner = clicker in (getattr(bridge.pipeline, "_owners", None) or set())

    _bg_tasks: set[asyncio.Task] = set()

    async def _run() -> None:
        cancel_event = threading.Event()
        try:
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
                            getattr(bridge, "config", {}).get(
                                "followup_timeout_s", 300
                            )
                            or 300
                        ),
                    )
            except AttributeError:
                result = await asyncio.wait_for(
                    asyncio.to_thread(
                        bridge.pipeline.run_agent_sync,
                        clicker,
                        prompt,
                        display_name=display,
                        is_owner=is_owner,
                        cancel_event=cancel_event,
                    ),
                    timeout=300,
                )
            await _send_result(channel, result)
        except asyncio.TimeoutError:
            try:
                await channel.send("Scan timed out — try again in a sec.")
            except Exception:
                pass
        except Exception as e:
            log.warning("scan preset run failed: %s", e)
            try:
                await channel.send("Scan errored. Type the preset to retry.")
            except Exception:
                pass

    task = asyncio.create_task(_run())
    _bg_tasks.add(task)
    task.add_done_callback(_bg_tasks.discard)
    return True


async def _send_result(channel: Any, result: Any) -> None:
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
