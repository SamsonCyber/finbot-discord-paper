"""
Raven Discord Bot — Entry Point

Default mode (AGENTIC_ONLY=True): Grok DM research agent only.
No scanners, no UW bridge, no daily loops, no channel spam, no !commands.

Full agent (alerts + scanners + commands): set AGENTIC_ONLY=False in config.py.

Run:
    python -m src.discord
    python discord_bot.py
"""

from __future__ import annotations

import os
from pathlib import Path

import discord
from discord.ext import commands

from .config import BOT_TOKEN_FILE, AGENTIC_ONLY, DM_CHAT_CONFIG

# ── Bot Setup ─────────────────────────────────────────────────────────

intents = discord.Intents.default()
intents.message_content = True
bot = commands.Bot(command_prefix="!", intents=intents, help_command=None)

_ready_logged = False


# ── Bot Events ────────────────────────────────────────────────────────

@bot.event
async def on_ready():
    global _ready_logged
    print(f"  Connected: {bot.user}")
    if _ready_logged:
        print("  on_ready reconnect — skip re-log")
        return
    _ready_logged = True

    if AGENTIC_ONLY:
        print("  Mode: AGENTIC_ONLY (DM research agent)")
        print("  Disabled: scanners, UW bridge, loops, channels, !commands")
        print(f"  Guilds: {len(bot.guilds)} (@mention-only in channels; DMs full)")
        return

    # ── Full agent path (AGENTIC_ONLY=False) ─────────────────────────
    from .config import (
        ALERT_CHANNEL_ID, ALERT_CHANNEL_NAME,
        NEWS_CHANNEL_ID, NEWS_CHANNEL_NAME, SCANNER_CHANNEL_NAME,
        FEEDBACK_CHANNEL_NAME, SUCCESS_COLOR, REALTIME_SCANNER_CONFIG,
    )
    from .utils import embed, load_subs, load_prefs
    from . import feeds

    feeds.subscriptions = load_subs()
    feeds.user_prefs = load_prefs()
    print(f"  Subscriptions: {sum(len(v) for v in feeds.subscriptions.values())}")
    print(f"  User preferences: {len(feeds.user_prefs)}")

    feeds.alert_channel = bot.get_channel(ALERT_CHANNEL_ID)
    if not feeds.alert_channel:
        for guild in bot.guilds:
            for channel in guild.text_channels:
                if channel.name == ALERT_CHANNEL_NAME:
                    feeds.alert_channel = channel
                    break
            if feeds.alert_channel:
                break

    feeds.news_channel = bot.get_channel(NEWS_CHANNEL_ID)
    if feeds.alert_channel:
        print(f"  Alert channel: #{feeds.alert_channel.name}")

    # Background loops + realtime scanner (full mode only)
    from .commands import (
        scan_rumors_loop, daily_scanner_loop, daily_signal_loop,
        weekly_scoreboard_loop, weekly_backtest_loop, weekly_discovery_loop,
        daily_setup_loop,
    )
    bot.loop.create_task(scan_rumors_loop(bot))
    bot.loop.create_task(daily_scanner_loop(bot))
    bot.loop.create_task(daily_signal_loop(bot))
    bot.loop.create_task(weekly_scoreboard_loop(bot))
    bot.loop.create_task(weekly_backtest_loop(bot))
    bot.loop.create_task(weekly_discovery_loop(bot))
    bot.loop.create_task(daily_setup_loop(bot))

    if REALTIME_SCANNER_CONFIG.get("enabled", True):
        try:
            from src.feeds.realtime_scanner import RealtimeScanner
            from src.feeds.uw_flow_bridge import UWFlowBridge
            realtime_scanner = RealtimeScanner(on_alert=feeds.deliver_realtime_alert)
            feeds.realtime_scanner = realtime_scanner
            uw_id = int(REALTIME_SCANNER_CONFIG.get("uw_raw_channel_id", 0) or 0)
            if REALTIME_SCANNER_CONFIG.get("uw_bridge_enabled", True) and uw_id:
                _uw_bridge = UWFlowBridge(
                    realtime_scanner, uw_id,
                    REALTIME_SCANNER_CONFIG.get("uw_min_premium", 0),
                )

                async def _uw_listener(message):
                    try:
                        await _uw_bridge.handle_message(message)
                    except Exception as ex:
                        print(f"  UW bridge error: {ex}")

                bot.add_listener(_uw_listener, "on_message")
                print(f"  UW flow bridge listening on channel {uw_id}")
            bot.loop.create_task(realtime_scanner.start())
            print("  Real-time scanner started")
        except Exception as ex:
            print(f"  Real-time scanner failed: {ex}")

    print("  Full agent background tasks started")


# ── Main ──────────────────────────────────────────────────────────────

def main():
    """Start the Discord bot (agentic-only or full agent)."""
    if not BOT_TOKEN_FILE.exists():
        print(f"Token not found: {BOT_TOKEN_FILE}")
        return

    token = BOT_TOKEN_FILE.read_text().strip()

    env_file = Path(__file__).parents[2] / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            try:
                k, v = line.split("=", 1)
                k, v = k.strip(), v.strip().strip('"').strip("'")
                if k:
                    os.environ.setdefault(k, v)
            except ValueError:
                continue

    if AGENTIC_ONLY:
        # Hermes-style gateway: event-driven DMs, no agent until authorized.
        try:
            from src.gateway.chat_log import setup_finbot_logging
            from src.gateway.discord_bridge import register_gateway
            from src.agent.grok_client import has_grok_credentials

            setup_finbot_logging()
            bridge = register_gateway(bot, config=DM_CHAT_CONFIG)
            grok_ok = has_grok_credentials()
            al = len(bridge.pipeline._allowlist)
            print(f"  Gateway: enabled={DM_CHAT_CONFIG.get('enabled')} "
                  f"allowlist={al} "
                  f"model={DM_CHAT_CONFIG.get('model')} "
                  f"grok={'ready' if grok_ok else 'NO CREDS'}")
            print("  Pipeline: dedup → dm-only → authz → lease → agent (tokens only on turn)")
        except Exception as ex:
            print(f"  Gateway failed to register: {ex}")
            raise

        print("\n  agent \u2014 Gateway DM research (Grok + Raven tools)")
        print("  -----------------------------------------------")
        print("  Scanners / loops / channels / !commands: OFF")
        print("  Idle: Discord WS only. Grok on authorized DM or @mention in guild.")
        print()
    else:
        from .commands import register_commands
        register_commands(bot)

        try:
            from src.gateway.discord_bridge import register_gateway
            from src.agent.grok_client import has_grok_credentials

            bridge = register_gateway(bot, config=DM_CHAT_CONFIG)
            print(f"  Gateway: allowlist={len(bridge.pipeline._allowlist)} "
                  f"grok={'ready' if has_grok_credentials() else 'NO CREDS'}")
        except Exception as ex:
            print(f"  Gateway failed to register: {ex}")

        try:
            from src.crash_monitor import install_global_handler
            install_global_handler("Raven-DiscordBot")
        except ImportError:
            pass

        print("\n  Raven \u2014 Full agent + Gateway DM agent")
        print("  --------------------------------")
        print(f"  Alpaca: {'Ready' if os.environ.get('ALPACA_API_KEY') else 'Missing keys'}")
        print()

    bot.run(token)
