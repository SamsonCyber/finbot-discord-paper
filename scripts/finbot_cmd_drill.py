#!/usr/bin/env python3
"""Short full-mode registration drill on the real Discord gateway.

Stops after logging registered commands. Does not start scanners/loops.
Run only while finbot-agent is stopped (one token, one gateway).
"""
from __future__ import annotations

import asyncio
import os
import sys

os.chdir("/opt/market-maker-sim")
sys.path.insert(0, "/opt/market-maker-sim")
os.environ.setdefault("PYTHONPATH", "/opt/market-maker-sim")
os.environ.setdefault("FINBOT_SECRETS_DIR", "/opt/finbot/secrets")

import discord
from discord.ext import commands

from src.discord.commands import register_commands
from src.discord.config import BOT_TOKEN_FILE

token = BOT_TOKEN_FILE.read_text().strip()
intents = discord.Intents.default()
intents.message_content = True
bot = commands.Bot(command_prefix="!", intents=intents, help_command=None)

register_commands(bot)
names = sorted(c.name for c in bot.commands)
print(f"DRILL_REGISTERED={len(names)}")
print("DRILL_NAMES=" + ",".join(names))


@bot.event
async def on_ready():
    print(f"DRILL_CONNECTED={bot.user}")
    print(f"DRILL_GUILDS={len(bot.guilds)}")
    print(f"DRILL_COMMANDS_LIVE={len(bot.commands)}")
    for probe in ("help", "ping", "status", "commands", "chart", "scan"):
        if bot.get_command(probe) is not None:
            print(f"DRILL_HAS_CMD={probe}")
    help_cmd = bot.get_command("help")
    print(
        "DRILL_HELP_CALLBACK="
        + ("present" if help_cmd is not None else "missing")
    )
    await asyncio.sleep(2)
    await bot.close()
    print("DRILL_DONE")


print("DRILL_START gateway connect...")
bot.run(token)
