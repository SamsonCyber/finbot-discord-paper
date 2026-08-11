"""Discord commands public surface.

Helpers and background loops: ``commands_support``
Command registration: ``commands_register``

``bot.py`` keeps importing from this module.
"""
from __future__ import annotations

from .commands_register import register_commands
from .commands_support import (
    daily_scanner_loop,
    daily_setup_loop,
    daily_signal_loop,
    recap_morning_picks,
    scan_rumors_loop,
    weekly_discovery_loop,
    weekly_scoreboard_loop,
)
from .schedulers import weekly_backtest_loop

__all__ = [
    "daily_scanner_loop",
    "daily_setup_loop",
    "daily_signal_loop",
    "recap_morning_picks",
    "register_commands",
    "scan_rumors_loop",
    "weekly_backtest_loop",
    "weekly_discovery_loop",
    "weekly_scoreboard_loop",
]
