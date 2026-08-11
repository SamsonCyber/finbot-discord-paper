"""Agent config — re-exports ``src.discord.config`` (single source of truth).

A full copy used to live here and drifted from Discord (timeouts, model names,
progress heartbeats). Production and tests should import from
``src.discord.config``; this module remains so ``from src.agent import config``
keeps working.
"""

from src.discord.config import *  # noqa: F403  # lint-layers: barrel -- intentional compat re-export
