"""Discord background scheduler loops.

Extracted from commands.py (audit HIGH #4) so the god-file stays
grep-able and the weekly backtest job is one place to audit.

bot.py still imports these via commands re-exports (or can import here).
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
from datetime import datetime, timedelta
from pathlib import Path

from . import feeds
from .config import BOT_FOOTER, BRAND_COLOR, DATA_DIR
from .utils import embed

log = logging.getLogger("raven.discord.schedulers")

# Hard timeout for the weekly portfolio backtest subprocess (seconds).
# Job is intentionally isolated: separate process, 600s cap, no shell=True.
BACKTEST_SUBPROCESS_TIMEOUT_S = 600


async def _execute_weekly_portfolio_backtest(et) -> None:
    """Run run_portfolio_backtest.py once and post a summary embed if cache exists.

    Subprocess is intentional isolation for the weekly job. Timeout is hard.
    """
    script = Path(__file__).resolve().parents[2] / "run_portfolio_backtest.py"
    if not script.exists():
        log.warning("Backtest: run_portfolio_backtest.py not found")
        return

    log.info("Backtest: running weekly portfolio backtest...")
    proc = await asyncio.create_subprocess_exec(
        "python",
        "-u",
        str(script),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        cwd=str(script.parent),
        env={
            **os.environ,
            "PYTHONPATH": str(script.parent),
            "PYTHONIOENCODING": "utf-8",
        },
    )
    stdout, stderr = await asyncio.wait_for(
        proc.communicate(),
        timeout=BACKTEST_SUBPROCESS_TIMEOUT_S,
    )
    log.info(
        "Backtest: completed (exit=%s, stdout_bytes=%s, stderr_bytes=%s)",
        proc.returncode,
        len(stdout or b""),
        len(stderr or b""),
    )

    cache = DATA_DIR / "portfolio_backtest_latest.json"
    if not cache.exists() or not feeds.scanner_channel:
        return

    r = json.loads(cache.read_text(encoding="utf-8"))
    e = embed(
        title="Weekly Portfolio Backtest",
        desc=f"{datetime.now(et).strftime('%B %d, %Y')}",
        color=BRAND_COLOR,
    )
    e.add_field(
        name="Performance",
        value=(
            f"Sharpe (net): **{r.get('sharpe_ratio', 0):+.2f}**\n"
            f"Sortino: **{r.get('sortino_ratio', 0):+.2f}**\n"
            f"Return: **{r.get('total_return', 0)*100:+.1f}%**\n"
            f"Hit Rate: **{r.get('hit_rate', 0):.1%}**"
        ),
        inline=True,
    )
    e.add_field(
        name="Risk",
        value=(
            f"Max DD: **{r.get('max_drawdown', 0)*100:.1f}%**\n"
            f"SPY Corr: **{r.get('spy_correlation', 0):+.3f}**\n"
            f"Beta: **{r.get('spy_beta', 0):+.2f}**\n"
            f"Calmar: **{r.get('calmar_ratio', 0):+.2f}**"
        ),
        inline=True,
    )
    e.set_footer(text=f"Full details: !finbot stats | /performance \u2022 {BOT_FOOTER}")
    await feeds.scanner_channel.send(embed=e)
    log.info("Backtest: posted summary to #%s", feeds.scanner_channel.name)


async def weekly_backtest_loop(bot):
    """Background loop: run portfolio backtest Saturday 8 AM ET.

    Updates the cache used by !finbot stats.
    """
    try:
        from zoneinfo import ZoneInfo
    except ImportError:
        from backports.zoneinfo import ZoneInfo

    et = ZoneInfo("America/New_York")
    await bot.wait_until_ready()

    while not bot.is_closed():
        now = datetime.now(et)
        # Next Saturday 8:07 AM ET
        days_until_sat = (5 - now.weekday()) % 7
        if days_until_sat == 0 and now.hour >= 8:
            days_until_sat = 7
        target = (now + timedelta(days=days_until_sat)).replace(
            hour=8, minute=7, second=0, microsecond=0
        )

        wait_secs = (target - now).total_seconds()
        log.info(
            "Backtest: next run at %s (%.1fh)",
            target.strftime("%Y-%m-%d %H:%M ET"),
            wait_secs / 3600,
        )
        await asyncio.sleep(wait_secs)

        try:
            await _execute_weekly_portfolio_backtest(et)
        except asyncio.TimeoutError:
            log.error(
                "Backtest: timed out (%ss)",
                BACKTEST_SUBPROCESS_TIMEOUT_S,
            )
        except Exception as ex:
            log.error("Backtest: error: %s", ex)

        await asyncio.sleep(60)
