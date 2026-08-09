"""
Scheduled calibration — keeps signal weights fresh automatically.

On startup:
  - Checks if any calibration cache is stale (>7 days old)
  - If stale, immediately recalibrates using yfinance hourly data

Daily at 9:30 AM ET (market open):
  - Recalibrates all tracked symbols
  - SignalScorer picks up new weights on next tick via get_weights()

Uses APScheduler's BackgroundScheduler (thread-based) because calibration
is CPU-bound numpy work, not async I/O. This avoids blocking the event loop.
"""

import logging
import threading
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger

logger = logging.getLogger("raven.scheduler")

SYMBOLS = ["AAPL", "SPY", "NVDA", "QQQ", "AMZN", "GOOGL", "META", "MSFT", "TSLA"]
CACHE_DIR = Path("data/calibration")
STALE_DAYS = 7

# US Eastern — auto-handles EDT/EST transitions
ET = ZoneInfo("America/New_York")


def _is_stale(symbol: str) -> bool:
    """Check if a symbol's calibration cache is missing or older than STALE_DAYS."""
    import json

    from src.input_guard import safe_ticker
    path = CACHE_DIR / f"{safe_ticker(symbol)}.json"
    if not path.exists():
        return True
    try:
        data = json.loads(path.read_text())
        cal_time = datetime.strptime(data["calibrated_at"], "%Y-%m-%d %H:%M:%S")
        return (datetime.now() - cal_time).days >= STALE_DAYS
    except Exception:
        return True


def resolve_alert_outcomes():
    """Fill pending alert outcomes with current prices — runs every 30 min during market hours."""
    try:
        from src.alerts.hit_tracker import resolve_pending
        resolve_pending()
        logger.info("Scheduler: alert outcomes resolved")
    except Exception:
        logger.exception("Scheduler: alert outcome resolution failed")

    # Also fill signal tracker predictions
    try:
        from src.tracking import SignalTracker
        tracker = SignalTracker()
        tracker.fill_pending_outcomes()
        logger.info("Scheduler: signal prediction outcomes filled")
    except Exception:
        logger.exception("Scheduler: signal prediction fill failed")


def market_close_accuracy_report():
    """Generate signal accuracy report — called daily at 4:30 PM ET."""
    try:
        from src.feeds.passive_intel import generate_accuracy_report
        report = generate_accuracy_report()
        logger.info("Scheduler: accuracy report generated (%s)", report.get("status", "ok"))
    except Exception:
        logger.exception("Scheduler: accuracy report failed")


def market_open_calibration():
    """Recalibrate all symbols and refresh caches — called daily at 9:30 AM ET."""
    from src.backtesting.calibration import rolling_calibrate
    from src.feeds.market_cache import start_cache_job

    logger.info("Scheduler: starting market-open calibration for %s", SYMBOLS)
    for sym in SYMBOLS:
        try:
            result = rolling_calibrate(sym, window_months=3, force=True,
                                       calibrated_by="scheduler")
            logger.info("  %s: IC=%.4f, horizon=%d, status=%s",
                        sym, result.composite_ic, result.best_horizon, result.status)
        except Exception:
            logger.exception("  %s: calibration failed", sym)
        # Also refresh market data cache
        try:
            start_cache_job(sym, days=90)
        except Exception:
            logger.exception("  %s: cache refresh failed", sym)
    logger.info("Scheduler: calibration complete")


def _hedgy_cycle():
    """Run one Hedgy analysis cycle."""
    try:
        from src.hedgy import hedgy_scheduled_analysis
        hedgy_scheduled_analysis()
    except Exception:
        logger.exception("Hedgy analysis cycle failed")


def _daily_signal_generation():
    """Generate and deliver daily ensemble signals to Discord."""
    try:
        import asyncio
        from src.discord.feeds import deliver_daily_signals
        loop = asyncio.get_event_loop()
        if loop.is_running():
            asyncio.ensure_future(deliver_daily_signals())
        else:
            loop.run_until_complete(deliver_daily_signals())
        logger.info("Daily signal generation completed")
    except Exception:
        logger.exception("Daily signal generation failed")


def _check_signal_outcomes():
    """Fill outcomes for ensemble predictions where target date has passed."""
    try:
        from src.tracking import fill_ensemble_outcomes, ensemble_accuracy_report
        filled = fill_ensemble_outcomes()
        if filled > 0:
            report = ensemble_accuracy_report()
            logger.info(
                "Signal outcomes: filled %d, total %d/%d correct (%.0f%%)",
                filled, report['correct'], report['total'],
                report['hr'] * 100,
            )
    except Exception:
        logger.exception("Signal outcome check failed")


def _startup_stale_check():
    """Run once at startup — recalibrate any stale symbols and refresh market data cache."""
    # 1. Recalibrate stale signal weights
    stale = [s for s in SYMBOLS if _is_stale(s)]
    if stale:
        logger.info("Scheduler: stale calibrations detected for %s, recalibrating...", stale)
        from src.backtesting.calibration import rolling_calibrate

        for sym in stale:
            try:
                result = rolling_calibrate(sym, window_months=3, force=True,
                                           calibrated_by="scheduler-startup")
                logger.info("  %s: IC=%.4f, status=%s",
                            sym, result.composite_ic, result.status)
            except Exception:
                logger.exception("  %s: startup calibration failed", sym)
    else:
        logger.info("Scheduler: all calibrations fresh, no startup recalibration needed")

    # 2. Kick off market data cache refresh for all tracked symbols
    try:
        from src.feeds.market_cache import start_cache_job
        for sym in SYMBOLS:
            start_cache_job(sym, days=90)
        logger.info("Scheduler: started cache refresh for %s", SYMBOLS)
    except Exception:
        logger.exception("Scheduler: cache refresh failed")


_scheduler: BackgroundScheduler | None = None


def start_scheduler():
    """Start the APScheduler background scheduler. Call once at app startup."""
    global _scheduler

    if _scheduler is not None:
        logger.warning("Scheduler already running, skipping start")
        return

    _scheduler = BackgroundScheduler()

    # Daily at 9:30 AM ET, weekdays only
    _scheduler.add_job(
        market_open_calibration,
        CronTrigger(hour=9, minute=30, day_of_week="mon-fri", timezone=ET),
        id="market_open_calibration",
        name="Market Open Calibration",
        misfire_grace_time=3600,  # still fires if server was down at 9:30
        replace_existing=True,
    )

    # Every 30 min during market hours (9:30-16:00 ET) — resolve alert + signal outcomes
    _scheduler.add_job(
        resolve_alert_outcomes,
        CronTrigger(hour="10-16", minute="0,30", day_of_week="mon-fri", timezone=ET),
        id="resolve_outcomes",
        name="Resolve Alert & Signal Outcomes",
        misfire_grace_time=1800,
        replace_existing=True,
    )

    # Daily at 4:30 PM ET, weekdays only — signal accuracy report
    _scheduler.add_job(
        market_close_accuracy_report,
        CronTrigger(hour=16, minute=30, day_of_week="mon-fri", timezone=ET),
        id="market_close_accuracy",
        name="Market Close Accuracy Report",
        misfire_grace_time=3600,
        replace_existing=True,
    )

    # Hedgy autonomous analyst — every 15 min during market hours
    _scheduler.add_job(
        _hedgy_cycle,
        CronTrigger(hour="9-16", minute="0,15,30,45", day_of_week="mon-fri", timezone=ET),
        id="hedgy_analysis",
        name="Hedgy Autonomous Analysis",
        misfire_grace_time=600,
        replace_existing=True,
    )

    # Hedgy pre-market brief (9:15 AM ET)
    _scheduler.add_job(
        _hedgy_cycle,
        CronTrigger(hour=9, minute=15, day_of_week="mon-fri", timezone=ET),
        id="hedgy_premarket",
        name="Hedgy Pre-Market Brief",
        misfire_grace_time=600,
        replace_existing=True,
    )

    # Hedgy closing summary (4:30 PM ET)
    _scheduler.add_job(
        _hedgy_cycle,
        CronTrigger(hour=16, minute=30, day_of_week="mon-fri", timezone=ET),
        id="hedgy_closing",
        name="Hedgy Closing Summary",
        misfire_grace_time=600,
        replace_existing=True,
    )

    # Daily ensemble signal generation (9:31 AM ET, 1 min after calibration)
    _scheduler.add_job(
        _daily_signal_generation,
        CronTrigger(hour=9, minute=31, day_of_week="mon-fri", timezone=ET),
        id="daily_signals",
        name="Daily Signal Generation",
        misfire_grace_time=3600,
        replace_existing=True,
    )

    # Check signal outcomes (4:31 PM ET, after market close accuracy report)
    _scheduler.add_job(
        _check_signal_outcomes,
        CronTrigger(hour=16, minute=31, day_of_week="mon-fri", timezone=ET),
        id="signal_outcomes",
        name="Check Signal Outcomes",
        misfire_grace_time=3600,
        replace_existing=True,
    )

    _scheduler.start()
    logger.info("Scheduler started — next calibration: %s, next accuracy report: %s",
                _scheduler.get_job("market_open_calibration").next_run_time,
                _scheduler.get_job("market_close_accuracy").next_run_time)
    try:
        hedgy_next = _scheduler.get_job("hedgy_analysis").next_run_time
        logger.info("Hedgy analyst scheduled — next analysis: %s", hedgy_next)
    except Exception:
        pass

    # Run stale check in a background thread so it doesn't block startup
    threading.Thread(target=_startup_stale_check, daemon=True).start()


def stop_scheduler():
    """Shut down the scheduler cleanly. Call at app shutdown."""
    global _scheduler
    if _scheduler:
        _scheduler.shutdown(wait=False)
        _scheduler = None
        logger.info("Scheduler stopped")
