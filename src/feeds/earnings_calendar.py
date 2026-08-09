"""
Earnings Calendar Tracker — yfinance-backed earnings date alerts

Polls yfinance hourly for upcoming earnings dates on watchlist tickers.
Alerts at multiple horizons so the market maker can adjust spreads,
reduce position sizes, or hedge before volatility events.

Alert levels:
    7_day  — earnings within a week, start monitoring IV
    3_day  — earnings imminent, widen spreads
    1_day  — tomorrow, max caution
    today  — earnings day, expect gaps

Architecture:
    EarningsTracker.start() → spawns async polling loop
    Each poll: yfinance (in executor) → check dates → dedup → callback
"""

from __future__ import annotations

import asyncio
import logging
import time
from datetime import datetime, timezone, timedelta
from typing import Callable, Optional

log = logging.getLogger("earnings-calendar")

# Alert thresholds in days
_ALERT_THRESHOLDS = [
    (7, "7_day"),
    (3, "3_day"),
    (1, "1_day"),
    (0, "today"),
]


class EarningsTracker:
    """Tracks upcoming earnings dates for watchlist tickers via yfinance."""

    def __init__(
        self,
        symbols: list[str],
        on_earnings: Optional[Callable[[dict], None]] = None,
        poll_interval: int = 3600,  # 1 hour
    ):
        self.symbols = [s.upper() for s in symbols]
        self.on_earnings = on_earnings
        self.poll_interval = poll_interval
        self._running = False
        # Dedup: (symbol, alert_level, earnings_date_str) → already fired
        self._fired: set[tuple[str, str, str]] = set()

    async def start(self):
        """Start the earnings polling loop."""
        self._running = True
        log.info("EarningsTracker starting for %d symbols", len(self.symbols))
        await self._poll_loop()

    def stop(self):
        self._running = False

    def update_symbols(self, symbols: list[str]):
        """Live-update the watchlist."""
        self.symbols = [s.upper() for s in symbols]

    async def _poll_loop(self):
        """Main polling loop — checks earnings dates hourly."""
        await asyncio.sleep(3)  # let other feeds connect first
        while self._running:
            try:
                await self._check_all()
            except Exception as e:
                log.warning("Earnings poll error: %s", e)
            await asyncio.sleep(self.poll_interval)

    async def _check_all(self):
        """Check earnings dates for every watchlist ticker."""
        import yfinance as yf

        loop = asyncio.get_event_loop()
        now = datetime.now(timezone.utc)

        for symbol in self.symbols:
            try:
                ticker = yf.Ticker(symbol)

                # yfinance is synchronous — run in thread pool
                cal = await loop.run_in_executor(None, lambda t=ticker: t.calendar)

                if cal is None or (hasattr(cal, 'empty') and cal.empty):
                    continue

                # yfinance .calendar returns a dict (newer versions) or DataFrame
                # Handle both formats
                if isinstance(cal, dict):
                    earnings_date = cal.get("Earnings Date")
                    eps_est = cal.get("EPS Estimate")
                    rev_est = cal.get("Revenue Estimate")
                    # earnings_date can be a list of dates
                    if isinstance(earnings_date, list) and earnings_date:
                        earnings_date = earnings_date[0]
                else:
                    # DataFrame format (older yfinance)
                    try:
                        earnings_date = cal.iloc[0, 0] if cal.shape[1] > 0 else None
                        eps_est = cal.loc["EPS Estimate"].iloc[0] if "EPS Estimate" in cal.index else None
                        rev_est = cal.loc["Revenue Estimate"].iloc[0] if "Revenue Estimate" in cal.index else None
                    except Exception:
                        continue

                if earnings_date is None:
                    continue

                # Normalize to datetime
                if hasattr(earnings_date, 'to_pydatetime'):
                    earnings_dt = earnings_date.to_pydatetime()
                elif isinstance(earnings_date, datetime):
                    earnings_dt = earnings_date
                elif isinstance(earnings_date, str):
                    earnings_dt = datetime.fromisoformat(earnings_date)
                else:
                    continue

                # Make timezone-aware if needed
                if earnings_dt.tzinfo is None:
                    earnings_dt = earnings_dt.replace(tzinfo=timezone.utc)

                days_until = (earnings_dt.date() - now.date()).days
                if days_until < 0:
                    continue  # past earnings, skip

                earnings_date_str = earnings_dt.strftime("%Y-%m-%d")

                # Get company name
                info = await loop.run_in_executor(
                    None, lambda t=ticker: t.info.get("shortName", symbol)
                )

                # Fire alerts for each threshold
                for threshold_days, alert_level in _ALERT_THRESHOLDS:
                    if days_until <= threshold_days:
                        dedup_key = (symbol, alert_level, earnings_date_str)
                        if dedup_key in self._fired:
                            continue
                        self._fired.add(dedup_key)

                        if self.on_earnings:
                            self.on_earnings({
                                "source_type": "earnings",
                                "symbol": symbol,
                                "company_name": info if isinstance(info, str) else symbol,
                                "earnings_date": earnings_date_str,
                                "days_until": days_until,
                                "alert_level": alert_level,
                                "eps_estimate": float(eps_est) if eps_est is not None else None,
                                "revenue_estimate": float(rev_est) if rev_est is not None else None,
                                "timestamp": time.time(),
                            })

            except Exception as e:
                log.debug("Earnings check error for %s: %s", symbol, e)

    def _prune_fired(self):
        """Remove dedup entries for earnings dates that have passed."""
        now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        self._fired = {
            (sym, level, date_str)
            for sym, level, date_str in self._fired
            if date_str >= now_str
        }
