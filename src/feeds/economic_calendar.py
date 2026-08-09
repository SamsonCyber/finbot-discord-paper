"""
Economic Calendar — FOMC, CPI, NFP alerts with optional FRED data

Hardcodes the 2026 schedule for the three macro events that move markets
the most, then polls hourly to fire alerts at T-1 day and morning-of.

Optional FRED API integration pulls the most recent value for each series
(e.g., prior month CPI, last NFP number) to give context on the alert.

Alert levels:
    1_day  — event tomorrow, prepare for volatility
    today  — event day, expect moves at release time

Data sources:
    - Hardcoded 2026 FOMC, CPI, NFP schedules (from Fed/BLS calendars)
    - FRED API (free, key from ~/.secrets/fred_api_key.txt or FRED_API_KEY env)

Architecture:
    EconomicCalendar.start() → spawns async polling loop
    Each poll: check dates → dedup → optionally fetch FRED → callback
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from datetime import datetime, timezone, date
from pathlib import Path
from typing import Callable, Optional

import httpx

log = logging.getLogger("economic-calendar")

# ── 2026 Schedules ────────────────────────────────────────────────────
# Sources:
#   FOMC: federalreserve.gov/monetarypolicy/fomccalendars.htm
#   CPI:  bls.gov/schedule/news_release/cpi.htm (typically 2nd/3rd Tue-Wed)
#   NFP:  bls.gov/schedule/news_release/empsit.htm (first Friday)

# FOMC: last day of each 2-day meeting (the announcement day)
FOMC_2026 = [
    date(2026, 1, 29),
    date(2026, 3, 19),
    date(2026, 5, 7),
    date(2026, 6, 18),
    date(2026, 7, 30),
    date(2026, 9, 17),
    date(2026, 11, 5),
    date(2026, 12, 17),
]

# CPI release dates (typically mid-month, 8:30 AM ET)
# These are approximate — BLS publishes the exact schedule in late prior year
CPI_2026 = [
    date(2026, 1, 14),   # Dec 2025 CPI
    date(2026, 2, 11),   # Jan 2026 CPI
    date(2026, 3, 11),   # Feb
    date(2026, 4, 14),   # Mar
    date(2026, 5, 13),   # Apr
    date(2026, 6, 10),   # May
    date(2026, 7, 15),   # Jun
    date(2026, 8, 12),   # Jul
    date(2026, 9, 16),   # Aug
    date(2026, 10, 14),  # Sep
    date(2026, 11, 12),  # Oct
    date(2026, 12, 10),  # Nov
]

# Non-Farm Payrolls (first Friday of each month, 8:30 AM ET)
NFP_2026 = [
    date(2026, 1, 9),    # Dec 2025 jobs
    date(2026, 2, 6),    # Jan 2026 jobs
    date(2026, 3, 6),    # Feb
    date(2026, 4, 3),    # Mar
    date(2026, 5, 8),    # Apr
    date(2026, 6, 5),    # May
    date(2026, 7, 2),    # Jun
    date(2026, 8, 7),    # Jul
    date(2026, 9, 4),    # Aug
    date(2026, 10, 2),   # Sep
    date(2026, 11, 6),   # Oct
    date(2026, 12, 4),   # Nov
]

# FRED series IDs for pulling the most recent prior value
_FRED_SERIES = {
    "FOMC": "FEDFUNDS",       # effective federal funds rate
    "CPI": "CPIAUCSL",        # CPI for all urban consumers
    "NFP": "PAYEMS",          # total nonfarm payrolls (thousands)
}

# Human-readable event metadata
_EVENT_META = {
    "FOMC": {
        "event_name": "FOMC Rate Decision",
        "expected_impact": "high",
        "description": "Federal Reserve interest rate decision and policy statement. "
                       "Moves bonds, equities, and FX. Statement at 2:00 PM ET, "
                       "press conference at 2:30 PM ET.",
    },
    "CPI": {
        "event_name": "Consumer Price Index (CPI)",
        "expected_impact": "high",
        "description": "Bureau of Labor Statistics inflation report released at 8:30 AM ET. "
                       "Core CPI (ex food/energy) is the number that moves markets most.",
    },
    "NFP": {
        "event_name": "Non-Farm Payrolls",
        "expected_impact": "high",
        "description": "BLS employment situation report at 8:30 AM ET. "
                       "Includes headline jobs number, unemployment rate, and wage growth.",
    },
}


def _load_fred_key() -> str:
    """Load FRED API key from env var or secrets file."""
    key = os.environ.get("FRED_API_KEY", "").strip()
    if key:
        return key

    secrets_path = Path.home() / ".secrets" / "fred_api_key.txt"
    try:
        if secrets_path.exists():
            key = secrets_path.read_text().strip()
    except Exception:
        pass
    return key


class EconomicCalendar:
    """Alerts on upcoming FOMC, CPI, and NFP events with optional FRED data."""

    def __init__(
        self,
        on_event: Optional[Callable[[dict], None]] = None,
        fred_api_key: str = "",
        poll_interval: int = 3600,  # 1 hour
    ):
        self.on_event = on_event
        self.fred_api_key = fred_api_key or _load_fred_key()
        self.poll_interval = poll_interval
        self._running = False
        self._client: httpx.AsyncClient | None = None
        # Dedup: (event_type, event_date_str, alert_level) → already fired
        self._fired: set[tuple[str, str, str]] = set()
        # Cache FRED values so we don't re-fetch every hour
        self._fred_cache: dict[str, tuple[float, float]] = {}  # series → (value, fetch_time)
        self._FRED_CACHE_TTL = 86400  # refresh FRED data once per day

        # Build unified event list
        self._events: list[dict] = []
        for d in FOMC_2026:
            self._events.append({"event_type": "FOMC", "event_date": d})
        for d in CPI_2026:
            self._events.append({"event_type": "CPI", "event_date": d})
        for d in NFP_2026:
            self._events.append({"event_type": "NFP", "event_date": d})

    async def start(self):
        """Start the economic calendar polling loop."""
        self._running = True
        self._client = httpx.AsyncClient(timeout=15)
        log.info(
            "EconomicCalendar starting — %d events tracked, FRED key %s",
            len(self._events),
            "present" if self.fred_api_key else "missing (date-only mode)",
        )
        await self._poll_loop()

    def stop(self):
        self._running = False

    def _get_upcoming_events(self, days_ahead: int = 7) -> list[dict]:
        """Get upcoming economic events within N days. Used by macro news feed."""
        from datetime import date, timedelta
        today = date.today()
        cutoff = today + timedelta(days=days_ahead)
        events = []

        for ev_date, ev_type, ev_name, ev_desc, ev_impact in self._all_events():
            if today <= ev_date <= cutoff:
                days_until = (ev_date - today).days
                events.append({
                    "event_type": ev_type,
                    "event_name": ev_name,
                    "event_date": str(ev_date),
                    "days_until": days_until,
                    "expected_impact": ev_impact,
                    "description": ev_desc,
                })

        return sorted(events, key=lambda x: x["event_date"])

    def _all_events(self):
        """Yield all scheduled events as (date, type, name, description, impact)."""
        for d in FOMC_2026:
            yield d, "FOMC", "FOMC Interest Rate Decision", "Federal Reserve rate decision and economic outlook.", "HIGH"
        for d in CPI_2026:
            yield d, "CPI", "Consumer Price Index", "Monthly inflation report. Drives Fed policy expectations.", "HIGH"
        for d in NFP_2026:
            yield d, "NFP", "Nonfarm Payrolls", "Monthly jobs report. Key indicator of economic strength.", "HIGH"

    async def _poll_loop(self):
        """Main polling loop — checks event dates hourly."""
        await asyncio.sleep(5)  # let other feeds connect first
        while self._running:
            try:
                await self._check_events()
            except Exception as e:
                log.warning("Economic calendar poll error: %s", e)
            await asyncio.sleep(self.poll_interval)

    async def _check_events(self):
        """Check all scheduled events against today's date."""
        today = datetime.now(timezone.utc).date()

        for event in self._events:
            event_type = event["event_type"]
            event_date = event["event_date"]
            days_until = (event_date - today).days

            if days_until < 0 or days_until > 7:
                continue  # past or too far out

            date_str = event_date.isoformat()
            meta = _EVENT_META[event_type]

            # Fire alerts at T-1 and T-0
            for threshold_days, alert_level in [(1, "1_day"), (0, "today")]:
                if days_until <= threshold_days:
                    dedup_key = (event_type, date_str, alert_level)
                    if dedup_key in self._fired:
                        continue
                    self._fired.add(dedup_key)

                    # Fetch prior value from FRED if we have a key
                    previous_value = await self._get_fred_value(event_type)

                    if self.on_event:
                        self.on_event({
                            "source_type": "economic",
                            "event_type": event_type,
                            "event_name": meta["event_name"],
                            "event_date": date_str,
                            "days_until": days_until,
                            "alert_level": alert_level,
                            "previous_value": previous_value,
                            "expected_impact": meta["expected_impact"],
                            "description": meta["description"],
                            "timestamp": time.time(),
                        })

    async def _get_fred_value(self, event_type: str) -> Optional[float]:
        """Fetch the most recent value for the relevant FRED series.

        Returns None if no FRED key or the request fails — the alert
        still fires, just without the prior data point.
        """
        if not self.fred_api_key:
            return None

        series_id = _FRED_SERIES.get(event_type)
        if not series_id:
            return None

        # Check cache
        cached = self._fred_cache.get(series_id)
        if cached:
            value, fetch_time = cached
            if time.time() - fetch_time < self._FRED_CACHE_TTL:
                return value

        try:
            resp = await self._client.get(
                "https://api.stlouisfed.org/fred/series/observations",
                params={
                    "series_id": series_id,
                    "api_key": self.fred_api_key,
                    "file_type": "json",
                    "sort_order": "desc",
                    "limit": "1",
                },
            )
            if resp.status_code != 200:
                log.debug("FRED API returned %d for %s", resp.status_code, series_id)
                return None

            data = resp.json()
            observations = data.get("observations", [])
            if observations:
                val_str = observations[0].get("value", "")
                if val_str and val_str != ".":
                    value = float(val_str)
                    self._fred_cache[series_id] = (value, time.time())
                    return value

        except Exception as e:
            log.debug("FRED fetch error for %s: %s", series_id, e)

        return None
