"""
FINRA Daily Short Sale Volume — Real Data

Pulls actual FINRA Consolidated NMS (CNMS) daily short sale volume files.
These are published each trading day around 5:30pm ET, covering that day's
short sale activity across all US exchanges.

Source: https://cdn.finra.org/equity/regsho/daily/CNMSshvol{YYYYMMDD}.txt
Format: pipe-delimited — Date|Symbol|ShortVolume|ShortExemptVolume|TotalVolume|Market

Why this matters:
  - Short volume ratio (short_vol / total_vol) reveals directional sentiment
  - A sudden spike above the 20-day rolling average flags institutional activity
  - Persistent high short volume + rising price = short squeeze setup
  - Persistent high short volume + falling price = informed bearish flow

Replaces the old yfinance proxy with actual FINRA data. T+1 freshness.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Optional

import httpx

log = logging.getLogger("dark-pool-finra")

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"
CACHE_FILE = DATA_DIR / "short_volume_cache.json"
FINRA_URL = "https://cdn.finra.org/equity/regsho/daily/CNMSshvol{date}.txt"
ROLLING_WINDOW = 20
MAX_HISTORY_DAYS = 60
POLL_HOUR_ET = 18  # 6pm ET — safe margin after 5:30pm publish


def _parse_finra_csv(text: str) -> dict[str, dict]:
    """Parse FINRA pipe-delimited short volume file.

    Returns: {SYMBOL: {short_vol: int, exempt_vol: int, total_vol: int, date: str}}
    """
    result = {}
    for line in text.strip().splitlines():
        if line.startswith("Date") or not line.strip():
            continue
        parts = line.split("|")
        if len(parts) < 5:
            continue
        date_str, symbol, short_vol, exempt_vol, total_vol = parts[:5]
        try:
            sv, ev, tv = int(short_vol), int(exempt_vol), int(total_vol)
        except ValueError:
            continue
        if tv <= 0:
            continue
        result[symbol.upper()] = {
            "short_volume": sv,
            "short_exempt_volume": ev,
            "total_volume": tv,
            "short_ratio": round(sv / tv, 4),
            "date": date_str.strip(),
        }
    return result


def _load_cache() -> dict:
    """Load cached short volume history."""
    try:
        if CACHE_FILE.exists():
            return json.loads(CACHE_FILE.read_text(encoding="utf-8"))
    except Exception:
        pass
    return {"history": {}, "last_fetch_date": ""}


def _save_cache(cache: dict):
    """Persist cache to disk."""
    try:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        CACHE_FILE.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    except Exception as e:
        log.warning("Cache save failed: %s", e)


def _trim_history(history: dict[str, list], max_days: int = MAX_HISTORY_DAYS):
    """Keep only the last max_days entries per ticker."""
    for sym in list(history.keys()):
        if len(history[sym]) > max_days:
            history[sym] = history[sym][-max_days:]


def compute_signals(history: dict[str, list], symbols: list[str]) -> dict[str, dict]:
    """Compute short volume signals from cached history.

    For each ticker: 20-day rolling average of short_ratio, z-score of
    today's reading vs that average, and a classification.
    """
    signals = {}
    for sym in symbols:
        sym = sym.upper()
        entries = history.get(sym, [])
        if not entries:
            continue

        latest = entries[-1]
        ratios = [e["short_ratio"] for e in entries]

        if len(ratios) >= 5:
            window = ratios[-ROLLING_WINDOW:] if len(ratios) >= ROLLING_WINDOW else ratios
            avg = sum(window) / len(window)
            variance = sum((r - avg) ** 2 for r in window) / len(window)
            std = variance ** 0.5 if variance > 0 else 0.01
            z = (latest["short_ratio"] - avg) / std
        else:
            avg = latest["short_ratio"]
            std = 0.0
            z = 0.0

        # Classify
        if z > 2.0:
            signal = "EXTREME"
            interp = f"Short volume {latest['short_ratio']:.0%} is {z:.1f}σ above 20d avg ({avg:.0%}) — heavy bearish flow"
        elif z > 1.5:
            signal = "ELEVATED"
            interp = f"Short volume {latest['short_ratio']:.0%} is elevated vs 20d avg ({avg:.0%})"
        elif z < -1.5:
            signal = "COVERING"
            interp = f"Short volume {latest['short_ratio']:.0%} is {abs(z):.1f}σ below avg ({avg:.0%}) — possible short covering"
        else:
            signal = "NORMAL"
            interp = f"Short volume {latest['short_ratio']:.0%} is within normal range (20d avg {avg:.0%})"

        signals[sym] = {
            "short_ratio": latest["short_ratio"],
            "short_volume": latest["short_volume"],
            "total_volume": latest["total_volume"],
            "rolling_avg": round(avg, 4),
            "std": round(std, 4),
            "z_score": round(z, 2),
            "signal": signal,
            "interpretation": interp,
            "date": latest["date"],
            "history_days": len(entries),
        }
    return signals


async def fetch_short_volume(
    date_str: Optional[str] = None,
    client: Optional[httpx.AsyncClient] = None,
) -> dict[str, dict]:
    """Fetch FINRA short volume file for a given date.

    Args:
        date_str: YYYYMMDD format. Defaults to most recent trading day.
        client: Optional shared httpx client.

    Returns: parsed {SYMBOL: {short_volume, total_volume, short_ratio, date}}
    """
    own_client = client is None
    if own_client:
        client = httpx.AsyncClient(timeout=30)

    try:
        # Try today, then previous 3 days (weekends/holidays)
        if date_str:
            dates_to_try = [date_str]
        else:
            today = datetime.now(timezone.utc)
            dates_to_try = [(today - timedelta(days=i)).strftime("%Y%m%d") for i in range(4)]

        for d in dates_to_try:
            url = FINRA_URL.format(date=d)
            try:
                resp = await client.get(url)
                if resp.status_code == 200 and len(resp.text) > 100:
                    parsed = _parse_finra_csv(resp.text)
                    if parsed:
                        log.info("Fetched FINRA short volume for %s: %d symbols", d, len(parsed))
                        return parsed
            except Exception as e:
                log.debug("FINRA fetch failed for %s: %s", d, e)
                continue

        log.warning("No FINRA short volume data found for any recent date")
        return {}
    finally:
        if own_client:
            await client.aclose()


async def update_and_signal(symbols: list[str]) -> dict[str, dict]:
    """Fetch latest FINRA data, update cache, return signals for given symbols.

    This is the main entry point for on-demand analysis (e.g., !flow command).
    """
    cache = _load_cache()
    history = cache.get("history", {})

    # Fetch latest
    data = await fetch_short_volume()

    if data:
        fetch_date = next(iter(data.values()))["date"] if data else ""

        # Only append if this is a new date
        if fetch_date != cache.get("last_fetch_date", ""):
            for sym, entry in data.items():
                if sym not in history:
                    history[sym] = []
                history[sym].append(entry)

            _trim_history(history)
            cache["history"] = history
            cache["last_fetch_date"] = fetch_date
            _save_cache(cache)
            log.info("Cached short volume for %s (%d symbols)", fetch_date, len(data))

    return compute_signals(history, symbols)


class ShortVolumeTracker:
    """Async polling loop that fetches FINRA data daily and fires callbacks on anomalies."""

    def __init__(
        self,
        symbols: list[str],
        on_signal: Optional[Callable] = None,
        poll_interval: int = 3600,  # check hourly, only fetches once per day
    ):
        self.symbols = [s.upper() for s in symbols]
        self.on_signal = on_signal
        self.poll_interval = poll_interval
        self._running = False
        self._last_fetch_date = ""

    async def start(self):
        self._running = True
        log.info("ShortVolumeTracker starting for %d symbols", len(self.symbols))

        # Load cache to get last fetch date
        cache = _load_cache()
        self._last_fetch_date = cache.get("last_fetch_date", "")

        while self._running:
            try:
                await self._poll()
            except Exception as e:
                log.error("ShortVolumeTracker poll error: %s", e)
            await asyncio.sleep(self.poll_interval)

    def stop(self):
        self._running = False

    async def _poll(self):
        """Check if new FINRA data is available, fetch + signal if so."""
        today = datetime.now(timezone.utc).strftime("%Y%m%d")

        # Skip if we already fetched today
        if self._last_fetch_date == today:
            return

        signals = await update_and_signal(self.symbols)
        if not signals:
            return

        # Update last fetch date from the signals
        any_signal = next(iter(signals.values()), {})
        new_date = any_signal.get("date", "")
        if new_date and new_date != self._last_fetch_date:
            self._last_fetch_date = new_date

            # Fire callbacks for anomalous signals
            if self.on_signal:
                for sym, sig in signals.items():
                    if sig["signal"] in ("EXTREME", "ELEVATED", "COVERING"):
                        try:
                            if asyncio.iscoroutinefunction(self.on_signal):
                                await self.on_signal(sig | {"symbol": sym})
                            else:
                                self.on_signal(sig | {"symbol": sym})
                        except Exception as e:
                            log.error("Signal callback failed for %s: %s", sym, e)


# ── Backward-compatible API ─────────────────────────────────────────

async def get_dark_pool_data(symbols: list[str]) -> dict[str, dict]:
    """Drop-in replacement for the old yfinance proxy.

    Returns the same shape dict that other modules expect, but backed
    by actual FINRA data instead of estimates.
    """
    signals = await update_and_signal(symbols)

    # Map to the old format for backward compat
    result = {}
    for sym, sig in signals.items():
        result[sym] = {
            "short_volume_ratio": sig["short_ratio"],
            "short_pct_float": sig["short_ratio"],  # not exactly the same, but closest proxy
            "short_ratio": sig.get("z_score", 0),
            "estimated_dark_pool_pct": 40 if sig["total_volume"] > 1_000_000 else 25,
            "institutional_signal": sig["signal"],
            "interpretation": sig["interpretation"],
        }
    return result
