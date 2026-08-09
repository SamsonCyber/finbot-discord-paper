"""
Congress Stock Trade Tracker — QuiverQuant + Capitol Trades

Polls for recent stock trades disclosed by US Congress members and alerts
when a politician trades a stock on the watchlist. Two data sources:

1. QuiverQuant API  — structured JSON, requires free API key (~100 req/day)
                      Key from ~/.secrets/quiverquant_key.txt or env QUIVERQUANT_API_KEY
2. Capitol Trades   — scrape-friendly JSON endpoint, no auth needed (fallback)

Each trade produces a standardized dict that feeds into the same callback
pipeline as news and filings. The on_trade callback receives one dict per
new trade matching the watchlist.

Architecture:
    CongressTracker.start() → polling loop (single async task)
    Each poll: fetch trades → filter to watchlist → dedup → callback(trade)
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

import httpx

log = logging.getLogger("congress-tracker")

# ── Dedup ─────────────────────────────────────────────────────────────
# Track seen trades by (politician, ticker, transaction_date) to avoid
# re-alerting on the same disclosure across polls or across sources.

_seen_trades: set[str] = set()
_MAX_SEEN = 2000


def _trade_key(politician: str, ticker: str, tx_date: str) -> str:
    """Dedup key: one alert per politician+ticker+date combo."""
    raw = f"{politician.lower().strip()}:{ticker.upper().strip()}:{tx_date.strip()}"
    return hashlib.md5(raw.encode()).hexdigest()


def _is_new_trade(key: str) -> bool:
    """Returns True if this trade hasn't been seen before."""
    if key in _seen_trades:
        return False
    _seen_trades.add(key)
    if len(_seen_trades) > _MAX_SEEN:
        to_remove = list(_seen_trades)[: _MAX_SEEN // 2]
        for k in to_remove:
            _seen_trades.discard(k)
    return True


# ── API key loading ───────────────────────────────────────────────────

def _load_quiver_key() -> Optional[str]:
    """Load QuiverQuant API key from env or secrets file."""
    key = os.environ.get("QUIVERQUANT_API_KEY", "").strip()
    if key:
        return key

    secrets_path = Path.home() / ".secrets" / "quiverquant_key.txt"
    try:
        if secrets_path.exists():
            key = secrets_path.read_text().strip()
            if key:
                return key
    except Exception as e:
        log.debug("Could not read %s: %s", secrets_path, e)

    return None


# ── Main Tracker ──────────────────────────────────────────────────────

class CongressTracker:
    """Polls for US Congress stock trades and alerts on watchlist matches."""

    def __init__(
        self,
        symbols: list[str],
        on_trade: Optional[Callable[[dict], None]] = None,
        poll_interval: int = 600,  # 10 minutes — conservative for 100 req/day limit
    ):
        self.symbols = {s.upper() for s in symbols}
        self.on_trade = on_trade
        self.poll_interval = poll_interval
        self._running = False
        self._client: httpx.AsyncClient | None = None
        self._quiver_key: Optional[str] = None
        self._quiver_available = True   # flips False on auth failure
        self._capitol_available = True  # flips False on persistent errors
        self._consecutive_errors = 0

    async def start(self):
        """Start the polling loop."""
        self._running = True
        self._quiver_key = _load_quiver_key()
        self._client = httpx.AsyncClient(timeout=30)

        if self._quiver_key:
            log.info(
                "CongressTracker starting — QuiverQuant key loaded, "
                "polling %d symbols every %ds",
                len(self.symbols), self.poll_interval,
            )
        else:
            log.info(
                "CongressTracker starting — no QuiverQuant key, "
                "using Capitol Trades fallback for %d symbols",
                len(self.symbols),
            )

        await self._poll_loop()

    def stop(self):
        """Stop the polling loop."""
        self._running = False
        log.info("CongressTracker stopping")

    def update_symbols(self, symbols: list[str]):
        """Live-update the watchlist."""
        self.symbols = {s.upper() for s in symbols}
        log.info("CongressTracker watchlist updated: %d symbols", len(self.symbols))

    # ── Poll loop ─────────────────────────────────────────────────────

    async def _poll_loop(self):
        """Main polling loop — tries QuiverQuant first, falls back to Capitol Trades."""
        await asyncio.sleep(3)  # let other feeds connect first
        while self._running:
            trades_found = 0
            try:
                # Primary: QuiverQuant
                if self._quiver_key and self._quiver_available:
                    trades_found = await self._poll_quiverquant()

                # Fallback: Capitol Trades (if QuiverQuant unavailable or returned nothing)
                if trades_found == 0 and self._capitol_available:
                    trades_found = await self._poll_capitol_trades()

                if trades_found > 0:
                    log.info("Congress trades matched: %d new", trades_found)

                self._consecutive_errors = 0

            except Exception as e:
                self._consecutive_errors += 1
                log.warning("Congress poll error (#%d): %s", self._consecutive_errors, e)

                # Back off if we keep failing
                if self._consecutive_errors >= 5:
                    backoff = min(self.poll_interval * 3, 3600)
                    log.warning("Too many errors, backing off %ds", backoff)
                    await asyncio.sleep(backoff)
                    self._consecutive_errors = 0

            await asyncio.sleep(self.poll_interval)

    # ── QuiverQuant ───────────────────────────────────────────────────

    async def _poll_quiverquant(self) -> int:
        """Fetch recent Congress trades from QuiverQuant API.

        Endpoint: GET /beta/live/congresstrading
        Returns JSON array of trades with: Representative, Party, Chamber,
        Ticker, Transaction, Amount, TransactionDate, DisclosureDate, etc.

        Rate limit: ~100 requests/day on free tier.
        """
        try:
            resp = await self._client.get(
                "https://api.quiverquant.com/beta/live/congresstrading",
                headers={
                    "Authorization": f"Bearer {self._quiver_key}",
                    "Accept": "application/json",
                },
            )

            if resp.status_code == 401 or resp.status_code == 403:
                log.warning("QuiverQuant auth failed (HTTP %d) — disabling", resp.status_code)
                self._quiver_available = False
                return 0

            if resp.status_code == 429:
                log.warning("QuiverQuant rate limited — skipping this cycle")
                return 0

            if resp.status_code != 200:
                log.debug("QuiverQuant HTTP %d", resp.status_code)
                return 0

            data = resp.json()
            if not isinstance(data, list):
                log.debug("QuiverQuant unexpected response type: %s", type(data).__name__)
                return 0

            return self._process_quiver_trades(data)

        except httpx.TimeoutException:
            log.debug("QuiverQuant request timed out")
            return 0
        except Exception as e:
            log.warning("QuiverQuant error: %s", e)
            return 0

    def _process_quiver_trades(self, trades: list[dict]) -> int:
        """Filter and emit QuiverQuant trades that match our watchlist."""
        count = 0
        for trade in trades:
            ticker = (trade.get("Ticker") or "").upper().strip()
            if not ticker or ticker not in self.symbols:
                continue

            politician = trade.get("Representative") or "Unknown"
            tx_date = trade.get("TransactionDate") or ""

            key = _trade_key(politician, ticker, tx_date)
            if not _is_new_trade(key):
                continue

            # Parse amount range (QuiverQuant gives strings like "$1,001 - $15,000")
            amount = trade.get("Amount") or trade.get("Range") or "Unknown"

            tx_type = trade.get("Transaction") or "Unknown"
            # Normalize: QuiverQuant uses "Purchase" / "Sale" / "Sale (Partial)"
            if "purchase" in tx_type.lower():
                tx_type = "Purchase"
            elif "sale" in tx_type.lower():
                tx_type = "Sale"

            party = trade.get("Party") or ""
            chamber = trade.get("Chamber") or trade.get("House") or ""
            disclosure_date = trade.get("DisclosureDate") or ""

            description = (
                f"{politician} ({party}-{chamber}) "
                f"{'bought' if tx_type == 'Purchase' else 'sold'} "
                f"{ticker} ({amount})"
            )

            if self.on_trade:
                self.on_trade({
                    "source_type": "congress",
                    "politician": politician,
                    "party": party,
                    "chamber": chamber,
                    "ticker": ticker,
                    "transaction_type": tx_type,
                    "amount_range": amount,
                    "transaction_date": tx_date,
                    "disclosure_date": disclosure_date,
                    "description": description,
                    "timestamp": time.time(),
                    "data_source": "quiverquant",
                })
                count += 1

        return count

    # ── Capitol Trades (fallback) ─────────────────────────────────────

    async def _poll_capitol_trades(self) -> int:
        """Fetch recent Congress trades from Capitol Trades.

        Capitol Trades exposes a JSON API at /trades that returns recent
        congressional stock transactions. No auth required.
        """
        try:
            resp = await self._client.get(
                "https://www.capitoltrades.com/trades",
                params={
                    "page": "1",
                    "pageSize": "50",
                },
                headers={
                    "Accept": "application/json",
                    "User-Agent": "Mozilla/5.0 (compatible; MarketBot/1.0)",
                },
            )

            if resp.status_code == 403 or resp.status_code == 451:
                log.warning("Capitol Trades blocked (HTTP %d) — disabling", resp.status_code)
                self._capitol_available = False
                return 0

            if resp.status_code != 200:
                log.debug("Capitol Trades HTTP %d", resp.status_code)
                return 0

            # Capitol Trades may return HTML or JSON depending on headers
            content_type = resp.headers.get("content-type", "")
            if "json" not in content_type:
                # Try the API-style endpoint instead
                return await self._poll_capitol_trades_api()

            data = resp.json()
            return self._process_capitol_trades(data)

        except httpx.TimeoutException:
            log.debug("Capitol Trades request timed out")
            return 0
        except Exception as e:
            log.debug("Capitol Trades error: %s", e)
            return 0

    async def _poll_capitol_trades_api(self) -> int:
        """Try the Capitol Trades API-style endpoint as a secondary fallback."""
        try:
            resp = await self._client.get(
                "https://bff.capitoltrades.com/trades",
                params={
                    "page": "1",
                    "pageSize": "50",
                    "sortBy": "-txDate",
                },
                headers={
                    "Accept": "application/json",
                    "User-Agent": "Mozilla/5.0 (compatible; MarketBot/1.0)",
                },
            )

            if resp.status_code != 200:
                log.debug("Capitol Trades API HTTP %d", resp.status_code)
                return 0

            data = resp.json()
            return self._process_capitol_trades(data)

        except Exception as e:
            log.debug("Capitol Trades API error: %s", e)
            return 0

    def _process_capitol_trades(self, data: dict | list) -> int:
        """Filter and emit Capitol Trades data that match our watchlist."""
        # Capitol Trades wraps results in {"data": [...]} or returns a list
        if isinstance(data, dict):
            trades = data.get("data") or data.get("trades") or []
        elif isinstance(data, list):
            trades = data
        else:
            return 0

        count = 0
        for trade in trades:
            # Capitol Trades nests asset info and politician info
            asset = trade.get("asset") or trade.get("ticker") or {}
            if isinstance(asset, dict):
                ticker = (asset.get("assetTicker") or asset.get("ticker") or "").upper().strip()
            else:
                ticker = str(asset).upper().strip()

            if not ticker or ticker not in self.symbols:
                continue

            # Politician info
            politician_obj = trade.get("politician") or {}
            if isinstance(politician_obj, dict):
                first = politician_obj.get("firstName") or ""
                last = politician_obj.get("lastName") or ""
                politician = f"{first} {last}".strip() or "Unknown"
                party = politician_obj.get("party") or ""
                chamber = politician_obj.get("chamber") or ""
            else:
                politician = str(politician_obj) or "Unknown"
                party = trade.get("party") or ""
                chamber = trade.get("chamber") or ""

            tx_date = trade.get("txDate") or trade.get("transactionDate") or ""
            # Normalize date format (Capitol Trades uses ISO 8601)
            if "T" in tx_date:
                tx_date = tx_date.split("T")[0]

            key = _trade_key(politician, ticker, tx_date)
            if not _is_new_trade(key):
                continue

            tx_type_raw = trade.get("txType") or trade.get("type") or "Unknown"
            if "buy" in tx_type_raw.lower() or "purchase" in tx_type_raw.lower():
                tx_type = "Purchase"
            elif "sell" in tx_type_raw.lower() or "sale" in tx_type_raw.lower():
                tx_type = "Sale"
            else:
                tx_type = tx_type_raw

            # Amount comes as a range string or separate min/max fields
            amount = trade.get("amount") or ""
            if not amount:
                amt_lo = trade.get("txAmount") or trade.get("amountMin") or ""
                amt_hi = trade.get("amountMax") or ""
                if amt_lo and amt_hi:
                    amount = f"${amt_lo} - ${amt_hi}"
                elif amt_lo:
                    amount = str(amt_lo)
                else:
                    amount = "Unknown"

            disclosure_date = trade.get("filingDate") or trade.get("disclosureDate") or ""
            if "T" in disclosure_date:
                disclosure_date = disclosure_date.split("T")[0]

            # Normalize party abbreviations
            if party.lower().startswith("dem"):
                party = "D"
            elif party.lower().startswith("rep"):
                party = "R"
            elif party.lower().startswith("ind"):
                party = "I"

            description = (
                f"{politician} ({party}-{chamber}) "
                f"{'bought' if tx_type == 'Purchase' else 'sold'} "
                f"{ticker} ({amount})"
            )

            if self.on_trade:
                self.on_trade({
                    "source_type": "congress",
                    "politician": politician,
                    "party": party,
                    "chamber": chamber,
                    "ticker": ticker,
                    "transaction_type": tx_type,
                    "amount_range": amount,
                    "transaction_date": tx_date,
                    "disclosure_date": disclosure_date,
                    "description": description,
                    "timestamp": time.time(),
                    "data_source": "capitoltrades",
                })
                count += 1

        return count
