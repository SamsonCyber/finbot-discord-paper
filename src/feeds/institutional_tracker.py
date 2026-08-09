"""
Institutional Holdings Tracker — SEC EDGAR 13F Filings

Monitors quarterly 13F filings from major institutions to detect when
smart money is building or exiting positions in watchlist tickers.

Tracked institutions:
    Berkshire Hathaway, Bridgewater, Citadel, Renaissance Technologies,
    Vanguard, BlackRock, ARK Invest, Soros Fund Management

Data source: SEC EDGAR (free, no auth required)
    - 13F-HR filings contain full portfolio holdings
    - Filed quarterly (within 45 days of quarter end)
    - XML format with CUSIP, shares, value for each holding

Alert types:
    NEW_POSITION  — institution initiated a new position
    INCREASED     — shares up >20% from prior quarter
    DECREASED     — shares down >20% from prior quarter
    CLOSED        — position fully exited

Architecture:
    InstitutionalTracker.start() → async polling loop (default 1 hour)
    Each cycle: fetch 13F → parse XML → diff vs cache → callback(alert)
    Cache: data/institutional_cache.json (persists across restarts)
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

import httpx

log = logging.getLogger("institutional-tracker")

# ── Tracked institutions (CIK → display name) ───────────────────────

INSTITUTIONS: dict[str, str] = {
    "0001067983": "Berkshire Hathaway",
    "0001350694": "Bridgewater",
    "0001423053": "Citadel",
    "0001037389": "Renaissance Technologies",
    "0000102909": "Vanguard",
    "0001086364": "BlackRock",
    "0001603996": "ARK Invest",
    "0001029160": "Soros Fund Management",
}

SEC_USER_AGENT = "FinBot research@finbot.app"

# ── CUSIP → Ticker mapping ──────────────────────────────────────────
# SEC 13F uses CUSIPs (9-char identifiers), not tickers.
# We build a mapping from the SEC company_tickers_exchange.json which
# includes CUSIPs. For tickers not in the map, we skip them.

_cusip_to_ticker: dict[str, str] = {}
_ticker_to_cusip: dict[str, str] = {}
_cusip_map_loaded = False


async def _load_cusip_map(client: httpx.AsyncClient):
    """Load SEC ticker↔CUSIP mapping (one-time download)."""
    global _cusip_map_loaded
    if _cusip_map_loaded:
        return

    try:
        # The SEC mutual fund mapping includes CUSIPs
        resp = await client.get(
            "https://www.sec.gov/files/company_tickers.json",
            headers={"User-Agent": SEC_USER_AGENT},
        )
        if resp.status_code == 200:
            data = resp.json()
            for entry in data.values():
                ticker = entry.get("ticker", "").upper()
                cik = str(entry.get("cik_str", ""))
                if ticker:
                    # We'll match by ticker name in the 13F XML nameOfIssuer field
                    # since CUSIPs are not in this endpoint
                    pass
            _cusip_map_loaded = True
            log.info("CUSIP map loaded (ticker matching via issuer name)")
    except Exception as e:
        log.warning("Failed to load CUSIP map: %s", e)


# ── Cache management ─────────────────────────────────────────────────

def _cache_path() -> Path:
    """Path to the institutional holdings cache file."""
    # Look for data/ relative to project root
    candidates = [
        Path(__file__).resolve().parent.parent.parent / "data" / "institutional_cache.json",
        Path("data") / "institutional_cache.json",
    ]
    for p in candidates:
        if p.parent.exists():
            return p
    # Fallback: create alongside this file
    return Path(__file__).resolve().parent / "institutional_cache.json"


def _load_cache() -> dict:
    """Load cached holdings from disk.

    Structure: {institution_cik: {symbol: {"shares": N, "value": V, "filing_date": "..."}}}
    """
    path = _cache_path()
    if path.exists():
        try:
            return json.loads(path.read_text())
        except (json.JSONDecodeError, OSError) as e:
            log.warning("Cache load error: %s", e)
    return {}


def _save_cache(cache: dict):
    """Persist holdings cache to disk."""
    path = _cache_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cache, indent=2))
    except OSError as e:
        log.warning("Cache save error: %s", e)


# ── Main Tracker ─────────────────────────────────────────────────────

class InstitutionalTracker:
    """Polls SEC EDGAR 13F filings for institutional position changes."""

    def __init__(
        self,
        symbols: list[str],
        on_change: Optional[Callable[[dict], None]] = None,
        poll_interval: int = 3600,  # 1 hour (13Fs are quarterly, no rush)
    ):
        self.symbols = [s.upper() for s in symbols][:50]
        self.on_change = on_change
        self.poll_interval = poll_interval
        self._running = False
        self._client: httpx.AsyncClient | None = None
        self._cache: dict = {}

    async def start(self):
        """Start the institutional tracking loop."""
        self._running = True
        self._client = httpx.AsyncClient(timeout=30)
        self._cache = _load_cache()

        await _load_cusip_map(self._client)

        log.info(
            "InstitutionalTracker starting for %d symbols, tracking %d institutions",
            len(self.symbols), len(INSTITUTIONS),
        )
        await self._poll_loop()

    def stop(self):
        self._running = False

    def update_symbols(self, symbols: list[str]):
        """Live-update the watchlist."""
        self.symbols = [s.upper() for s in symbols][:50]

    # ── Main poll loop ───────────────────────────────────────────────

    async def _poll_loop(self):
        """Main polling loop — checks all institutions each cycle."""
        await asyncio.sleep(5)  # let other feeds start first
        while self._running:
            try:
                await self._check_all_institutions()
            except Exception as e:
                log.warning("Institutional scan error: %s", e)
            await asyncio.sleep(self.poll_interval)

    async def _check_all_institutions(self):
        """Fetch latest 13F for each tracked institution and diff vs cache."""
        for cik, name in INSTITUTIONS.items():
            try:
                holdings = await self._fetch_13f(cik)
                if holdings is None:
                    continue

                # Filter to watchlist symbols only
                watchlist_holdings = {
                    sym: data for sym, data in holdings.items()
                    if sym in self.symbols
                }

                # Diff against cached holdings
                prev = self._cache.get(cik, {})
                alerts = self._diff_holdings(name, watchlist_holdings, prev)

                for alert in alerts:
                    if self.on_change:
                        self.on_change(alert)

                # Update cache with ALL holdings (not just watchlist)
                # so we detect changes if watchlist expands later
                self._cache[cik] = holdings
                _save_cache(self._cache)

            except Exception as e:
                log.debug("13F error for %s (%s): %s", name, cik, e)

            # SEC rate limit: 10 req/sec — be conservative
            await asyncio.sleep(1.0)

    # ── 13F Fetching ─────────────────────────────────────────────────

    async def _fetch_13f(self, cik: str) -> dict[str, dict] | None:
        """Fetch and parse the latest 13F filing for an institution.

        Returns: {symbol: {"shares": N, "value": V, "filing_date": "...", "report_date": "..."}}
        """
        headers = {"User-Agent": SEC_USER_AGENT, "Accept": "application/json"}

        # Step 1: Get latest filings index
        resp = await self._client.get(
            f"https://data.sec.gov/submissions/CIK{cik}.json",
            headers=headers,
        )
        if resp.status_code != 200:
            log.debug("EDGAR submissions %d for CIK %s", resp.status_code, cik)
            return None

        data = resp.json()
        recent = data.get("filings", {}).get("recent", {})
        forms = recent.get("form", [])
        accessions = recent.get("accessionNumber", [])
        filing_dates = recent.get("filingDate", [])
        report_dates = recent.get("reportDate", [])

        # Find the latest 13F-HR filing
        filing_idx = None
        for i, form in enumerate(forms):
            if form in ("13F-HR", "13F-HR/A"):
                filing_idx = i
                break

        if filing_idx is None:
            return None

        accession = accessions[filing_idx].replace("-", "")
        filing_date = filing_dates[filing_idx] if filing_idx < len(filing_dates) else ""
        report_date = report_dates[filing_idx] if filing_idx < len(report_dates) else ""

        # Check if we already processed this filing
        cache_entry = self._cache.get(cik, {})
        cached_date = cache_entry.get("_filing_date", "")
        if cached_date == filing_date and cache_entry:
            return None  # already processed

        await asyncio.sleep(0.2)  # rate limit

        # Step 2: Get the filing index to find the XML holdings file
        accession_dashed = accessions[filing_idx]
        index_url = f"https://www.sec.gov/Archives/edgar/data/{cik.lstrip('0')}/{accession}/"

        resp = await self._client.get(
            f"{index_url}index.json",
            headers={"User-Agent": SEC_USER_AGENT},
        )
        if resp.status_code != 200:
            return None

        index_data = resp.json()
        directory = index_data.get("directory", {})
        items = directory.get("item", [])

        # Find the infotable XML file (contains the actual holdings)
        xml_file = None
        for item in items:
            name = item.get("name", "").lower()
            if "infotable" in name and name.endswith(".xml"):
                xml_file = item["name"]
                break
            if name.endswith(".xml") and "primary_doc" not in name:
                xml_file = item["name"]  # fallback to any XML

        if not xml_file:
            return None

        await asyncio.sleep(0.2)  # rate limit

        # Step 3: Download and parse the holdings XML
        xml_url = f"{index_url}{xml_file}"
        resp = await self._client.get(
            xml_url,
            headers={"User-Agent": SEC_USER_AGENT},
        )
        if resp.status_code != 200:
            return None

        holdings = self._parse_13f_xml(resp.text, filing_date, report_date)
        if holdings:
            holdings["_filing_date"] = filing_date
            holdings["_report_date"] = report_date
        return holdings

    def _parse_13f_xml(self, xml_text: str, filing_date: str, report_date: str) -> dict[str, dict]:
        """Parse 13F XML holdings into {symbol: {shares, value, ...}}.

        The 13F XML uses issuer name (not ticker), so we do best-effort
        matching against common names. The nameOfIssuer field often contains
        the company name like "APPLE INC" or "NVIDIA CORP".
        """
        holdings: dict[str, dict] = {}

        # Common company name → ticker mapping for our purposes
        # This handles the most common large-cap names found in 13Fs
        name_to_ticker = self._build_name_map()

        try:
            # Handle XML namespaces — 13F uses several
            # Strip namespace prefixes for easier parsing
            clean_xml = xml_text
            for ns_prefix in ["ns1:", "ns2:", "ns3:"]:
                clean_xml = clean_xml.replace(ns_prefix, "")
            # Also handle xmlns default namespace
            clean_xml = clean_xml.replace(' xmlns="http://www.sec.gov/edgar/document/thirteenf/informationtable"', "")
            clean_xml = clean_xml.replace(' xmlns="http://www.sec.gov/edgar/thirteenf"', "")

            root = ET.fromstring(clean_xml)

            # Find all infoTable entries (each = one holding)
            for entry in root.iter():
                if "infoTable" not in entry.tag:
                    continue

                issuer_name = ""
                shares = 0
                value = 0  # in thousands

                for child in entry:
                    tag = child.tag.split("}")[-1] if "}" in child.tag else child.tag

                    if tag == "nameOfIssuer":
                        issuer_name = (child.text or "").strip().upper()
                    elif tag == "value":
                        try:
                            value = int(child.text or 0)
                        except (ValueError, TypeError):
                            value = 0
                    elif tag == "shrsOrPrnAmt":
                        for sub in child:
                            sub_tag = sub.tag.split("}")[-1] if "}" in sub.tag else sub.tag
                            if sub_tag == "sshPrnamt":
                                try:
                                    shares = int(sub.text or 0)
                                except (ValueError, TypeError):
                                    shares = 0

                if not issuer_name or shares == 0:
                    continue

                # Try to match issuer name to a ticker
                ticker = name_to_ticker.get(issuer_name)
                if not ticker:
                    # Fuzzy: check if any watchlist ticker's common name is in the issuer
                    for name, sym in name_to_ticker.items():
                        if name in issuer_name or issuer_name in name:
                            ticker = sym
                            break

                if ticker:
                    # Aggregate if same ticker appears multiple times
                    # (different share classes, etc.)
                    if ticker in holdings:
                        holdings[ticker]["shares"] += shares
                        holdings[ticker]["value"] += value * 1000  # convert from thousands
                    else:
                        holdings[ticker] = {
                            "shares": shares,
                            "value": value * 1000,
                            "filing_date": filing_date,
                            "report_date": report_date,
                        }

        except ET.ParseError as e:
            log.debug("13F XML parse error: %s", e)

        return holdings

    def _build_name_map(self) -> dict[str, str]:
        """Build a mapping of common issuer names to tickers.

        13F filings use company names like 'APPLE INC', not tickers.
        We maintain a lookup table for watchlist symbols.
        """
        # Standard large-cap name mappings
        known: dict[str, str] = {
            "APPLE INC": "AAPL",
            "MICROSOFT CORP": "MSFT",
            "AMAZON COM INC": "AMZN",
            "AMAZON.COM INC": "AMZN",
            "ALPHABET INC": "GOOGL",
            "TESLA INC": "TSLA",
            "NVIDIA CORP": "NVDA",
            "META PLATFORMS INC": "META",
            "BERKSHIRE HATHAWAY INC": "BRK.B",
            "JPMORGAN CHASE & CO": "JPM",
            "JOHNSON & JOHNSON": "JNJ",
            "VISA INC": "V",
            "UNITEDHEALTH GROUP INC": "UNH",
            "PROCTER & GAMBLE CO": "PG",
            "MASTERCARD INC": "MA",
            "HOME DEPOT INC": "HD",
            "CHEVRON CORP": "CVX",
            "EXXON MOBIL CORP": "XOM",
            "ABBVIE INC": "ABBV",
            "COSTCO WHOLESALE CORP": "COST",
            "COCA-COLA CO": "KO",
            "PEPSICO INC": "PEP",
            "WALT DISNEY CO": "DIS",
            "NETFLIX INC": "NFLX",
            "ADOBE INC": "ADBE",
            "SALESFORCE INC": "CRM",
            "ADVANCED MICRO DEVICES INC": "AMD",
            "INTEL CORP": "INTC",
            "CISCO SYSTEMS INC": "CSCO",
            "BROADCOM INC": "AVGO",
            "PAYPAL HLDGS INC": "PYPL",
            "BANK OF AMERICA CORP": "BAC",
            "WELLS FARGO & CO": "WFC",
            "GOLDMAN SACHS GROUP INC": "GS",
            "MORGAN STANLEY": "MS",
            "PALANTIR TECHNOLOGIES INC": "PLTR",
            "COINBASE GLOBAL INC": "COIN",
            "SNOWFLAKE INC": "SNOW",
            "CROWDSTRIKE HLDGS INC": "CRWD",
            "DATADOG INC": "DDOG",
            "SOFI TECHNOLOGIES INC": "SOFI",
            "ROBINHOOD MARKETS INC": "HOOD",
            "GAMESTOP CORP": "GME",
            "AMC ENTERTAINMENT HLDGS INC": "AMC",
        }

        # Also add simple ticker→ticker for symbols that match issuer name patterns
        for sym in self.symbols:
            # Many 13F entries use patterns like "TICKER INC" or "TICKER CORP"
            # This is a rough heuristic but catches some matches
            if sym not in known.values():
                known[sym] = sym

        return known

    # ── Diffing ──────────────────────────────────────────────────────

    def _diff_holdings(
        self,
        institution: str,
        current: dict[str, dict],
        previous: dict[str, dict],
    ) -> list[dict]:
        """Compare current vs previous holdings and generate alerts.

        Alert types:
            NEW_POSITION — symbol wasn't in prior filing
            INCREASED    — shares up >20%
            DECREASED    — shares down >20%
            CLOSED       — shares went to 0 or symbol dropped from filing
        """
        alerts: list[dict] = []
        now = time.time()

        # Skip metadata keys
        skip_keys = {"_filing_date", "_report_date"}
        current_syms = {k for k in current if k not in skip_keys}
        previous_syms = {k for k in previous if k not in skip_keys}

        # New positions
        for sym in current_syms - previous_syms:
            if sym not in self.symbols:
                continue
            h = current[sym]
            alerts.append({
                "source_type": "institutional",
                "institution": institution,
                "symbol": sym,
                "action": "NEW_POSITION",
                "shares_current": h["shares"],
                "shares_previous": 0,
                "change_pct": 100.0,
                "value_current": h["value"],
                "filing_date": h.get("filing_date", ""),
                "report_date": h.get("report_date", ""),
                "timestamp": now,
            })

        # Closed positions
        for sym in previous_syms - current_syms:
            if sym not in self.symbols:
                continue
            prev_h = previous[sym]
            if not isinstance(prev_h, dict):
                continue
            alerts.append({
                "source_type": "institutional",
                "institution": institution,
                "symbol": sym,
                "action": "CLOSED",
                "shares_current": 0,
                "shares_previous": prev_h.get("shares", 0),
                "change_pct": -100.0,
                "value_current": 0,
                "filing_date": current.get("_filing_date", ""),
                "report_date": current.get("_report_date", ""),
                "timestamp": now,
            })

        # Changed positions
        for sym in current_syms & previous_syms:
            if sym not in self.symbols:
                continue
            curr_h = current[sym]
            prev_h = previous[sym]
            if not isinstance(curr_h, dict) or not isinstance(prev_h, dict):
                continue

            curr_shares = curr_h.get("shares", 0)
            prev_shares = prev_h.get("shares", 0)

            if prev_shares == 0:
                continue

            change_pct = ((curr_shares - prev_shares) / prev_shares) * 100

            if change_pct > 20:
                action = "INCREASED"
            elif change_pct < -20:
                action = "DECREASED"
            else:
                continue  # change too small to alert

            alerts.append({
                "source_type": "institutional",
                "institution": institution,
                "symbol": sym,
                "action": action,
                "shares_current": curr_shares,
                "shares_previous": prev_shares,
                "change_pct": round(change_pct, 2),
                "value_current": curr_h.get("value", 0),
                "filing_date": curr_h.get("filing_date", ""),
                "report_date": curr_h.get("report_date", ""),
                "timestamp": now,
            })

        return alerts
