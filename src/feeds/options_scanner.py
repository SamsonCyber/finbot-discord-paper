"""
Options Unusual Activity Scanner — Tradier Sandbox + yfinance fallback

Monitors options chains for unusual activity that often precedes big moves:

1. Volume/OI ratio > 3x  — someone is opening new positions aggressively
2. Single-strike volume > 5000 — large block trades (institutional)
3. Heavy put buying       — hedging or bearish bets
4. Call sweeps            — aggressive bullish positioning across strikes

Data sources:
    Primary:  Tradier Sandbox API (free key, 120 req/min)
    Fallback: yfinance options chains (slower, no greeks)

Each alert produces a standardized dict that feeds into the same
Discord delivery pipeline as news and volume alerts.

Architecture:
    OptionsScanner.start() → async polling loop (default 5 min)
    Each cycle: fetch chains → scan for unusual → dedup → callback(alert)
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

import httpx

log = logging.getLogger("options-scanner")

# ── API Key ──────────────────────────────────────────────────────────

def _load_tradier_key() -> str | None:
    """Load Tradier API key from env var or secrets file."""
    key = os.environ.get("TRADIER_API_KEY")
    if key:
        return key.strip()

    secrets_path = Path.home() / ".secrets" / "tradier_key.txt"
    if secrets_path.exists():
        return secrets_path.read_text().strip()

    return None


# ── Alert type constants ─────────────────────────────────────────────

UNUSUAL_VOLUME = "UNUSUAL_VOLUME"    # vol > 3x open interest
LARGE_BLOCK    = "LARGE_BLOCK"       # single-strike vol > 5000
PUT_HEAVY      = "PUT_HEAVY"         # put vol >> call vol at same strike
CALL_SWEEP     = "CALL_SWEEP"        # calls bought aggressively across strikes


# ── Main Scanner ─────────────────────────────────────────────────────

class OptionsScanner:
    """Polls options chains for unusual activity on watchlist tickers."""

    def __init__(
        self,
        symbols: list[str],
        on_unusual: Optional[Callable[[dict], None]] = None,
        poll_interval: int = 300,  # 5 minutes
    ):
        self.symbols = [s.upper() for s in symbols][:30]
        self.on_unusual = on_unusual
        self.poll_interval = poll_interval
        self._running = False
        self._client: httpx.AsyncClient | None = None
        self._tradier_key: str | None = None
        self._use_tradier = False

    async def start(self):
        """Start the options scanning loop."""
        self._running = True
        self._client = httpx.AsyncClient(timeout=20)
        self._tradier_key = _load_tradier_key()
        self._use_tradier = self._tradier_key is not None

        if self._use_tradier:
            log.info("OptionsScanner starting with Tradier API for %d symbols", len(self.symbols))
        else:
            log.info("OptionsScanner starting with yfinance fallback for %d symbols (no Tradier key)", len(self.symbols))

        await self._poll_loop()

    def stop(self):
        self._running = False

    def update_symbols(self, symbols: list[str]):
        """Live-update the watchlist."""
        self.symbols = [s.upper() for s in symbols][:30]

    # ── Main poll loop ───────────────────────────────────────────────

    async def _poll_loop(self):
        """Main polling loop — scans all symbols each cycle."""
        await asyncio.sleep(3)  # let other feeds connect first
        while self._running:
            try:
                await self._scan_all()
            except Exception as e:
                log.warning("Options scan error: %s", e)
            await asyncio.sleep(self.poll_interval)

    async def _scan_all(self):
        """Scan options chains for all watchlist tickers."""
        # Dedup within this poll cycle: (symbol, strike, expiration, alert_type)
        seen_this_cycle: set[tuple] = set()

        for symbol in self.symbols:
            try:
                if self._use_tradier:
                    chains = await self._fetch_tradier(symbol)
                else:
                    chains = await self._fetch_yfinance(symbol)

                if not chains:
                    continue

                alerts = self._analyze_chains(symbol, chains)

                for alert in alerts:
                    dedup_key = (
                        alert["symbol"],
                        alert["strike"],
                        alert["expiration"],
                        alert["alert_type"],
                    )
                    if dedup_key in seen_this_cycle:
                        continue
                    seen_this_cycle.add(dedup_key)

                    if self.on_unusual:
                        self.on_unusual(alert)

            except Exception as e:
                log.debug("Options scan error for %s: %s", symbol, e)

    # ── Tradier API ──────────────────────────────────────────────────

    async def _fetch_tradier(self, symbol: str) -> list[dict]:
        """Fetch options chains from Tradier Sandbox API.

        Returns a flat list of option contracts with:
            strike, expiration, option_type, volume, open_interest,
            bid, ask, last, implied_volatility
        """
        headers = {
            "Authorization": f"Bearer {self._tradier_key}",
            "Accept": "application/json",
        }
        base = "https://sandbox.tradier.com/v1/markets/options"

        # Step 1: get expiration dates (nearest 2)
        resp = await self._client.get(
            f"{base}/expirations",
            params={"symbol": symbol, "includeAllRoots": "false"},
            headers=headers,
        )
        if resp.status_code != 200:
            log.debug("Tradier expirations %d for %s", resp.status_code, symbol)
            return []

        exp_data = resp.json().get("expirations", {})
        dates = exp_data.get("date", [])
        if isinstance(dates, str):
            dates = [dates]
        dates = dates[:2]  # nearest 2 expirations

        if not dates:
            return []

        # Step 2: fetch chains for each expiration
        all_contracts: list[dict] = []
        for exp_date in dates:
            resp = await self._client.get(
                f"{base}/chains",
                params={"symbol": symbol, "expiration": exp_date, "greeks": "true"},
                headers=headers,
            )
            if resp.status_code != 200:
                continue

            options = resp.json().get("options", {})
            option_list = options.get("option", [])
            if isinstance(option_list, dict):
                option_list = [option_list]

            for opt in option_list:
                greeks = opt.get("greeks", {}) or {}
                all_contracts.append({
                    "strike": opt.get("strike", 0),
                    "expiration": exp_date,
                    "option_type": opt.get("option_type", "").lower(),  # "call" or "put"
                    "volume": opt.get("volume", 0) or 0,
                    "open_interest": opt.get("open_interest", 0) or 0,
                    "bid": opt.get("bid", 0) or 0,
                    "ask": opt.get("ask", 0) or 0,
                    "last": opt.get("last", 0) or 0,
                    "implied_volatility": greeks.get("mid_iv", 0) or 0,
                    "gamma": greeks.get("gamma", 0) or 0,
                    "delta": greeks.get("delta", 0) or 0,
                })

            # Respect rate limit: 120 req/min = 2/sec
            await asyncio.sleep(0.6)

        return all_contracts

    # ── yfinance fallback ────────────────────────────────────────────

    async def _fetch_yfinance(self, symbol: str) -> list[dict]:
        """Fallback: fetch options chains via yfinance (synchronous library).

        Slower and missing greeks, but works without any API key.
        We run it in an executor to avoid blocking the event loop.
        """
        import yfinance as yf

        loop = asyncio.get_event_loop()

        def _get_chains():
            ticker = yf.Ticker(symbol)
            expirations = ticker.options
            if not expirations:
                return []

            contracts = []
            for exp_date in expirations[:2]:  # nearest 2
                chain = ticker.option_chain(exp_date)

                for _, row in chain.calls.iterrows():
                    contracts.append({
                        "strike": float(row.get("strike", 0)),
                        "expiration": exp_date,
                        "option_type": "call",
                        "volume": int(row.get("volume", 0) or 0),
                        "open_interest": int(row.get("openInterest", 0) or 0),
                        "bid": float(row.get("bid", 0) or 0),
                        "ask": float(row.get("ask", 0) or 0),
                        "last": float(row.get("lastPrice", 0) or 0),
                        "implied_volatility": float(row.get("impliedVolatility", 0) or 0),
                    })

                for _, row in chain.puts.iterrows():
                    contracts.append({
                        "strike": float(row.get("strike", 0)),
                        "expiration": exp_date,
                        "option_type": "put",
                        "volume": int(row.get("volume", 0) or 0),
                        "open_interest": int(row.get("openInterest", 0) or 0),
                        "bid": float(row.get("bid", 0) or 0),
                        "ask": float(row.get("ask", 0) or 0),
                        "last": float(row.get("lastPrice", 0) or 0),
                        "implied_volatility": float(row.get("impliedVolatility", 0) or 0),
                    })

            return contracts

        return await loop.run_in_executor(None, _get_chains)

    # ── Analysis engine ──────────────────────────────────────────────

    def _analyze_chains(self, symbol: str, contracts: list[dict]) -> list[dict]:
        """Scan contracts for unusual activity patterns.

        Returns a list of alert dicts ready for the callback.
        """
        alerts: list[dict] = []

        # Group by (expiration, strike) for cross-type analysis
        strike_map: dict[tuple[str, float], dict[str, dict]] = {}
        for c in contracts:
            key = (c["expiration"], c["strike"])
            if key not in strike_map:
                strike_map[key] = {}
            strike_map[key][c["option_type"]] = c

        # Per-expiration totals for put/call ratio
        exp_call_vol: dict[str, int] = {}
        exp_put_vol: dict[str, int] = {}

        for c in contracts:
            exp = c["expiration"]
            if c["option_type"] == "call":
                exp_call_vol[exp] = exp_call_vol.get(exp, 0) + c["volume"]
            else:
                exp_put_vol[exp] = exp_put_vol.get(exp, 0) + c["volume"]

        now = time.time()

        for c in contracts:
            vol = c["volume"]
            oi = c["open_interest"]
            mid = (c["bid"] + c["ask"]) / 2 if (c["bid"] + c["ask"]) > 0 else c["last"]
            vol_oi_ratio = vol / oi if oi > 0 else 0
            premium_total = vol * mid * 100  # each contract = 100 shares

            base_alert = {
                "source_type": "options",
                "symbol": symbol,
                "strike": c["strike"],
                "expiration": c["expiration"],
                "option_type": c["option_type"],
                "volume": vol,
                "open_interest": oi,
                "vol_oi_ratio": round(vol_oi_ratio, 2),
                "implied_volatility": round(c["implied_volatility"], 4),
                "premium_total": round(premium_total, 2),
                "timestamp": now,
            }

            # ── Check 1: Volume > 3x open interest ──────────────────
            if oi > 0 and vol > 3 * oi:
                sentiment = "BULLISH" if c["option_type"] == "call" else "BEARISH"
                alerts.append({
                    **base_alert,
                    "alert_type": UNUSUAL_VOLUME,
                    "sentiment": sentiment,
                })

            # ── Check 2: Single-strike volume > 5000 ────────────────
            if vol > 5000:
                sentiment = "BULLISH" if c["option_type"] == "call" else "BEARISH"
                alerts.append({
                    **base_alert,
                    "alert_type": LARGE_BLOCK,
                    "sentiment": sentiment,
                })

        # ── Check 3: Heavy put buying (per expiration) ───────────────
        # Flag when total put volume > 2x call volume for an expiration
        for exp in set(exp_put_vol.keys()) | set(exp_call_vol.keys()):
            p_vol = exp_put_vol.get(exp, 0)
            c_vol = exp_call_vol.get(exp, 0)

            if p_vol > 0 and c_vol > 0 and p_vol > 2 * c_vol:
                # Find the highest-volume put for this expiration
                top_put = max(
                    (c for c in contracts if c["expiration"] == exp and c["option_type"] == "put"),
                    key=lambda x: x["volume"],
                    default=None,
                )
                if top_put and top_put["volume"] > 100:
                    mid = (top_put["bid"] + top_put["ask"]) / 2 if (top_put["bid"] + top_put["ask"]) > 0 else top_put["last"]
                    oi = top_put["open_interest"]
                    vol_oi = top_put["volume"] / oi if oi > 0 else 0
                    alerts.append({
                        "source_type": "options",
                        "symbol": symbol,
                        "alert_type": PUT_HEAVY,
                        "strike": top_put["strike"],
                        "expiration": exp,
                        "option_type": "put",
                        "volume": top_put["volume"],
                        "open_interest": oi,
                        "vol_oi_ratio": round(vol_oi, 2),
                        "implied_volatility": round(top_put["implied_volatility"], 4),
                        "premium_total": round(top_put["volume"] * mid * 100, 2),
                        "sentiment": "BEARISH",
                        "timestamp": now,
                    })

        # ── Check 4: Call sweeps ─────────────────────────────────────
        # Multiple strikes with elevated call volume in same expiration
        for exp in exp_call_vol:
            hot_calls = [
                c for c in contracts
                if c["expiration"] == exp
                and c["option_type"] == "call"
                and c["volume"] > 500
                and c["open_interest"] > 0
                and c["volume"] > 1.5 * c["open_interest"]
            ]
            if len(hot_calls) >= 3:
                # Pick the strike with highest volume as representative
                top_call = max(hot_calls, key=lambda x: x["volume"])
                mid = (top_call["bid"] + top_call["ask"]) / 2 if (top_call["bid"] + top_call["ask"]) > 0 else top_call["last"]
                oi = top_call["open_interest"]
                vol_oi = top_call["volume"] / oi if oi > 0 else 0
                total_sweep_vol = sum(c["volume"] for c in hot_calls)
                alerts.append({
                    "source_type": "options",
                    "symbol": symbol,
                    "alert_type": CALL_SWEEP,
                    "strike": top_call["strike"],
                    "expiration": exp,
                    "option_type": "call",
                    "volume": total_sweep_vol,
                    "open_interest": oi,
                    "vol_oi_ratio": round(vol_oi, 2),
                    "implied_volatility": round(top_call["implied_volatility"], 4),
                    "premium_total": round(total_sweep_vol * mid * 100, 2),
                    "sentiment": "BULLISH",
                    "timestamp": now,
                })

        return alerts


# ── Standalone GEX chain fetcher ──────────────────────────────────────

async def fetch_live_options_chain(
    symbol: str,
    max_expirations: int = 0,
) -> tuple[list[dict], float | None]:
    """Fetch a real options chain for GEX computation.

    Returns (chain, spot_price) where chain is formatted for compute_gex().
    Uses Tradier (with greeks/gamma) if key available, else yfinance fallback.

    Args:
        symbol: ticker symbol
        max_expirations: 0 = ALL available expirations (full chain).
            Set to a positive int to limit (e.g. 4 = nearest 4 expirations).
    """
    tradier_key = _load_tradier_key()

    async with httpx.AsyncClient(timeout=20) as client:
        if tradier_key:
            return await _fetch_gex_chain_tradier(client, symbol, tradier_key, max_expirations)
        else:
            return await _fetch_gex_chain_yfinance(symbol, max_expirations)


async def _fetch_gex_chain_tradier(
    client: httpx.AsyncClient,
    symbol: str,
    api_key: str,
    max_expirations: int,
) -> tuple[list[dict], float | None]:
    """Fetch chain from Tradier with real greeks."""
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Accept": "application/json",
    }
    base = "https://sandbox.tradier.com/v1/markets"

    # Get spot price
    spot = None
    try:
        resp = await client.get(
            f"{base}/quotes",
            params={"symbols": symbol},
            headers=headers,
        )
        if resp.status_code == 200:
            quotes = resp.json().get("quotes", {}).get("quote", {})
            if isinstance(quotes, list):
                quotes = quotes[0]
            spot = quotes.get("last", None)
    except Exception:
        pass

    # Get expirations
    resp = await client.get(
        f"{base}/options/expirations",
        params={"symbol": symbol, "includeAllRoots": "false"},
        headers=headers,
    )
    if resp.status_code != 200:
        return [], spot

    exp_data = resp.json().get("expirations", {})
    dates = exp_data.get("date", [])
    if isinstance(dates, str):
        dates = [dates]
    if max_expirations > 0:
        dates = dates[:max_expirations]

    chain = []
    for exp_date in dates:
        resp = await client.get(
            f"{base}/options/chains",
            params={"symbol": symbol, "expiration": exp_date, "greeks": "true"},
            headers=headers,
        )
        if resp.status_code != 200:
            continue

        options = resp.json().get("options", {})
        option_list = options.get("option", [])
        if isinstance(option_list, dict):
            option_list = [option_list]

        for opt in option_list:
            greeks = opt.get("greeks", {}) or {}
            gamma = greeks.get("gamma", 0) or 0
            oi = opt.get("open_interest", 0) or 0

            if gamma == 0 or oi == 0:
                continue  # skip contracts with no gamma or no OI

            chain.append({
                "strike": opt.get("strike", 0),
                "expiration": exp_date,
                "option_type": opt.get("option_type", "").lower(),
                "gamma": gamma,
                "open_interest": oi,
            })

        await asyncio.sleep(0.6)

    return chain, spot


async def _fetch_gex_chain_yfinance(
    symbol: str,
    max_expirations: int,
) -> tuple[list[dict], float | None]:
    """Fallback: yfinance with estimated gamma via Black-Scholes."""
    import math

    loop = asyncio.get_event_loop()

    def _get():
        import yfinance as yf
        ticker = yf.Ticker(symbol)
        spot = ticker.info.get("regularMarketPrice") or ticker.info.get("previousClose")
        expirations = ticker.options
        if not expirations:
            return [], spot

        chain = []
        exp_list = expirations[:max_expirations] if max_expirations > 0 else expirations
        for exp_date in exp_list:
            opt_chain = ticker.option_chain(exp_date)

            for _, row in opt_chain.calls.iterrows():
                oi = int(row.get("openInterest", 0) or 0)
                iv = float(row.get("impliedVolatility", 0) or 0)
                strike = float(row.get("strike", 0))
                if oi == 0 or iv == 0 or strike == 0 or not spot:
                    continue
                # Estimate gamma: d2N/dS2 ~ N'(d1) / (S * iv * sqrt(T))
                T = max(1 / 365, 30 / 365)  # rough DTE estimate
                d1 = (math.log(spot / strike) + (0.5 * iv**2) * T) / (iv * math.sqrt(T))
                gamma = math.exp(-d1**2 / 2) / (math.sqrt(2 * math.pi) * spot * iv * math.sqrt(T))
                chain.append({
                    "strike": strike,
                    "expiration": exp_date,
                    "option_type": "call",
                    "gamma": gamma,
                    "open_interest": oi,
                })

            for _, row in opt_chain.puts.iterrows():
                oi = int(row.get("openInterest", 0) or 0)
                iv = float(row.get("impliedVolatility", 0) or 0)
                strike = float(row.get("strike", 0))
                if oi == 0 or iv == 0 or strike == 0 or not spot:
                    continue
                T = max(1 / 365, 30 / 365)
                d1 = (math.log(spot / strike) + (0.5 * iv**2) * T) / (iv * math.sqrt(T))
                gamma = math.exp(-d1**2 / 2) / (math.sqrt(2 * math.pi) * spot * iv * math.sqrt(T))
                chain.append({
                    "strike": strike,
                    "expiration": exp_date,
                    "option_type": "put",
                    "gamma": gamma,
                    "open_interest": oi,
                })

        return chain, spot

    return await loop.run_in_executor(None, _get)
