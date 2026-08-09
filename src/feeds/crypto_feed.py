"""
CoinGecko Cryptocurrency Feed — real-time polling for crypto prices

Polls CoinGecko's free API (no key required, 30 req/min limit) for
price, 24h change, market cap, and volume. Also fetches trending coins.

Usage:
    feed = CryptoFeed(coins=["bitcoin", "ethereum"], on_update=my_cb)
    await feed.start()  # blocks, polls every 60s

Callback dict:
    {source_type: "crypto", coin: "bitcoin", symbol: "BTC",
     price: 67000, change_24h: 2.5, market_cap: 1.3e12, volume_24h: 25e9}

CoinGecko free tier: 30 requests/minute, no API key needed.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Callable, Optional

import httpx

log = logging.getLogger("crypto-feed")

# ── Common name / ticker mapping ─────────────────────────────────────

TICKER_TO_ID: dict[str, str] = {
    "BTC": "bitcoin",
    "ETH": "ethereum",
    "SOL": "solana",
    "DOGE": "dogecoin",
    "ADA": "cardano",
    "XRP": "ripple",
    "AVAX": "avalanche-2",
    "MATIC": "matic-network",
    "LINK": "chainlink",
    "DOT": "polkadot",
}

ID_TO_TICKER: dict[str, str] = {v: k for k, v in TICKER_TO_ID.items()}

BASE_URL = "https://api.coingecko.com"


class CryptoFeed:
    """Cryptocurrency price feed via CoinGecko free API.

    Polls at `poll_interval` seconds (default 60). Fires `on_update`
    callback for each coin with price, 24h change, market cap, and volume.
    """

    def __init__(
        self,
        coins: Optional[list[str]] = None,
        on_update: Optional[Callable[[dict], None]] = None,
        poll_interval: int = 60,
    ):
        self.coins = coins or ["bitcoin", "ethereum", "solana"]
        self.on_update = on_update
        self.poll_interval = poll_interval
        self._running = False
        self._client: Optional[httpx.AsyncClient] = None

    def update_coins(self, coins: list[str]):
        """Live-update the coin list (use CoinGecko IDs)."""
        self.coins = list(coins)

    def stop(self):
        self._running = False

    async def start(self):
        """Start the polling loop. Blocks until stop() is called."""
        self._running = True
        log.info("CryptoFeed starting — polling %d coins every %ds", len(self.coins), self.poll_interval)

        async with httpx.AsyncClient(timeout=15) as client:
            self._client = client
            while self._running:
                try:
                    await self._poll_prices(client)
                except Exception as e:
                    log.warning("CryptoFeed poll error: %s", e)

                await asyncio.sleep(self.poll_interval)

        self._client = None

    async def _poll_prices(self, client: httpx.AsyncClient):
        """Fetch current prices for all tracked coins."""
        if not self.coins:
            return

        ids = ",".join(self.coins)
        resp = await client.get(
            f"{BASE_URL}/api/v3/simple/price",
            params={
                "ids": ids,
                "vs_currencies": "usd",
                "include_24hr_change": "true",
                "include_market_cap": "true",
                "include_24hr_vol": "true",
            },
        )

        if resp.status_code != 200:
            log.warning("CoinGecko /simple/price returned %d", resp.status_code)
            return

        data = resp.json()

        for coin_id, vals in data.items():
            price = vals.get("usd", 0)
            change = vals.get("usd_24h_change", 0)
            mcap = vals.get("usd_market_cap", 0)
            vol = vals.get("usd_24h_vol", 0)

            ticker = ID_TO_TICKER.get(coin_id, coin_id.upper()[:5])

            if self.on_update:
                try:
                    self.on_update({
                        "source_type": "crypto",
                        "coin": coin_id,
                        "symbol": ticker,
                        "price": price,
                        "change_24h": round(change, 2) if change else 0,
                        "market_cap": mcap,
                        "volume_24h": vol,
                    })
                except Exception as e:
                    log.debug("CryptoFeed callback error: %s", e)

    # ── Single-coin queries ──────────────────────────────────────────────

    async def get_price(self, coin_id: str) -> Optional[dict]:
        """Fetch current price, 24h change, market cap, volume for one coin.

        Returns:
            {coin, symbol, price, change_24h, market_cap, volume_24h}
            or None on failure.
        """
        async with httpx.AsyncClient(timeout=15) as client:
            resp = await client.get(
                f"{BASE_URL}/api/v3/simple/price",
                params={
                    "ids": coin_id,
                    "vs_currencies": "usd",
                    "include_24hr_change": "true",
                    "include_market_cap": "true",
                    "include_24hr_vol": "true",
                },
            )

        if resp.status_code != 200:
            return None

        data = resp.json().get(coin_id)
        if not data:
            return None

        ticker = ID_TO_TICKER.get(coin_id, coin_id.upper()[:5])
        return {
            "coin": coin_id,
            "symbol": ticker,
            "price": data.get("usd", 0),
            "change_24h": round(data.get("usd_24h_change", 0) or 0, 2),
            "market_cap": data.get("usd_market_cap", 0),
            "volume_24h": data.get("usd_24h_vol", 0),
        }

    async def get_trending(self) -> list[dict]:
        """Fetch top 7 trending coins from CoinGecko.

        Returns list of:
            {coin, symbol, name, market_cap_rank, thumb}
        """
        async with httpx.AsyncClient(timeout=15) as client:
            resp = await client.get(f"{BASE_URL}/api/v3/search/trending")

        if resp.status_code != 200:
            log.warning("CoinGecko /search/trending returned %d", resp.status_code)
            return []

        data = resp.json()
        coins = data.get("coins", [])

        results = []
        for entry in coins[:7]:
            item = entry.get("item", {})
            results.append({
                "coin": item.get("id", ""),
                "symbol": item.get("symbol", ""),
                "name": item.get("name", ""),
                "market_cap_rank": item.get("market_cap_rank"),
                "thumb": item.get("thumb", ""),
            })

        return results

    async def get_sparkline(self, coin_id: str, days: int = 7) -> Optional[list[float]]:
        """Fetch 7-day price sparkline for a coin.

        Returns list of USD prices (one per ~hour for 7 days).
        """
        async with httpx.AsyncClient(timeout=15) as client:
            resp = await client.get(
                f"{BASE_URL}/api/v3/coins/{coin_id}/market_chart",
                params={"vs_currency": "usd", "days": str(days)},
            )

        if resp.status_code != 200:
            return None

        data = resp.json()
        prices = data.get("prices", [])
        return [p[1] for p in prices]  # each entry is [timestamp_ms, price]
