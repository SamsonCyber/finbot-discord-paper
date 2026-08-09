"""
Finnhub Real-Time News WebSocket

Replaces Yahoo Finance polling with real-time news delivery.
Finnhub aggregates from major providers (Reuters, Bloomberg summaries,
MarketWatch, Benzinga, etc.) and delivers via WebSocket.

Free tier: 60 API calls/min REST, WebSocket real-time.
Auth: API key from finnhub.io (free signup).

The WebSocket streams company news for subscribed tickers in real-time.
When a headline arrives, we fire the callback — same interface as
the news aggregator so Discord delivery works identically.

Architecture:
    FinnhubNews subscribes to news for watchlist tickers.
    Headlines arrive via WebSocket in <1 second.
    Each headline fires on_news callback → Discord delivery.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import time
from pathlib import Path
from typing import Callable, Optional

log = logging.getLogger("finnhub-news")

SECRETS_DIR = Path.home() / ".secrets"


def _get_finnhub_key() -> str:
    """Load Finnhub API key from env or secrets dirs (CT200 + desktop)."""
    key = os.environ.get("FINNHUB_API_KEY", "").strip()
    if key:
        return key
    dirs = [SECRETS_DIR]
    env_dir = os.environ.get("FINBOT_SECRETS_DIR", "").strip()
    if env_dir:
        dirs.insert(0, Path(env_dir))
    dirs.append(Path("/opt/finbot/secrets"))
    for d in dirs:
        for name in ("finnhub_key.txt", "finnhub_api_key.txt", "finnhub.txt"):
            key_file = d / name
            try:
                if key_file.is_file():
                    key = key_file.read_text(encoding="utf-8").strip()
                    if key and "PASTE_" not in key:
                        return key
            except Exception:
                continue
    return ""


class FinnhubNews:
    """Real-time news stream via Finnhub WebSocket.

    Usage:
        fn = FinnhubNews(symbols=["AAPL", "NVDA"], on_news=my_callback)
        await fn.start()  # blocks forever, reconnects on failure
    """

    WS_URL = "wss://ws.finnhub.io"

    def __init__(
        self,
        symbols: list[str],
        on_news: Optional[Callable[[dict], None]] = None,
        api_key: str = "",
    ):
        self.symbols = [s.upper() for s in symbols][:50]
        self.on_news = on_news
        self.api_key = api_key or _get_finnhub_key()
        self._running = False
        self._seen: set[str] = set()  # dedup by headline hash
        self._MAX_SEEN = 3000

    def update_symbols(self, symbols: list[str]):
        """Live-update the watchlist."""
        self.symbols = [s.upper() for s in symbols][:50]

    async def start(self):
        """Connect and stream news. Blocks forever, auto-reconnects."""
        if not self.api_key:
            log.warning("No Finnhub API key — skipping news stream. Get one free at finnhub.io")
            return

        try:
            import websockets
        except ImportError:
            log.error("websockets not installed — pip install websockets")
            return

        self._running = True
        while self._running:
            try:
                url = f"{self.WS_URL}?token={self.api_key}"
                async with websockets.connect(url) as ws:
                    log.info("Finnhub WebSocket connected")

                    # Subscribe to news for each ticker
                    for sym in self.symbols:
                        await ws.send(json.dumps({
                            "type": "subscribe-news",
                            "symbol": sym,
                        }))
                    log.info("Subscribed to news for %d symbols", len(self.symbols))

                    # Also subscribe to trades for general market awareness
                    # (Finnhub sends trade data too, but we only care about news here)

                    async for raw in ws:
                        if not self._running:
                            break
                        try:
                            msg = json.loads(raw)
                            await self._handle_message(msg)
                        except Exception:
                            pass

            except Exception as e:
                if self._running:
                    log.warning("Finnhub WS error: %s — reconnecting in 5s", e)
                    await asyncio.sleep(5)

    def stop(self):
        self._running = False

    async def _handle_message(self, msg: dict):
        """Process a Finnhub WebSocket message.

        News messages have type "news" with fields:
            category, datetime, headline, id, image, related, source, summary, url
        """
        msg_type = msg.get("type", "")

        if msg_type == "news":
            data = msg.get("data", [])
            if not isinstance(data, list):
                data = [data]

            for item in data:
                await self._process_news_item(item)

    async def _process_news_item(self, item: dict):
        """Process a single news item from Finnhub."""
        headline = item.get("headline", "").strip()
        if not headline:
            return

        # Dedup
        key = hashlib.md5(headline.encode()).hexdigest()
        if key in self._seen:
            return
        self._seen.add(key)
        if len(self._seen) > self._MAX_SEEN:
            self._seen = set(list(self._seen)[self._MAX_SEEN // 2:])

        # Extract related tickers
        related = item.get("related", "")
        symbols = [s.strip().upper() for s in related.split(",") if s.strip()]

        # Filter to our watchlist
        watched = set(self.symbols)
        relevant = [s for s in symbols if s in watched]
        if not relevant and symbols:
            return  # news not about our tickers
        if not relevant:
            relevant = symbols[:3]  # keep if no filter match but has tickers

        source = item.get("source", "Finnhub")
        url = item.get("url", "")
        summary = item.get("summary", "")
        category = item.get("category", "")

        if self.on_news:
            try:
                self.on_news({
                    "source_type": "finnhub",
                    "headline": headline[:300],
                    "summary": summary[:500],
                    "source": source,
                    "url": url,
                    "symbols": relevant,
                    "category": category,
                    "timestamp": time.time(),
                })
            except Exception as e:
                log.debug("Finnhub news callback error: %s", e)


# ── Finnhub REST API helpers ─────────────────────────────────────────
# For features that don't have WebSocket support.

async def get_company_news(symbol: str, days_back: int = 3) -> list[dict]:
    """Fetch recent company news via REST API (fallback if WS unavailable)."""
    import httpx
    from datetime import datetime, timedelta

    key = _get_finnhub_key()
    if not key:
        return []

    end = datetime.now().strftime("%Y-%m-%d")
    start = (datetime.now() - timedelta(days=days_back)).strftime("%Y-%m-%d")

    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.get(
                "https://finnhub.io/api/v1/company-news",
                params={"symbol": symbol, "from": start, "to": end, "token": key},
            )
            if resp.status_code == 200:
                return resp.json()[:20]
    except Exception:
        pass
    return []


async def get_earnings_calendar(from_date: str = "", to_date: str = "") -> list[dict]:
    """Fetch upcoming earnings via Finnhub REST API."""
    import httpx
    from datetime import datetime, timedelta

    key = _get_finnhub_key()
    if not key:
        return []

    if not from_date:
        from_date = datetime.now().strftime("%Y-%m-%d")
    if not to_date:
        to_date = (datetime.now() + timedelta(days=7)).strftime("%Y-%m-%d")

    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.get(
                "https://finnhub.io/api/v1/calendar/earnings",
                params={"from": from_date, "to": to_date, "token": key},
            )
            if resp.status_code == 200:
                return resp.json().get("earningsCalendar", [])
    except Exception:
        pass
    return []
