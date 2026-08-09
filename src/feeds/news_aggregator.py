"""
Multi-Source News Aggregator — Yahoo, StockTwits, SEC EDGAR

Runs alongside the Alpaca WebSocket (which handles real-time Benzinga news).
This module polls the free APIs that don't have WebSocket support:

1. Yahoo Finance  — mainstream news (Motley Fool, IBD, Bloomberg, Reuters)
                    Polled every 5 minutes per ticker via yfinance
2. StockTwits     — $cashtag sentiment, retail pulse, trending posts
                    Polled every 2 minutes via their free REST API
3. SEC EDGAR      — 8-K, 10-Q, 10-K filings (material events, earnings, annual)
                    Polled every 10 minutes via SEC submissions API

Each source produces a standardized NewsItem dict that feeds into the same
Discord delivery pipeline as Alpaca news. The AI summarizer handles all of them.

Architecture:
    NewsAggregator.start() → spawns 3 async polling loops
    Each loop: fetch → dedup → callback(news_item) → Discord
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import time
from collections import deque
from datetime import datetime, timezone
from typing import Callable, Optional

import httpx

log = logging.getLogger("news-aggregator")

# Dedup: track seen article IDs so we don't post the same headline twice
_seen_ids: set[str] = set()
_MAX_SEEN = 5000


def _dedup_key(source: str, title: str, url: str = "") -> str:
    """Generate a unique key for deduplication."""
    raw = f"{source}:{title}:{url}"
    return hashlib.md5(raw.encode()).hexdigest()


def _is_new(key: str) -> bool:
    """Returns True if we haven't seen this article before."""
    if key in _seen_ids:
        return False
    _seen_ids.add(key)
    # Prevent unbounded growth
    if len(_seen_ids) > _MAX_SEEN:
        # Remove oldest half (set doesn't track order, but this is fine
        # for dedup purposes — worst case we re-post one old article)
        to_remove = list(_seen_ids)[:_MAX_SEEN // 2]
        for k in to_remove:
            _seen_ids.discard(k)
    return True


# ── Ticker → CIK mapping for SEC EDGAR ────────────────────────────────
# SEC uses CIK numbers, not tickers. We cache the mapping.

_ticker_to_cik: dict[str, str] = {}
_cik_loaded = False


async def _load_cik_map(client: httpx.AsyncClient):
    """Load the SEC ticker→CIK mapping (one-time, ~2MB JSON)."""
    global _cik_loaded
    if _cik_loaded:
        return

    try:
        resp = await client.get(
            "https://www.sec.gov/files/company_tickers.json",
            headers={"User-Agent": "FinBot research@finbot.app"},
        )
        if resp.status_code == 200:
            data = resp.json()
            for entry in data.values():
                ticker = entry.get("ticker", "").upper()
                cik = str(entry.get("cik_str", ""))
                if ticker and cik:
                    _ticker_to_cik[ticker] = cik.zfill(10)  # zero-pad to 10 digits
            _cik_loaded = True
            log.info("Loaded %d ticker→CIK mappings from SEC", len(_ticker_to_cik))
    except Exception as e:
        log.warning("Failed to load CIK map: %s", e)


# ── Filing type descriptions ──────────────────────────────────────────

FILING_DESCRIPTIONS = {
    "8-K": "Material event (earnings, M&A, leadership changes, guidance)",
    "10-Q": "Quarterly earnings report",
    "10-K": "Annual report",
    "S-1": "IPO registration",
    "S-3": "Shelf registration (stock offering)",
    "424B5": "Prospectus supplement (stock offering in progress)",
    "SC 13G": "Institutional ownership disclosure (>5% stake)",
    "SC 13D": "Activist investor disclosure (>5% stake with intent)",
    "SCHEDULE 13G/A": "Updated institutional ownership",
    "4": "Insider trade (buy/sell by executives or directors)",
    "DEF 14A": "Proxy statement (shareholder meeting, compensation)",
    "FWP": "Free writing prospectus (marketing for offering)",
}

IMPORTANT_FILINGS = {"8-K", "10-Q", "10-K", "S-1", "SC 13D", "4"}  # always alert
MODERATE_FILINGS = {"S-3", "424B5", "SC 13G", "SCHEDULE 13G/A", "DEF 14A"}  # alert on normal+


# ── Main Aggregator ───────────────────────────────────────────────────

class NewsAggregator:
    """Polls Yahoo Finance, StockTwits, and SEC EDGAR for watchlist news."""

    def __init__(
        self,
        symbols: list[str],
        on_news: Optional[Callable[[dict], None]] = None,
        on_filing: Optional[Callable[[dict], None]] = None,
        yahoo_interval: int = 180,      # 3 min (yfinance caches, going faster doesn't help)
        stocktwits_interval: int = 45,   # 45 sec (200 req/hr = 3.3/min, we do ~0.5/ticker)
        edgar_interval: int = 30,        # 30 sec (RSS feed is near real-time)
    ):
        self.symbols = [s.upper() for s in symbols][:30]
        self.on_news = on_news
        self.on_filing = on_filing  # separate callback for SEC filings
        self.yahoo_interval = yahoo_interval
        self.stocktwits_interval = stocktwits_interval
        self.edgar_interval = edgar_interval
        self._running = False
        self._client: httpx.AsyncClient | None = None
        # Track last-seen filing dates per ticker to avoid re-alerting
        self._last_filing_dates: dict[str, str] = {}

    async def start(self):
        """Start all polling loops."""
        self._running = True
        self._client = httpx.AsyncClient(timeout=20)

        # Load SEC CIK mapping
        await _load_cik_map(self._client)

        log.info("NewsAggregator starting for %d symbols", len(self.symbols))
        await asyncio.gather(
            self._yahoo_loop(),
            self._stocktwits_loop(),
            self._edgar_loop(),
        )

    def stop(self):
        self._running = False

    def update_symbols(self, symbols: list[str]):
        """Live-update the watchlist."""
        self.symbols = [s.upper() for s in symbols][:30]

    # ── Yahoo Finance ─────────────────────────────────────────────────

    async def _yahoo_loop(self):
        """Poll Yahoo Finance news for each watchlist ticker."""
        await asyncio.sleep(5)  # let other streams connect first
        while self._running:
            try:
                await self._poll_yahoo()
            except Exception as e:
                log.warning("Yahoo poll error: %s", e)
            await asyncio.sleep(self.yahoo_interval)

    async def _poll_yahoo(self):
        """Fetch news from Yahoo Finance via yfinance.

        yfinance is synchronous, so we run it in an executor to
        avoid blocking the event loop.
        """
        import yfinance as yf

        loop = asyncio.get_event_loop()

        for symbol in self.symbols:
            try:
                ticker = yf.Ticker(symbol)
                # yfinance is sync — run in thread pool
                news = await loop.run_in_executor(None, lambda: ticker.news)

                if not news:
                    continue

                for article in news[:5]:  # max 5 per ticker per poll
                    content = article.get("content", {})
                    title = content.get("title", "")
                    if not title:
                        continue

                    provider = content.get("provider", {})
                    pub_name = provider.get("displayName", "Yahoo Finance")
                    url_obj = content.get("canonicalUrl", {})
                    url = url_obj.get("url", "") if isinstance(url_obj, dict) else str(url_obj)
                    summary = content.get("summary", "")
                    pub_date = content.get("pubDate", "")

                    key = _dedup_key("yahoo", title, url)
                    if not _is_new(key):
                        continue

                    if self.on_news:
                        self.on_news({
                            "source_type": "yahoo",
                            "headline": title,
                            "summary": summary[:500],
                            "source": pub_name,
                            "url": url,
                            "symbols": [symbol],
                            "timestamp": time.time(),
                            "pub_date": pub_date,
                        })

            except Exception as e:
                log.debug("Yahoo error for %s: %s", symbol, e)

    # ── StockTwits ────────────────────────────────────────────────────

    async def _stocktwits_loop(self):
        """Poll StockTwits for $cashtag sentiment."""
        await asyncio.sleep(10)
        while self._running:
            try:
                await self._poll_stocktwits()
            except Exception as e:
                log.warning("StockTwits poll error: %s", e)
            await asyncio.sleep(self.stocktwits_interval)

    async def _poll_stocktwits(self):
        """Fetch top posts from StockTwits per ticker.

        StockTwits free API: no auth needed, 200 req/hr.
        Returns messages with sentiment (bullish/bearish) and engagement.
        """
        for symbol in self.symbols:
            try:
                resp = await self._client.get(
                    f"https://api.stocktwits.com/api/2/streams/symbol/{symbol}.json",
                    params={"limit": 5},
                )
                if resp.status_code != 200:
                    continue

                data = resp.json()
                messages = data.get("messages", [])

                for msg in messages[:3]:  # top 3 per ticker
                    body = msg.get("body", "")
                    if not body or len(body) < 20:
                        continue

                    msg_id = str(msg.get("id", ""))
                    key = _dedup_key("stocktwits", msg_id)
                    if not _is_new(key):
                        continue

                    # Extract sentiment if tagged
                    entities = msg.get("entities", {})
                    sentiment_obj = entities.get("sentiment", {})
                    sentiment = sentiment_obj.get("basic", "neutral") if sentiment_obj else "neutral"

                    user = msg.get("user", {})
                    username = user.get("username", "")
                    followers = user.get("followers", 0)
                    likes = msg.get("likes", {}).get("total", 0)

                    # Only surface posts with some engagement or from accounts with followers
                    if followers < 100 and likes < 3:
                        continue

                    if self.on_news:
                        self.on_news({
                            "source_type": "stocktwits",
                            "headline": body[:200],
                            "summary": "",
                            "source": f"@{username} on StockTwits ({followers:,} followers)",
                            "url": f"https://stocktwits.com/{username}/message/{msg_id}",
                            "symbols": [symbol],
                            "timestamp": time.time(),
                            "sentiment_tag": sentiment,  # "Bullish" or "Bearish"
                            "likes": likes,
                            "followers": followers,
                        })

            except Exception as e:
                log.debug("StockTwits error for %s: %s", symbol, e)

    # ── SEC EDGAR (fast path: RSS feed) ─────────────────────────────
    # The EDGAR RSS feed updates every ~10 seconds with ALL new filings.
    # We poll it every 30s and filter to our watchlist — ONE request
    # catches filings for ALL tickers, vs the old approach of one
    # request PER ticker hitting the submissions API.
    #
    # This gets us filings within ~30-60 seconds of being posted to SEC.

    async def _edgar_loop(self):
        """Poll SEC EDGAR RSS feed for new filings on watchlist tickers."""
        await asyncio.sleep(10)
        while self._running:
            try:
                await self._poll_edgar_rss()
            except Exception as e:
                log.warning("EDGAR poll error: %s", e)
            await asyncio.sleep(self.edgar_interval)

    async def _poll_edgar_rss(self):
        """Fast-path: poll the EDGAR latest filings RSS feed.

        ONE request gets the latest ~40 filings across ALL companies.
        We match against our watchlist by CIK. This is how the pros
        do it — monitor the firehose, filter locally.
        """
        import re as _re

        # Build reverse map: CIK → ticker for fast lookup
        # We index both padded and unpadded forms because SEC is inconsistent
        watched_ciks = {}
        for sym in self.symbols:
            cik = _ticker_to_cik.get(sym)
            if cik:
                watched_ciks[cik] = sym                     # 0001045810
                watched_ciks[cik.lstrip("0")] = sym         # 1045810
                watched_ciks[cik.lstrip("0").zfill(10)] = sym  # redundant but safe

        if not watched_ciks:
            return

        # Fetch the latest filings RSS feed (covers ALL form types)
        resp = await self._client.get(
            "https://www.sec.gov/cgi-bin/browse-edgar",
            params={
                "action": "getcurrent",
                "type": "",  # all types
                "dateb": "",
                "owner": "include",
                "count": "40",
                "search_text": "",
                "start": "0",
                "output": "atom",
            },
            headers={"User-Agent": "FinBot research@finbot.app"},
        )
        if resp.status_code != 200:
            return

        text = resp.text

        # Parse the ATOM feed — extract entries
        # Each entry has: <title>, <link>, <updated>, <summary>, <id>
        entries = _re.findall(
            r'<entry>(.*?)</entry>', text, _re.DOTALL,
        )

        for entry in entries:
            # Extract CIK from multiple places:
            # 1. Link URL: /edgar/data/1045810/...
            # 2. Title: (0001045810)
            # We check all matches since Form 4 has two entries per filing
            # (one for the insider = Reporting, one for the company = Issuer)
            cik_candidates = set()
            for m in _re.finditer(r'/edgar/data/(\d+)/', entry):
                cik_candidates.add(m.group(1))
            for m in _re.finditer(r'\((\d{7,10})\)', entry):
                cik_candidates.add(m.group(1).lstrip("0"))

            # Match any CIK against our watchlist
            symbol = None
            for cik_val in cik_candidates:
                symbol = watched_ciks.get(cik_val)
                if symbol:
                    break
            if not symbol:
                continue

            # Extract fields
            title_match = _re.search(r'<title[^>]*>([^<]+)</title>', entry)
            link_match = _re.search(r'<link[^>]*href="([^"]+)"', entry)
            updated_match = _re.search(r'<updated>([^<]+)</updated>', entry)
            summary_match = _re.search(r'<summary[^>]*>([^<]+)</summary>', entry)

            title = title_match.group(1).strip() if title_match else ""
            link = link_match.group(1).strip() if link_match else ""
            updated = updated_match.group(1).strip() if updated_match else ""
            summary = summary_match.group(1).strip() if summary_match else ""

            # Extract form type from title (format: "4 - Company Name (CIK)")
            form_match = _re.match(r'^([\w\-/]+)\s*-\s*(.+?)(?:\s*\()', title)
            form_type = form_match.group(1).strip() if form_match else ""
            company_name = form_match.group(2).strip() if form_match else symbol

            if not form_type:
                continue

            # Dedup
            key = _dedup_key("edgar_rss", f"{symbol}:{form_type}:{updated}:{link}")
            if not _is_new(key):
                continue

            # Get the filing's primary document URL from the index page
            filing_url = link  # default to the index link
            if link:
                try:
                    idx_resp = await self._client.get(
                        link, headers={"User-Agent": "FinBot research@finbot.app"},
                    )
                    if idx_resp.status_code == 200:
                        # Find the primary document (first .htm or .xml file)
                        doc_matches = _re.findall(
                            r'href="(/Archives/edgar/data/[^"]+\.(?:htm|xml))"',
                            idx_resp.text,
                        )
                        if doc_matches:
                            filing_url = f"https://www.sec.gov{doc_matches[0]}"
                except Exception:
                    pass

            desc = FILING_DESCRIPTIONS.get(form_type, f"SEC filing: {form_type}")
            importance = "high" if form_type in IMPORTANT_FILINGS else "medium" if form_type in MODERATE_FILINGS else "low"

            # Auto-parse the filing for the "good stuff"
            from .filing_parser import parse_form4, parse_8k, parse_13dg

            parsed = None
            try:
                if form_type == "4":
                    parsed = await parse_form4(filing_url, self._client)
                elif form_type == "8-K":
                    parsed = await parse_8k(filing_url, self._client)
                elif form_type in ("SC 13D", "SC 13G", "SCHEDULE 13G/A", "SC 13D/A", "SC 13G/A"):
                    parsed = await parse_13dg(filing_url, self._client)
            except Exception as e:
                log.debug("Filing parse error for %s %s: %s", symbol, form_type, e)

            filing_date = updated[:10] if updated else ""

            if self.on_filing:
                self.on_filing({
                    "source_type": "edgar",
                    "symbol": symbol,
                    "company_name": company_name,
                    "form_type": form_type,
                    "filing_date": filing_date,
                    "description": desc,
                    "form_description": desc,
                    "url": filing_url,
                    "importance": importance,
                    "timestamp": time.time(),
                    "parsed": parsed,
                })
