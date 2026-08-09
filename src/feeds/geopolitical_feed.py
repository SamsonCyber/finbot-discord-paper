"""
Geopolitical / Conflict News Feed

Monitors for war, sanctions, military, and geopolitical events that
move markets — oil spikes, defense stocks, safe haven flows.

Sources (all free):
  1. Finnhub market news filtered for geopolitical keywords
  2. RSS feeds from major wire services (AP, Reuters via Google News)

Why this matters for trading:
  - War/conflict → oil spikes, defense stocks up, risk-off
  - Sanctions → commodity disruption, currency moves
  - Trade wars → tariff-sensitive sectors, supply chain disruption
  - Territorial disputes → regional market impact
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
import time
from typing import Optional, Callable
from xml.etree import ElementTree as ET

import httpx

log = logging.getLogger("geopolitical-feed")

# Keywords that indicate geopolitical/conflict news
GEO_KEYWORDS = [
    "war", "military", "missile", "strike", "attack", "bomb", "troops",
    "invasion", "ceasefire", "sanctions", "nato", "nuclear", "weapons",
    "defense", "defence", "conflict", "territorial", "airspace",
    "navy", "army", "pentagon", "kremlin", "escalat",
    "tariff", "trade war", "embargo", "blockade", "coup",
    "iran", "israel", "ukraine", "russia", "china", "taiwan",
    "north korea", "houthi", "red sea", "strait of hormuz",
    "opec", "oil embargo", "energy crisis", "refugee",
]

# Market impact mapping
IMPACT_TICKERS = {
    "oil": ["USO", "XLE", "CL=F"],
    "defense": ["LMT", "RTX", "NOC", "GD", "BA"],
    "gold_safe_haven": ["GLD", "GC=F"],
    "risk_off": ["SPY", "QQQ", "TLT", "VIX"],
    "shipping": ["ZIM", "SBLK"],
    "cyber": ["CRWD", "PANW", "FTNT"],
    "semiconductor": ["NVDA", "TSM", "ASML"],
}

# Seen articles for dedup
_seen: set[str] = set()


def _is_geopolitical(headline: str) -> bool:
    """Check if a headline is geopolitical/conflict related."""
    lower = headline.lower()
    return any(kw in lower for kw in GEO_KEYWORDS)


def _classify_impact(headline: str) -> dict:
    """Determine which market sectors a geopolitical event impacts."""
    lower = headline.lower()
    affected = set()
    categories = []

    if any(w in lower for w in ["oil", "opec", "energy", "pipeline", "strait", "hormuz", "red sea"]):
        affected.update(IMPACT_TICKERS["oil"])
        categories.append("energy")

    if any(w in lower for w in ["defense", "defence", "military", "missile", "weapons", "pentagon", "nato"]):
        affected.update(IMPACT_TICKERS["defense"])
        categories.append("defense")

    if any(w in lower for w in ["risk", "war", "invasion", "nuclear", "escalat", "conflict"]):
        affected.update(IMPACT_TICKERS["gold_safe_haven"])
        affected.update(IMPACT_TICKERS["risk_off"])
        categories.append("risk-off")

    if any(w in lower for w in ["taiwan", "semiconductor", "chip", "tsmc"]):
        affected.update(IMPACT_TICKERS["semiconductor"])
        categories.append("semiconductors")

    if any(w in lower for w in ["cyber", "hack", "ransomware"]):
        affected.update(IMPACT_TICKERS["cyber"])
        categories.append("cyber")

    if any(w in lower for w in ["shipping", "red sea", "suez", "houthi", "blockade"]):
        affected.update(IMPACT_TICKERS["shipping"])
        categories.append("shipping")

    if any(w in lower for w in ["sanction", "tariff", "trade war", "embargo"]):
        categories.append("sanctions")

    return {
        "affected_tickers": list(affected)[:6],
        "categories": categories or ["geopolitical"],
        "severity": "high" if any(w in lower for w in ["war", "invasion", "nuclear", "attack"]) else "medium",
    }


async def fetch_geopolitical_news(max_items: int = 15) -> list[dict]:
    """Fetch geopolitical/conflict news from multiple sources.

    Returns list of:
        {
            "headline": "...",
            "source": "Reuters",
            "url": "...",
            "timestamp": "...",
            "sentiment": "bearish",
            "category": "geopolitical",
            "sub_categories": ["defense", "energy"],
            "affected_tickers": ["LMT", "RTX", "USO"],
            "severity": "high",
            "summary": "...",
        }
    """
    results = []

    # Source 1: Finnhub general news filtered for geo keywords
    try:
        from src.feeds.finnhub_news import _get_finnhub_key
        key = _get_finnhub_key()
        if key:
            async with httpx.AsyncClient(timeout=10) as client:
                resp = await client.get(
                    "https://finnhub.io/api/v1/news",
                    params={"category": "general", "token": key},
                )
                if resp.status_code == 200:
                    for article in resp.json()[:50]:
                        headline = article.get("headline", "")
                        if not _is_geopolitical(headline):
                            continue

                        key_hash = hashlib.md5(headline[:60].lower().encode()).hexdigest()
                        if key_hash in _seen:
                            continue
                        _seen.add(key_hash)

                        impact = _classify_impact(headline)
                        results.append({
                            "headline": headline,
                            "source": article.get("source", "Finnhub"),
                            "url": article.get("url", ""),
                            "timestamp": str(article.get("datetime", "")),
                            "sentiment": "bearish",
                            "category": "geopolitical",
                            "sub_categories": impact["categories"],
                            "affected_tickers": impact["affected_tickers"],
                            "severity": impact["severity"],
                            "summary": article.get("summary", "")[:200],
                        })
    except Exception as e:
        log.debug("Finnhub geo news error: %s", e)

    # Source 2: Google News RSS for conflict/war topics
    rss_queries = [
        "war+conflict+military",
        "sanctions+geopolitical",
        "defense+missile+nato",
    ]

    async with httpx.AsyncClient(timeout=8) as client:
        for query in rss_queries:
            try:
                resp = await client.get(
                    f"https://news.google.com/rss/search?q={query}&hl=en-US&gl=US&ceid=US:en",
                    headers={"User-Agent": "Mozilla/5.0"},
                )
                if resp.status_code != 200:
                    continue

                root = ET.fromstring(resp.text)
                for item in root.findall(".//item")[:10]:
                    title_el = item.find("title")
                    link_el = item.find("link")
                    source_el = item.find("source")
                    pub_el = item.find("pubDate")

                    if title_el is None:
                        continue
                    headline = title_el.text or ""

                    if not _is_geopolitical(headline):
                        continue

                    key_hash = hashlib.md5(headline[:60].lower().encode()).hexdigest()
                    if key_hash in _seen:
                        continue
                    _seen.add(key_hash)

                    impact = _classify_impact(headline)
                    results.append({
                        "headline": headline,
                        "source": source_el.text if source_el is not None else "Google News",
                        "url": link_el.text if link_el is not None else "",
                        "timestamp": pub_el.text if pub_el is not None else "",
                        "sentiment": "bearish",
                        "category": "geopolitical",
                        "sub_categories": impact["categories"],
                        "affected_tickers": impact["affected_tickers"],
                        "severity": impact["severity"],
                        "summary": "",
                    })
            except Exception:
                continue

    # Prune seen cache
    if len(_seen) > 2000:
        _seen.clear()

    return results[:max_items]
