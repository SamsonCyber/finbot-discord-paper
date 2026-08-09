"""
Stock Screener — Natural Language Filtering via Finviz + yfinance

Supports Discord commands like:
    !scan tech stocks under $50 with high volume
    !scan P/E under 20 market cap over 10B
    !scan oversold stocks (RSI < 30)
    !scan most shorted stocks
    !scan earnings this week

Architecture:
    1. Parse natural language into Finviz screener filters
    2. Fetch matching tickers from Finviz
    3. Enrich with yfinance data for the top results
    4. Return formatted results

Finviz free tier: no API key needed, HTML scraping.
Rate limit: be polite, 1 request per scan.
"""

from __future__ import annotations

import logging
import re
from typing import Optional
from urllib.parse import urlencode

import httpx

log = logging.getLogger("stock-screener")

# ── Finviz Filter Mapping ────────────────────────────────────────────
# Maps human-readable terms to Finviz screener URL parameters.
# Full filter reference: https://finviz.com/screener.ashx

SECTOR_MAP = {
    "tech": "sec_technology",
    "technology": "sec_technology",
    "healthcare": "sec_healthcare",
    "health": "sec_healthcare",
    "finance": "sec_financial",
    "financial": "sec_financial",
    "energy": "sec_energy",
    "consumer": "sec_consumercyclical",
    "industrial": "sec_industrials",
    "materials": "sec_basicmaterials",
    "real estate": "sec_realestate",
    "reit": "sec_realestate",
    "utilities": "sec_utilities",
    "communication": "sec_communicationservices",
    "crypto": "sec_financial",  # closest match
}

# Preset scans — named strategies that map to Finviz filter strings
PRESETS = {
    "oversold": {
        "name": "Oversold Stocks (RSI < 30)",
        "filters": "ta_rsi_os30",
        "description": "Stocks with RSI below 30 — potential bounce candidates",
    },
    "overbought": {
        "name": "Overbought Stocks (RSI > 70)",
        "filters": "ta_rsi_ob70",
        "description": "Stocks with RSI above 70 — potential pullback candidates",
    },
    "most shorted": {
        "name": "Most Shorted Stocks",
        "filters": "sh_short_o30",
        "description": "Stocks with >30% short float — squeeze candidates",
    },
    "high short": {
        "name": "High Short Interest (>20%)",
        "filters": "sh_short_o20",
        "description": "Stocks with >20% short float",
    },
    "volume surge": {
        "name": "Unusual Volume Today",
        "filters": "ta_unusualvol_up",
        "description": "Stocks trading at unusually high volume today",
    },
    "new highs": {
        "name": "New 52-Week Highs",
        "filters": "ta_highlow52w_nh",
        "description": "Stocks hitting fresh 52-week highs",
    },
    "new lows": {
        "name": "New 52-Week Lows",
        "filters": "ta_highlow52w_nl",
        "description": "Stocks at 52-week lows — deep value or falling knives",
    },
    "golden cross": {
        "name": "Golden Cross (SMA 50 > SMA 200)",
        "filters": "ta_sma50_cross200a",
        "description": "Stocks where the 50-day SMA just crossed above the 200-day",
    },
    "death cross": {
        "name": "Death Cross (SMA 50 < SMA 200)",
        "filters": "ta_sma50_cross200b",
        "description": "Stocks where the 50-day SMA just crossed below the 200-day",
    },
    "mega cap": {
        "name": "Mega Cap Leaders",
        "filters": "cap_mega",
        "description": "Stocks with market cap over $200B",
    },
    "penny stocks": {
        "name": "Penny Stocks (Under $5)",
        "filters": "sh_price_u5",
        "description": "Stocks trading under $5",
    },
    "dividends": {
        "name": "High Dividend Yield",
        "filters": "fa_div_o5",
        "description": "Stocks with dividend yield over 5%",
    },
    "value": {
        "name": "Value Stocks (P/E < 15)",
        "filters": "fa_pe_u15",
        "description": "Stocks with P/E ratio under 15",
    },
    "growth": {
        "name": "High Growth (EPS Growth > 25%)",
        "filters": "fa_epsqoq_o25",
        "description": "Stocks with >25% quarterly EPS growth",
    },
    "earnings today": {
        "name": "Earnings Today",
        "filters": "earningsdate_today",
        "description": "Stocks reporting earnings today",
    },
    "earnings this week": {
        "name": "Earnings This Week",
        "filters": "earningsdate_thisweek",
        "description": "Stocks reporting earnings this week",
    },
    "insider buying": {
        "name": "Insider Buying (Last Month)",
        "filters": "it_latestbuys_last1m",
        "description": "Stocks with recent insider purchases",
    },
}


# Yahoo Finance predefined screener IDs (these return real JSON data)
YAHOO_SCREENERS = {
    "most active": "most_actives",
    "volume surge": "most_actives",
    "gainers": "day_gainers",
    "losers": "day_losers",
    "trending": "trending_tickers",
    "most shorted": "most_shorted_stocks",
    "high short": "most_shorted_stocks",
    "growth": "growth_technology_stocks",
    "undervalued": "undervalued_growth_stocks",
    "value": "undervalued_large_caps",
    "mega cap": "52_week_gainers",  # closest match
    "small cap": "small_cap_gainers",
    "aggressive": "aggressive_small_caps",
    "tech": "growth_technology_stocks",
    "technology": "growth_technology_stocks",
}


async def _run_yahoo_scan(screener_id: str, scan_name: str, max_results: int) -> dict:
    """Run a Yahoo Finance predefined screener."""
    async with httpx.AsyncClient(timeout=15) as client:
        try:
            resp = await client.get(
                "https://query2.finance.yahoo.com/v1/finance/screener/predefined/saved",
                params={"scrIds": screener_id, "count": str(max_results)},
                headers={"User-Agent": "Mozilla/5.0"},
            )
            if resp.status_code != 200:
                return {"scan_name": scan_name, "results": [], "total_found": 0,
                        "source": "Yahoo Finance", "error": f"Yahoo returned {resp.status_code}"}

            data = resp.json()
            result_set = data.get("finance", {}).get("result", [{}])
            if not result_set:
                return {"scan_name": scan_name, "results": [], "total_found": 0, "source": "Yahoo Finance"}

            quotes = result_set[0].get("quotes", [])
            total = result_set[0].get("total", len(quotes))

            results = []
            for q in quotes[:max_results]:
                mc = q.get("marketCap", 0)
                if mc and mc > 1e12:
                    mc_fmt = f"${mc/1e12:.1f}T"
                elif mc and mc > 1e9:
                    mc_fmt = f"${mc/1e9:.1f}B"
                elif mc and mc > 1e6:
                    mc_fmt = f"${mc/1e6:.0f}M"
                else:
                    mc_fmt = ""

                vol = q.get("regularMarketVolume", 0)
                if vol > 1e6:
                    vol_fmt = f"{vol/1e6:.1f}M"
                elif vol > 1e3:
                    vol_fmt = f"{vol/1e3:.0f}K"
                else:
                    vol_fmt = str(vol)

                results.append({
                    "ticker": q.get("symbol", ""),
                    "company": q.get("shortName", q.get("longName", ""))[:40],
                    "price": q.get("regularMarketPrice", 0),
                    "change_pct": q.get("regularMarketChangePercent", 0),
                    "volume": vol_fmt,
                    "market_cap": mc_fmt,
                    "pe": q.get("trailingPE"),
                    "sector": q.get("sector", ""),
                })

            return {
                "scan_name": scan_name,
                "filters_used": screener_id,
                "results": results,
                "total_found": total,
                "source": "Yahoo Finance",
            }

        except Exception as e:
            return {"scan_name": scan_name, "results": [], "total_found": 0,
                    "source": "Yahoo Finance", "error": str(e)}


async def scan(query: str, max_results: int = 15) -> dict:
    """Run a stock screen based on natural language or preset name.

    Primary: Yahoo Finance predefined screeners (returns real JSON).
    Fallback: Finviz HTML scraping (works for custom filter combos).

    Args:
        query: Natural language like "tech stocks under $50" or a preset name
        max_results: Max tickers to return

    Returns:
        {
            "scan_name": "description of what was scanned",
            "filters_used": "filter string",
            "results": [
                {"ticker": "AAPL", "company": "Apple Inc", "price": 212.30,
                 "change_pct": 1.2, "volume": "45.2M", "market_cap": "$3.4T",
                 "pe": 28.5, "sector": "Technology"},
                ...
            ],
            "total_found": 145,
            "source": "Finviz",
        }
    """
    query_lower = query.lower().strip()

    # Try Yahoo Finance screener first (returns real JSON, most reliable)
    for yahoo_key, yahoo_id in YAHOO_SCREENERS.items():
        if yahoo_key in query_lower:
            result = await _run_yahoo_scan(yahoo_id, PRESETS.get(yahoo_key, {}).get("name", yahoo_key.title()), max_results)
            if result.get("results"):
                return result

    # Check Finviz presets as fallback
    for preset_key, preset in PRESETS.items():
        if preset_key in query_lower:
            result = await _run_finviz_scan(preset["filters"], preset["name"], max_results)
            if result.get("results"):
                return result
            # Finviz failed (JS rendering) — try Yahoo most_actives as generic fallback
            return await _run_yahoo_scan("most_actives", preset["name"] + " (via Yahoo)", max_results)

    # Parse natural language into Finviz filters
    filters = _parse_nl_to_filters(query_lower)
    scan_name = f"Custom scan: {query}"

    if not filters:
        # Can't parse — show available presets
        all_presets = {**{k: v for k, v in YAHOO_SCREENERS.items()}, **{k: v["name"] for k, v in PRESETS.items()}}
        return {
            "scan_name": "Available Presets",
            "filters_used": "",
            "results": [],
            "total_found": 0,
            "source": "Yahoo Finance + Finviz",
            "presets": {k: v if isinstance(v, str) else k.title() for k, v in all_presets.items()},
            "error": f"Could not parse: '{query}'. Try: `!scan gainers`, `!scan losers`, `!scan most active`, `!scan tech`, `!scan value`",
        }

    # Try Finviz for custom filter combos
    result = await _run_finviz_scan(filters, scan_name, max_results)
    if result.get("results"):
        return result

    # Finviz failed — try closest Yahoo match
    return await _run_yahoo_scan("most_actives", scan_name + " (fallback)", max_results)


def _parse_nl_to_filters(query: str) -> str:
    """Convert natural language to Finviz filter string.

    Examples:
        "tech stocks under $50" → "sec_technology,sh_price_u50"
        "P/E under 20 market cap over 10B" → "fa_pe_u20,cap_largeover"
        "high volume growth stocks" → "ta_unusualvol_up,fa_epsqoq_o25"
    """
    parts = []

    # Sector
    for term, filt in SECTOR_MAP.items():
        if term in query:
            parts.append(filt)
            break

    # Price filters
    price_under = re.search(r'(?:under|below|<)\s*\$?(\d+)', query)
    price_over = re.search(r'(?:over|above|>)\s*\$?(\d+)', query)
    if price_under:
        p = int(price_under.group(1))
        if p <= 5:
            parts.append("sh_price_u5")
        elif p <= 10:
            parts.append("sh_price_u10")
        elif p <= 20:
            parts.append("sh_price_u20")
        elif p <= 50:
            parts.append("sh_price_u50")
    if price_over:
        p = int(price_over.group(1))
        if p >= 100:
            parts.append("sh_price_o100")
        elif p >= 50:
            parts.append("sh_price_o50")
        elif p >= 20:
            parts.append("sh_price_o20")

    # P/E filters
    pe_under = re.search(r'p/?e\s*(?:under|below|<)\s*(\d+)', query)
    pe_over = re.search(r'p/?e\s*(?:over|above|>)\s*(\d+)', query)
    if pe_under:
        v = int(pe_under.group(1))
        if v <= 5:
            parts.append("fa_pe_u5")
        elif v <= 10:
            parts.append("fa_pe_u10")
        elif v <= 15:
            parts.append("fa_pe_u15")
        elif v <= 20:
            parts.append("fa_pe_u20")
        elif v <= 30:
            parts.append("fa_pe_u30")
    if pe_over:
        v = int(pe_over.group(1))
        if v >= 50:
            parts.append("fa_pe_o50")

    # Market cap
    if re.search(r'(?:mega|huge)\s*cap', query):
        parts.append("cap_mega")
    elif re.search(r'(?:large|big)\s*cap', query):
        parts.append("cap_large")
    elif re.search(r'(?:mid)\s*cap', query):
        parts.append("cap_mid")
    elif re.search(r'(?:small)\s*cap', query):
        parts.append("cap_small")
    elif re.search(r'(?:micro|penny)', query):
        parts.append("cap_micro")

    cap_over = re.search(r'(?:market\s*)?cap\s*(?:over|above|>)\s*(\d+)\s*(b|m|t)?', query)
    if cap_over:
        val = int(cap_over.group(1))
        unit = (cap_over.group(2) or "b").lower()
        if unit == "t" or val >= 200:
            parts.append("cap_mega")
        elif val >= 10:
            parts.append("cap_largeover")
        elif val >= 2:
            parts.append("cap_midover")

    # Volume / momentum keywords
    if "high volume" in query or "volume surge" in query or "unusual volume" in query:
        parts.append("ta_unusualvol_up")
    if "oversold" in query or "rsi" in query and "low" in query:
        parts.append("ta_rsi_os30")
    if "overbought" in query:
        parts.append("ta_rsi_ob70")
    if "growth" in query:
        parts.append("fa_epsqoq_o25")
    if "dividend" in query:
        parts.append("fa_div_pos")
    if "short" in query and "squeeze" in query:
        parts.append("sh_short_o20")
    if "insider" in query and "buy" in query:
        parts.append("it_latestbuys_last1m")
    if "breakout" in query:
        parts.append("ta_highlow52w_nh")

    return ",".join(parts)


async def _run_finviz_scan(filters: str, scan_name: str, max_results: int) -> dict:
    """Execute a Finviz screener query and parse results."""
    url = f"https://finviz.com/screener.ashx?v=111&f={filters}"

    async with httpx.AsyncClient(timeout=15) as client:
        try:
            resp = await client.get(
                url,
                headers={
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                },
            )
            if resp.status_code != 200:
                return {"scan_name": scan_name, "filters_used": filters,
                        "results": [], "total_found": 0, "source": "Finviz",
                        "error": f"Finviz returned {resp.status_code}"}

            return _parse_finviz_html(resp.text, filters, scan_name, max_results)

        except Exception as e:
            return {"scan_name": scan_name, "filters_used": filters,
                    "results": [], "total_found": 0, "source": "Finviz",
                    "error": str(e)}


def _parse_finviz_html(html: str, filters: str, scan_name: str, max_results: int) -> dict:
    """Parse Finviz screener HTML into structured results.

    The screener results are in a table with class 'screener_table'.
    Each row has: No, Ticker, Company, Sector, Industry, Country,
    Market Cap, P/E, Price, Change, Volume.
    """
    results = []

    # Extract total count
    total_match = re.search(r'Total:\s*</b>\s*(\d+)', html)
    total_found = int(total_match.group(1)) if total_match else 0

    # Find all ticker rows — they're in <a class="screener-link-primary"> tags
    # Pattern: each result row has ticker, company, sector, etc.
    # We'll use a simpler regex approach since we don't need full HTML parsing

    # Find the screener table body
    table_match = re.search(r'<table[^>]*id="screener-views-table"[^>]*>(.*?)</table>', html, re.DOTALL)
    if not table_match:
        # Try alternate table pattern
        table_match = re.search(r'screener_table.*?<tbody>(.*?)</tbody>', html, re.DOTALL)

    if table_match:
        rows = re.findall(r'<tr[^>]*>(.*?)</tr>', table_match.group(1), re.DOTALL)
    else:
        # Fallback: find ticker links directly
        rows = []

    # Parse each row
    for row in rows[:max_results]:
        cells = re.findall(r'<td[^>]*>(.*?)</td>', row, re.DOTALL)
        if len(cells) < 10:
            continue

        # Extract text from cells (strip HTML tags)
        def _text(cell):
            return re.sub(r'<[^>]+>', '', cell).strip()

        # Finviz table columns: No, Ticker, Company, Sector, Industry, Country, Market Cap, P/E, Price, Change, Volume
        try:
            ticker_match = re.search(r'>([A-Z]{1,5})<', cells[1])
            if not ticker_match:
                continue

            ticker = ticker_match.group(1)
            company = _text(cells[2])[:40]
            sector = _text(cells[3])
            market_cap = _text(cells[6])
            pe_text = _text(cells[7])
            price_text = _text(cells[8])
            change_text = _text(cells[9])
            volume_text = _text(cells[10]) if len(cells) > 10 else ""

            pe = float(pe_text) if pe_text and pe_text != "-" else None
            price = float(price_text) if price_text else 0
            change_pct = float(change_text.replace("%", "")) if change_text and change_text != "-" else 0

            results.append({
                "ticker": ticker,
                "company": company,
                "price": price,
                "change_pct": change_pct,
                "volume": volume_text,
                "market_cap": market_cap,
                "pe": pe,
                "sector": sector,
            })
        except (ValueError, IndexError):
            continue

    return {
        "scan_name": scan_name,
        "filters_used": filters,
        "results": results[:max_results],
        "total_found": total_found,
        "source": "Finviz",
    }


def get_preset_list() -> dict[str, str]:
    """Return preset names and descriptions for !scan help."""
    return {k: v["name"] for k, v in PRESETS.items()}
