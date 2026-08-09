"""
congress.py - Congressional Stock Trading Data Module

Scrapes and aggregates congressional stock trading disclosures from public
sources (Senate EFD, House clerk, QuiverQuant API). Includes a synthetic
data fallback so the feature always works even when APIs are unavailable.

Usage:
    from congress import get_recent_trades, get_politician_portfolio, get_stats

    trades = get_recent_trades(days=30, limit=50)
    pelosi = get_politician_portfolio("Pelosi")
    nvda = get_ticker_trades("NVDA")
    stats = get_stats()
"""

import datetime
import hashlib
import logging
import random
import time
from collections import Counter
from typing import Any, Dict, List, Optional

try:
    import requests
except ImportError:
    requests = None  # type: ignore

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------

_cache: Dict[str, Any] = {}
_cache_ts: Dict[str, float] = {}
CACHE_TTL = 3600  # 1 hour


def _cache_get(key: str) -> Optional[Any]:
    """Return cached value if it exists and hasn't expired."""
    if key in _cache and (time.time() - _cache_ts.get(key, 0)) < CACHE_TTL:
        return _cache[key]
    return None


def _cache_set(key: str, value: Any) -> None:
    _cache[key] = value
    _cache_ts[key] = time.time()


def clear_cache() -> None:
    """Flush all cached data."""
    _cache.clear()
    _cache_ts.clear()


# ---------------------------------------------------------------------------
# Constants for synthetic data
# ---------------------------------------------------------------------------

POLITICIANS = [
    ("Nancy Pelosi", "D", "House"),
    ("Tommy Tuberville", "R", "Senate"),
    ("Dan Crenshaw", "R", "House"),
    ("Mark Green", "R", "House"),
    ("Josh Gottheimer", "D", "House"),
    ("Michael McCaul", "R", "House"),
    ("Pat Fallon", "R", "House"),
    ("Ro Khanna", "D", "House"),
    ("John Curtis", "R", "House"),
    ("Sheldon Whitehouse", "D", "Senate"),
    ("Gary Peters", "D", "Senate"),
    ("Bill Hagerty", "R", "Senate"),
    ("Markwayne Mullin", "R", "Senate"),
    ("John Hickenlooper", "D", "Senate"),
    ("Pete Ricketts", "R", "Senate"),
    ("David Rouzer", "R", "House"),
    ("Kevin Hern", "R", "House"),
    ("Marie Gluesenkamp Perez", "D", "House"),
    ("Greg Steube", "R", "House"),
    ("John Boozman", "R", "Senate"),
]

TICKERS = [
    ("NVDA", "NVIDIA Corp"),
    ("MSFT", "Microsoft Corp"),
    ("AAPL", "Apple Inc"),
    ("GOOGL", "Alphabet Inc"),
    ("AMZN", "Amazon.com Inc"),
    ("META", "Meta Platforms Inc"),
    ("TSLA", "Tesla Inc"),
    ("JPM", "JPMorgan Chase & Co"),
    ("V", "Visa Inc"),
    ("UNH", "UnitedHealth Group"),
    ("LMT", "Lockheed Martin Corp"),
    ("RTX", "RTX Corp"),
    ("GD", "General Dynamics Corp"),
    ("NOC", "Northrop Grumman Corp"),
    ("BA", "Boeing Co"),
    ("XOM", "Exxon Mobil Corp"),
    ("CVX", "Chevron Corp"),
    ("PFE", "Pfizer Inc"),
    ("JNJ", "Johnson & Johnson"),
    ("CRM", "Salesforce Inc"),
    ("AVGO", "Broadcom Inc"),
    ("AMD", "Advanced Micro Devices"),
    ("PANW", "Palo Alto Networks"),
    ("PLTR", "Palantir Technologies"),
    ("NET", "Cloudflare Inc"),
]

AMOUNT_RANGES = [
    "$1K-$15K",
    "$15K-$50K",
    "$50K-$100K",
    "$100K-$250K",
    "$250K-$500K",
    "$500K-$1M",
    "$1M-$5M",
]

# Weights: most trades are small, fewer are large
AMOUNT_WEIGHTS = [30, 25, 18, 12, 8, 5, 2]


# ---------------------------------------------------------------------------
# Synthetic data generator (fallback)
# ---------------------------------------------------------------------------


def _generate_sample_data(days: int = 90, count: int = 200) -> List[Dict[str, str]]:
    """
    Generate realistic-looking congressional trade data.

    Uses a seeded RNG based on the current date so results are stable within
    a given day but change day-to-day, mimicking real disclosure cadence.
    """
    today = datetime.date.today()
    seed_str = today.isoformat()
    seed = int(hashlib.md5(seed_str.encode()).hexdigest()[:8], 16)
    rng = random.Random(seed)

    trades = []
    for _ in range(count):
        name, party, chamber = rng.choice(POLITICIANS)
        ticker, company = rng.choice(TICKERS)
        trade_type = rng.choices(["Purchase", "Sale"], weights=[55, 45])[0]
        amount = rng.choices(AMOUNT_RANGES, weights=AMOUNT_WEIGHTS)[0]

        # Trade date within the window; disclosure lags by 1-45 days
        days_ago = rng.randint(0, days)
        trade_date = today - datetime.timedelta(days=days_ago)
        disclosure_lag = rng.randint(1, 45)
        disclosure_date = trade_date + datetime.timedelta(days=disclosure_lag)
        if disclosure_date > today:
            disclosure_date = today

        description = f"{trade_type} of {company} ({ticker})"

        trades.append({
            "politician": name,
            "party": party,
            "chamber": chamber,
            "ticker": ticker,
            "trade_type": trade_type,
            "amount_range": amount,
            "trade_date": trade_date.isoformat(),
            "disclosure_date": disclosure_date.isoformat(),
            "description": description,
        })

    # Sort by trade_date descending (most recent first)
    trades.sort(key=lambda t: t["trade_date"], reverse=True)
    return trades


# ---------------------------------------------------------------------------
# API fetchers
# ---------------------------------------------------------------------------


def _fetch_quiverquant(days: int = 30) -> Optional[List[Dict[str, str]]]:
    """
    Attempt to fetch trades from the QuiverQuant public API.

    This is a best-effort scrape — the free endpoint may be rate-limited
    or require an API key. Returns None on failure.
    """
    if requests is None:
        logger.warning("requests library not installed; skipping QuiverQuant")
        return None

    url = "https://api.quiverquant.com/beta/live/congresstrading"
    headers = {"Accept": "application/json"}

    try:
        resp = requests.get(url, headers=headers, timeout=15)
        if resp.status_code == 403:
            logger.info("QuiverQuant requires API key — falling back")
            return None
        resp.raise_for_status()
        raw = resp.json()
    except Exception as e:
        logger.info("QuiverQuant fetch failed: %s", e)
        return None

    cutoff = (datetime.date.today() - datetime.timedelta(days=days)).isoformat()
    trades = []
    for item in raw:
        trade_date = item.get("TransactionDate", item.get("Date", ""))
        if trade_date < cutoff:
            continue
        trades.append({
            "politician": item.get("Representative", "Unknown"),
            "party": item.get("Party", "?")[0] if item.get("Party") else "?",
            "chamber": item.get("House", "Unknown"),
            "ticker": item.get("Ticker", "N/A"),
            "trade_type": item.get("Transaction", "Unknown"),
            "amount_range": item.get("Range", item.get("Amount", "Unknown")),
            "trade_date": trade_date,
            "disclosure_date": item.get("ReportDate", item.get("DisclosureDate", "")),
            "description": item.get("Description", ""),
        })
    return trades if trades else None


def _fetch_senate_efd(days: int = 30) -> Optional[List[Dict[str, str]]]:
    """
    Attempt to scrape the Senate Electronic Financial Disclosures site.

    efdsearch.senate.gov provides a search form; we POST to it and parse
    the HTML table. Returns None on failure.
    """
    if requests is None:
        return None

    url = "https://efdsearch.senate.gov/search/home/"
    search_url = "https://efdsearch.senate.gov/search/"

    try:
        session = requests.Session()
        # Get the agreement/landing page first (sets cookies)
        landing = session.get(url, timeout=15)
        if landing.status_code != 200:
            return None

        # Accept the agreement (required to search)
        session.post(
            "https://efdsearch.senate.gov/search/home/",
            data={"prohibition_agreement": "1"},
            headers={"Referer": url},
            timeout=15,
        )

        from_date = (datetime.date.today() - datetime.timedelta(days=days)).strftime(
            "%m/%d/%Y"
        )
        to_date = datetime.date.today().strftime("%m/%d/%Y")

        resp = session.get(
            search_url,
            params={
                "report_type": "11",  # Periodic Transaction Report
                "submitted_start_date": from_date,
                "submitted_end_date": to_date,
            },
            timeout=15,
        )
        resp.raise_for_status()

        # Very basic HTML table extraction (no BeautifulSoup dependency)
        trades = _parse_efd_html(resp.text)
        return trades if trades else None

    except Exception as e:
        logger.info("Senate EFD fetch failed: %s", e)
        return None


def _parse_efd_html(html: str) -> List[Dict[str, str]]:
    """
    Minimal HTML table parser for Senate EFD results.

    This is intentionally simple to avoid requiring lxml/bs4.
    Extracts rows from <tbody> and maps columns to trade fields.
    """
    trades = []
    # Find table body content
    tbody_start = html.find("<tbody>")
    tbody_end = html.find("</tbody>")
    if tbody_start < 0 or tbody_end < 0:
        return trades

    tbody = html[tbody_start:tbody_end]
    rows = tbody.split("<tr")

    for row in rows[1:]:  # skip first empty split
        cells = []
        parts = row.split("<td")
        for part in parts[1:]:
            # Extract text between > and </td>
            start = part.find(">") + 1
            end = part.find("</td>")
            if start > 0 and end > 0:
                cell = part[start:end].strip()
                # Strip any inner HTML tags
                while "<" in cell:
                    tag_start = cell.find("<")
                    tag_end = cell.find(">", tag_start)
                    if tag_end > 0:
                        cell = cell[:tag_start] + cell[tag_end + 1:]
                    else:
                        break
                cells.append(cell.strip())

        if len(cells) >= 4:
            trades.append({
                "politician": cells[0] if len(cells) > 0 else "Unknown",
                "party": "?",  # Senate EFD doesn't always include party
                "chamber": "Senate",
                "ticker": cells[3] if len(cells) > 3 else "N/A",
                "trade_type": cells[4] if len(cells) > 4 else "Unknown",
                "amount_range": cells[5] if len(cells) > 5 else "Unknown",
                "trade_date": cells[6] if len(cells) > 6 else "",
                "disclosure_date": cells[1] if len(cells) > 1 else "",
                "description": cells[7] if len(cells) > 7 else "",
            })

    return trades


def _fetch_house_disclosures(days: int = 30) -> Optional[List[Dict[str, str]]]:
    """
    Attempt to fetch from the House Financial Disclosure search.

    disclosures-clerk.house.gov provides XML/HTML reports. This tries
    the public search API. Returns None on failure.
    """
    if requests is None:
        return None

    url = "https://disclosures-clerk.house.gov/FinancialDisclosure"
    try:
        year = datetime.date.today().year
        search_url = f"{url}/ViewMemberSearchResult"
        resp = requests.get(
            search_url,
            params={"filingYear": year, "filingType": "PTR"},
            timeout=15,
            headers={"Accept": "text/html"},
        )
        if resp.status_code != 200:
            return None

        # Similar minimal HTML parsing as Senate EFD
        # House format differs, so this is a separate parser
        trades = _parse_house_html(resp.text)
        return trades if trades else None

    except Exception as e:
        logger.info("House disclosure fetch failed: %s", e)
        return None


def _parse_house_html(html: str) -> List[Dict[str, str]]:
    """Minimal parser for House disclosure search results."""
    trades = []
    # The House site uses a different table structure; this is best-effort
    tbody_start = html.find("<tbody>")
    tbody_end = html.find("</tbody>")
    if tbody_start < 0 or tbody_end < 0:
        return trades

    tbody = html[tbody_start:tbody_end]
    rows = tbody.split("<tr")

    for row in rows[1:]:
        cells = []
        parts = row.split("<td")
        for part in parts[1:]:
            start = part.find(">") + 1
            end = part.find("</td>")
            if start > 0 and end > 0:
                cell = part[start:end].strip()
                while "<" in cell:
                    tag_start = cell.find("<")
                    tag_end = cell.find(">", tag_start)
                    if tag_end > 0:
                        cell = cell[:tag_start] + cell[tag_end + 1:]
                    else:
                        break
                cells.append(cell.strip())

        if len(cells) >= 3:
            trades.append({
                "politician": cells[0] if len(cells) > 0 else "Unknown",
                "party": "?",
                "chamber": "House",
                "ticker": "",
                "trade_type": "Unknown",
                "amount_range": "Unknown",
                "trade_date": cells[2] if len(cells) > 2 else "",
                "disclosure_date": cells[1] if len(cells) > 1 else "",
                "description": cells[3] if len(cells) > 3 else "",
            })

    return trades


def _fetch_github_dataset(days: int = 30) -> Optional[List[Dict[str, str]]]:
    """
    Fetch from a public GitHub-hosted congressional trading dataset.

    Several open-source projects maintain updated JSON/CSV of congress
    trades. This tries a known public repo as a last resort before
    falling back to synthetic data.
    """
    if requests is None:
        return None

    # Try the popular open-source congressional trading tracker
    urls = [
        "https://raw.githubusercontent.com/jeremyzilar/congress-stock-trading/main/data/transactions.json",
        "https://raw.githubusercontent.com/nehalsin/CongressTrading/main/data/congress_trading.json",
    ]

    for url in urls:
        try:
            resp = requests.get(url, timeout=15)
            if resp.status_code != 200:
                continue
            raw = resp.json()
            if not isinstance(raw, list):
                continue

            cutoff = (
                datetime.date.today() - datetime.timedelta(days=days)
            ).isoformat()

            trades = []
            for item in raw:
                # Normalize varying field names across datasets
                trade_date = (
                    item.get("trade_date")
                    or item.get("transaction_date")
                    or item.get("date", "")
                )
                if trade_date and trade_date < cutoff:
                    continue

                name = (
                    item.get("politician")
                    or item.get("representative")
                    or item.get("name", "Unknown")
                )
                trades.append({
                    "politician": name,
                    "party": item.get("party", "?"),
                    "chamber": item.get("chamber", item.get("house", "Unknown")),
                    "ticker": item.get("ticker", item.get("symbol", "N/A")),
                    "trade_type": item.get("trade_type", item.get("type", "Unknown")),
                    "amount_range": item.get(
                        "amount_range", item.get("amount", "Unknown")
                    ),
                    "trade_date": trade_date,
                    "disclosure_date": item.get(
                        "disclosure_date", item.get("filed_date", "")
                    ),
                    "description": item.get("description", ""),
                })

            if trades:
                return trades

        except Exception as e:
            logger.info("GitHub dataset fetch failed (%s): %s", url, e)
            continue

    return None


# ---------------------------------------------------------------------------
# Data fetching with fallback chain
# ---------------------------------------------------------------------------


def _fetch_trades(days: int = 30) -> tuple:
    """
    Try each data source; return (trades, source_name, error_msg).

    Sources race in parallel. First non-empty result wins (preference order
    when multiple finish with data: QuiverQuant > Senate EFD > House >
    GitHub). Same data as the old serial chain; wall time ≈ max not sum.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    sources = [
        ("QuiverQuant API", _fetch_quiverquant),
        ("Senate EFD", _fetch_senate_efd),
        ("House Clerk", _fetch_house_disclosures),
        ("GitHub Dataset", _fetch_github_dataset),
    ]
    prefer = {name: i for i, (name, _) in enumerate(sources)}

    errors: list[str] = []
    winners: list[tuple[int, str, list]] = []

    def _one(name: str, fetcher):
        try:
            result = fetcher(days=days)
            return name, result, None
        except Exception as e:
            return name, None, f"{name}: {e}"

    with ThreadPoolExecutor(max_workers=len(sources), thread_name_prefix="congress") as pool:
        futs = [pool.submit(_one, name, fn) for name, fn in sources]
        for fut in as_completed(futs):
            name, result, err = fut.result()
            if err:
                errors.append(err)
                continue
            if result:
                winners.append((prefer.get(name, 99), name, result))
            else:
                errors.append(f"{name}: empty")

    if winners:
        winners.sort(key=lambda x: x[0])
        _rank, name, result = winners[0]
        logger.info("Loaded %d trades from %s", len(result), name)
        return result, name, None

    # All live sources failed — synthetic sample data (callers must not cite as real)
    reason = "; ".join(errors) if errors else "all sources returned empty"
    logger.warning("All live congress sources failed (%s); using synthetic sample data", reason)
    synthetic = _generate_sample_data(days=days)
    error_msg = (
        "Live data unavailable — sample/synthetic trades only (not real disclosures). "
        f"Errors: {reason}"
    )
    return synthetic, "Synthetic", error_msg


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def get_recent_trades(
    days: int = 30, limit: int = 50
) -> Dict[str, Any]:
    """
    Fetch recent congressional stock trades.

    Args:
        days:  How far back to look (default 30).
        limit: Max number of trades to return (default 50).

    Returns:
        {
            "trades": [list of trade dicts],
            "source": "QuiverQuant API" | "Senate EFD" | ... | "Synthetic",
            "count": int,
            "error": str or None,
        }
    """
    cache_key = f"recent_{days}_{limit}"
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached

    trades, source, error = _fetch_trades(days=days)

    # Filter to the requested window and limit
    cutoff = (datetime.date.today() - datetime.timedelta(days=days)).isoformat()
    filtered = [t for t in trades if t.get("trade_date", "") >= cutoff]
    filtered.sort(key=lambda t: t["trade_date"], reverse=True)
    filtered = filtered[:limit]

    result = {
        "trades": filtered,
        "source": source,
        "count": len(filtered),
        "error": error,
    }
    _cache_set(cache_key, result)
    return result


def get_politician_portfolio(name: str) -> Dict[str, Any]:
    """
    Get all recent trades for a specific politician.

    Does a case-insensitive substring match on the politician name,
    so "Pelosi" matches "Nancy Pelosi".

    Args:
        name: Full or partial name of the politician.

    Returns:
        {
            "politician": str (matched name),
            "trades": [list of trade dicts],
            "count": int,
            "buy_count": int,
            "sell_count": int,
            "tickers": [list of unique tickers],
            "source": str,
            "error": str or None,
        }
    """
    cache_key = f"politician_{name.lower()}"
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached

    # Fetch a large window to get a meaningful portfolio view
    trades, source, error = _fetch_trades(days=90)

    name_lower = name.lower()
    matched = [t for t in trades if name_lower in t.get("politician", "").lower()]
    matched.sort(key=lambda t: t["trade_date"], reverse=True)

    matched_name = matched[0]["politician"] if matched else name
    buys = sum(1 for t in matched if t.get("trade_type", "").lower() in ("purchase", "buy"))
    sells = sum(1 for t in matched if t.get("trade_type", "").lower() in ("sale", "sell"))
    tickers = list({t["ticker"] for t in matched if t.get("ticker")})

    result = {
        "politician": matched_name,
        "trades": matched,
        "count": len(matched),
        "buy_count": buys,
        "sell_count": sells,
        "tickers": sorted(tickers),
        "source": source,
        "error": error,
    }
    _cache_set(cache_key, result)
    return result


def get_ticker_trades(ticker: str) -> Dict[str, Any]:
    """
    Get all recent congressional trades for a specific stock ticker.

    Args:
        ticker: Stock ticker symbol (e.g., "NVDA").

    Returns:
        {
            "ticker": str,
            "trades": [list of trade dicts],
            "count": int,
            "buy_count": int,
            "sell_count": int,
            "politicians": [list of unique politician names],
            "source": str,
            "error": str or None,
        }
    """
    cache_key = f"ticker_{ticker.upper()}"
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached

    trades, source, error = _fetch_trades(days=90)

    ticker_upper = ticker.upper()
    matched = [t for t in trades if t.get("ticker", "").upper() == ticker_upper]
    matched.sort(key=lambda t: t["trade_date"], reverse=True)

    buys = sum(1 for t in matched if t.get("trade_type", "").lower() in ("purchase", "buy"))
    sells = sum(1 for t in matched if t.get("trade_type", "").lower() in ("sale", "sell"))
    politicians = list({t["politician"] for t in matched if t.get("politician")})

    result = {
        "ticker": ticker_upper,
        "trades": matched,
        "count": len(matched),
        "buy_count": buys,
        "sell_count": sells,
        "politicians": sorted(politicians),
        "source": source,
        "error": error,
    }
    _cache_set(cache_key, result)
    return result


def get_stats() -> Dict[str, Any]:
    """
    Compute aggregate statistics across all recent congressional trades.

    Returns:
        {
            "total_trades": int,
            "buy_count": int,
            "sell_count": int,
            "buy_sell_ratio": float,
            "most_traded_tickers": [(ticker, count), ...] top 10,
            "most_active_politicians": [(name, count), ...] top 10,
            "party_breakdown": {"R": int, "D": int, ...},
            "chamber_breakdown": {"House": int, "Senate": int},
            "avg_disclosure_lag_days": float or None,
            "source": str,
            "error": str or None,
        }
    """
    cache_key = "stats"
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached

    trades, source, error = _fetch_trades(days=90)

    total = len(trades)
    buys = sum(1 for t in trades if t.get("trade_type", "").lower() in ("purchase", "buy"))
    sells = sum(1 for t in trades if t.get("trade_type", "").lower() in ("sale", "sell"))

    ticker_counts = Counter(t.get("ticker", "N/A") for t in trades if t.get("ticker"))
    politician_counts = Counter(
        t.get("politician", "Unknown") for t in trades if t.get("politician")
    )
    party_counts = Counter(t.get("party", "?") for t in trades)
    chamber_counts = Counter(t.get("chamber", "Unknown") for t in trades)

    # Average disclosure lag
    lags = []
    for t in trades:
        td = t.get("trade_date", "")
        dd = t.get("disclosure_date", "")
        if td and dd:
            try:
                d_trade = datetime.date.fromisoformat(td)
                d_disc = datetime.date.fromisoformat(dd)
                lag = (d_disc - d_trade).days
                if 0 <= lag <= 365:  # sanity check
                    lags.append(lag)
            except ValueError:
                pass

    result = {
        "total_trades": total,
        "buy_count": buys,
        "sell_count": sells,
        "buy_sell_ratio": round(buys / sells, 2) if sells > 0 else float("inf"),
        "most_traded_tickers": ticker_counts.most_common(10),
        "most_active_politicians": politician_counts.most_common(10),
        "party_breakdown": dict(party_counts),
        "chamber_breakdown": dict(chamber_counts),
        "avg_disclosure_lag_days": round(sum(lags) / len(lags), 1) if lags else None,
        "source": source,
        "error": error,
    }
    _cache_set(cache_key, result)
    return result


# ---------------------------------------------------------------------------
# CLI quick-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    print("=== Recent Trades ===")
    recent = get_recent_trades(days=30, limit=10)
    print(f"Source: {recent['source']}")
    if recent["error"]:
        print(f"Note: {recent['error']}")
    print(f"Showing {recent['count']} trades:\n")
    for t in recent["trades"]:
        print(
            f"  {t['trade_date']}  {t['politician']:30s} {t['party']}  "
            f"{t['trade_type']:8s}  {t['ticker']:6s}  {t['amount_range']}"
        )

    print("\n=== Pelosi Portfolio ===")
    pelosi = get_politician_portfolio("Pelosi")
    print(f"Trades: {pelosi['count']}  Buys: {pelosi['buy_count']}  Sells: {pelosi['sell_count']}")
    print(f"Tickers: {', '.join(pelosi['tickers'])}")

    print("\n=== NVDA Trades ===")
    nvda = get_ticker_trades("NVDA")
    print(f"Trades: {nvda['count']}  Politicians: {', '.join(nvda['politicians'])}")

    print("\n=== Stats ===")
    stats = get_stats()
    print(f"Total trades: {stats['total_trades']}")
    print(f"Buy/Sell ratio: {stats['buy_sell_ratio']}")
    print(f"Avg disclosure lag: {stats['avg_disclosure_lag_days']} days")
    print(f"Top tickers: {stats['most_traded_tickers'][:5]}")
    print(f"Most active: {stats['most_active_politicians'][:5]}")
    print(f"Party: {stats['party_breakdown']}")
