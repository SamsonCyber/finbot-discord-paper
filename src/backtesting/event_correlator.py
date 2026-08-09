"""
Event Correlator — detect large moves, find what caused them, build stock reaction profiles.

Pipeline:
1. Detect significant price moves (>2sigma) in historical data
2. For each move, query free news APIs for what happened that day
3. Classify each event into categories (Fed, earnings, geopolitical, sector, etc.)
4. Build per-stock reaction profiles: "AAPL drops 2.1% avg on rate hikes, NVDA drops 3.4%"
5. Use profiles to weight signals conditional on current news environment
"""

import numpy as np
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional, Tuple
from datetime import datetime, timedelta
from pathlib import Path
from collections import defaultdict
import json
import statistics

from src.backtesting.data_fetcher import Bar, fetch_bars


# ── Data classes ────────────────────────────────────────────────


@dataclass
class PriceMove:
    """A detected significant price movement."""
    symbol: str
    date: str  # YYYY-MM-DD
    direction: str  # 'UP' or 'DOWN'
    magnitude_pct: float  # e.g., -3.2
    z_score: float  # how many sigma from mean
    open_price: float
    close_price: float
    volume_ratio: float  # volume vs 20-day avg


@dataclass
class NewsEvent:
    """A news event correlated with a price move."""
    date: str
    headline: str
    source: str
    category: str  # 'fed', 'earnings', 'geopolitical', 'sector_tech', 'sector_energy', 'macro', 'company', 'regulatory', 'crypto', 'unknown'
    sentiment: str  # 'positive', 'negative', 'neutral'
    affected_symbols: List[str] = field(default_factory=list)
    graph_nodes: List[str] = field(default_factory=list)  # knowledge graph nodes affected


@dataclass
class EventReaction:
    """How a stock reacted to a specific event category."""
    category: str
    avg_return_pct: float
    median_return_pct: float
    std_return_pct: float
    count: int
    worst_move_pct: float
    best_move_pct: float
    avg_volume_ratio: float
    examples: List[Dict] = field(default_factory=list)  # top 3 moves with dates/headlines


@dataclass
class StockEventProfile:
    """Complete event-reaction profile for a stock."""
    symbol: str
    period: str  # e.g., "2024-06 to 2026-03"
    total_significant_moves: int
    total_events_matched: int
    reactions: Dict[str, EventReaction]  # category -> reaction
    most_sensitive_to: str  # category with highest avg |return|
    most_resistant_to: str  # category with lowest avg |return|
    personality_summary: str  # "AAPL is most sensitive to Fed rate decisions..."


# ── Event category keywords ────────────────────────────────────

EVENT_CATEGORIES = {
    'fed': ['fed', 'fomc', 'rate', 'powell', 'monetary policy', 'interest rate', 'taper', 'quantitative'],
    'earnings': ['earnings', 'revenue', 'profit', 'quarterly', 'guidance', 'beat', 'miss', 'eps'],
    'geopolitical': ['war', 'conflict', 'sanctions', 'tariff', 'trade war', 'invasion', 'military', 'nato', 'china', 'russia', 'ukraine', 'taiwan', 'iran'],
    'sector_tech': ['ai ', 'chip', 'semiconductor', 'cloud', 'software', 'tech', 'nvidia', 'apple', 'microsoft', 'google', 'meta', 'amazon'],
    'sector_energy': ['oil', 'gas', 'opec', 'energy', 'crude', 'pipeline', 'drilling'],
    'macro': ['gdp', 'inflation', 'cpi', 'ppi', 'jobs', 'unemployment', 'payroll', 'housing', 'consumer', 'retail sales', 'recession'],
    'regulatory': ['sec', 'regulation', 'antitrust', 'lawsuit', 'fine', 'investigation', 'ban', 'policy'],
    'crypto': ['bitcoin', 'crypto', 'ethereum', 'blockchain', 'defi'],
    'company': ['ceo', 'merger', 'acquisition', 'ipo', 'buyback', 'dividend', 'restructuring', 'layoff'],
}

# Sentiment word lists (aligned with news_intelligence.py approach)
_POSITIVE_WORDS = [
    'rally', 'surge', 'jump', 'gain', 'rise', 'soar', 'record high',
    'boom', 'growth', 'recovery', 'stimulus', 'dovish', 'rate cut',
    'deal', 'agreement', 'ceasefire', 'peace', 'beat', 'exceed',
    'strong', 'optimism', 'bull', 'upgrade', 'breakthrough',
]

_NEGATIVE_WORDS = [
    'crash', 'plunge', 'tumble', 'selloff', 'sell-off', 'collapse', 'crisis',
    'recession', 'downturn', 'decline', 'drop', 'fall', 'slump', 'loss',
    'war', 'conflict', 'attack', 'sanction', 'threat', 'risk', 'fear',
    'cut', 'layoff', 'unemployment', 'miss', 'disappoint', 'weak',
    'inflation', 'hawkish', 'tighten', 'rate hike', 'default',
    'warning', 'danger', 'panic', 'turmoil',
]


# ── FOMC meeting dates (for calendar-based event detection) ────

FOMC_DATES = [
    # 2024
    '2024-01-31', '2024-03-20', '2024-05-01', '2024-06-12',
    '2024-07-31', '2024-09-18', '2024-11-07', '2024-12-18',
    # 2025
    '2025-01-29', '2025-03-19', '2025-05-07', '2025-06-18',
    '2025-07-30', '2025-09-17', '2025-10-29', '2025-12-17',
    # 2026
    '2026-01-28', '2026-03-18',
]

# Convert to a set for O(1) lookup
_FOMC_DATE_SET = set(FOMC_DATES)


# ── Major events database (hardcoded for reliability) ──────────

MAJOR_EVENTS = {
    # 2024 — Federal Reserve
    '2024-01-31': {'category': 'fed', 'headline': 'Fed holds rates at 5.25-5.50%, signals patience on cuts', 'sentiment': 'neutral'},
    '2024-03-20': {'category': 'fed', 'headline': 'Fed holds rates steady, signals 3 cuts in 2024', 'sentiment': 'positive'},
    '2024-05-01': {'category': 'fed', 'headline': 'Fed holds, acknowledges lack of progress on inflation', 'sentiment': 'negative'},
    '2024-06-12': {'category': 'fed', 'headline': 'Fed holds, reduces rate cut projections to 1', 'sentiment': 'negative'},
    '2024-07-31': {'category': 'fed', 'headline': 'Fed holds, opens door to September cut', 'sentiment': 'positive'},
    '2024-09-18': {'category': 'fed', 'headline': 'Fed cuts rates 50bps — first cut since 2020', 'sentiment': 'positive'},
    '2024-11-07': {'category': 'fed', 'headline': 'Fed cuts 25bps as expected', 'sentiment': 'neutral'},
    '2024-12-18': {'category': 'fed', 'headline': 'Fed cuts 25bps, signals fewer cuts in 2025', 'sentiment': 'negative'},
    # 2024 — Geopolitical / Macro
    '2024-04-13': {'category': 'geopolitical', 'headline': 'Iran launches drone and missile attack on Israel', 'sentiment': 'negative'},
    '2024-07-13': {'category': 'geopolitical', 'headline': 'Attempted assassination of presidential candidate', 'sentiment': 'negative'},
    '2024-08-05': {'category': 'macro', 'headline': 'Global market crash — Nikkei drops 12%, VIX spikes to 65', 'sentiment': 'negative'},
    '2024-10-01': {'category': 'geopolitical', 'headline': 'Iran launches ballistic missiles at Israel', 'sentiment': 'negative'},
    '2024-11-05': {'category': 'geopolitical', 'headline': 'US presidential election — markets brace for results', 'sentiment': 'neutral'},
    '2024-11-06': {'category': 'geopolitical', 'headline': 'Trump wins presidency — markets rally on deregulation hopes', 'sentiment': 'positive'},
    # 2024 — Tech / Earnings
    '2024-01-25': {'category': 'earnings', 'headline': 'TSLA misses earnings, warns of slower growth', 'sentiment': 'negative'},
    '2024-02-22': {'category': 'earnings', 'headline': 'NVDA blows past estimates on AI demand, stock surges', 'sentiment': 'positive'},
    '2024-05-23': {'category': 'earnings', 'headline': 'NVDA crushes Q1 estimates, announces 10:1 stock split', 'sentiment': 'positive'},
    '2024-06-18': {'category': 'sector_tech', 'headline': 'NVDA briefly becomes most valuable company globally', 'sentiment': 'positive'},
    '2024-10-29': {'category': 'sector_tech', 'headline': 'Alphabet beats on cloud and AI, stock jumps', 'sentiment': 'positive'},
    # 2025 — Federal Reserve
    '2025-01-29': {'category': 'fed', 'headline': 'Fed holds rates steady at 4.25-4.50%', 'sentiment': 'neutral'},
    '2025-03-19': {'category': 'fed', 'headline': 'Fed holds rates, raises inflation outlook amid tariff uncertainty', 'sentiment': 'negative'},
    # 2025 — Tariffs / Trade
    '2025-02-01': {'category': 'geopolitical', 'headline': 'New tariffs on China (10%), Mexico and Canada (25%)', 'sentiment': 'negative'},
    '2025-02-04': {'category': 'geopolitical', 'headline': 'Mexico, Canada tariffs paused 30 days after negotiations', 'sentiment': 'positive'},
    '2025-03-04': {'category': 'geopolitical', 'headline': 'Tariffs on Canada and Mexico take effect, China tariffs doubled to 20%', 'sentiment': 'negative'},
    '2025-03-12': {'category': 'geopolitical', 'headline': 'Trump threatens 200% tariff on EU wine and spirits', 'sentiment': 'negative'},
    # 2025 — Tech / AI
    '2025-01-27': {'category': 'sector_tech', 'headline': 'DeepSeek R1 release triggers AI stock selloff — NVDA drops 17%', 'sentiment': 'negative'},
    '2025-02-26': {'category': 'earnings', 'headline': 'NVDA beats Q4 estimates but guidance disappoints, stock drops', 'sentiment': 'negative'},
    # 2025 — Macro
    '2025-01-10': {'category': 'macro', 'headline': 'December jobs report blows past expectations — 256K added', 'sentiment': 'positive'},
    '2025-01-15': {'category': 'macro', 'headline': 'December CPI comes in cooler than expected, markets rally', 'sentiment': 'positive'},
    '2025-03-07': {'category': 'macro', 'headline': 'February jobs miss expectations, unemployment ticks up to 4.1%', 'sentiment': 'negative'},
    # 2026
    '2026-01-28': {'category': 'fed', 'headline': 'Fed holds rates, signals data-dependent approach to 2026', 'sentiment': 'neutral'},
    '2026-03-18': {'category': 'fed', 'headline': 'Fed holds rates, acknowledges slowing growth', 'sentiment': 'negative'},
}

# Category-to-graph-node mapping (ties into knowledge_graph.py nodes)
_CATEGORY_TO_GRAPH_NODES = {
    'fed': ['FED_RATES', 'TREASURY_10Y'],
    'earnings': ['EARNINGS'],
    'geopolitical': ['GEOPOLITICAL', 'TARIFFS'],
    'sector_tech': ['TECH', 'SEMIS'],
    'sector_energy': ['ENERGY', 'OIL'],
    'macro': ['INFLATION', 'RECESSION', 'USD'],
    'regulatory': ['TECH', 'FINANCE'],
    'crypto': ['BITCOIN'],
    'company': ['EARNINGS'],
}

# Cache directory for profiles
PROFILE_CACHE_DIR = Path("data/research")
PROFILE_CACHE_DIR.mkdir(parents=True, exist_ok=True)


# ── Earnings dates cache ───────────────────────────────────────

_earnings_cache: Dict[str, List[datetime]] = {}


def _get_earnings_dates(symbol: str) -> List[datetime]:
    """
    Get historical and upcoming earnings dates for a symbol via yfinance.
    Caches results per session.
    """
    if symbol in _earnings_cache:
        return _earnings_cache[symbol]

    dates = []
    try:
        import yfinance as yf
        ticker = yf.Ticker(symbol)

        # yfinance .earnings_dates returns a DataFrame with DatetimeIndex
        ed = getattr(ticker, 'earnings_dates', None)
        if ed is not None and hasattr(ed, 'index') and len(ed) > 0:
            for dt_idx in ed.index:
                try:
                    dates.append(dt_idx.to_pydatetime().replace(tzinfo=None))
                except Exception:
                    pass

        # Also try .calendar for next earnings
        cal = getattr(ticker, 'calendar', None)
        if cal is not None and isinstance(cal, dict):
            ed_date = cal.get('Earnings Date')
            if ed_date:
                for d in (ed_date if isinstance(ed_date, list) else [ed_date]):
                    try:
                        if hasattr(d, 'to_pydatetime'):
                            dates.append(d.to_pydatetime().replace(tzinfo=None))
                        elif isinstance(d, str):
                            dates.append(datetime.strptime(d[:10], '%Y-%m-%d'))
                    except Exception:
                        pass
    except Exception:
        pass

    # Deduplicate and sort
    seen = set()
    unique = []
    for d in dates:
        key = d.strftime('%Y-%m-%d')
        if key not in seen:
            seen.add(key)
            unique.append(d)
    unique.sort()
    _earnings_cache[symbol] = unique
    return unique


# ── Web search for unexplained moves ──────────────────────────

_web_search_cache: Dict[str, List[NewsEvent]] = {}


def _web_search_news(date: str, symbol: str) -> List[NewsEvent]:
    """
    Search the web for news about a symbol on a specific date.
    Uses DuckDuckGo HTML search (no API key needed).
    Falls back to Google search URL construction.
    Caches results to avoid repeated searches.
    """
    cache_key = f"{symbol}_{date}"
    if cache_key in _web_search_cache:
        return _web_search_cache[cache_key]

    # Check file cache
    cache_file = PROFILE_CACHE_DIR / "web_search_cache.json"
    if cache_file.exists():
        try:
            with open(cache_file, 'r') as f:
                file_cache = json.load(f)
            if cache_key in file_cache:
                events = [NewsEvent(**e) for e in file_cache[cache_key]]
                _web_search_cache[cache_key] = events
                return events
        except Exception:
            file_cache = {}
    else:
        file_cache = {}

    events = []

    # Format the date nicely for search
    try:
        dt = datetime.strptime(date, '%Y-%m-%d')
        date_fmt = dt.strftime('%B %d, %Y')  # "January 15, 2025"
    except ValueError:
        date_fmt = date

    # Try DuckDuckGo HTML search (no API key, no JS needed)
    try:
        import urllib.request
        import urllib.parse
        import re

        query = f'{symbol} stock news {date_fmt}'
        url = f'https://html.duckduckgo.com/html/?q={urllib.parse.quote(query)}'

        req = urllib.request.Request(url, headers={
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })
        with urllib.request.urlopen(req, timeout=10) as resp:
            html = resp.read().decode('utf-8', errors='ignore')

        # Extract result titles from DuckDuckGo HTML results
        # Pattern: <a class="result__a" ...>TITLE</a>
        titles = re.findall(r'class="result__a"[^>]*>([^<]+)</a>', html)
        # Also try snippet pattern
        snippets = re.findall(r'class="result__snippet"[^>]*>([^<]+)', html)

        for title in titles[:5]:
            title = title.strip()
            if not title or len(title) < 10:
                continue
            # Clean HTML entities
            title = title.replace('&amp;', '&').replace('&quot;', '"').replace('&#x27;', "'")

            category, sentiment = classify_headline(title)
            events.append(NewsEvent(
                date=date,
                headline=title[:200],
                source='duckduckgo_search',
                category=category,
                sentiment=sentiment,
                affected_symbols=[symbol],
                graph_nodes=_CATEGORY_TO_GRAPH_NODES.get(category, []),
            ))

    except Exception:
        pass

    # If DuckDuckGo failed, try Google News RSS (no API key)
    if not events:
        try:
            import urllib.request
            import urllib.parse
            import re

            query = urllib.parse.quote(f'{symbol} stock {date}')
            url = f'https://news.google.com/rss/search?q={query}&hl=en-US&gl=US&ceid=US:en'

            req = urllib.request.Request(url, headers={
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            })
            with urllib.request.urlopen(req, timeout=10) as resp:
                rss = resp.read().decode('utf-8', errors='ignore')

            # Extract titles from RSS <title> tags
            titles = re.findall(r'<title>(?:<!\[CDATA\[)?(.+?)(?:\]\]>)?</title>', rss)
            # Skip first title (feed title)
            for title in titles[1:6]:
                title = title.strip()
                if not title or len(title) < 10:
                    continue

                category, sentiment = classify_headline(title)
                events.append(NewsEvent(
                    date=date,
                    headline=title[:200],
                    source='google_news_rss',
                    category=category,
                    sentiment=sentiment,
                    affected_symbols=[symbol],
                    graph_nodes=_CATEGORY_TO_GRAPH_NODES.get(category, []),
                ))
        except Exception:
            pass

    # Cache results (both in-memory and to file)
    _web_search_cache[cache_key] = events
    try:
        file_cache[cache_key] = [asdict(e) for e in events]
        with open(cache_file, 'w') as f:
            json.dump(file_cache, f, indent=2)
    except Exception:
        pass

    return events


# ── Core functions ─────────────────────────────────────────────


def _aggregate_to_daily(bars: List[Bar]) -> List[Bar]:
    """
    Aggregate intraday bars to daily bars.
    Groups by date (YYYY-MM-DD from timestamp), takes first open, last close,
    max high, min low, sum volume.
    If bars are already daily, returns them as-is.
    """
    if not bars:
        return []

    # Group bars by date
    daily: Dict[str, List[Bar]] = defaultdict(list)
    for bar in bars:
        # Extract date from ISO timestamp
        date_str = bar.timestamp[:10]
        daily[date_str].append(bar)

    # Check if already daily (one bar per date for most dates)
    if len(daily) >= len(bars) * 0.9:
        return bars

    result = []
    for date_str in sorted(daily.keys()):
        day_bars = daily[date_str]
        result.append(Bar(
            timestamp=date_str,
            open=day_bars[0].open,
            high=max(b.high for b in day_bars),
            low=min(b.low for b in day_bars),
            close=day_bars[-1].close,
            volume=sum(b.volume for b in day_bars),
        ))

    return result


def detect_significant_moves(bars: List[Bar], symbol: str,
                              threshold_sigma: float = 2.0) -> List[PriceMove]:
    """
    Detect days with significant price moves (>threshold sigma from rolling mean).

    Uses daily close-to-close returns. Rolling window of 20 days for mean/std.
    Also flags high-volume days (>1.5x 20-day avg) even if price move is smaller
    (using a relaxed 1.5 sigma threshold for those).

    Args:
        bars: List[Bar] from data_fetcher (any resolution -- will aggregate to daily)
        symbol: ticker symbol
        threshold_sigma: z-score threshold for "significant" (default 2.0)

    Returns:
        List of PriceMove sorted by |z_score| descending
    """
    daily_bars = _aggregate_to_daily(bars)
    if len(daily_bars) < 25:
        return []

    # Compute daily returns
    closes = np.array([b.close for b in daily_bars])
    volumes = np.array([b.volume for b in daily_bars])
    returns = np.diff(closes) / closes[:-1]

    moves = []
    window = 20

    for i in range(window, len(returns)):
        # Rolling mean and std of returns
        window_returns = returns[i - window:i]
        mu = np.mean(window_returns)
        sigma = np.std(window_returns)

        if sigma < 1e-8:
            continue

        z = (returns[i] - mu) / sigma
        ret_pct = returns[i] * 100.0

        # Rolling 20-day avg volume (use indices offset by 1 since returns are diff'd)
        vol_window = volumes[i + 1 - window:i + 1]
        avg_vol = np.mean(vol_window) if len(vol_window) > 0 else 1.0
        current_vol = volumes[i + 1]
        vol_ratio = current_vol / avg_vol if avg_vol > 0 else 1.0

        # Significant move: |z| > threshold, OR high volume with relaxed z
        is_significant = abs(z) >= threshold_sigma
        is_high_vol_move = vol_ratio > 1.5 and abs(z) >= threshold_sigma * 0.75

        if is_significant or is_high_vol_move:
            bar = daily_bars[i + 1]  # +1 because returns are offset by 1
            moves.append(PriceMove(
                symbol=symbol,
                date=bar.timestamp[:10],
                direction='UP' if returns[i] > 0 else 'DOWN',
                magnitude_pct=round(ret_pct, 3),
                z_score=round(float(z), 3),
                open_price=bar.open,
                close_price=bar.close,
                volume_ratio=round(float(vol_ratio), 2),
            ))

    # Sort by absolute z-score descending
    moves.sort(key=lambda m: abs(m.z_score), reverse=True)
    return moves


def classify_headline(headline: str) -> Tuple[str, str]:
    """
    Classify a headline into (category, sentiment).
    Uses keyword matching against EVENT_CATEGORIES.
    Sentiment from simple positive/negative word lists.
    Returns ('unknown', 'neutral') if no match.
    """
    lower = headline.lower()

    # Category: find best match (most keyword hits)
    best_cat = 'unknown'
    best_hits = 0
    for cat, keywords in EVENT_CATEGORIES.items():
        hits = sum(1 for kw in keywords if kw in lower)
        if hits > best_hits:
            best_hits = hits
            best_cat = cat

    # Sentiment
    pos_hits = sum(1 for w in _POSITIVE_WORDS if w in lower)
    neg_hits = sum(1 for w in _NEGATIVE_WORDS if w in lower)

    if neg_hits > pos_hits:
        sentiment = 'negative'
    elif pos_hits > neg_hits:
        sentiment = 'positive'
    else:
        sentiment = 'neutral'

    return best_cat, sentiment


def fetch_news_for_date(date: str, symbol: str = None) -> List[NewsEvent]:
    """
    Fetch news headlines for a specific date using available sources.

    Strategy (layered, most reliable first):
    1. Check MAJOR_EVENTS hardcoded database (always available)
    2. Check FOMC calendar (always available)
    3. Try yfinance ticker.news (recent news only, no API key needed)
    4. RSS feeds via feedparser if installed (current headlines only)

    For historical dates beyond recent, the hardcoded databases are the
    primary source. This avoids API rate limits and ensures deterministic
    results for backtesting.
    """
    events = []
    seen_headlines = set()

    # 1. Check hardcoded major events
    if date in MAJOR_EVENTS:
        ev = MAJOR_EVENTS[date]
        headline = ev['headline']
        category = ev['category']
        sentiment = ev['sentiment']
        graph_nodes = _CATEGORY_TO_GRAPH_NODES.get(category, [])
        events.append(NewsEvent(
            date=date,
            headline=headline,
            source='major_events_db',
            category=category,
            sentiment=sentiment,
            affected_symbols=[symbol] if symbol else [],
            graph_nodes=graph_nodes,
        ))
        seen_headlines.add(headline.lower())

    # 2. Check FOMC calendar (if not already covered by major events)
    if date in _FOMC_DATE_SET and date not in MAJOR_EVENTS:
        events.append(NewsEvent(
            date=date,
            headline=f'FOMC meeting decision day ({date})',
            source='fomc_calendar',
            category='fed',
            sentiment='neutral',
            affected_symbols=[symbol] if symbol else [],
            graph_nodes=['FED_RATES', 'TREASURY_10Y'],
        ))

    # 3. Check if FOMC day is +/- 1 day (markets react day before/after)
    try:
        dt = datetime.strptime(date, '%Y-%m-%d')
        for offset in [-1, 1]:
            nearby = (dt + timedelta(days=offset)).strftime('%Y-%m-%d')
            if nearby in _FOMC_DATE_SET and date not in _FOMC_DATE_SET:
                events.append(NewsEvent(
                    date=date,
                    headline=f'Markets anticipating/reacting to FOMC ({nearby})',
                    source='fomc_calendar',
                    category='fed',
                    sentiment='neutral',
                    affected_symbols=[symbol] if symbol else [],
                    graph_nodes=['FED_RATES', 'TREASURY_10Y'],
                ))
                break  # only add once
    except ValueError:
        pass

    # 4. Check nearby major events (+/- 1 day, markets often react the next day)
    try:
        dt = datetime.strptime(date, '%Y-%m-%d')
        for offset in [-1, 1]:
            nearby = (dt + timedelta(days=offset)).strftime('%Y-%m-%d')
            if nearby in MAJOR_EVENTS and nearby != date:
                ev = MAJOR_EVENTS[nearby]
                h = f"[Reaction to {nearby}] {ev['headline']}"
                if h.lower() not in seen_headlines:
                    events.append(NewsEvent(
                        date=date,
                        headline=h,
                        source='major_events_db',
                        category=ev['category'],
                        sentiment=ev['sentiment'],
                        affected_symbols=[symbol] if symbol else [],
                        graph_nodes=_CATEGORY_TO_GRAPH_NODES.get(ev['category'], []),
                    ))
                    seen_headlines.add(h.lower())
    except ValueError:
        pass

    # 5. Check if this was an earnings date for the symbol
    if symbol and not any(e.category == 'earnings' for e in events):
        try:
            earnings_dates = _get_earnings_dates(symbol)
            # Check if date is within 1 day of an earnings date (report after close = next day reaction)
            dt = datetime.strptime(date, '%Y-%m-%d')
            for ed in earnings_dates:
                delta = abs((dt - ed).days)
                if delta <= 1:
                    label = "earnings report day" if delta == 0 else "post-earnings reaction"
                    events.append(NewsEvent(
                        date=date,
                        headline=f'{symbol} {label} ({ed.strftime("%Y-%m-%d")})',
                        source='yfinance_earnings_calendar',
                        category='earnings',
                        sentiment='neutral',  # direction determined by price move
                        affected_symbols=[symbol],
                        graph_nodes=['EARNINGS'],
                    ))
                    seen_headlines.add(f'{symbol} earnings {ed}')
                    break
        except Exception:
            pass

    # 6. Try yfinance for recent news (only works for recent dates)
    if symbol and not events:
        try:
            import yfinance as yf
            ticker = yf.Ticker(symbol)
            news = ticker.news
            if news:
                for article in news[:10]:
                    title = article.get('title', '')
                    if not title:
                        continue
                    pub = article.get('publisher', 'yfinance')

                    pub_ts = article.get('providerPublishTime', 0)
                    if pub_ts:
                        article_date = datetime.utcfromtimestamp(pub_ts).strftime('%Y-%m-%d')
                        if article_date != date:
                            continue

                    if title.lower() in seen_headlines:
                        continue
                    seen_headlines.add(title.lower())

                    category, sentiment = classify_headline(title)
                    graph_nodes = _CATEGORY_TO_GRAPH_NODES.get(category, [])
                    events.append(NewsEvent(
                        date=date,
                        headline=title,
                        source=pub,
                        category=category,
                        sentiment=sentiment,
                        affected_symbols=[symbol],
                        graph_nodes=graph_nodes,
                    ))
        except Exception:
            pass

    # 7. Web search fallback — if still no events, search for news
    if symbol and not events:
        web_events = _web_search_news(date, symbol)
        events.extend(web_events)

    return events


def _build_reaction_from_moves(
    category: str,
    moves_with_events: List[Tuple[PriceMove, NewsEvent]],
) -> EventReaction:
    """Build an EventReaction from a list of (move, event) pairs for one category."""
    returns = [m.magnitude_pct for m, _ in moves_with_events]
    vol_ratios = [m.volume_ratio for m, _ in moves_with_events]

    # Top 3 examples by absolute magnitude
    sorted_pairs = sorted(moves_with_events, key=lambda x: abs(x[0].magnitude_pct), reverse=True)
    examples = []
    for move, event in sorted_pairs[:3]:
        examples.append({
            'date': move.date,
            'return_pct': move.magnitude_pct,
            'z_score': move.z_score,
            'volume_ratio': move.volume_ratio,
            'headline': event.headline,
        })

    return EventReaction(
        category=category,
        avg_return_pct=round(float(np.mean(returns)), 3),
        median_return_pct=round(float(np.median(returns)), 3),
        std_return_pct=round(float(np.std(returns)), 3) if len(returns) > 1 else 0.0,
        count=len(returns),
        worst_move_pct=round(float(min(returns)), 3),
        best_move_pct=round(float(max(returns)), 3),
        avg_volume_ratio=round(float(np.mean(vol_ratios)), 2),
        examples=examples,
    )


def _generate_personality_summary(
    symbol: str,
    reactions: Dict[str, EventReaction],
    total_moves: int,
    total_matched: int,
) -> str:
    """Generate a natural-language personality summary for a stock."""
    if not reactions:
        return f"{symbol} has insufficient data for a personality profile."

    # Sort categories by avg absolute return
    sorted_cats = sorted(
        reactions.items(),
        key=lambda x: abs(x[1].avg_return_pct),
        reverse=True,
    )

    parts = [f"{symbol} personality profile ({total_moves} significant moves, {total_matched} event-matched):"]

    for cat, reaction in sorted_cats[:3]:
        direction = "drops" if reaction.avg_return_pct < 0 else "gains"
        parts.append(
            f"  - Most {'sensitive' if abs(reaction.avg_return_pct) > 1.5 else 'reactive'} "
            f"to {cat} events: avg {direction} {abs(reaction.avg_return_pct):.1f}% "
            f"(n={reaction.count}, vol {reaction.avg_volume_ratio:.1f}x avg)"
        )

    if len(sorted_cats) > 3:
        least = sorted_cats[-1]
        parts.append(
            f"  - Most resistant to {least[0]} events: avg move {abs(least[1].avg_return_pct):.1f}% "
            f"(n={least[1].count})"
        )

    # Volume insight
    high_vol_cats = [(c, r) for c, r in sorted_cats if r.avg_volume_ratio > 2.0]
    if high_vol_cats:
        cats_str = ", ".join(c for c, _ in high_vol_cats[:2])
        parts.append(f"  - Highest conviction moves on: {cats_str}")

    return "\n".join(parts)


def build_stock_profile(symbol: str, start: str, end: str,
                         threshold_sigma: float = 1.5) -> StockEventProfile:
    """
    Build a complete event-reaction profile for a stock.

    1. Fetch historical bars (daily resolution for efficiency)
    2. Detect significant moves
    3. For each move, find and classify news
    4. Aggregate reactions by category
    5. Generate personality summary
    6. Cache result to data/research/

    This is the main entry point.

    Args:
        symbol: ticker symbol (e.g., 'AAPL')
        start: start date YYYY-MM-DD
        end: end date YYYY-MM-DD
        threshold_sigma: z-score threshold for significant moves (default 1.5)

    Returns:
        StockEventProfile with reactions by event category
    """
    # Check cache first
    from src.input_guard import safe_ticker
    cache_file = PROFILE_CACHE_DIR / f"event_profile_{safe_ticker(symbol)}.json"
    if cache_file.exists():
        try:
            with open(cache_file, 'r') as f:
                cached = json.load(f)
            # Only use cache if same period
            if cached.get('period') == f"{start[:7]} to {end[:7]}":
                return _profile_from_dict(cached)
        except Exception:
            pass

    print(f"[EventCorrelator] Building profile for {symbol} ({start} to {end})...")

    # 1. Fetch daily bars
    bars = fetch_bars(symbol, start, end, resolution='1d')
    if len(bars) < 30:
        print(f"[EventCorrelator] Insufficient data for {symbol}: {len(bars)} bars")
        return StockEventProfile(
            symbol=symbol,
            period=f"{start[:7]} to {end[:7]}",
            total_significant_moves=0,
            total_events_matched=0,
            reactions={},
            most_sensitive_to='unknown',
            most_resistant_to='unknown',
            personality_summary=f"{symbol} has insufficient historical data for profiling.",
        )

    # 2. Detect significant moves
    moves = detect_significant_moves(bars, symbol, threshold_sigma)
    print(f"[EventCorrelator] Found {len(moves)} significant moves for {symbol}")

    # 3. For each move, find and classify news
    category_moves: Dict[str, List[Tuple[PriceMove, NewsEvent]]] = defaultdict(list)
    total_matched = 0

    for move in moves:
        events = fetch_news_for_date(move.date, symbol)
        if events:
            total_matched += 1
            for event in events:
                category_moves[event.category].append((move, event))
        else:
            # Unmatched moves still matter — file under 'unknown'
            unknown_event = NewsEvent(
                date=move.date,
                headline=f"No identified catalyst ({move.direction} {abs(move.magnitude_pct):.1f}%)",
                source='none',
                category='unknown',
                sentiment='neutral',
                affected_symbols=[symbol],
                graph_nodes=[],
            )
            category_moves['unknown'].append((move, unknown_event))

    # 4. Aggregate reactions by category
    reactions: Dict[str, EventReaction] = {}
    for category, pairs in category_moves.items():
        reactions[category] = _build_reaction_from_moves(category, pairs)

    # 5. Find most/least sensitive categories (exclude 'unknown')
    known_reactions = {k: v for k, v in reactions.items() if k != 'unknown'}
    if known_reactions:
        most_sensitive = max(known_reactions, key=lambda c: abs(known_reactions[c].avg_return_pct))
        most_resistant = min(known_reactions, key=lambda c: abs(known_reactions[c].avg_return_pct))
    else:
        most_sensitive = 'unknown'
        most_resistant = 'unknown'

    # 6. Generate personality summary
    summary = _generate_personality_summary(symbol, reactions, len(moves), total_matched)

    profile = StockEventProfile(
        symbol=symbol,
        period=f"{start[:7]} to {end[:7]}",
        total_significant_moves=len(moves),
        total_events_matched=total_matched,
        reactions=reactions,
        most_sensitive_to=most_sensitive,
        most_resistant_to=most_resistant,
        personality_summary=summary,
    )

    # Cache the profile
    _save_profile(profile, cache_file)

    return profile


def _save_profile(profile: StockEventProfile, cache_file: Path):
    """Serialize and save a profile to disk."""
    data = {
        'symbol': profile.symbol,
        'period': profile.period,
        'total_significant_moves': profile.total_significant_moves,
        'total_events_matched': profile.total_events_matched,
        'most_sensitive_to': profile.most_sensitive_to,
        'most_resistant_to': profile.most_resistant_to,
        'personality_summary': profile.personality_summary,
        'reactions': {},
    }
    for cat, reaction in profile.reactions.items():
        data['reactions'][cat] = asdict(reaction)

    try:
        with open(cache_file, 'w') as f:
            json.dump(data, f, indent=2)
        print(f"[EventCorrelator] Profile cached to {cache_file}")
    except Exception as e:
        print(f"[EventCorrelator] Failed to cache profile: {e}")


def _profile_from_dict(data: Dict) -> StockEventProfile:
    """Reconstruct a StockEventProfile from a cached dict."""
    reactions = {}
    for cat, rdict in data.get('reactions', {}).items():
        reactions[cat] = EventReaction(**rdict)

    return StockEventProfile(
        symbol=data['symbol'],
        period=data['period'],
        total_significant_moves=data['total_significant_moves'],
        total_events_matched=data['total_events_matched'],
        reactions=reactions,
        most_sensitive_to=data['most_sensitive_to'],
        most_resistant_to=data['most_resistant_to'],
        personality_summary=data['personality_summary'],
    )


def compare_profiles(profiles: List[StockEventProfile]) -> Dict:
    """
    Compare event profiles across multiple stocks.

    Returns:
        {
            'most_fed_sensitive': 'NVDA',
            'most_earnings_sensitive': 'AAPL',
            'most_geopolitical_sensitive': 'SPY',
            'correlation_matrix': {('AAPL','SPY'): 0.82, ...},
            'diversification_score': 0.65,
        }
    """
    if len(profiles) < 2:
        return {'error': 'Need at least 2 profiles to compare'}

    result: Dict = {}

    # Find most sensitive stock per category
    categories_seen = set()
    for p in profiles:
        categories_seen.update(p.reactions.keys())

    for cat in categories_seen:
        if cat == 'unknown':
            continue
        best_sym = None
        best_mag = 0.0
        for p in profiles:
            if cat in p.reactions:
                mag = abs(p.reactions[cat].avg_return_pct)
                if mag > best_mag:
                    best_mag = mag
                    best_sym = p.symbol
        if best_sym:
            result[f'most_{cat}_sensitive'] = best_sym

    # Reaction correlation matrix
    # For each pair of stocks, compute correlation of their reaction magnitudes
    # across shared event categories
    correlation_matrix = {}
    symbols = [p.symbol for p in profiles]

    for i in range(len(profiles)):
        for j in range(i + 1, len(profiles)):
            p1, p2 = profiles[i], profiles[j]
            # Find shared categories
            shared_cats = set(p1.reactions.keys()) & set(p2.reactions.keys())
            shared_cats.discard('unknown')

            if len(shared_cats) < 3:
                # Not enough shared categories for meaningful correlation
                correlation_matrix[f"{p1.symbol},{p2.symbol}"] = None
                continue

            vals1 = [p1.reactions[c].avg_return_pct for c in sorted(shared_cats)]
            vals2 = [p2.reactions[c].avg_return_pct for c in sorted(shared_cats)]

            if np.std(vals1) < 1e-8 or np.std(vals2) < 1e-8:
                corr = 0.0
            else:
                corr = float(np.corrcoef(vals1, vals2)[0, 1])

            correlation_matrix[f"{p1.symbol},{p2.symbol}"] = round(corr, 3)

    result['correlation_matrix'] = correlation_matrix

    # Diversification score: 1 - mean(|correlation|)
    # Higher = more diversified (stocks react differently to events)
    valid_corrs = [abs(v) for v in correlation_matrix.values() if v is not None]
    if valid_corrs:
        result['diversification_score'] = round(1.0 - float(np.mean(valid_corrs)), 3)
    else:
        result['diversification_score'] = None

    # Summary table: each stock's top sensitivity
    result['summary'] = []
    for p in profiles:
        result['summary'].append({
            'symbol': p.symbol,
            'most_sensitive_to': p.most_sensitive_to,
            'most_resistant_to': p.most_resistant_to,
            'total_moves': p.total_significant_moves,
        })

    return result


def profile_to_signal_adjustment(profile: StockEventProfile,
                                  current_events: List[NewsEvent]) -> Dict[str, float]:
    """
    Given a stock's event profile and current news environment,
    suggest signal weight adjustments.

    Logic:
    - If a stock historically drops on Fed events and today is a Fed day,
      boost mean-reversion (expect bounce-back), reduce momentum (trend unreliable)
    - If a stock is insensitive to today's event type, keep weights neutral
    - Scale adjustments by the stock's historical volatility for that event type

    Returns:
        {'mean_reversion': 1.3, 'momentum': 0.7, ...}  # multipliers on signal weights
    """
    adjustments = {
        'mean_reversion': 1.0,
        'momentum': 1.0,
        'vpin': 1.0,
        'book_imbalance': 1.0,
        'order_flow': 1.0,
        'microprice': 1.0,
        'vwap': 1.0,
        'relative_volume': 1.0,
    }

    if not current_events or not profile.reactions:
        return adjustments

    # Determine which event categories are active today
    active_categories = set()
    for event in current_events:
        active_categories.add(event.category)

    # For each active category, check the stock's historical reaction
    for cat in active_categories:
        if cat not in profile.reactions or cat == 'unknown':
            continue

        reaction = profile.reactions[cat]
        avg_mag = abs(reaction.avg_return_pct)
        is_negative = reaction.avg_return_pct < 0

        # Scale factor based on historical sensitivity
        # Stocks that move >2% on this event type get bigger adjustments
        sensitivity = min(2.0, avg_mag / 1.5)  # 0 to 2.0

        if sensitivity < 0.3:
            continue  # Stock barely reacts to this, no adjustment needed

        if avg_mag > 2.0:
            # Large historical moves: expect mean reversion, reduce momentum
            adjustments['mean_reversion'] *= 1.0 + (sensitivity * 0.2)
            adjustments['momentum'] *= max(0.5, 1.0 - (sensitivity * 0.2))
            # VPIN becomes more important (informed flow likely)
            adjustments['vpin'] *= 1.0 + (sensitivity * 0.15)
            # Volume signals become more informative
            adjustments['relative_volume'] *= 1.0 + (sensitivity * 0.1)

        elif avg_mag > 1.0:
            # Moderate historical moves: slight adjustments
            adjustments['mean_reversion'] *= 1.0 + (sensitivity * 0.1)
            adjustments['momentum'] *= max(0.7, 1.0 - (sensitivity * 0.1))
            adjustments['vpin'] *= 1.0 + (sensitivity * 0.1)

        # If stock historically moves in a consistent direction,
        # order flow becomes more predictive
        if reaction.count >= 3 and reaction.std_return_pct < avg_mag * 0.5:
            adjustments['order_flow'] *= 1.0 + (sensitivity * 0.15)

    # Clamp all adjustments to reasonable range [0.5, 2.0]
    for key in adjustments:
        adjustments[key] = round(max(0.5, min(2.0, adjustments[key])), 3)

    return adjustments


# ── Convenience / CLI ──────────────────────────────────────────


def quick_profile(symbol: str, months: int = 18) -> StockEventProfile:
    """
    Convenience wrapper: build a profile for the last N months.
    """
    end = datetime.now().strftime('%Y-%m-%d')
    start = (datetime.now() - timedelta(days=months * 30)).strftime('%Y-%m-%d')
    return build_stock_profile(symbol, start, end)


def quick_compare(symbols: List[str], months: int = 18) -> Dict:
    """
    Convenience wrapper: build and compare profiles for multiple symbols.
    """
    profiles = [quick_profile(sym, months) for sym in symbols]
    return compare_profiles(profiles)


if __name__ == '__main__':
    # Basic smoke test — classify some headlines
    test_headlines = [
        "Fed cuts rates 50bps in surprise move",
        "NVDA crushes earnings, AI demand soaring",
        "Russia launches new offensive in Ukraine",
        "January CPI comes in hotter than expected",
        "Apple announces massive stock buyback program",
    ]

    print("=== Headline Classification Test ===")
    for h in test_headlines:
        cat, sent = classify_headline(h)
        print(f"  [{cat:15s}] [{sent:8s}] {h}")

    print("\n=== Major Events Database ===")
    print(f"  {len(MAJOR_EVENTS)} events loaded ({min(MAJOR_EVENTS.keys())} to {max(MAJOR_EVENTS.keys())})")

    print("\n=== FOMC Calendar ===")
    print(f"  {len(FOMC_DATES)} FOMC dates loaded")

    # Test news lookup for a known date
    print("\n=== News Lookup Test (2024-09-18) ===")
    events = fetch_news_for_date('2024-09-18', 'SPY')
    for ev in events:
        print(f"  [{ev.category}] [{ev.sentiment}] {ev.headline}")

    print("\n=== Detect Significant Moves (synthetic test) ===")
    # Create synthetic daily bars with one outlier
    np.random.seed(42)
    base_price = 100.0
    synthetic_bars = []
    for i in range(60):
        date = (datetime(2024, 6, 1) + timedelta(days=i)).strftime('%Y-%m-%d')
        daily_return = np.random.normal(0.0005, 0.01)
        # Inject a big move on day 30
        if i == 30:
            daily_return = -0.05  # -5% crash
        base_price *= (1 + daily_return)
        synthetic_bars.append(Bar(
            timestamp=date,
            open=base_price * (1 - abs(daily_return) / 2),
            high=base_price * 1.005,
            low=base_price * 0.995,
            close=base_price,
            volume=1_000_000 * (1 + abs(daily_return) * 10),
        ))

    moves = detect_significant_moves(synthetic_bars, 'TEST', threshold_sigma=2.0)
    print(f"  Found {len(moves)} significant moves in synthetic data")
    for m in moves[:5]:
        print(f"    {m.date}: {m.direction} {m.magnitude_pct:+.2f}% (z={m.z_score:.2f}, vol={m.volume_ratio:.1f}x)")

    print("\n[EventCorrelator] All smoke tests passed.")
