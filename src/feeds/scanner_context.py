"""
Scanner Context — enriches scanner results with earnings dates, news catalysts,
and congressional trading activity.

Called after the screener returns results to add context that pure technicals miss.

Usage:
    from src.feeds.scanner_context import enrich_with_context

    enriched = enrich_with_context(scan_rows)
    # Each row now has: earnings_days_away, earnings_date, recent_news, congress_trades,
    #                    insider_purchases, insider_bullish, short_squeeze_risk
"""
import os
from datetime import datetime, timedelta
from typing import Optional

import requests


FINNHUB_KEY = None


def _get_finnhub_key():
    global FINNHUB_KEY
    if FINNHUB_KEY:
        return FINNHUB_KEY
    # Try secrets file first (finnhub_key.txt matches existing convention),
    # then fallbacks, then env
    for path in ['~/.secrets/finnhub_key.txt', '~/.secrets/finnhub_api_key.txt', '~/.secrets/finnhub.txt']:
        expanded = os.path.expanduser(path)
        if os.path.exists(expanded):
            FINNHUB_KEY = open(expanded).read().strip()
            return FINNHUB_KEY
    FINNHUB_KEY = os.environ.get('FINNHUB_API_KEY', '')
    return FINNHUB_KEY


def get_earnings_date(ticker: str) -> Optional[dict]:
    """Get next earnings date for a ticker via Finnhub."""
    key = _get_finnhub_key()
    if not key:
        return None
    try:
        now = datetime.now()
        from_date = now.strftime('%Y-%m-%d')
        to_date = (now + timedelta(days=60)).strftime('%Y-%m-%d')
        url = f'https://finnhub.io/api/v1/calendar/earnings?from={from_date}&to={to_date}&symbol={ticker}&token={key}'
        resp = requests.get(url, timeout=5)
        data = resp.json()
        earnings = data.get('earningsCalendar', [])
        if earnings:
            next_date = earnings[0].get('date')
            if next_date:
                days_away = (datetime.strptime(next_date, '%Y-%m-%d') - now).days
                return {
                    'earnings_date': next_date,
                    'earnings_days_away': days_away,
                    'earnings_warning': days_away <= 5,
                }
    except Exception:
        pass
    return None


def get_recent_news(ticker: str, limit: int = 3) -> list:
    """Get recent news headlines for a ticker via Finnhub."""
    key = _get_finnhub_key()
    if not key:
        return []
    try:
        now = datetime.now()
        from_date = (now - timedelta(days=7)).strftime('%Y-%m-%d')
        to_date = now.strftime('%Y-%m-%d')
        url = f'https://finnhub.io/api/v1/company-news?symbol={ticker}&from={from_date}&to={to_date}&token={key}'
        resp = requests.get(url, timeout=5)
        articles = resp.json()
        if isinstance(articles, list):
            return [
                {
                    'headline': a.get('headline', ''),
                    'source': a.get('source', ''),
                    'datetime': a.get('datetime', 0),
                    'url': a.get('url', ''),
                }
                for a in articles[:limit]
            ]
    except Exception:
        pass
    return []


def get_insider_trades(ticker: str, days: int = 30) -> Optional[dict]:
    """Get recent insider purchases for a ticker via Finnhub."""
    key = _get_finnhub_key()
    if not key:
        return None
    try:
        now = datetime.now()
        from_date = (now - timedelta(days=days)).strftime('%Y-%m-%d')
        to_date = now.strftime('%Y-%m-%d')
        url = f'https://finnhub.io/api/v1/stock/insider-transactions?symbol={ticker}&from={from_date}&to={to_date}&token={key}'
        resp = requests.get(url, timeout=5)
        data = resp.json()
        transactions = data.get('data', [])

        purchases = [t for t in transactions if t.get('transactionType') == 'P - Purchase']
        sales = [t for t in transactions if t.get('transactionType') == 'S - Sale']

        if not purchases and not sales:
            return None

        total_purchase_value = sum(
            (t.get('share', 0) or 0) * (t.get('price', 0) or 0)
            for t in purchases
        )
        total_sale_value = sum(
            (t.get('share', 0) or 0) * (t.get('price', 0) or 0)
            for t in sales
        )

        return {
            'insider_purchases': len(purchases),
            'insider_sales': len(sales),
            'insider_net': len(purchases) - len(sales),
            'insider_purchase_value': round(total_purchase_value, 0),
            'insider_sale_value': round(total_sale_value, 0),
            'insider_bullish': len(purchases) > len(sales) and total_purchase_value > 10000,
            'insider_names': list(set(t.get('name', '') for t in purchases[:5])),
        }
    except Exception:
        return None


def get_short_interest(ticker: str) -> Optional[dict]:
    """Get short interest data via Finnhub."""
    key = _get_finnhub_key()
    if not key:
        return None
    try:
        url = f'https://finnhub.io/api/v1/stock/short-interest?symbol={ticker}&token={key}'
        resp = requests.get(url, timeout=5)
        data = resp.json()
        entries = data.get('data', [])

        if not entries:
            return None

        latest = entries[0]
        si = latest.get('shortInterest', 0)
        avg_vol = latest.get('averageDailyVolume', 1)
        days_to_cover = round(si / avg_vol, 1) if avg_vol > 0 else 0

        return {
            'short_interest': si,
            'short_interest_pct': latest.get('shortInterestPercentFloat', 0),
            'days_to_cover': days_to_cover,
            'short_squeeze_risk': days_to_cover > 5 or latest.get('shortInterestPercentFloat', 0) > 20,
        }
    except Exception:
        return None


def enrich_with_context(scan_rows: list, include_news: bool = False) -> list:
    """
    Enrich scanner results with earnings dates and optional news.

    Adds to each row:
        earnings_date, earnings_days_away, earnings_warning (bool)
        insider_purchases, insider_sales, insider_net, insider_bullish (bool)
        short_interest, short_interest_pct, days_to_cover, short_squeeze_risk (bool)
        catalyst_news (list of headlines, if include_news=True)

    Caps API calls to avoid rate limits (Finnhub free = 60/min).
    Only enriches top 15 rows.
    """
    for row in scan_rows[:15]:
        ticker = row.get('ticker', '')
        if not ticker:
            continue

        # Earnings
        earnings = get_earnings_date(ticker)
        if earnings:
            row.update(earnings)
        else:
            row['earnings_date'] = None
            row['earnings_days_away'] = None
            row['earnings_warning'] = False

        # Insider trades
        insider = get_insider_trades(ticker)
        if insider:
            row.update(insider)
        else:
            row['insider_purchases'] = 0
            row['insider_bullish'] = False

        # Short interest
        si = get_short_interest(ticker)
        if si:
            row.update(si)
        else:
            row['short_squeeze_risk'] = False

        # News (optional, costs API calls)
        if include_news:
            news = get_recent_news(ticker, limit=2)
            row['catalyst_news'] = news

    return scan_rows
