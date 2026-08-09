"""
Social Sentiment — X/Twitter cashtag scraping via Playwright headless browser.

Uses a headless Chromium instance with saved cookies to scrape X search results
for any cashtag ($IREN, $AAPL, etc.) and returns structured tweet data with
basic sentiment analysis.

No API key needed — uses your existing X session cookies.
"""

import json
import re
import asyncio
from pathlib import Path
from datetime import datetime
from typing import Optional

DATA_DIR = Path(__file__).parent.parent / "data"
COOKIE_FILE = DATA_DIR / "x_cookies.json"

# ─── Sentiment Keywords ───

BULLISH_WORDS = {
    'buy', 'bullish', 'moon', 'rocket', 'long', 'calls', 'breakout',
    'accumulate', 'undervalued', 'support', 'upside', 'rally', 'green',
    'squeeze', 'gap up', 'strong', 'ripping', 'pumping', 'flying',
    'all time high', 'ath', 'oversold', 'bounce', 'reversal', 'loading',
    'adding', 'buying', 'diamond hands', 'hold', 'dip buy', 'cheap',
    'screaming buy', 'massive upside', 'parabolic', 'send it', 'largest',
}

BEARISH_WORDS = {
    'sell', 'bearish', 'short', 'puts', 'crash', 'dump', 'overvalued',
    'resistance', 'downside', 'red', 'drilling', 'tanking', 'falling',
    'gap down', 'weak', 'breaking down', 'overbought', 'top', 'exit',
    'cutting', 'selling', 'paper hands', 'bag holder', 'dead cat',
    'capitulation', 'rekt', 'fading', 'avoid', 'warning', 'down',
}


def _analyze_sentiment(text: str) -> dict:
    """Basic keyword sentiment analysis."""
    text_lower = text.lower()
    bull_count = sum(1 for w in BULLISH_WORDS if w in text_lower)
    bear_count = sum(1 for w in BEARISH_WORDS if w in text_lower)
    total = bull_count + bear_count

    if total == 0:
        return {"score": 0.0, "label": "neutral", "bull": 0, "bear": 0}

    score = (bull_count - bear_count) / total
    if score > 0.2:
        label = "bullish"
    elif score < -0.2:
        label = "bearish"
    else:
        label = "neutral"

    return {"score": round(score, 2), "label": label, "bull": bull_count, "bear": bear_count}


def _load_cookies() -> dict:
    """Load saved X cookies from disk."""
    if COOKIE_FILE.exists():
        with open(COOKIE_FILE) as f:
            return json.load(f)
    return {}


async def get_cashtag_tweets(ticker: str, count: int = 20) -> dict:
    """Fetch recent tweets for a cashtag using Playwright headless browser.

    Args:
        ticker: Stock ticker without $ (e.g., "IREN", "AAPL")
        count: Max tweets to return (up to 30)

    Returns:
        {
            "ticker": "IREN",
            "tweets": [...],
            "sentiment_summary": {...},
            "tweet_count": 15,
            "fetched_at": "2026-03-21T..."
        }
    """
    cookies = _load_cookies()
    if not cookies.get('auth_token'):
        return {
            "error": "No X cookies saved. Add auth_token and ct0 to data/x_cookies.json",
            "ticker": ticker,
            "tweets": [],
        }

    ticker = ticker.upper().strip()
    count = min(count, 30)

    try:
        from playwright.async_api import async_playwright

        # Acquire browser pool slot (max 3 concurrent) to prevent OOM
        try:
            from src.session_state import browser_pool as _bp
            await _bp.acquire()
        except ImportError:
            _bp = None

        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=True)
            context = await browser.new_context(
                user_agent='Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36'
            )

            # Inject cookies
            await context.add_cookies([
                {'name': 'auth_token', 'value': cookies['auth_token'],
                 'domain': '.x.com', 'path': '/'},
                {'name': 'ct0', 'value': cookies.get('ct0', ''),
                 'domain': '.x.com', 'path': '/'},
            ])

            page = await context.new_page()

            # Navigate to cashtag search (Latest tab)
            url = f'https://x.com/search?q=%24{ticker}&f=live'
            await page.goto(url, wait_until='domcontentloaded', timeout=15000)

            # Wait for tweets to render
            try:
                await page.wait_for_selector('[data-testid="tweet"]', timeout=10000)
            except Exception:
                await browser.close()
                return {
                    "ticker": ticker,
                    "tweets": [],
                    "sentiment_summary": {"avg_score": 0, "label": "no tweets", "total_tweets": 0},
                    "fetched_at": datetime.utcnow().isoformat(),
                }

            # Scroll down to load more tweets if needed
            if count > 5:
                for _ in range(3):
                    await page.mouse.wheel(0, 2000)
                    await asyncio.sleep(0.5)

            # Extract tweets
            tweet_elements = await page.query_selector_all('[data-testid="tweet"]')
            tweets = []

            for tweet_el in tweet_elements[:count]:
                try:
                    # User name + handle
                    user_el = await tweet_el.query_selector('[data-testid="User-Name"]')
                    user_text = await user_el.inner_text() if user_el else 'Unknown'

                    # Tweet text
                    text_el = await tweet_el.query_selector('[data-testid="tweetText"]')
                    text = await text_el.inner_text() if text_el else ''

                    # Timestamp
                    time_el = await tweet_el.query_selector('time')
                    time_iso = await time_el.get_attribute('datetime') if time_el else ''
                    time_display = await time_el.inner_text() if time_el else ''

                    # Engagement metrics
                    reply_el = await tweet_el.query_selector('[data-testid="reply"]')
                    retweet_el = await tweet_el.query_selector('[data-testid="retweet"]')
                    like_el = await tweet_el.query_selector('[data-testid="like"]')

                    reply_count = await reply_el.inner_text() if reply_el else '0'
                    retweet_count = await retweet_el.inner_text() if retweet_el else '0'
                    like_count = await like_el.inner_text() if like_el else '0'

                    # Parse user info
                    parts = user_text.split('@')
                    name = parts[0].strip().split('\n')[0] if parts else 'Unknown'
                    handle = ''
                    if len(parts) > 1:
                        handle_raw = parts[-1].split('\n')[0].split('·')[0].strip()
                        handle = f'@{handle_raw}'

                    # Check if verified (blue check)
                    verified_el = await tweet_el.query_selector('svg[data-testid="icon-verified"]')
                    verified = verified_el is not None

                    if not text:
                        continue

                    sentiment = _analyze_sentiment(text)

                    tweets.append({
                        "user": name,
                        "handle": handle,
                        "verified": verified,
                        "text": text[:500],
                        "time": time_iso,
                        "time_display": time_display,
                        "likes": _parse_count(like_count),
                        "retweets": _parse_count(retweet_count),
                        "replies": _parse_count(reply_count),
                        "sentiment": sentiment,
                    })
                except Exception:
                    continue

            await browser.close()

        # Compute aggregate sentiment
        if tweets:
            scores = [t["sentiment"]["score"] for t in tweets]
            avg_score = sum(scores) / len(scores)
            bull_total = sum(t["sentiment"]["bull"] for t in tweets)
            bear_total = sum(t["sentiment"]["bear"] for t in tweets)

            if avg_score > 0.15:
                overall = "bullish"
            elif avg_score < -0.15:
                overall = "bearish"
            else:
                overall = "neutral"

            summary = {
                "avg_score": round(avg_score, 2),
                "label": overall,
                "bullish_signals": bull_total,
                "bearish_signals": bear_total,
                "total_tweets": len(tweets),
            }
        else:
            summary = {"avg_score": 0, "label": "no data", "total_tweets": 0}

        # Release browser pool slot on success
        if _bp:
            _bp.release()

        return {
            "ticker": ticker,
            "tweets": tweets,
            "sentiment_summary": summary,
            "tweet_count": len(tweets),
            "fetched_at": datetime.utcnow().isoformat(),
        }

    except ImportError:
        return {"error": "Playwright not installed. Run: pip install playwright && playwright install chromium", "tweets": []}
    except Exception as e:
        # Release browser pool slot on error
        try:
            if '_bp' in dir() and _bp:
                _bp.release()
        except Exception:
            pass
        error_msg = str(e)
        if "auth" in error_msg.lower() or "login" in error_msg.lower():
            return {"error": "X session expired. Update cookies in data/x_cookies.json", "tweets": []}
        return {"error": error_msg, "ticker": ticker, "tweets": []}


def _parse_count(text: str) -> int:
    """Parse engagement count strings like '1.2K', '3M', '15'."""
    text = text.strip()
    if not text or text == '0':
        return 0
    try:
        text = text.replace(',', '')
        if text.endswith('K'):
            return int(float(text[:-1]) * 1000)
        elif text.endswith('M'):
            return int(float(text[:-1]) * 1000000)
        return int(text)
    except (ValueError, IndexError):
        return 0


async def get_social_status() -> dict:
    """Check if X/Twitter integration is active."""
    cookies = _load_cookies()
    try:
        from playwright.async_api import async_playwright
        has_playwright = True
    except ImportError:
        has_playwright = False

    return {
        "playwright_installed": has_playwright,
        "cookies_saved": bool(cookies.get('auth_token')),
    }
