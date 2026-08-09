"""
Social Intelligence — Hedge fund grade signal extraction from X/Twitter.

Takes raw tweet data from social.py and produces actionable intelligence:
- Noise filtering (remove spam, bots, low-engagement)
- Signal extraction (what are verified/high-follower accounts saying?)
- Theme clustering (group tweets by narrative)
- Sentiment aggregation (per-theme, not per-tweet)
- Velocity tracking (mentions per hour vs baseline)
- Credibility scoring (weight by verification, followers, engagement)
- One intelligence brief per ticker

This is NOT a social feed — it's a synthesis layer.
"""

import re
from datetime import datetime, timezone
from typing import Optional


# ─── Noise Filters ───

# Common spam patterns in stock tweets
SPAM_PATTERNS = [
    r'(?i)join\s+(my|our)\s+(discord|telegram|group)',
    r'(?i)free\s+signals',
    r'(?i)100x\s+gem',
    r'(?i)dm\s+(me|for)\s+(details|info)',
    r'(?i)next\s+1000x',
    r'(?i)guaranteed\s+(profit|return)',
    r'(?i)copy\s+trad(e|ing)',
    r'(?i)send\s+me\s+\d+\s*(btc|eth|sol)',
    r'(?i)giveaway',
    r'(?i)airdrop',
    r'(?i)pump\s+group',
    r'(?i)not\s+financial\s+advice.*call\s+me',
]

# Minimum engagement to not be noise
MIN_LIKES_THRESHOLD = 0
MIN_TEXT_LENGTH = 10


def _is_spam(tweet: dict) -> bool:
    """Check if a tweet is spam/bot noise."""
    text = tweet.get("text", "")
    if len(text) < MIN_TEXT_LENGTH:
        return True
    for pattern in SPAM_PATTERNS:
        if re.search(pattern, text):
            return True
    return False


def _is_signal(tweet: dict) -> bool:
    """Check if a tweet contains actual signal (not just a ticker mention)."""
    text = tweet.get("text", "")
    # Just a ticker with nothing else = no signal
    if len(text.strip()) < 15:
        return False
    # Has at least some substance
    words = text.split()
    non_ticker_words = [w for w in words if not w.startswith('$') and not w.startswith('@')]
    return len(non_ticker_words) >= 3


# ─── Credibility Scoring ───

def _credibility_score(tweet: dict) -> float:
    """Score tweet credibility 0-1 based on engagement and verification."""
    score = 0.0

    # Verification is the biggest signal
    if tweet.get("verified"):
        score += 0.4

    # Engagement signals
    likes = tweet.get("likes", 0)
    retweets = tweet.get("retweets", 0)
    replies = tweet.get("replies", 0)

    if likes >= 100:
        score += 0.2
    elif likes >= 20:
        score += 0.15
    elif likes >= 5:
        score += 0.1
    elif likes >= 1:
        score += 0.05

    if retweets >= 10:
        score += 0.15
    elif retweets >= 3:
        score += 0.1

    if replies >= 5:
        score += 0.1
    elif replies >= 1:
        score += 0.05

    # Text quality — longer substantive text scores higher
    text = tweet.get("text", "")
    if len(text) > 200:
        score += 0.15
    elif len(text) > 100:
        score += 0.1
    elif len(text) > 50:
        score += 0.05

    return min(score, 1.0)


# ─── Theme Extraction ───

THEME_KEYWORDS = {
    "earnings": ["earnings", "revenue", "eps", "beat", "miss", "guidance", "quarter", "q1", "q2", "q3", "q4", "fy"],
    "technical": ["chart", "breakout", "support", "resistance", "wedge", "triangle", "gap", "rsi", "macd", "moving average", "sma", "ema", "fibonacci", "level"],
    "institutional": ["accumulate", "accumulation", "institutional", "fund", "whale", "insider", "13f", "position", "stake", "holding", "blackrock", "vanguard"],
    "catalyst": ["catalyst", "announcement", "news", "fda", "approval", "contract", "deal", "partnership", "merger", "acquisition", "gtc", "conference"],
    "momentum": ["momentum", "ripping", "pumping", "flying", "parabolic", "squeeze", "volume", "surge", "explosive"],
    "valuation": ["undervalued", "overvalued", "fair value", "pe", "p/e", "market cap", "billion", "cheap", "expensive", "discount"],
    "risk": ["risk", "warning", "caution", "red flag", "danger", "crash", "dump", "ponzi", "scam", "fraud", "dilution", "offering"],
    "macro": ["fed", "rates", "inflation", "recession", "gdp", "jobs", "cpi", "fomc", "powell", "tariff", "trade war"],
}


def _extract_themes(text: str) -> list:
    """Extract themes from tweet text."""
    text_lower = text.lower()
    themes = []
    for theme, keywords in THEME_KEYWORDS.items():
        if any(kw in text_lower for kw in keywords):
            themes.append(theme)
    return themes if themes else ["general"]


# ─── Intelligence Brief Generator ───

def generate_intelligence_brief(ticker: str, raw_data: dict) -> dict:
    """Generate a hedge fund grade intelligence brief from raw tweet data.

    Args:
        ticker: Stock ticker (e.g., "IREN")
        raw_data: Output from get_cashtag_tweets()

    Returns:
        Intelligence brief with filtered signals, themes, and synthesis
    """
    tweets = raw_data.get("tweets", [])
    if not tweets:
        return {
            "ticker": ticker,
            "signal": "NO DATA",
            "brief": f"No social chatter found for ${ticker}.",
            "confidence": 0,
            "velocity": 0,
            "key_voices": [],
            "themes": {},
            "sentiment": {"score": 0, "label": "no data"},
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }

    # Step 1: Filter noise
    clean_tweets = [t for t in tweets if not _is_spam(t)]
    signal_tweets = [t for t in clean_tweets if _is_signal(t)]

    # Step 2: Score credibility
    for tweet in signal_tweets:
        tweet["_credibility"] = _credibility_score(tweet)

    # Sort by credibility (highest first)
    signal_tweets.sort(key=lambda t: t["_credibility"], reverse=True)

    # Step 3: Extract themes
    theme_counts = {}
    theme_tweets = {}
    for tweet in signal_tweets:
        themes = _extract_themes(tweet.get("text", ""))
        for theme in themes:
            theme_counts[theme] = theme_counts.get(theme, 0) + 1
            if theme not in theme_tweets:
                theme_tweets[theme] = []
            theme_tweets[theme].append(tweet)

    # Step 4: Aggregate sentiment (weighted by credibility)
    total_weight = 0
    weighted_sentiment = 0
    bull_count = 0
    bear_count = 0
    neutral_count = 0

    for tweet in signal_tweets:
        weight = tweet["_credibility"] + 0.1  # minimum weight
        score = tweet.get("sentiment", {}).get("score", 0)
        weighted_sentiment += score * weight
        total_weight += weight

        label = tweet.get("sentiment", {}).get("label", "neutral")
        if label == "bullish":
            bull_count += 1
        elif label == "bearish":
            bear_count += 1
        else:
            neutral_count += 1

    avg_sentiment = weighted_sentiment / total_weight if total_weight > 0 else 0

    if avg_sentiment > 0.15:
        sentiment_label = "BULLISH"
    elif avg_sentiment < -0.15:
        sentiment_label = "BEARISH"
    else:
        sentiment_label = "NEUTRAL"

    # Step 5: Key voices (top 5 by credibility)
    key_voices = []
    seen_handles = set()
    for tweet in signal_tweets:
        handle = tweet.get("handle", "")
        if handle in seen_handles:
            continue
        seen_handles.add(handle)

        key_voices.append({
            "user": tweet.get("user", "Unknown"),
            "handle": handle,
            "verified": tweet.get("verified", False),
            "text": tweet.get("text", "")[:200],
            "time_display": tweet.get("time_display", ""),
            "likes": tweet.get("likes", 0),
            "credibility": round(tweet["_credibility"], 2),
            "sentiment": tweet.get("sentiment", {}).get("label", "neutral"),
        })
        if len(key_voices) >= 5:
            break

    # Step 6: Velocity (tweets per hour estimate)
    # Use timestamp spread to estimate
    velocity = len(clean_tweets)  # tweets in our sample window (~20 min typical)
    velocity_per_hour = round(velocity * 3, 1)  # rough extrapolation

    # Step 7: Credibility score for the overall signal
    verified_count = sum(1 for t in signal_tweets if t.get("verified"))
    high_cred_count = sum(1 for t in signal_tweets if t["_credibility"] > 0.5)
    overall_credibility = round(
        min(1.0, (verified_count * 0.15 + high_cred_count * 0.1 + len(signal_tweets) * 0.02)), 2
    )

    # Step 8: Generate narrative
    dominant_themes = sorted(theme_counts.items(), key=lambda x: x[1], reverse=True)[:3]
    theme_names = [t[0] for t in dominant_themes]

    narrative_parts = []
    if "institutional" in theme_names:
        narrative_parts.append("Institutional accumulation thesis circulating")
    if "technical" in theme_names:
        narrative_parts.append("Technical breakout patterns being discussed")
    if "catalyst" in theme_names:
        narrative_parts.append("Upcoming catalyst driving attention")
    if "earnings" in theme_names:
        narrative_parts.append("Earnings-related discussion active")
    if "momentum" in theme_names:
        narrative_parts.append("Momentum/price action driving conversation")
    if "risk" in theme_names:
        narrative_parts.append("Risk warnings present — contrarian voices active")
    if "valuation" in theme_names:
        narrative_parts.append("Valuation debate ongoing")
    if "macro" in theme_names:
        narrative_parts.append("Macro factors influencing sentiment")
    if not narrative_parts:
        narrative_parts.append("General discussion without dominant narrative")

    # Check for contrarian signals
    if bull_count > 0 and bear_count > 0:
        bull_pct = bull_count / (bull_count + bear_count) * 100
        if bull_pct > 80:
            narrative_parts.append(f"Crowded trade warning — {bull_pct:.0f}% bullish consensus")
        elif bull_pct < 20:
            narrative_parts.append(f"Extreme bearish sentiment — potential contrarian buy signal")

    narrative = ". ".join(narrative_parts) + "."

    # Build brief
    brief = f"${ticker} — {len(signal_tweets)} quality signals from {len(clean_tweets)} total mentions"
    if verified_count > 0:
        brief += f" ({verified_count} verified accounts)"
    brief += f". {narrative}"

    # Step 9: Determine overall signal strength
    if len(signal_tweets) >= 5 and abs(avg_sentiment) > 0.3 and overall_credibility > 0.3:
        signal_strength = "STRONG"
    elif len(signal_tweets) >= 3 and abs(avg_sentiment) > 0.15:
        signal_strength = "MODERATE"
    elif len(signal_tweets) >= 1:
        signal_strength = "WEAK"
    else:
        signal_strength = "NONE"

    # Clean up internal fields
    for tweet in signal_tweets:
        tweet.pop("_credibility", None)

    return {
        "ticker": ticker,
        "signal": f"{sentiment_label} ({signal_strength})",
        "brief": brief,
        "narrative": narrative,
        "confidence": overall_credibility,
        "velocity": {
            "mentions_per_hour": velocity_per_hour,
            "sample_size": len(clean_tweets),
        },
        "sentiment": {
            "score": round(avg_sentiment, 2),
            "label": sentiment_label.lower(),
            "bullish": bull_count,
            "bearish": bear_count,
            "neutral": neutral_count,
        },
        "themes": {t: c for t, c in dominant_themes},
        "key_voices": key_voices,
        "stats": {
            "total_tweets": len(tweets),
            "after_noise_filter": len(clean_tweets),
            "quality_signals": len(signal_tweets),
            "verified_accounts": verified_count,
            "spam_filtered": len(tweets) - len(clean_tweets),
        },
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
