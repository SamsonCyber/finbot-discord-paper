"""
Social Volume Tracker — Detect irregular tweet activity for tickers.

Stores tweet count snapshots over time and compares current volume
against the rolling baseline. When current volume exceeds 2x the
baseline, flags it as unusual. 3x+ = extreme.

This is the "something is happening" detector. Price hasn't moved yet
but FinTwit just went from 10 tweets/hr to 200 tweets/hr on $IREN.

Storage: SQLite at data/social_volume.db
"""

import json
import sqlite3
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Optional

DATA_DIR = Path(__file__).parent.parent / "data"
DB_PATH = DATA_DIR / "social_volume.db"

# ─── Thresholds ───
NORMAL_MULTIPLIER = 1.0     # 1x baseline = normal
ELEVATED_MULTIPLIER = 1.5   # 1.5x = elevated
HIGH_MULTIPLIER = 2.0       # 2x = unusual
EXTREME_MULTIPLIER = 3.0    # 3x = something is happening
VIRAL_MULTIPLIER = 5.0      # 5x = viral / breaking news

# Minimum baseline to avoid false positives on low-volume tickers
MIN_BASELINE_TWEETS = 3


def _get_db() -> sqlite3.Connection:
    """Get or create the SQLite database."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.execute("""
        CREATE TABLE IF NOT EXISTS snapshots (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ticker TEXT NOT NULL,
            tweet_count INTEGER NOT NULL,
            avg_sentiment REAL DEFAULT 0,
            bullish_pct REAL DEFAULT 0,
            bearish_pct REAL DEFAULT 0,
            verified_count INTEGER DEFAULT 0,
            timestamp REAL NOT NULL
        )
    """)
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_ticker_ts ON snapshots(ticker, timestamp)
    """)
    conn.commit()
    return conn


def record_snapshot(ticker: str, tweet_data: dict):
    """Record a social volume snapshot for a ticker.

    Args:
        ticker: Stock ticker (e.g., "IREN")
        tweet_data: Output from get_cashtag_tweets() or intelligence brief
    """
    ticker = ticker.upper()
    tweets = tweet_data.get("tweets", [])
    tweet_count = len(tweets)

    if tweet_count == 0:
        return

    # Calculate metrics
    sentiments = [t.get("sentiment", {}).get("score", 0) for t in tweets]
    avg_sentiment = sum(sentiments) / len(sentiments) if sentiments else 0

    bull = sum(1 for t in tweets if t.get("sentiment", {}).get("label") == "bullish")
    bear = sum(1 for t in tweets if t.get("sentiment", {}).get("label") == "bearish")
    total = len(tweets)

    bullish_pct = bull / total * 100 if total > 0 else 0
    bearish_pct = bear / total * 100 if total > 0 else 0
    verified_count = sum(1 for t in tweets if t.get("verified"))

    conn = _get_db()
    try:
        conn.execute(
            "INSERT INTO snapshots (ticker, tweet_count, avg_sentiment, bullish_pct, bearish_pct, verified_count, timestamp) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (ticker, tweet_count, avg_sentiment, bullish_pct, bearish_pct, verified_count, time.time())
        )
        conn.commit()
    finally:
        conn.close()


def get_baseline(ticker: str, hours: int = 24) -> dict:
    """Get the rolling baseline for a ticker over the last N hours.

    Returns:
        {
            "avg_tweets_per_snapshot": 12.5,
            "avg_sentiment": 0.15,
            "avg_bullish_pct": 45.0,
            "snapshot_count": 20,
            "hours_covered": 24,
        }
    """
    ticker = ticker.upper()
    cutoff = time.time() - (hours * 3600)

    conn = _get_db()
    try:
        rows = conn.execute(
            "SELECT tweet_count, avg_sentiment, bullish_pct, bearish_pct "
            "FROM snapshots WHERE ticker = ? AND timestamp > ? ORDER BY timestamp",
            (ticker, cutoff)
        ).fetchall()
    finally:
        conn.close()

    if not rows:
        return {
            "avg_tweets_per_snapshot": 0,
            "avg_sentiment": 0,
            "avg_bullish_pct": 0,
            "snapshot_count": 0,
            "hours_covered": hours,
        }

    avg_tweets = sum(r[0] for r in rows) / len(rows)
    avg_sentiment = sum(r[1] for r in rows) / len(rows)
    avg_bullish = sum(r[2] for r in rows) / len(rows)

    return {
        "avg_tweets_per_snapshot": round(avg_tweets, 1),
        "avg_sentiment": round(avg_sentiment, 2),
        "avg_bullish_pct": round(avg_bullish, 1),
        "snapshot_count": len(rows),
        "hours_covered": hours,
    }


def check_volume_anomaly(ticker: str, current_count: int) -> dict:
    """Check if current tweet volume is abnormal compared to baseline.

    Returns:
        {
            "ticker": "IREN",
            "current": 45,
            "baseline": 12.5,
            "multiplier": 3.6,
            "level": "EXTREME",
            "alert": True,
            "message": "$IREN social volume 3.6x normal — something is happening",
        }
    """
    ticker = ticker.upper()
    baseline = get_baseline(ticker, hours=24)
    avg = baseline["avg_tweets_per_snapshot"]

    # If we don't have enough history, check against 7-day baseline
    if baseline["snapshot_count"] < 5:
        baseline_7d = get_baseline(ticker, hours=168)
        if baseline_7d["snapshot_count"] >= 3:
            avg = baseline_7d["avg_tweets_per_snapshot"]
            baseline = baseline_7d

    # If still no baseline, can't compare
    if avg < MIN_BASELINE_TWEETS:
        return {
            "ticker": ticker,
            "current": current_count,
            "baseline": avg,
            "multiplier": 0,
            "level": "INSUFFICIENT_DATA",
            "alert": False,
            "message": f"Not enough history for ${ticker} to detect anomalies. Need more snapshots.",
            "baseline_info": baseline,
        }

    multiplier = current_count / avg if avg > 0 else 0

    if multiplier >= VIRAL_MULTIPLIER:
        level = "VIRAL"
        alert = True
        message = f"${ticker} social volume {multiplier:.1f}x normal — VIRAL activity, potential breaking news"
    elif multiplier >= EXTREME_MULTIPLIER:
        level = "EXTREME"
        alert = True
        message = f"${ticker} social volume {multiplier:.1f}x normal — something significant is happening"
    elif multiplier >= HIGH_MULTIPLIER:
        level = "HIGH"
        alert = True
        message = f"${ticker} social volume {multiplier:.1f}x normal — unusual activity detected"
    elif multiplier >= ELEVATED_MULTIPLIER:
        level = "ELEVATED"
        alert = False
        message = f"${ticker} social volume {multiplier:.1f}x normal — slightly elevated"
    else:
        level = "NORMAL"
        alert = False
        message = f"${ticker} social volume is normal ({multiplier:.1f}x baseline)"

    return {
        "ticker": ticker,
        "current": current_count,
        "baseline": round(avg, 1),
        "multiplier": round(multiplier, 1),
        "level": level,
        "alert": alert,
        "message": message,
        "baseline_info": baseline,
    }


def get_sentiment_shift(ticker: str) -> dict:
    """Detect sentiment shifts — is the mood changing?

    Compares last 2 hours of sentiment vs previous 24 hours.
    If sentiment swung significantly, that's signal.
    """
    ticker = ticker.upper()
    now = time.time()

    conn = _get_db()
    try:
        # Recent (last 2 hours)
        recent = conn.execute(
            "SELECT avg_sentiment, bullish_pct, bearish_pct FROM snapshots "
            "WHERE ticker = ? AND timestamp > ? ORDER BY timestamp DESC",
            (ticker, now - 7200)
        ).fetchall()

        # Previous (2-26 hours ago)
        previous = conn.execute(
            "SELECT avg_sentiment, bullish_pct, bearish_pct FROM snapshots "
            "WHERE ticker = ? AND timestamp > ? AND timestamp <= ?",
            (ticker, now - 93600, now - 7200)
        ).fetchall()
    finally:
        conn.close()

    if not recent or not previous:
        return {
            "ticker": ticker,
            "shift_detected": False,
            "message": "Not enough history to detect sentiment shifts",
            "recent_sentiment": 0,
            "previous_sentiment": 0,
            "delta": 0,
        }

    recent_avg = sum(r[0] for r in recent) / len(recent)
    prev_avg = sum(r[0] for r in previous) / len(previous)
    delta = recent_avg - prev_avg

    recent_bull = sum(r[1] for r in recent) / len(recent)
    prev_bull = sum(r[1] for r in previous) / len(previous)
    bull_delta = recent_bull - prev_bull

    shift_detected = abs(delta) > 0.2 or abs(bull_delta) > 15

    if delta > 0.3:
        direction = "BULLISH SHIFT"
        message = f"${ticker} sentiment turning bullish — shifted +{delta:.2f} in last 2hrs"
    elif delta < -0.3:
        direction = "BEARISH SHIFT"
        message = f"${ticker} sentiment turning bearish — shifted {delta:.2f} in last 2hrs"
    elif bull_delta > 15:
        direction = "BULLISH MOMENTUM"
        message = f"${ticker} bullish % up {bull_delta:.0f}% vs 24hr avg"
    elif bull_delta < -15:
        direction = "BEARISH MOMENTUM"
        message = f"${ticker} bullish % down {abs(bull_delta):.0f}% vs 24hr avg"
    else:
        direction = "STABLE"
        message = f"${ticker} sentiment stable (delta: {delta:+.2f})"

    return {
        "ticker": ticker,
        "shift_detected": shift_detected,
        "direction": direction,
        "message": message,
        "recent_sentiment": round(recent_avg, 2),
        "previous_sentiment": round(prev_avg, 2),
        "delta": round(delta, 2),
        "recent_bullish_pct": round(recent_bull, 1),
        "previous_bullish_pct": round(prev_bull, 1),
        "bullish_delta": round(bull_delta, 1),
    }


def get_volume_history(ticker: str, hours: int = 24) -> list:
    """Get volume snapshots for charting."""
    ticker = ticker.upper()
    cutoff = time.time() - (hours * 3600)

    conn = _get_db()
    try:
        rows = conn.execute(
            "SELECT tweet_count, avg_sentiment, bullish_pct, verified_count, timestamp "
            "FROM snapshots WHERE ticker = ? AND timestamp > ? ORDER BY timestamp",
            (ticker, cutoff)
        ).fetchall()
    finally:
        conn.close()

    return [
        {
            "tweet_count": r[0],
            "sentiment": r[1],
            "bullish_pct": r[2],
            "verified_count": r[3],
            "timestamp": datetime.fromtimestamp(r[4], tz=timezone.utc).isoformat(),
        }
        for r in rows
    ]


def cleanup_old_data(days: int = 30):
    """Remove snapshots older than N days."""
    cutoff = time.time() - (days * 86400)
    conn = _get_db()
    try:
        conn.execute("DELETE FROM snapshots WHERE timestamp < ?", (cutoff,))
        conn.commit()
    finally:
        conn.close()
