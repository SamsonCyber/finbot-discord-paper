"""
Raven Discord Bot — Utilities

Shared helpers: embed builder, progress bar, news dedup, sentiment tracker,
user preferences, AI news summarizer.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from datetime import datetime

import httpx

import discord

from .config import (
    BOT_FOOTER,
    BRAND_COLOR,
    NEWS_DEDUP_WINDOW,
    NEWS_SEEN_MAX,
    PREFS_FILE,
    PRICE_ALERTS_FILE,
    SENTIMENT_WINDOW,
    SUBS_FILE,
)

# ── Embed Builder ─────────────────────────────────────────────────────

def _no_em_dashes(text: str) -> str:
    try:
        from src.agent.security import strip_em_dashes

        return strip_em_dashes(text or "")
    except Exception:
        t = text or ""
        for ch in ("\u2014", "\u2015", "\u2e3a", "\u2e3b"):
            t = t.replace(ch, " - ")
        return t


def embed(title: str = "", desc: str = "", color: int = BRAND_COLOR,
          fields: list[tuple[str, str, bool]] | None = None) -> discord.Embed:
    """Quick embed builder with consistent branding. Em dashes never ship."""
    e = discord.Embed(
        title=_no_em_dashes(title),
        description=_no_em_dashes(desc),
        color=color,
        timestamp=datetime.utcnow(),
    )
    e.set_footer(text=_no_em_dashes(BOT_FOOTER))
    for name, value, inline in (fields or []):
        e.add_field(
            name=_no_em_dashes(str(name)),
            value=_no_em_dashes(str(value)),
            inline=inline,
        )
    return e


def bar(value: float, max_val: float = 10.0, length: int = 10) -> str:
    """Unicode progress bar."""
    filled = int(min(value / max(max_val, 0.01), 1.0) * length)
    return "\u2593" * filled + "\u2591" * (length - filled)


# ── JSON persistence (subs / prefs / price alerts) ────────────────────

def _load_json(path, default):
    if path.exists():
        try:
            return json.loads(path.read_text())
        except Exception:
            pass
    return default


def _save_json(path, data) -> None:
    path.write_text(json.dumps(data, indent=2))


def load_subs() -> dict[str, list[int]]:
    return _load_json(SUBS_FILE, {})


def save_subs(subs: dict[str, list[int]]):
    _save_json(SUBS_FILE, subs)


def load_prefs() -> dict[str, dict]:
    return _load_json(PREFS_FILE, {})


def save_prefs(prefs: dict[str, dict]):
    _save_json(PREFS_FILE, prefs)


def get_user_tier(user_prefs: dict, user_id: int) -> str:
    return user_prefs.get(str(user_id), {}).get("tier", "normal")


def load_price_alerts() -> dict:
    """Load price alerts: {user_id: [{symbol, target, direction, created}]}"""
    return _load_json(PRICE_ALERTS_FILE, {})


def save_price_alerts(alerts: dict):
    _save_json(PRICE_ALERTS_FILE, alerts)


# ── News Dedup ────────────────────────────────────────────────────────

_news_seen: dict[str, float] = {}

_FILLER_WORDS = {
    "the", "a", "an", "in", "on", "for", "of", "to", "and", "is", "its",
    "are", "was", "were", "has", "have", "had", "be", "been", "with", "that",
    "this", "from", "by", "at", "as", "or", "but", "not", "it", "about",
    "over", "into", "new", "after", "says", "could", "may", "will",
}


def news_dedup_key(headline: str) -> str:
    """Generate a fuzzy dedup key from a headline."""
    clean = headline.lower().strip()
    if len(clean) < 3:
        return hashlib.md5(clean.encode()).hexdigest()
    clean = re.sub(r'[^\w\s]', '', clean)
    clean = re.sub(r'\s+', ' ', clean)
    clean = re.sub(r'(\d+)[,.](\d+)', r'\1\2', clean)
    clean = re.sub(r'(\d+)[kKmMbBtT]', r'\1', clean)
    clean = re.sub(r'\d{4,}', lambda m: m.group(0)[:3], clean)
    words = [w for w in clean.split() if w not in _FILLER_WORDS and len(w) > 1]
    return hashlib.md5(" ".join(words[:4]).encode()).hexdigest()


def is_news_duplicate(headline: str) -> bool:
    """Check if we've posted a similar headline recently."""
    key = news_dedup_key(headline)
    now = time.time()
    if len(_news_seen) > NEWS_SEEN_MAX:
        _news_seen.clear()
    if key in _news_seen and (now - _news_seen[key]) < NEWS_DEDUP_WINDOW:
        return True
    _news_seen[key] = now
    return False


# ── Sentiment Consensus Tracker ───────────────────────────────────────

_sentiment_log: dict[str, list] = {}


def log_sentiment(ticker: str, sentiment: str, source: str):
    """Log a sentiment reading for the consensus tracker."""
    now = time.time()
    if ticker not in _sentiment_log:
        _sentiment_log[ticker] = []
    _sentiment_log[ticker].append({"sentiment": sentiment, "source": source, "time": now})
    cutoff = now - SENTIMENT_WINDOW
    _sentiment_log[ticker] = [s for s in _sentiment_log[ticker] if s["time"] > cutoff]


def get_sentiment_consensus(ticker: str) -> dict:
    """Get the rolling sentiment consensus for a ticker."""
    readings = _sentiment_log.get(ticker.upper(), [])
    if not readings:
        return {"ticker": ticker, "bullish": 0, "bearish": 0, "neutral": 0,
                "total": 0, "consensus": "NEUTRAL", "strength": 0.0, "sources": []}

    bull = sum(1 for r in readings if r["sentiment"] == "BULLISH")
    bear = sum(1 for r in readings if r["sentiment"] == "BEARISH")
    neutral = sum(1 for r in readings if r["sentiment"] == "NEUTRAL")
    total = len(readings)
    sources = list(set(r["source"] for r in readings))

    if bull > bear and bull > neutral:
        consensus = "BULLISH"
    elif bear > bull and bear > neutral:
        consensus = "BEARISH"
    else:
        consensus = "NEUTRAL"

    return {
        "ticker": ticker.upper(),
        "bullish": bull, "bearish": bear, "neutral": neutral,
        "total": total, "consensus": consensus,
        "strength": round((bull - bear) / total if total else 0.0, 2),
        "sources": sources,
    }


# ── AI News Summarizer ────────────────────────────────────────────────

_NEWS_PROMPT = """You are a financial news analyst. Analyze this headline and give a structured assessment. This is for informational purposes only, not investment advice.

Headline: {headline}
Summary: {summary}
Tickers: {symbols}

Respond in EXACTLY this format (no extra text):
SENTIMENT: [BULLISH/BEARISH/NEUTRAL]
IMPACT: [HIGH/MEDIUM/LOW]
SUMMARY: [One sentence explaining what this means for the stock in plain English]
CONTEXT: [One sentence \u2014 what market factor or catalyst is driving this]"""

_news_http: httpx.AsyncClient | None = None


async def summarize_news(headline: str, summary: str, symbols: list[str]) -> dict:
    """Call local Ollama to summarize a news article."""
    global _news_http
    if _news_http is None or _news_http.is_closed:
        _news_http = httpx.AsyncClient(timeout=30)

    ollama_url = os.environ.get("OLLAMA_URL", "http://localhost:11434")
    model = os.environ.get("OLLAMA_NEWS_MODEL", os.environ.get("OLLAMA_MODEL", "qwen3.5:9b"))

    prompt = _NEWS_PROMPT.format(
        headline=headline[:200], summary=summary[:500], symbols=", ".join(symbols),
    )

    try:
        resp = await _news_http.post(
            f"{ollama_url}/api/generate",
            json={"model": model, "prompt": prompt, "stream": False,
                  "options": {"temperature": 0.2, "num_predict": 150}},
        )
        if resp.status_code != 200:
            return fallback_sentiment(headline)
        return _parse_sentiment(resp.json().get("response", ""))
    except Exception:
        return fallback_sentiment(headline)


def _parse_sentiment(text: str) -> dict:
    result = {"sentiment": "NEUTRAL", "impact": "MEDIUM", "summary": "", "context": "", "action": ""}
    for line in text.strip().split("\n"):
        line = line.strip()
        if line.upper().startswith("SENTIMENT:"):
            val = line.split(":", 1)[1].strip().upper()
            if val in ("BULLISH", "BEARISH", "NEUTRAL"):
                result["sentiment"] = val
        elif line.upper().startswith("IMPACT:"):
            val = line.split(":", 1)[1].strip().upper()
            if val in ("HIGH", "MEDIUM", "LOW"):
                result["impact"] = val
        elif line.upper().startswith("SUMMARY:"):
            result["summary"] = line.split(":", 1)[1].strip()
        elif line.upper().startswith("CONTEXT:"):
            result["context"] = line.split(":", 1)[1].strip()
            result["action"] = result["context"]  # backward compat
        elif line.upper().startswith("ACTION:"):
            result["action"] = line.split(":", 1)[1].strip()
    return result


def fallback_sentiment(headline: str) -> dict:
    """Keyword-based fallback when LLM is unavailable."""
    h = headline.lower()
    bearish = ["recall", "lawsuit", "downgrade", "miss", "loss", "decline",
               "crash", "cut", "layoff", "investigation", "fine", "sell",
               "warning", "weak", "drops", "falls", "plunge"]
    bullish = ["upgrade", "beat", "surge", "record", "profit", "growth",
               "buy", "raise", "launch", "partnership", "acquisition",
               "approve", "strong", "rise", "rally", "breakthrough"]
    bear_score = sum(1 for w in bearish if w in h)
    bull_score = sum(1 for w in bullish if w in h)
    if bull_score > bear_score:
        sentiment = "BULLISH"
    elif bear_score > bull_score:
        sentiment = "BEARISH"
    else:
        sentiment = "NEUTRAL"
    return {"sentiment": sentiment, "impact": "MEDIUM", "summary": headline, "action": "Monitor for follow-through."}
