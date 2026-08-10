"""News helpers (yfinance nested + legacy shapes)."""
from __future__ import annotations

from datetime import datetime
from typing import Any

from src.analysis.yf_common import _require_yfinance, yf

# ── News & Sentiment ─────────────────────────────────────────────────


def _url_from_news_field(val: Any) -> str:
    """Normalize yfinance link field (str or {url: ...})."""
    if isinstance(val, str) and val.strip():
        return val.strip()
    if isinstance(val, dict):
        u = val.get("url") or val.get("link") or ""
        return str(u).strip() if u else ""
    return ""


def normalize_yfinance_news_item(article: Any) -> dict[str, Any] | None:
    """Map one yfinance news row (legacy flat or nested content) to a headline dict.

    Yahoo flipped many tickers to ``{id, content: {title, provider, ...}}``.
    Older code only read top-level title/publisher/link → empty strings.
    """
    if not isinstance(article, dict):
        return None

    # Nested "content" envelope (2025+ Yahoo finance API shape)
    body = article.get("content") if isinstance(article.get("content"), dict) else None
    src = body if body else article

    title = str(src.get("title") or "").strip()
    if not title:
        return None

    publisher = ""
    prov = src.get("provider") or src.get("publisher")
    if isinstance(prov, dict):
        publisher = str(prov.get("displayName") or prov.get("name") or "").strip()
    elif prov:
        publisher = str(prov).strip()
    if not publisher:
        publisher = str(src.get("publisher") or article.get("publisher") or "").strip()

    link = (
        _url_from_news_field(src.get("clickThroughUrl"))
        or _url_from_news_field(src.get("canonicalUrl"))
        or _url_from_news_field(src.get("link"))
        or _url_from_news_field(src.get("url"))
        or _url_from_news_field(article.get("link"))
    )

    published = ""
    if src.get("pubDate"):
        published = str(src.get("pubDate")).replace("T", " ").replace("Z", "")[:16]
    elif src.get("displayTime"):
        published = str(src.get("displayTime")).replace("T", " ").replace("Z", "")[:16]
    elif article.get("providerPublishTime"):
        try:
            published = datetime.fromtimestamp(
                int(article["providerPublishTime"])
            ).strftime("%Y-%m-%d %H:%M")
        except (TypeError, ValueError, OSError):
            published = ""

    summary = str(src.get("summary") or src.get("description") or "").strip()
    atype = str(src.get("contentType") or article.get("type") or "").strip()

    return {
        "title": title,
        "publisher": publisher,
        "link": link,
        "published": published,
        "type": atype,
        "summary": summary[:500] if summary else "",
    }


def get_news(ticker: str, max_items: int = 10) -> dict:
    """
    Fetch recent news for a ticker via yfinance.

    Returns list of headlines with timestamps and publishers.
    Blank titles never count (normalize drops them). Empty feed is a valid
    structured outcome (news_count=0), not a silent fail.
    """
    import logging

    log = logging.getLogger("equity_research.analysis")
    _require_yfinance()

    t = (ticker or "").strip().upper()
    try:
        max_n = max(1, min(30, int(max_items)))
    except (TypeError, ValueError):
        max_n = 10

    if not t:
        return {
            "ticker": "",
            "news_count": 0,
            "articles": [],
            "reliability": "PROBABLE",
            "source": "yfinance",
            "error": "empty_ticker",
        }

    try:
        stock = yf.Ticker(t)
        news = stock.news or []
    except Exception as e:
        log.warning("get_news yfinance failed ticker=%s: %s: %s", t, type(e).__name__, e)
        news = []
        return {
            "ticker": t,
            "news_count": 0,
            "articles": [],
            "reliability": "PROBABLE",
            "source": "yfinance",
            "error": f"{type(e).__name__}: {e}",
        }

    if not isinstance(news, list):
        news = []

    items: list[dict[str, Any]] = []
    for article in news:
        if len(items) >= max_n:
            break
        row = normalize_yfinance_news_item(article)
        if row and str(row.get("title") or "").strip():
            items.append(row)

    return {
        "ticker": t,
        "news_count": len(items),
        "articles": items,
        "reliability": "PROBABLE",
        "source": "yfinance",
    }


