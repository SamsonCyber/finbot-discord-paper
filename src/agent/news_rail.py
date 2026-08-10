"""News hardening rail: pure formatters for prefetch inject + attempt policy.

Keeps empty-feed vs tool-grounded headlines deterministic so tests can assert
theater strings never appear, and real titles always ship in the inject block.
"""
from __future__ import annotations

from typing import Any

# Multi-bullet empty-news theater (user-facing checklist scorecards).
# "Do NOT invent earnings-sanity..." ban language in inject is allowed.
EARNINGS_SANITY_THEATER = (
    "news feed: ❌",
    "news feed: x",
    "sec body: ⚠️",
    "sec body: ⚠",
    "x/social tape:",
    "holding the lean at neutral pending",
    "per your rule, no beat",
    "2+ headlines + body + tape",
)

_EMPTY_FEED_INSTRUCTION = (
    "Say feed empty once. Do NOT invent a multi-line "
    "'earnings-sanity rule check' checklist. Use SEC/earnings tools "
    "you already have; call get_sec_filing_body only for claims that need it. "
    "X/social is optional. Do not withhold a lean forever solely because "
    "optional streams were not pulled."
)


def articles_from_tool_result(result: Any) -> list[dict[str, Any]]:
    """Unwrap registry/tool get_news payload to a list of article dicts."""
    if not isinstance(result, dict):
        return []
    val = result.get("value") if isinstance(result.get("value"), dict) else result
    if not isinstance(val, dict):
        return []
    arts = val.get("articles") or val.get("news") or val.get("items") or []
    if not isinstance(arts, list):
        return []
    out: list[dict[str, Any]] = []
    for a in arts:
        if not isinstance(a, dict):
            continue
        title = str(a.get("title") or "").strip()
        if not title:
            continue
        out.append(a)
    return out


def format_news_empty_block(ticker: str) -> str:
    """Single empty-feed inject after a real get_news attempt returned zero rows."""
    t = (ticker or "?").strip().upper() or "?"
    return (
        f"[NEWS PREFETCH] {t}: yfinance returned 0 headlines this turn. "
        f"{_EMPTY_FEED_INSTRUCTION}"
    )


def format_news_prefetch_block(ticker: str, articles: list[dict[str, Any]]) -> str:
    """Tool-grounded headline inject for research turns."""
    t = (ticker or "?").strip().upper() or "?"
    clean = articles_from_tool_result({"articles": articles}) if articles else []
    # If caller passed already-clean articles, re-filter titles only
    if not clean and articles:
        for a in articles:
            if isinstance(a, dict) and str(a.get("title") or "").strip():
                clean.append(a)
    if not clean:
        return format_news_empty_block(t)
    lines = [f"[NEWS PREFETCH] {t} — {len(clean)} headlines (tool-grounded):"]
    for a in clean[:6]:
        title = str(a.get("title") or "").strip()
        if not title:
            continue
        pub = str(a.get("publisher") or "").strip()
        when = str(a.get("published") or "").strip()
        extra = " · ".join(x for x in (pub, when) if x)
        lines.append(f"- {title}" + (f" ({extra})" if extra else ""))
    lines.append(
        "Lead with these when the user asked for news. "
        "Do not claim News feed empty. Do not invent beat/miss from headlines alone."
    )
    return "\n".join(lines)


def inject_contains_theater(text: str) -> bool:
    """True if inject text smuggles multi-bullet earnings-sanity scorecards."""
    low = (text or "").lower()
    if any(p in low for p in EARNINGS_SANITY_THEATER):
        return True
    # Bullet scorecard: multiple "❌" / "⚠️" gate lines
    if low.count("❌") + low.count("⚠") >= 2:
        return True
    return False


def should_prefetch_news(*, intent_kind: str, intent_path: str | None) -> bool:
    """Policy: research-style kinds get a forced get_news attempt."""
    kind = (intent_kind or "").lower()
    path = (intent_path or "").lower()
    if kind in {"banter", "scan", "chart"}:
        return False
    if path == "macro_fed":
        return False
    return True
