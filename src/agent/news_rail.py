"""News hardening rail: pure formatters for prefetch inject + attempt policy.

Keeps empty-feed vs tool-grounded headlines deterministic so tests can assert
theater strings never appear, and real titles always ship in the inject block.
"""
from __future__ import annotations

import re
from typing import Any

# Multi-bullet empty-news theater (user-facing checklist scorecards).
# "Do NOT invent earnings-sanity..." ban language in inject is allowed.
EARNINGS_SANITY_THEATER = (
    "news feed: ❌",
    "news feed: x",
    "sec body: ⚠️",
    "sec body: ⚠",
    "sec body: 0 of",
    "bodies audited",
    "0 of 4 bodies",
    "all [probable]",
    "x/social tape:",
    "supergrok oauth offline",
    "supergrok oauth missing",
    "x still offline",
    "same as 6 turns ago",
    "infra issue, not signal",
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


def should_prefetch_x(
    *,
    intent_kind: str,
    intent_path: str | None,
    user_text: str = "",
) -> bool:
    """Research / social-ish turns get a forced x_search_ticker attempt."""
    kind = (intent_kind or "").lower()
    path = (intent_path or "").lower()
    if kind in {"banter", "scan", "chart"}:
        return False
    if path == "macro_fed":
        return False
    # Always for deep/report/research; also when user mentions social/X
    if kind in {"deep", "report", "research", "memory", "casual"}:
        return True
    low = (user_text or "").lower()
    if any(
        w in low
        for w in (
            " on x",
            "twitter",
            "social",
            "what are people saying",
            "sentiment",
            "tape",
            "reddit",
        )
    ):
        return True
    return False


def format_sec_body_prefetch_block(
    ticker: str,
    *,
    form: str,
    filed: str,
    url: str,
    body: dict[str, Any],
    summary: str = "",
) -> str:
    """Inject Item-focused EDGAR body so the model cannot invent '0 of N audited'."""
    t = (ticker or "?").strip().upper() or "?"
    form_s = (form or "8-K").strip()
    filed_s = (filed or "?").strip()
    url_s = (url or "").strip()
    b = body if isinstance(body, dict) else {}
    text = str(b.get("text") or "").strip()
    items = b.get("items_in_excerpt") or b.get("items") or []
    if not isinstance(items, list):
        items = []
    item_s = ", ".join(str(x) for x in items[:8]) if items else "none detected"
    if not b.get("ok") or not text:
        err = str(b.get("error") or "empty body")
        return (
            f"[SEC BODY PREFETCH] {t} {form_s} {filed_s}: body pull failed ({err[:120]}). "
            f"Do NOT invent 'SEC body: 0 of N audited' scorecards. "
            f"Cite listing metadata only, or retry get_sec_filing_body."
        )
    # Compact excerpt for the model (not the full 12k dump)
    clip = re.sub(r"\s+", " ", text)[:900]
    link = f"[{form_s} {filed_s}]({url_s})" if url_s else f"{form_s} {filed_s}"
    sum_s = (summary or "").strip()
    head = f"[SEC BODY PREFETCH] {t} — body pulled this turn (tool-grounded)."
    lines = [
        head,
        f"Filing: {link}" + (f" — {sum_s}" if sum_s else ""),
        f"Items in excerpt: {item_s}. chars={b.get('chars')}. reliability={b.get('reliability')}.",
        f"Excerpt: {clip}",
        (
            "Body text is available this turn. Do NOT invent an empty SEC-body audit scorecard. "
            "Quote or paraphrase this excerpt for body-level claims; tag interpretation PROBABLE. "
            "Call get_sec_filing_body again only if you need a different form/item."
        ),
    ]
    return "\n".join(lines)


def format_x_prefetch_block(ticker: str, tool_result: Any) -> str:
    """Tool-grounded X/social inject. Never invent OAuth status."""
    t = (ticker or "?").strip().upper() or "?"
    res = tool_result if isinstance(tool_result, dict) else {}
    val = res.get("value") if isinstance(res.get("value"), dict) else res
    if not isinstance(val, dict):
        val = {}
    err = str(res.get("error") or val.get("error") or "").strip()
    ok = bool(val.get("ok")) and not err
    posts = val.get("posts") or val.get("items") or []
    if not isinstance(posts, list):
        posts = []
    backend = str(val.get("backend") or res.get("source") or "?")
    token_src = str(val.get("token_source") or "")

    if ok and posts:
        lines = [
            f"[X PREFETCH] {t} — ONLINE backend={backend} posts={len(posts)} "
            f"{('token=' + token_src) if token_src else ''}".strip(),
        ]
        for p in posts[:5]:
            if not isinstance(p, dict):
                continue
            user = str(p.get("username") or p.get("user") or "?").lstrip("@")
            text = str(p.get("text") or "").replace("\n", " ").strip()
            if not text:
                continue
            if len(text) > 160:
                text = text[:157] + "..."
            lines.append(f"- @{user}: {text}")
        lines.append(
            "SuperGrok/X is LIVE this turn (tool-grounded). "
            "Do NOT claim SuperGrok OAuth offline / missing / same-as-N-turns-ago. "
            "If you discuss social, use these posts or call x_search again."
        )
        return "\n".join(lines)

    # Failed or empty
    reason = err or ("empty posts backend=" + backend if ok else "unavailable")
    return (
        f"[X PREFETCH] {t} — pull this turn: {reason[:180]}. "
        f"backend={backend}. "
        "State only this-turn tool result. "
        "Do not invent SuperGrok OAuth offline from memory of older turns. "
        "X/social is optional for lean; do not withhold solely for empty tape."
    )
