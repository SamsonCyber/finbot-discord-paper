"""Claim audit: check free-text claims against EDGAR body excerpt.

Deterministic keyword / phrase presence. Does not call an LLM.
"""

from __future__ import annotations

import re
from typing import Any

from src.agent.edgar_body import fetch_filing_body


def _normalize(s: str) -> str:
    t = (s or "").lower()
    t = re.sub(r"[^\w\s.%$-]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def _money_tokens(claim: str) -> list[str]:
    """Extract $ and plain large-number tokens for soft match."""
    out: list[str] = []
    for m in re.finditer(r"\$?\s*([\d,]+(?:\.\d+)?)\s*([mb]illion|bn|m|b)?", claim, re.I):
        num = m.group(1).replace(",", "")
        unit = (m.group(2) or "").lower()
        out.append(num)
        if unit:
            out.append(unit[:3])
    return out


def _phrases(claim: str) -> list[str]:
    """Significant tokens / short n-grams from the claim."""
    norm = _normalize(claim)
    stop = {
        "the",
        "a",
        "an",
        "and",
        "or",
        "of",
        "to",
        "in",
        "on",
        "for",
        "with",
        "is",
        "are",
        "was",
        "were",
        "be",
        "as",
        "by",
        "at",
        "from",
        "that",
        "this",
        "it",
        "its",
        "has",
        "have",
        "will",
        "would",
        "could",
        "may",
        "about",
        "than",
        "into",
        "via",
        "per",
        "vs",
        "said",
        "says",
    }
    words = [w for w in norm.split() if len(w) > 2 and w not in stop]
    phrases: list[str] = []
    # multi-word windows
    for n in (3, 2):
        for i in range(len(words) - n + 1):
            phrases.append(" ".join(words[i : i + n]))
    phrases.extend(words)
    # de-dupe preserve order
    seen = set()
    out: list[str] = []
    for p in phrases:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out[:40]


def audit_claim_against_text(
    claim: str,
    body_text: str,
    *,
    min_hits: int = 2,
) -> dict[str, Any]:
    """
    Score how well claim tokens appear in body.

    verdict:
      SUPPORTED - enough distinctive phrases present
      PARTIAL - some overlap
      NOT_FOUND - little/no overlap
      EMPTY - missing inputs
    """
    claim = (claim or "").strip()
    body = (body_text or "").strip()
    if not claim:
        return {
            "verdict": "EMPTY",
            "reliability": "UNSURE",
            "hits": [],
            "misses": [],
            "score": 0.0,
            "note": "empty claim",
        }
    if not body:
        return {
            "verdict": "EMPTY",
            "reliability": "UNSURE",
            "hits": [],
            "misses": [],
            "score": 0.0,
            "note": "empty body",
        }

    body_n = _normalize(body)
    phrases = _phrases(claim)
    hits: list[str] = []
    misses: list[str] = []
    for p in phrases:
        if p in body_n:
            hits.append(p)
        else:
            misses.append(p)

    # money soft match
    money_hits = 0
    for tok in _money_tokens(claim):
        if tok and tok.lower() in body_n:
            money_hits += 1
            if tok not in hits:
                hits.append(tok)

    if not phrases:
        score = 0.0
    else:
        score = len(hits) / max(len(phrases), 1)
        if money_hits:
            score = min(1.0, score + 0.1 * money_hits)

    if len(hits) >= max(min_hits, 3) or score >= 0.35:
        verdict = "SUPPORTED"
        reliability = "PROBABLE"
    elif len(hits) >= 1 or score >= 0.12:
        verdict = "PARTIAL"
        reliability = "PROBABLE"
    else:
        verdict = "NOT_FOUND"
        reliability = "UNSURE"

    return {
        "verdict": verdict,
        "reliability": reliability,
        "score": round(score, 3),
        "hits": hits[:15],
        "misses": misses[:15],
        "hit_count": len(hits),
        "phrase_count": len(phrases),
        "note": (
            "Deterministic phrase match against EDGAR excerpt. "
            "SUPPORTED means language overlap, not legal certainty."
        ),
    }


def audit_claim(
    claim: str,
    *,
    filing_url: str = "",
    body_text: str = "",
    max_chars: int = 12_000,
) -> dict[str, Any]:
    """Audit claim using provided body or by fetching filing_url."""
    body = body_text or ""
    fetch_meta: dict[str, Any] | None = None
    if not body and filing_url:
        fetch_meta = fetch_filing_body(filing_url, max_chars=max_chars)
        if not fetch_meta.get("ok"):
            return {
                "claim": claim[:500],
                "verdict": "EMPTY",
                "reliability": "UNSURE",
                "error": fetch_meta.get("error"),
                "url": filing_url,
            }
        body = fetch_meta.get("text") or ""

    result = audit_claim_against_text(claim, body)
    out: dict[str, Any] = {
        "claim": claim[:500],
        **result,
        "body_chars": len(body),
    }
    if filing_url:
        out["url"] = filing_url
    if fetch_meta:
        out["filing_fetch"] = {
            k: fetch_meta.get(k) for k in ("ok", "truncated", "chars", "as_of", "url")
        }
    return out
