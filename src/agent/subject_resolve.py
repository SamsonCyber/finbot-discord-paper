"""Scope-first subject resolution for conversational turns.

First principles (why this exists):
  1. User speech is ambiguous. Subject is a *scope* problem (market vs name),
     not an English denylist problem.
  2. High-precision extract may claim a name; free English must not invent one.
  3. Sticky is a continuation hypothesis for *name-level* discourse only.
     Market-wide asks never inherit sticky (even if memory is poisoned).
  4. Constant STOP-list patches are process waste. Put binding rules here once.

Downstream (intent, sticky_policy) must call resolve_subject rather than
inventing ad-hoc sticky inject paths.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from src.agent.safe_ticker import (
    extract_company_tickers,
    extract_tickers,
    is_hard_stop_ticker,
    is_stop_ticker,
    normalize_user_text,
    safe_ticker,
)

Scope = Literal["banter", "market", "macro", "name", "none"]


@dataclass(frozen=True)
class SubjectResolution:
    """Resolved discourse subject for one user turn."""

    scope: Scope
    tickers: tuple[str, ...]
    sticky_bound: bool
    reason: str

    @property
    def primary(self) -> str | None:
        return self.tickers[0] if self.tickers else None


# Market-universe discourse: screens, sleeves, "what's oversold rn"
# (not single-name "is AAPL oversold").
_MARKET_SCOPE_RE = re.compile(
    r"(?ix)\b("
    r"run\s+(a\s+)?scan|market\s+scan|scan\s+the\s+market|screen\s+the\s+market|"
    r"screener|screeners|scanners?|scans?\b|"
    r"volume\s+surge|unusual\s+volume|"
    r"find\s+(me\s+)?(oversold|overbought|movers|gappers?|squeeze)|"
    r"what'?s\s+(oversold|overbought)\b|"
    r"whats\s+(oversold|overbought)\b|"
    r"what\s+is\s+(oversold|overbought)\b|"
    r"(?:any|show|list|screen|scan)\s+(?:\w+\s+){0,3}(oversold|overbought)\b|"
    r"(oversold|overbought)\s+(rn|right\s+now|now|today|names?|stocks?|setups?|candidates?)\b|"
    r"(names?|stocks?|tickers?)\s+(that\s+are\s+)?(oversold|overbought)\b|"
    r"what'?s\s+(moving|surging)|top\s+(gainers|losers)|"
    r"gap\s*ups?|gap\s*downs?|short\s+squeeze\s+candidates|"
    r"scan\s+for|preset\s+scan|custom\s+scan|"
    r"what\s+(scanners?|scans?|screens?|presets?)\b|"
    r"which\s+(scanners?|scans?|screens?|presets?)\b"
    r")\b"
)

# Anaphora / continuation: bind sticky only when discourse is name-level.
_ANAPHORA_RE = re.compile(
    r"(?ix)\b("
    r"it|its|it'?s|this|that|the\s+(name|one|ticker|same)|"
    r"same\s+(one|name|ticker)|still|again|update|levels?|rsi|macd|"
    r"overbought|oversold|extended|stretched|volume|support|resistance|"
    r"why\s+is\s+it|is\s+it|is\s+this|is\s+that"
    r")\b"
)

_BANTER_RE = re.compile(
    r"^(?:"
    r"gm|gn|good\s+morning|good\s+night|good\s+evening|"
    r"hey(?:\s+(?:there|man|dude|bro|y'?all|friend))?|"
    r"hi(?:\s+(?:there|man|dude|bro))?|"
    r"hello(?:\s+(?:there|man|dude|bro|friend))?|"
    r"howdy|yo|sup|what'?s\s+up|whats\s+up|"
    r"thanks|thank\s+you|ty|thx|"
    r"lol|lmao|nice|cool|ok|okay|k|np|yep|yeah|yup|naw|nah|bruh|gg|"
    r"bye|later|cya|ping|test"
    r")[.!?,…\s]*$",
    re.I,
)

_MACRO_RE = re.compile(
    r"(?ix)\b("
    r"fed|fomc|rate\s+cut|rate\s+hike|cpi|gdp|macro|treasury|yields?"
    r")\b"
)


def _clean_tickers(raw: str) -> list[str]:
    found: list[str] = []
    for t in extract_tickers(raw, max_n=6):
        if t and not is_hard_stop_ticker(t) and not is_stop_ticker(t) and t not in found:
            found.append(t)
    try:
        for ct in extract_company_tickers(raw, max_n=4):
            if (
                ct
                and not is_hard_stop_ticker(ct)
                and not is_stop_ticker(ct)
                and ct not in found
            ):
                found.append(ct)
            if len(found) >= 6:
                break
    except Exception:
        pass
    return found


def _valid_sticky(active: str | None) -> str | None:
    cand = safe_ticker(active or "")
    if not cand or is_stop_ticker(cand) or is_hard_stop_ticker(cand):
        return None
    return cand


def resolve_subject(
    text: str,
    *,
    active_ticker: str | None = None,
) -> SubjectResolution:
    """Resolve discourse scope and subject tickers for one turn.

    Order (scope first):
      1. banter → no subject
      2. high-precision extract → name (explicit), no sticky bind
      3. market-universe discourse → market, never sticky
      4. macro without name → macro
      5. sticky bind only if name-level continuation (anaphora / property ask)
      6. else none
    """
    raw = normalize_user_text(text or "").strip()
    if not raw or _BANTER_RE.match(raw):
        return SubjectResolution("banter", (), False, "banter")

    explicit = tuple(_clean_tickers(raw))
    sticky = _valid_sticky(active_ticker)

    if explicit:
        return SubjectResolution(
            "name",
            explicit,
            False,
            "high_precision_extract",
        )

    if _MARKET_SCOPE_RE.search(raw):
        return SubjectResolution(
            "market",
            (),
            False,
            "market_universe_no_sticky",
        )

    if _MACRO_RE.search(raw) and not sticky:
        return SubjectResolution("macro", (), False, "macro_no_name")

    # Name-level continuation: bind sticky only when discourse is about a name
    if sticky and _ANAPHORA_RE.search(raw):
        return SubjectResolution(
            "name",
            (sticky,),
            True,
            "sticky_anaphora",
        )

    # Very short name-property asks with sticky ("overbought?", "levels?")
    if sticky and len(raw) <= 24 and _ANAPHORA_RE.search(raw):
        return SubjectResolution(
            "name",
            (sticky,),
            True,
            "sticky_short_property",
        )

    if sticky and len(raw) <= 48 and re.search(
        r"(?ix)^(overbought|oversold|extended|rsi|levels?|volume|support|resistance|"
        r"update|thoughts?|still|again)\b",
        raw,
    ):
        return SubjectResolution(
            "name",
            (sticky,),
            True,
            "sticky_short_ta",
        )

    return SubjectResolution("none", (), False, "no_subject")
