"""Scope-first subject resolution for conversational turns.

First principles (why this exists):
  1. User speech is ambiguous. Subject is a *scope* problem (market vs name),
     not an English denylist problem.
  2. High-precision extract may claim a name; free English must not invent one.
  3. Sticky is a continuation hypothesis for *name-level* discourse only.
     Market-wide asks never inherit sticky (even if memory is poisoned).
  4. Constant STOP-list patches are process waste. Put binding rules here once.
  5. When rules cannot decide, one optional LLM adjudicator returns the same
     SubjectResolution schema (still a single entry point: resolve_subject).

Downstream (intent, sticky_policy) must call resolve_subject rather than
inventing ad-hoc sticky inject paths.
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass
from typing import Any, Callable, Literal

from src.agent.safe_ticker import (
    extract_company_tickers,
    extract_tickers,
    is_hard_stop_ticker,
    is_stop_ticker,
    normalize_user_text,
    safe_ticker,
)

log = logging.getLogger("equity_research.subject_resolve")

Scope = Literal["banter", "market", "macro", "name", "none"]
_VALID_SCOPES = frozenset({"banter", "market", "macro", "name", "none"})

# Injected for tests; production uses GrokClient.simple_chat when unset.
AdjudicatorFn = Callable[[str, str | None], str | None]
_adjudicator_fn: AdjudicatorFn | None = None
_adjudicator_calls = 0


def set_adjudicator_fn(fn: AdjudicatorFn | None) -> None:
    """Test hook: inject a fake adjudicator (returns raw JSON string or None)."""
    global _adjudicator_fn
    _adjudicator_fn = fn


def reset_adjudicator_stats() -> None:
    global _adjudicator_calls
    _adjudicator_calls = 0


def adjudicator_call_count() -> int:
    return _adjudicator_calls


def adjudicator_enabled() -> bool:
    raw = (os.environ.get("FINBOT_SUBJECT_ADJUDICATOR") or "1").strip().lower()
    return raw not in {"0", "false", "off", "no", "disabled", "none"}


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

# Anaphora / continuation: bind sticky only when discourse is clearly name-level.
# Bare "this/that" alone is too broad ("after that print" is not sticky bind).
_ANAPHORA_RE = re.compile(
    r"(?ix)\b("
    r"it|its|it'?s|"
    r"the\s+(name|one|ticker|same)|"
    r"same\s+(one|name|ticker)|"
    r"(?:this|that)\s+(one|name|ticker)|"
    r"is\s+(it|this|that)|why\s+is\s+it|"
    r"overbought|oversold|extended|stretched"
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

# Name-level TA continuation with sticky (not market "whats oversold rn")
_SHORT_TA_RE = re.compile(
    r"(?ix)("
    r"^(overbought|oversold|extended|rsi|levels?|volume|support|resistance|"
    r"update|thoughts?|still|again)\b|"
    r"what(?:'s|\s+is)\s+(the\s+)?(rsi|macd|volume|level|levels)\b|"
    r"\b(rsi|macd)\b|"
    r"(yeah|yep|ok|okay|but).{0,20}\b(volume|rsi|levels?)\b"
    r")"
)

_ADJ_SYSTEM = (
    "You classify the SUBJECT of a trading chat message. "
    "Reply with JSON only, no markdown:\n"
    '{"scope":"banter|market|macro|name|none","tickers":[],"sticky_bound":false,"reason":"..."}\n'
    "Rules:\n"
    "- market = screen/sleeve/universe ask (whats oversold rn, scanners, top gainers). "
    "Never sticky_bound for market/macro/banter.\n"
    "- name = one or more specific tickers; tickers must be real US symbols (AAPL, NVDA), "
    "never English (ITS, LOOKS, RSI as a word).\n"
    "- sticky_bound true only when continuing the sticky name via pronouns/it/this/short TA "
    "and sticky is a real equity.\n"
    "- none when unclear and no safe name.\n"
    "- Prefer market over inventing a name from English."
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


def _scrub_ticker_list(raw_tickers: Any, *, max_n: int = 4) -> list[str]:
    out: list[str] = []
    if not isinstance(raw_tickers, (list, tuple)):
        return out
    for item in raw_tickers:
        t = safe_ticker(str(item or ""))
        if not t or is_stop_ticker(t) or is_hard_stop_ticker(t):
            continue
        if t not in out:
            out.append(t)
        if len(out) >= max_n:
            break
    return out


def sanitize_resolution(
    scope: str,
    tickers: Any,
    sticky_bound: bool,
    reason: str,
    *,
    sticky: str | None = None,
) -> SubjectResolution:
    """Hard post-filters for any resolution (rules or LLM). Pure / unit-testable."""
    sc: Scope = scope if scope in _VALID_SCOPES else "none"  # type: ignore[assignment]
    cleaned = tuple(_scrub_ticker_list(tickers))
    bound = bool(sticky_bound)

    if sc in ("market", "macro", "banter"):
        bound = False
        if sc == "market":
            cleaned = ()  # universe ask never carries a subject ticker
        elif sc == "banter":
            cleaned = ()
    if sc == "name":
        if bound:
            if sticky:
                cleaned = (sticky,) + tuple(t for t in cleaned if t != sticky)
            elif not cleaned:
                # Cannot bind sticky without a valid sticky symbol
                bound = False
                sc = "none"
        if not cleaned and not bound:
            sc = "none"
    if sc == "none":
        bound = False
        cleaned = ()

    return SubjectResolution(sc, cleaned, bound, (reason or "sanitized")[:120])


def parse_adjudicator_payload(
    text: str | None,
    *,
    sticky: str | None = None,
) -> SubjectResolution | None:
    """Parse LLM JSON into SubjectResolution. None if unusable. Pure."""
    if not text or not str(text).strip():
        return None
    raw = str(text).strip()
    # Strip optional markdown fences
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.I)
        raw = re.sub(r"\s*```$", "", raw)
    # First JSON object in the string
    m = re.search(r"\{[^{}]*\}", raw, re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None
    scope = str(obj.get("scope") or "").strip().lower()
    if scope not in _VALID_SCOPES:
        return None
    return sanitize_resolution(
        scope,
        obj.get("tickers") or [],
        bool(obj.get("sticky_bound")),
        f"llm_adjudicate:{obj.get('reason') or scope}",
        sticky=sticky,
    )


def needs_adjudicator(
    raw: str,
    *,
    sticky: str | None,
    rule: SubjectResolution,
) -> bool:
    """True when deterministic rules returned none and discourse is still unclear."""
    if rule.scope != "none":
        return False
    if not raw or len(raw.strip()) < 3:
        return False
    if _BANTER_RE.match(raw):
        return False
    # Sticky present → model may decide name vs market vs none
    if sticky:
        return True
    # No sticky: only longer non-trivial messages (avoid cost on "ok"/"hm")
    if len(raw.strip()) >= 12:
        return True
    return False


def _default_llm_adjudicate(user_text: str, sticky: str | None) -> str | None:
    """Live cheap completion via GrokClient.simple_chat."""
    try:
        from src.agent.grok_client import GrokClient

        client = GrokClient(timeout=12.0, max_retries=1)
        user = (
            f"message: {user_text!r}\n"
            f"sticky_ticker: {sticky or 'null'}\n"
            "Classify subject JSON:"
        )
        return client.simple_chat(
            _ADJ_SYSTEM,
            user,
            temperature=0.0,
            max_tokens=120,
        )
    except Exception as e:
        log.debug("subject adjudicator LLM unavailable: %s", e)
        return None


def adjudicate_subject(
    text: str,
    *,
    sticky: str | None = None,
) -> SubjectResolution | None:
    """Call LLM (or inject) and map to SubjectResolution. None on failure."""
    global _adjudicator_calls
    _adjudicator_calls += 1
    fn = _adjudicator_fn or _default_llm_adjudicate
    try:
        raw_out = fn(text, sticky)
    except Exception as e:
        log.debug("adjudicator fn raised: %s", e)
        return None
    return parse_adjudicator_payload(raw_out, sticky=sticky)


def _rules_resolve(raw: str, sticky: str | None) -> SubjectResolution:
    """Deterministic high-confidence path only."""
    if not raw or _BANTER_RE.match(raw):
        return SubjectResolution("banter", (), False, "banter")

    explicit = tuple(_clean_tickers(raw))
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

    if sticky and _ANAPHORA_RE.search(raw):
        return SubjectResolution(
            "name",
            (sticky,),
            True,
            "sticky_anaphora",
        )

    if sticky and len(raw) <= 48 and _SHORT_TA_RE.search(raw):
        return SubjectResolution(
            "name",
            (sticky,),
            True,
            "sticky_short_ta",
        )

    return SubjectResolution("none", (), False, "no_subject")


def resolve_subject(
    text: str,
    *,
    active_ticker: str | None = None,
    allow_llm: bool | None = None,
) -> SubjectResolution:
    """Resolve discourse scope and subject tickers for one turn.

    Single public entry point. High-confidence rules first; optional LLM
    adjudicator only when rules return none and discourse is ambiguous.
    """
    raw = normalize_user_text(text or "").strip()
    sticky = _valid_sticky(active_ticker)
    rule = _rules_resolve(raw, sticky)

    use_llm = adjudicator_enabled() if allow_llm is None else bool(allow_llm)
    if use_llm and needs_adjudicator(raw, sticky=sticky, rule=rule):
        adj = adjudicate_subject(raw, sticky=sticky)
        if adj is not None:
            return adj
        # Safe fallback: never invent name from English; never bind poisoned sticky
        return SubjectResolution(
            "none",
            (),
            False,
            "adjudicator_fallback_none",
        )

    return rule
