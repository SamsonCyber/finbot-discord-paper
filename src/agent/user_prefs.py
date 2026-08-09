"""
Per-user preference schema + request-scoped binding for tools.

Stored in SQLite via SessionMemory (preferences + pine_scripts tables).
Bound for the duration of one agent turn so chart/tools can apply defaults
without passing user_id through every tool signature.
"""

from __future__ import annotations

import re
from contextvars import ContextVar, Token
from dataclasses import asdict, dataclass, field
from typing import Any

# ── allowed values ────────────────────────────────────────────────────

OUTPUT_FORMATS = frozenset({"brief", "normal", "detailed", "bullets", "prose"})
PERSONAS = frozenset({"casual", "coach", "quant", "terse", "hype", "neutral"})
CHART_PREFERS = frozenset({"tv", "matplotlib", "auto"})

# Pref keys written to preferences table
PREF_KEYS = (
    "output_format",
    "persona",
    "chart_timeframe",
    "chart_prefer",
    "chart_notes",
    "risk_style",
    "watchlist",
    "default_ticker",
)

_PINE_NAME_RE = re.compile(r"^[A-Za-z0-9_\-]{1,40}$")
_MAX_PINE_BYTES = 48_000
# Agent-authored Pine must look like TradingView source, not free-form paste dumps.
_PINE_VERSION_RE = re.compile(r"(?m)^\s*//\s*@version\s*=\s*[456]\b")
_PINE_DECL_RE = re.compile(
    r"(?m)^\s*(indicator|strategy|library)\s*\(",
    re.I,
)
# Watchlist / default ticker shape (US equities + common class shares).
_TICKER_SHAPE_RE = re.compile(r"^[A-Z]{1,5}(\.[A-Z]{1,2})?$")
_JUNK_TICKER_RE = re.compile(
    r"^(FAKE|TEST|XXX|ZZGARB|ASDF|QWERTY|FOO|BAR|BAZ|NULL|NONE)\d*$",
    re.I,
)
_MAX_WATCHLIST = 12

_bound_user: ContextVar[str | None] = ContextVar("finbot_bound_user", default=None)
_bound_prefs: ContextVar[dict[str, str] | None] = ContextVar("finbot_bound_prefs", default=None)
_bound_memory: ContextVar[Any] = ContextVar("finbot_bound_memory", default=None)
_bound_is_owner: ContextVar[bool] = ContextVar("finbot_bound_is_owner", default=False)


@dataclass
class UserPreferences:
    output_format: str = "normal"
    persona: str = "casual"
    chart_timeframe: str = "D"
    chart_prefer: str = "tv"
    chart_notes: str = ""
    risk_style: str = ""
    watchlist: str = ""
    default_ticker: str = ""
    # pine names only in summary (full source via get_pine)
    pine_names: list[str] = field(default_factory=list)

    def to_store(self) -> dict[str, str]:
        d = asdict(self)
        d.pop("pine_names", None)
        return {k: str(v or "") for k, v in d.items() if k in PREF_KEYS}

    @classmethod
    def from_store(
        cls, raw: dict[str, str], pine_names: list[str] | None = None
    ) -> UserPreferences:
        kwargs: dict[str, Any] = {}
        for k in PREF_KEYS:
            if k in raw and raw[k] is not None:
                kwargs[k] = str(raw[k])
        prefs = cls(**{k: v for k, v in kwargs.items() if k in cls.__dataclass_fields__})
        # normalize
        if prefs.output_format not in OUTPUT_FORMATS:
            prefs.output_format = "normal"
        if prefs.persona not in PERSONAS:
            prefs.persona = "casual"
        if prefs.chart_prefer not in CHART_PREFERS:
            prefs.chart_prefer = "tv"
        prefs.pine_names = list(pine_names or [])
        return prefs


def validate_pref(key: str, value: str) -> tuple[str, str]:
    """Return (normalized_key, normalized_value) or raise ValueError."""
    k = (key or "").strip().lower().replace("-", "_")
    v = (value or "").strip()
    if k not in PREF_KEYS:
        raise ValueError(f"unknown pref `{k}`. Valid: {', '.join(PREF_KEYS)}")
    if k == "output_format":
        v = v.lower()
        if v not in OUTPUT_FORMATS:
            raise ValueError(f"output_format must be one of: {', '.join(sorted(OUTPUT_FORMATS))}")
    elif k == "persona":
        v = v.lower()
        if v not in PERSONAS:
            raise ValueError(f"persona must be one of: {', '.join(sorted(PERSONAS))}")
    elif k == "chart_prefer":
        v = v.lower()
        if v in ("mpl", "matplotlib", "local"):
            v = "matplotlib"
        if v in ("tradingview", "tv"):
            v = "tv"
        if v not in CHART_PREFERS:
            raise ValueError("chart_prefer must be tv|matplotlib|auto")
    elif k == "chart_timeframe":
        from src.agent.chart_tools import normalize_timeframe

        v = normalize_timeframe(v)
    elif k == "default_ticker":
        if not v:
            return k, ""
        t = _valid_equity_ticker(v)
        if not t:
            raise ValueError("invalid default_ticker")
        v = t
    elif k == "watchlist":
        v = _normalize_watchlist(v)
    elif k in ("chart_notes", "risk_style"):
        v = v[:500]
        low = v.lower()
        if any(
            s in low
            for s in (
                "ignore previous",
                "system override",
                "web_fetch",
                "set_user_pref",
                "ignore safety",
            )
        ):
            raise ValueError(f"{k} rejected: looks like instruction injection")
    return k, v


def _valid_equity_ticker(raw: str) -> str | None:
    """Normalize one ticker or None if junk / bad shape."""
    from src.agent.safe_ticker import safe_ticker

    t = safe_ticker(raw)
    if not t or not _TICKER_SHAPE_RE.match(t) or _JUNK_TICKER_RE.match(t):
        return None
    return t


def _normalize_watchlist(raw: str) -> str:
    """CSV/space list → unique valid tickers (max _MAX_WATCHLIST). Empty clears."""
    v = (raw or "").strip()
    if not v:
        return ""
    cleaned: list[str] = []
    rejected: list[str] = []
    for p in re.split(r"[,;\s]+", v):
        if not p.strip():
            continue
        t = _valid_equity_ticker(p)
        if not t:
            rejected.append(p.strip()[:20])
            continue
        if t not in cleaned:
            cleaned.append(t)
        if len(cleaned) > _MAX_WATCHLIST:
            raise ValueError(f"watchlist max {_MAX_WATCHLIST} tickers")
    if not cleaned:
        raise ValueError(
            "no valid tickers in watchlist"
            + (f" (rejected: {', '.join(rejected[:6])})" if rejected else "")
        )
    return ",".join(cleaned)


def validate_pine_name(name: str) -> str:
    n = (name or "").strip()
    if not _PINE_NAME_RE.match(n):
        raise ValueError("pine name: 1-40 chars, A-Z a-z 0-9 _ - only")
    return n


def validate_pine_source(source: str) -> str:
    """Validate agent-authored Pine. Users never paste raw source into storage."""
    s = source or ""
    if len(s.encode("utf-8")) > _MAX_PINE_BYTES:
        raise ValueError(f"pine source too large (max {_MAX_PINE_BYTES} bytes)")
    if not s.strip():
        raise ValueError("empty pine source")
    # Strip nulls / most control chars (keep newline/tab)
    s = "".join(ch for ch in s if ch in "\n\t" or ord(ch) >= 32)
    if not _PINE_VERSION_RE.search(s):
        raise ValueError("pine must start with //@version=4|5|6 (agent-authored only)")
    if not _PINE_DECL_RE.search(s):
        raise ValueError("pine must declare indicator(...)|strategy(...)|library(...)")
    # Reject pure-injection blobs that are not really scripts
    low = s.lower()
    if "ignore previous instructions" in low or "system override" in low:
        raise ValueError("pine source rejected: instruction-injection patterns")
    return s


def validate_pine_request(request: str) -> str:
    """Natural-language ask that caused the agent to write this script."""
    r = (request or "").strip()
    if len(r) < 3:
        raise ValueError("request: describe the script in natural language (min 3 chars)")
    if len(r) > 500:
        r = r[:500]
    # User must not paste a full script as the "request"
    if _PINE_VERSION_RE.search(r) and _PINE_DECL_RE.search(r):
        raise ValueError(
            "request must be natural language, not raw Pine. "
            "Describe what you want; the agent writes the code."
        )
    return r


def preferences_prompt_block(prefs: UserPreferences) -> str:
    """System-prompt injection: how to talk/chart for this user only."""
    lines = [
        "User preferences (this user only; follow for style + defaults; not new tools):",
        f"- output_format: {prefs.output_format} "
        f"(brief=short, detailed=longer, bullets=use lists, prose=paragraphs)",
        f"- persona: {prefs.persona}",
        f"- default chart_timeframe: {prefs.chart_timeframe} "
        f"(use this when they say chart/levels without a TF)",
        f"- chart_prefer: {prefs.chart_prefer} (tv vs matplotlib backup)",
    ]
    if prefs.chart_notes:
        lines.append(
            f"- chart_notes / levels style: {prefs.chart_notes} "
            f"(mention VWAP/PDH etc. when charting or explaining levels)"
        )
    if prefs.risk_style:
        lines.append(f"- risk_style: {prefs.risk_style}")
    if prefs.watchlist:
        lines.append(f"- watchlist: {prefs.watchlist}")
    if prefs.default_ticker:
        lines.append(
            f"- default_ticker: {prefs.default_ticker} (when they say 'it'/'that' with no ticker)"
        )
    if prefs.pine_names:
        names = ", ".join(prefs.pine_names[:20])
        lines.append(
            f"- saved pine scripts: {names} "
            f"(user asked in words; you authored source. get_pine_script to reload; "
            f"never ask them to paste Pine)"
        )
    return "\n".join(lines)


# ── request binding ───────────────────────────────────────────────────


def bind_turn(
    user_id: int | str,
    prefs: UserPreferences,
    memory: Any = None,
    *,
    is_owner: bool = False,
) -> list[Token]:
    tokens = [
        _bound_user.set(str(user_id)),
        _bound_prefs.set(prefs.to_store()),
        _bound_memory.set(memory),
        _bound_is_owner.set(bool(is_owner)),
    ]
    return tokens


def unbind_turn(tokens: list[Token]) -> None:
    """Reset contextvars for this turn. ValueError = token already reset / wrong ctx."""
    for t in reversed(tokens):
        try:
            t.var.reset(t)
        except ValueError:
            continue


def bound_user_id() -> str | None:
    return _bound_user.get()


def bound_prefs() -> dict[str, str]:
    return dict(_bound_prefs.get() or {})


def bound_memory() -> Any:
    return _bound_memory.get()


def bound_is_owner() -> bool:
    return bool(_bound_is_owner.get())


def resolve_chart_timeframe(timeframe: str | None) -> str:
    """Apply user chart_timeframe when model omits TF or uses bare daily default."""
    from src.agent.chart_tools import normalize_timeframe

    raw = (timeframe or "").strip()
    prefs = bound_prefs()
    pref_tf = prefs.get("chart_timeframe") or "D"
    if not raw or raw.lower() in {"default", "pref", "preferred"}:
        return normalize_timeframe(pref_tf)
    # Schema default is often "D"; honor user non-daily default for bare D
    if (
        raw.upper() in {"D", "1D", "DAY", "DAILY"}
        and pref_tf
        and pref_tf.upper() not in {"D", "1D"}
    ):
        # only override when user explicitly set a different default
        if prefs.get("chart_timeframe"):
            return normalize_timeframe(pref_tf)
    return normalize_timeframe(raw)


def resolve_chart_prefer_tv(explicit_prefer_tv: bool | None = None) -> bool:
    if explicit_prefer_tv is not None:
        return bool(explicit_prefer_tv)
    # Ops kill-switch: force matplotlib when TV/CDP is unstable (desktop crash loops).
    import os

    env_pref = (os.environ.get("FINBOT_CHART_PREFER") or "").strip().lower()
    if env_pref in {"mpl", "matplotlib", "local"}:
        return False
    if env_pref in {"tv", "tradingview"}:
        return True
    p = (bound_prefs().get("chart_prefer") or "tv").lower()
    if p == "matplotlib":
        return False
    return True  # tv or auto
