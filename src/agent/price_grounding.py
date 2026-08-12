"""Same-turn price claim rail for the agent answers.

If the model names a **real ticker** with a **dollar price**, that ticker must
have been touched by a price-bearing tool this turn. Ungrounded dollar claims
get flagged. English prose (FORM 4, AT 63, UP 7%) must never be treated as
ticker-price claims.
"""

from __future__ import annotations

import logging
import re
from typing import Any

log = logging.getLogger("equity_research.agent")

# Tools that prove a price was tool-fetched this turn for their ticker arg.
_PRICE_TOOLS = frozenset(
    {
        "get_ohlcv",
        "get_technicals",
        "dossier_quick",
        "dossier_deep",
        "deep_research",
        "chart",
        "chart_tv",
        "chart_quick",
        "chart_tv_multi",
        "tv_levels",
        "explain_ta",
        "chase_guard",
        "get_full_dossier",
        "compare_tickers",
        "catalyst_pack",
        "get_earnings",
        "position_size",
    }
)

# Tools that ground broad index / mega-ETF tape without a ticker arg.
_INDEX_GROUND_TOOLS = frozenset(
    {
        "index_snapshot",
        "get_macro_context",
        "market_session",
    }
)

_INDEX_TICKERS = frozenset(
    {
        "SPY",
        "QQQ",
        "IWM",
        "DIA",
        "VIX",
        "^GSPC",
        "^IXIC",
        "^RUT",
        "^VIX",
        "^KS11",
        "^KQ11",
        "^N225",
        "EWY",
    }
)

# Extra prose tokens that look like tickers next to numbers (SEC/chart copy).
_PRICE_CLAIM_STOP = frozenset(
    {
        "AT",
        "UP",
        "DOWN",
        "HIGH",
        "LOW",
        "OPEN",
        "OPENS",
        "CLOSE",
        "CLOSES",
        "FORM",
        "FORMS",
        "ITEM",
        "ITEMS",
        "ABOVE",
        "BELOW",
        "NEAR",
        "AROUND",
        "FROM",
        "INTO",
        "OVER",
        "UNDER",
        "ABOUT",
        "LINE",
        "LINES",
        "LEVEL",
        "LEVELS",
        "RANGE",
        "ZONE",
        "FLOOR",
        "CEIL",
        "TOP",
        "BOT",
        "LOSE",
        "GAIN",
        "GAINS",
        "SIT",
        "SITS",
        "OUT",
        "OFF",
        "ON",
        "BY",
        "AS",
        "AN",
        "OR",
        "IF",
        "THEN",
        "VS",
        "PER",
        "PCT",
        "BPS",
        "VOL",
        "RVOL",
        "RSI",
        "EMA",
        "SMA",
        "MACD",
        "ATR",
        "DTE",
        "EPS",
        "PE",
        "PB",
        "SEC",
        "CEO",
        "CFO",
        "CTO",
        "IPO",
        "ETF",
        "USD",
        "CAD",
        "EUR",
        "JAN",
        "FEB",
        "MAR",
        "APR",
        "MAY",
        "JUN",
        "JUL",
        "AUG",
        "SEP",
        "OCT",
        "NOV",
        "DEC",
        "MON",
        "TUE",
        "WED",
        "THU",
        "FRI",
        "SAT",
        "SUN",
        "ALL",
        "AND",
        "THE",
        "OF",
        "IS",
        "IT",
        "TO",
        "IN",
        "FOR",
        "WITH",
        "THIS",
        "THAT",
        "K",
    }
)

# Strict claim shapes only:
#   AAPL @ $214.50 | AAPL at $214.50 | AAPL $214.50 | AAPL @ 214.50
# Bare "WORD 123" without $ is NOT a price claim (FORM 4, UP 7.7, OF 770).
_PRICE_CLAIM_RE = re.compile(
    r"\b([A-Z]{1,5}|\^[A-Z0-9]{1,8})\b"
    r"(?:"
    r"\s*(?:@|at|near|around|~)\s*\$?\s*(\d{1,6}(?:\.\d{1,4})?)"
    r"|"
    r"\s+\$\s*(\d{1,6}(?:\.\d{1,4})?)"
    r")\b",
    re.I,
)


def _is_stop_ticker(token: str) -> bool:
    """True if safe_ticker marks token as a stop word (SEC/TA/single-letter noise)."""
    try:
        from src.agent.safe_ticker import is_stop_ticker

        return is_stop_ticker(token)
    except Exception as e:
        log.debug("safe_ticker stop check skipped: %s", e)
        return False


def _resolve_symbol(sym: str) -> str:
    """Resolve data symbol via safe_ticker, falling back to identity on dependency failure."""
    try:
        from src.agent.safe_ticker import resolve_data_symbol

        return resolve_data_symbol(sym) or sym
    except Exception as e:
        log.debug("safe_ticker resolve skipped: %s", e)
        return sym


def _is_price_claim_token(token: str) -> bool:
    """False for English / SEC / TA words that are not equity tickers."""
    t = (token or "").strip().upper()
    if not t or t.startswith("^"):
        return bool(t)
    if t in _PRICE_CLAIM_STOP:
        return False
    if _is_stop_ticker(t):
        return False
    # Single-letter tokens are almost never intentional price subjects here
    if len(t) == 1:
        return False
    return True


def _args_tickers(entry: dict[str, Any]) -> set[str]:
    args = entry.get("arguments") if isinstance(entry.get("arguments"), dict) else {}
    out: set[str] = set()
    for key in ("ticker", "symbol", "name"):
        raw = args.get(key)
        if isinstance(raw, str) and raw.strip():
            out.add(raw.strip().upper())
    for key in ("tickers", "symbols"):
        raw = args.get(key)
        if isinstance(raw, list):
            for x in raw:
                if isinstance(x, str) and x.strip():
                    out.add(x.strip().upper())
        elif isinstance(raw, str) and raw.strip():
            for part in re.split(r"[\s,;]+", raw):
                if part.strip():
                    out.add(part.strip().upper())
    # Also honor resolved data symbols on the result value
    val = entry.get("value") if isinstance(entry.get("value"), dict) else {}
    for key in ("ticker", "symbol"):
        raw = val.get(key)
        if isinstance(raw, str) and raw.strip():
            out.add(raw.strip().upper())
    return out


def tickers_with_price_from_tools(used_tools: list[dict[str, Any]] | None) -> set[str]:
    """Tickers that had a price-bearing tool call this turn."""
    grounded: set[str] = set()
    for entry in used_tools or []:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("name") or "")
        if name in _INDEX_GROUND_TOOLS:
            grounded |= set(_INDEX_TICKERS)
            continue
        if name not in _PRICE_TOOLS:
            continue
        grounded |= _args_tickers(entry)
    return grounded


def ungrounded_price_claims(
    text: str, used_tools: list[dict[str, Any]] | None
) -> list[tuple[str, str, str]]:
    """Return (ticker, price_str, match) for price claims without tool grounding."""
    if not text:
        return []
    grounded = tickers_with_price_from_tools(used_tools)
    grounded_resolved = {_resolve_symbol(t) for t in grounded} | set(grounded)

    claims: list[tuple[str, str, str]] = []
    for m in _PRICE_CLAIM_RE.finditer(text):
        ticker = m.group(1).upper()
        price = m.group(2) or m.group(3)
        if not price:
            continue
        if not _is_price_claim_token(ticker):
            continue
        # Date fragments: 07-30 style already not matched (hyphen breaks). Skip years-only noise.
        try:
            pv = float(price)
        except ValueError:
            continue
        # Reject pure integers that look like share counts / form numbers when
        # the match used @/at without $ — still allow AAPL at 12.5 and low ints.
        full = m.group(0)
        has_dollar = "$" in full
        # AAPL at 50000 is a share count, not a price claim (handles decimals-none).
        if not has_dollar and pv >= 10_000 and pv == int(pv):
            continue
        resolved = _resolve_symbol(ticker)
        if ticker in grounded_resolved or resolved in grounded_resolved:
            continue
        if ticker in _INDEX_TICKERS and (_INDEX_TICKERS & grounded_resolved):
            continue
        claims.append((ticker, price, m.group(0)))
    return claims


def enforce_price_grounding(
    text: str, used_tools: list[dict[str, Any]] | None
) -> tuple[str, list[tuple[str, str, str]]]:
    """Strip or flag ungrounded price claims. Returns (safe_text, claims)."""
    claims = ungrounded_price_claims(text or "", used_tools)
    if not claims:
        return text or "", []
    safe = text or ""
    for ticker, price, match in claims:
        replacement = f"{ticker} (price not live-pulled this turn)"
        safe = safe.replace(match, replacement, 1)
        safe = re.sub(
            rf"\b{re.escape(ticker)}\b[^\n]{{0,12}}\${re.escape(price)}\b",
            replacement,
            safe,
            count=1,
            flags=re.I,
        )
    return safe, claims
