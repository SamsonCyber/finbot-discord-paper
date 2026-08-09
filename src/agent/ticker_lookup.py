"""Resolve symbols before sticky write or identity claims.

Never claim "non-ticker" / "no data" / company name without a lookup.
"""

from __future__ import annotations

import logging
import time
from typing import Any

log = logging.getLogger("equity_research.ticker_lookup")

# Short process cache so sticky + prefetch do not double-hit yfinance
_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_CACHE_TTL_S = 120.0
_CACHE_MAX = 128


def lookup_ticker(symbol: str, *, force: bool = False) -> dict[str, Any]:
    """Return whether a symbol resolves to live market data.

    Shape:
      ok: bool
      ticker: str
      price: float | None
      change_pct: float | None
      name: str | None
      reason: str | None  (when not ok)
      source: str
    """
    from src.agent.safe_ticker import is_stop_ticker, safe_ticker

    t = safe_ticker(symbol or "")
    if not t:
        return {
            "ok": False,
            "ticker": "",
            "price": None,
            "change_pct": None,
            "name": None,
            "reason": "empty",
            "source": "safe_ticker",
        }
    if is_stop_ticker(t):
        return {
            "ok": False,
            "ticker": t,
            "price": None,
            "change_pct": None,
            "name": None,
            "reason": "stop_word",
            "source": "safe_ticker",
        }

    now = time.time()
    if not force:
        hit = _CACHE.get(t)
        if hit is not None and hit[0] > now:
            return dict(hit[1])

    out: dict[str, Any] = {
        "ok": False,
        "ticker": t,
        "price": None,
        "change_pct": None,
        "name": None,
        "reason": None,
        "source": "yfinance",
    }
    try:
        from src.analysis.toolkit import get_ohlcv

        data = get_ohlcv(t, period="5d", interval="1d")
        if not isinstance(data, dict):
            out["reason"] = "bad_payload"
        elif data.get("error"):
            out["reason"] = str(data.get("error"))
        else:
            px = data.get("current_price")
            if px is None:
                out["reason"] = "no_price"
            else:
                out["ok"] = True
                out["price"] = float(px)
                ch = data.get("change_pct")
                if ch is not None:
                    try:
                        out["change_pct"] = float(ch)
                    except (TypeError, ValueError):
                        pass
                # Optional company name from info cache (cheap if already warm)
                try:
                    from src.analysis.toolkit import _get_ticker_info

                    info = _get_ticker_info(t) or {}
                    name = info.get("longName") or info.get("shortName")
                    if name:
                        out["name"] = str(name)[:120]
                except Exception:
                    pass
                out["reason"] = None
    except Exception as e:
        out["reason"] = f"{type(e).__name__}: {e}"
        out["source"] = "error"
        log.debug("lookup_ticker %s failed: %s", t, e)

    _CACHE[t] = (now + _CACHE_TTL_S, dict(out))
    while len(_CACHE) > _CACHE_MAX:
        victim = min(_CACHE, key=lambda k: _CACHE[k][0])
        _CACHE.pop(victim, None)
    return out


# When these symbols resolve ok, training-data "still private" claims are forbidden.
# Keys = safe ticker. Value = one-line listing fact for the model.
_LISTING_FACTS: dict[str, str] = {
    "SPCX": (
        "SPCX is the public NASDAQ listing for SpaceX / Space Exploration Technologies Corp. "
        "LISTED=true. Never open with 'SpaceX is private' / 'no ticker' / 'no EDGAR'. "
        "For earnings-style asks: use catalyst_pack, 8-K/10-Q filings, and live tape on SPCX "
        "(not RKLB/RDW proxies, and not a private-company lecture)."
    ),
}


def format_lookup_block(lookups: list[dict[str, Any]]) -> str:
    """System/user inject: model must ground claims on this block.

    Framed as LIVE MARKET CHECK FIRST so the model does not invent
    private/public from training before quoting tools.
    """
    if not lookups:
        return ""
    lines = [
        "[LIVE MARKET CHECK FIRST - tool result, data plane]",
        "This turn already checked live market data (quote path; charts use TV first when charting).",
        "Rules:",
        "- Live quote wins over training memory for listed/private status.",
        "- If ok=true LISTED=true: company is public for this product. Do NOT say private/pre-IPO/no ticker.",
        "- If ok=false: say lookup failed / no quote. Do NOT invent a company.",
        "- Never invent hard prices outside this block / same-turn tools.",
        "- Lead with the live symbol and price. No private-company lecture first.",
    ]
    listing_extra: list[str] = []
    any_listed = False
    for u in lookups:
        t = (u.get("ticker") or "?").upper()
        if u.get("ok"):
            any_listed = True
            bits = [f"{t}: ok=true LISTED=true live_quote=true"]
            if u.get("price") is not None:
                bits.append(f"price={u['price']}")
            if u.get("change_pct") is not None:
                bits.append(f"change_pct={u['change_pct']}")
            if u.get("name"):
                bits.append(f"name={u['name']}")
            lines.append(" | ".join(bits))
            fact = _LISTING_FACTS.get(t)
            if fact:
                listing_extra.append(f"LISTING FACT ({t}): {fact}")
        else:
            lines.append(
                f"{t}: ok=false reason={u.get('reason') or 'unresolved'} "
                f"source={u.get('source') or '?'}"
            )
    if listing_extra:
        lines.append("[LISTING FACTS - mandatory]")
        lines.extend(listing_extra)
    if any_listed:
        lines.append(
            "ANSWER SHAPE: open with TICKER @ price from this block (or chart). "
            "Forbidden openers: 'is private', 'no public ticker', 'no EDGAR', "
            "'no quarterly report because private'. "
            "SpaceX + SPCX listed => treat as public SPCX."
        )
    return "\n".join(lines)


def clear_lookup_cache() -> None:
    """Test helper."""
    _CACHE.clear()
