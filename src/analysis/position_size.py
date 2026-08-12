"""Position size / 1R helpers from entry, invalidation, and risk %.

No demo stops. Invalidation and entry must come from caller (levels / thesis).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any


def _f(x: Any) -> float | None:
    try:
        if x is None or x == "":
            return None
        v = float(x)
        if v != v:
            return None
        return v
    except (TypeError, ValueError):
        return None


def resolve_invalidation_from_levels(
    levels: Mapping[str, Any] | None,
    *,
    side: str = "long",
    entry: float | None = None,
) -> dict[str, Any]:
    """Pick invalidation from a levels-style structure.

    Prefer explicit ``invalidation`` / ``invalidation_price``. Else for long:
    nearest support below entry; for short: nearest resistance above entry.
    """
    if not isinstance(levels, Mapping):
        return {"invalidation": None, "source": None, "error": "no_levels"}

    for key in ("invalidation", "invalidation_price", "inv"):
        v = _f(levels.get(key))
        if v is not None and v > 0:
            return {"invalidation": v, "source": key, "error": None}

    side_l = (side or "long").lower()
    entry_f = _f(entry) or _f(levels.get("price") or levels.get("last") or levels.get("current_price"))

    supports = levels.get("supports") or levels.get("support_levels") or []
    resists = levels.get("resistances") or levels.get("resistance_levels") or []
    if not isinstance(supports, Sequence):
        supports = []
    if not isinstance(resists, Sequence):
        resists = []

    if side_l in ("short", "sell", "bear"):
        candidates = [_f(x) for x in resists]
        candidates = [c for c in candidates if c is not None and c > 0]
        if entry_f is not None:
            above = [c for c in candidates if c > entry_f]
            pick = min(above) if above else (min(candidates) if candidates else None)
        else:
            pick = min(candidates) if candidates else None
        src = "nearest_resistance"
    else:
        candidates = [_f(x) for x in supports]
        candidates = [c for c in candidates if c is not None and c > 0]
        if entry_f is not None:
            below = [c for c in candidates if c < entry_f]
            pick = max(below) if below else (max(candidates) if candidates else None)
        else:
            pick = max(candidates) if candidates else None
        src = "nearest_support"

    if pick is None:
        return {"invalidation": None, "source": None, "error": "no_invalidation_in_levels"}
    return {"invalidation": pick, "source": src, "error": None}


def compute_position_size(
    *,
    entry: float,
    invalidation: float,
    risk_pct: float,
    account_equity: float,
    side: str = "long",
) -> dict[str, Any]:
    """Share count so dollar risk ≈ risk_pct of equity for 1R = |entry - inv|.

    Arithmetic:
      risk_dollars = account_equity * (risk_pct / 100)
      risk_per_share = abs(entry - invalidation)
      shares = floor(risk_dollars / risk_per_share)
      one_r_dollars = shares * risk_per_share  (actual risk after floor)
    """
    e = _f(entry)
    inv = _f(invalidation)
    rp = _f(risk_pct)
    eq = _f(account_equity)
    side_l = (side or "long").lower()

    if e is None or e <= 0:
        return {"error": "invalid_entry", "shares": None, "one_r_dollars": None}
    if inv is None or inv <= 0:
        return {"error": "invalid_invalidation", "shares": None, "one_r_dollars": None}
    if rp is None or rp <= 0 or rp > 100:
        return {"error": "invalid_risk_pct", "shares": None, "one_r_dollars": None}
    if eq is None or eq <= 0:
        return {"error": "invalid_account_equity", "shares": None, "one_r_dollars": None}

    # Side consistency: long inv below entry; short inv above entry (soft check)
    side_note = None
    if side_l in ("long", "buy", "bull") and inv >= e:
        side_note = "invalidation_not_below_entry_for_long"
    if side_l in ("short", "sell", "bear") and inv <= e:
        side_note = "invalidation_not_above_entry_for_short"

    risk_per_share = abs(e - inv)
    if risk_per_share < 1e-9:
        return {
            "error": "zero_risk_distance",
            "shares": None,
            "one_r_dollars": None,
            "entry": e,
            "invalidation": inv,
        }

    risk_budget = eq * (rp / 100.0)
    shares = int(math.floor(risk_budget / risk_per_share))
    if shares < 0:
        shares = 0
    one_r = shares * risk_per_share
    notional = shares * e

    return {
        "error": None,
        "side": side_l,
        "entry": round(e, 6),
        "invalidation": round(inv, 6),
        "risk_pct": rp,
        "account_equity": round(eq, 2),
        "risk_budget_dollars": round(risk_budget, 4),
        "risk_per_share": round(risk_per_share, 6),
        "shares": shares,
        "one_r_dollars": round(one_r, 4),
        "one_r_pct_of_equity": round((one_r / eq) * 100.0, 4) if eq else None,
        "position_notional": round(notional, 2),
        "side_note": side_note,
        "formula": "shares = floor((equity * risk_pct/100) / |entry - invalidation|); 1R = shares * |entry - inv|",
    }


def compute_position_size_from_levels(
    *,
    entry: float | None,
    levels: Mapping[str, Any] | None,
    risk_pct: float,
    account_equity: float,
    side: str = "long",
    invalidation: float | None = None,
) -> dict[str, Any]:
    """1R helper that reuses levels output when invalidation is not explicit."""
    entry_f = _f(entry)
    if entry_f is None and isinstance(levels, Mapping):
        entry_f = _f(levels.get("price") or levels.get("last") or levels.get("current_price"))

    inv_f = _f(invalidation)
    inv_source = "argument"
    if inv_f is None:
        resolved = resolve_invalidation_from_levels(levels, side=side, entry=entry_f)
        inv_f = resolved.get("invalidation")
        inv_source = resolved.get("source") or "levels"
        if resolved.get("error") and inv_f is None:
            return {
                "error": resolved.get("error"),
                "shares": None,
                "one_r_dollars": None,
                "invalidation_source": inv_source,
            }

    if entry_f is None:
        return {
            "error": "invalid_entry",
            "shares": None,
            "one_r_dollars": None,
            "invalidation_source": inv_source,
        }

    out = compute_position_size(
        entry=entry_f,
        invalidation=float(inv_f),  # type: ignore[arg-type]
        risk_pct=risk_pct,
        account_equity=account_equity,
        side=side,
    )
    out["invalidation_source"] = inv_source
    if isinstance(levels, Mapping):
        out["levels_excerpt"] = {
            "supports": (levels.get("supports") or levels.get("support_levels") or [])[:5],
            "resistances": (levels.get("resistances") or levels.get("resistance_levels") or [])[:5],
            "price": levels.get("price") or levels.get("last") or levels.get("current_price"),
        }
    return out
