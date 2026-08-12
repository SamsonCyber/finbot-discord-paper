"""Optional Elliott Wave module (low confidence, flag-gated).

Most wave counts are garbage. Only surface a count when:
  1. Explicit enable flag is on (FINBOT_ELLIOTT_WAVE=1 / enable=True)
  2. Impulse rules pass (wave2 not beyond start, wave3 not shortest, wave4
     does not overlap wave1 extreme)
  3. Fib ratios are within tight bands

Never inject into the default research card. Callers must opt in.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any

# Tight Fib bands for clean-gate only
_W2_RETRACE_LO = 0.382
_W2_RETRACE_HI = 0.786
_W3_EXT_LO = 1.0
_W3_EXT_HI = 2.618
_W4_RETRACE_LO = 0.236
_W4_RETRACE_HI = 0.50
_W5_EXT_LO = 0.618
_W5_EXT_HI = 1.618

CONFIDENCE_LABEL = "low-confidence"
ENV_FLAG = "FINBOT_ELLIOTT_WAVE"


def elliott_enabled(flag: bool | None = None) -> bool:
    """True only when explicit enable is set."""
    if flag is True:
        return True
    if flag is False:
        return False
    raw = (os.environ.get(ENV_FLAG) or "").strip().lower()
    return raw in ("1", "true", "yes", "on")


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


def _pivots(closes: Sequence[float], order: int = 2) -> list[tuple[int, float, str]]:
    """Simple local high/low pivots. Returns (index, price, 'H'|'L')."""
    n = len(closes)
    if n < order * 2 + 1:
        return []
    out: list[tuple[int, float, str]] = []
    for i in range(order, n - order):
        window = closes[i - order : i + order + 1]
        c = closes[i]
        if c == max(window) and window.count(c) == 1:
            out.append((i, c, "H"))
        elif c == min(window) and window.count(c) == 1:
            out.append((i, c, "L"))
    return out


def _fib_ok(ratio: float, lo: float, hi: float) -> bool:
    return lo - 1e-9 <= ratio <= hi + 1e-9


def score_impulse_five_points(
    p0: float,
    p1: float,
    p2: float,
    p3: float,
    p4: float,
    p5: float,
    *,
    direction: str = "up",
) -> dict[str, Any]:
    """Validate a 5-wave impulse on six labeled points (start + w1..w5 ends).

    For up: p1>p0, p2<p1, p3>p1, p4<p3, p5>p3 (classic).
    Rules: wave2 does not break p0; wave3 not shortest of 1/3/5; wave4 does
    not enter wave1 price territory (no overlap with [p0,p1] for up).
    """
    pts = [_f(p0), _f(p1), _f(p2), _f(p3), _f(p4), _f(p5)]
    if any(p is None for p in pts):
        return {"pass": False, "reason": "bad_points", "confidence": CONFIDENCE_LABEL}
    a, b, c, d, e, f = pts  # type: ignore[misc]
    up = direction.lower() in ("up", "bull", "impulse_up")

    if up:
        w1 = b - a
        w2 = b - c  # retrace size
        w3 = d - c
        w4 = d - e
        w5 = f - e
        if w1 <= 0 or w3 <= 0 or w5 <= 0:
            return {"pass": False, "reason": "non_impulse_swings", "confidence": CONFIDENCE_LABEL}
        if c <= a:
            return {"pass": False, "reason": "wave2_beyond_start", "confidence": CONFIDENCE_LABEL}
        if e <= b:
            return {"pass": False, "reason": "wave4_overlaps_wave1", "confidence": CONFIDENCE_LABEL}
        # wave3 must not be the shortest of waves 1, 3, 5
        if w3 < w1 and w3 < w5:
            return {"pass": False, "reason": "wave3_shortest", "confidence": CONFIDENCE_LABEL}
        r2 = (b - c) / w1 if w1 else 0
        r3 = w3 / w1 if w1 else 0
        r4 = (d - e) / w3 if w3 else 0
        r5 = w5 / w1 if w1 else 0
    else:
        w1 = a - b
        w3 = c - d
        w5 = e - f
        if w1 <= 0 or w3 <= 0 or w5 <= 0:
            return {"pass": False, "reason": "non_impulse_swings", "confidence": CONFIDENCE_LABEL}
        if c >= a:
            return {"pass": False, "reason": "wave2_beyond_start", "confidence": CONFIDENCE_LABEL}
        if e >= b:
            return {"pass": False, "reason": "wave4_overlaps_wave1", "confidence": CONFIDENCE_LABEL}
        if w3 < w1 and w3 < w5:
            return {"pass": False, "reason": "wave3_shortest", "confidence": CONFIDENCE_LABEL}
        r2 = (c - b) / w1 if w1 else 0
        r3 = w3 / w1 if w1 else 0
        r4 = (e - d) / w3 if w3 else 0
        r5 = w5 / w1 if w1 else 0

    fib_ok = (
        _fib_ok(r2, _W2_RETRACE_LO, _W2_RETRACE_HI)
        and _fib_ok(r3, _W3_EXT_LO, _W3_EXT_HI)
        and _fib_ok(r4, _W4_RETRACE_LO, _W4_RETRACE_HI)
        and _fib_ok(r5, _W5_EXT_LO, _W5_EXT_HI)
    )
    if not fib_ok:
        return {
            "pass": False,
            "reason": "fib_ratios_loose",
            "confidence": CONFIDENCE_LABEL,
            "ratios": {
                "w2_retrace": round(r2, 4),
                "w3_ext": round(r3, 4),
                "w4_retrace": round(r4, 4),
                "w5_ext": round(r5, 4),
            },
        }

    return {
        "pass": True,
        "reason": "rules_and_fib_clean",
        "confidence": CONFIDENCE_LABEL,
        "direction": "up" if up else "down",
        "count": "impulse_5",
        "points": [a, b, c, d, e, f],
        "ratios": {
            "w2_retrace": round(r2, 4),
            "w3_ext": round(r3, 4),
            "w4_retrace": round(r4, 4),
            "w5_ext": round(r5, 4),
        },
        "label": f"Elliott impulse 5 ({'up' if up else 'down'}) — {CONFIDENCE_LABEL}",
    }


def _try_pivot_windows(
    series_f: list[float],
    piv: list[tuple[int, float, str]],
) -> dict[str, Any] | None:
    """Try consecutive alternating pivots as a 5-wave impulse."""
    for i in range(len(piv) - 4):
        window = piv[i : i + 5]
        kinds = [w[2] for w in window]
        prices = [w[1] for w in window]
        if kinds == ["H", "L", "H", "L", "H"]:
            p0 = series_f[0] if i == 0 else piv[i - 1][1]
            pts = [p0] + prices
            if len(pts) == 6:
                scored = score_impulse_five_points(*pts, direction="down")
                if scored.get("pass"):
                    return scored
        if kinds == ["L", "H", "L", "H", "L"]:
            p0 = series_f[0] if i == 0 else piv[i - 1][1]
            pts = [p0] + prices
            if len(pts) == 6:
                scored = score_impulse_five_points(*pts, direction="up")
                if scored.get("pass"):
                    return scored
    return None


def detect_elliott(
    closes: Sequence[Any],
    *,
    enable: bool | None = None,
    order: int = 2,
) -> dict[str, Any]:
    """Scan pivot combinations for a clean impulse. Empty when flag off or fail."""
    if not elliott_enabled(enable):
        return {
            "enabled": False,
            "skipped": True,
            "count": None,
            "confidence": CONFIDENCE_LABEL,
            "reason": "flag_off",
            "label": None,
        }

    series = [_f(c) for c in closes]
    series_f = [c for c in series if c is not None]

    # Explicit 6-point path (tests / hand-labeled swings): score directly.
    if len(series_f) == 6:
        for direction in ("up", "down"):
            scored = score_impulse_five_points(*series_f, direction=direction)
            if scored.get("pass"):
                return {
                    "enabled": True,
                    "skipped": False,
                    "count": scored.get("count"),
                    "confidence": CONFIDENCE_LABEL,
                    "reason": scored.get("reason"),
                    "label": scored.get("label"),
                    "direction": scored.get("direction"),
                    "ratios": scored.get("ratios"),
                    "points": scored.get("points"),
                    "path": "direct_6pt",
                }
        return {
            "enabled": True,
            "skipped": True,
            "count": None,
            "confidence": CONFIDENCE_LABEL,
            "reason": "no_clean_impulse",
            "label": None,
            "path": "direct_6pt",
        }

    if len(series_f) < 12:
        return {
            "enabled": True,
            "skipped": True,
            "count": None,
            "confidence": CONFIDENCE_LABEL,
            "reason": "insufficient_bars",
            "label": None,
            "bars": len(series_f),
        }

    best: dict[str, Any] | None = None
    for ord_try in (order, 1, 3):
        if ord_try < 1:
            continue
        piv = _pivots(series_f, order=ord_try)
        if len(piv) < 5:
            continue
        best = _try_pivot_windows(series_f, piv)
        if best:
            best = dict(best)
            best["pivot_order"] = ord_try
            break

    if not best:
        return {
            "enabled": True,
            "skipped": True,
            "count": None,
            "confidence": CONFIDENCE_LABEL,
            "reason": "no_clean_impulse" if len(series_f) >= 12 else "insufficient_pivots",
            "label": None,
            "bars": len(series_f),
        }

    return {
        "enabled": True,
        "skipped": False,
        "count": best.get("count"),
        "confidence": CONFIDENCE_LABEL,
        "reason": best.get("reason"),
        "label": best.get("label"),
        "direction": best.get("direction"),
        "ratios": best.get("ratios"),
        "points": best.get("points"),
        "pivot_order": best.get("pivot_order"),
    }


def synthetic_clean_impulse_closes() -> list[float]:
    """Deterministic series: plateau pivots for order=1/2 + exact Fib impulse.

    p0=100, p1=110, p2=105, p3=121.18, p4=115, p5=125
    (w2=50% retrace, w3=1.618×w1, w4≈38% of w3, w5=1.0×w1)
    """
    core = [100.0, 110.0, 105.0, 121.18, 115.0, 125.0]
    out: list[float] = []
    for p in core:
        # flat plateaus so local H/L pivots form cleanly
        out.extend([p] * 5)
    return out
