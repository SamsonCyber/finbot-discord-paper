"""Fed funds futures odds (FedWatch-style, PROBABLE).

CME FedWatch web endpoints are often bot-blocked. This module derives a
transparent next-meeting lean from 30-Day Fed Funds futures (ZQ=F via
yfinance) plus the next FOMC date from the local calendar.

Never invents CME FedWatch table cells. Labels reliability PROBABLE.
"""

from __future__ import annotations

import logging
from datetime import date, datetime, timezone
from typing import Any

log = logging.getLogger(__name__)

# 25 bp steps used by FOMC target range midpoints
_STEP = 0.25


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


def _next_fomc_dates(n: int = 4) -> list[str]:
    """Upcoming FOMC announcement dates (YYYY-MM-DD) from local calendar."""
    try:
        from src.feeds.economic_calendar import FOMC_2026
    except Exception:
        FOMC_2026 = []
    today = date.today()
    out: list[str] = []
    for d in FOMC_2026 or []:
        try:
            if isinstance(d, date):
                dd = d
            else:
                dd = date.fromisoformat(str(d)[:10])
        except Exception:
            continue
        if dd >= today:
            out.append(dd.isoformat())
        if len(out) >= n:
            break
    return out


def _zq_implied_rate() -> dict[str, Any]:
    """Front-month 30-Day Fed Funds futures: price → implied avg rate = 100 - price."""
    try:
        import yfinance as yf
    except Exception as e:
        return {"ok": False, "error": f"yfinance missing: {e}"}

    try:
        t = yf.Ticker("ZQ=F")
        hist = t.history(period="10d")
        price = None
        if hist is not None and len(hist) > 0 and "Close" in hist.columns:
            price = _f(hist["Close"].iloc[-1])
        if price is None:
            fi = getattr(t, "fast_info", None) or {}
            price = _f(fi.get("lastPrice") or fi.get("last_price"))
        if price is None or price <= 0 or price >= 100:
            return {"ok": False, "error": "ZQ=F price unavailable", "symbol": "ZQ=F"}
        implied = round(100.0 - price, 4)
        return {
            "ok": True,
            "symbol": "ZQ=F",
            "futures_price": round(price, 4),
            "implied_avg_rate_pct": implied,
        }
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}", "symbol": "ZQ=F"}


def _short_rate_proxy() -> dict[str, Any]:
    """13-week T-bill yield (^IRX) as near-term rate proxy when EFFR unavailable."""
    try:
        import yfinance as yf

        t = yf.Ticker("^IRX")
        hist = t.history(period="10d")
        if hist is not None and len(hist) > 0 and "Close" in hist.columns:
            v = _f(hist["Close"].iloc[-1])
            if v is not None:
                return {"ok": True, "source": "^IRX", "rate_pct": round(v, 4)}
        fi = getattr(t, "fast_info", None) or {}
        v = _f(fi.get("lastPrice") or fi.get("last_price"))
        if v is not None:
            return {"ok": True, "source": "^IRX", "rate_pct": round(v, 4)}
    except Exception as e:
        log.debug("IRX proxy failed: %s", e)
    return {"ok": False, "error": "short rate proxy unavailable"}


def _bucket_probs(implied: float, current: float) -> dict[str, Any]:
    """Map implied vs current into hold / cut / hike % for the next meeting.

    Uses a simple linear ramp over ±50 bp around current mid. This is NOT the
    full CME multi-contract FedWatch tree; it is a transparent single-horizon
    lean from the front ZQ contract.
    """
    delta = implied - current  # negative → market prices lower avg rate (cut lean)
    # Full 50bp move → 100% directional mass
    scale = 0.50
    if abs(delta) < 1e-9:
        hold, cut, hike = 100.0, 0.0, 0.0
    elif delta < 0:
        # cut lean
        cut = min(100.0, max(0.0, (-delta / scale) * 100.0))
        hold = 100.0 - cut
        hike = 0.0
    else:
        hike = min(100.0, max(0.0, (delta / scale) * 100.0))
        hold = 100.0 - hike
        cut = 0.0
    # Snap to 0.1%
    hold, cut, hike = round(hold, 1), round(cut, 1), round(hike, 1)
    # Renormalize float dust
    s = hold + cut + hike
    if s > 0 and abs(s - 100.0) > 0.05:
        hold = round(hold * 100.0 / s, 1)
        cut = round(cut * 100.0 / s, 1)
        hike = round(100.0 - hold - cut, 1)
    return {
        "hold_pct": hold,
        "cut_pct": cut,
        "hike_pct": hike,
        "delta_bp": round(delta * 100.0, 1),
        "method": "zq_front_vs_short_rate_linear_50bp",
    }


def fetch_fed_odds() -> dict[str, Any]:
    """Return next-meeting style odds pack. Soft structure when data thin."""
    as_of = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    meetings = _next_fomc_dates(4)
    zq = _zq_implied_rate()
    short = _short_rate_proxy()

    if not zq.get("ok"):
        return {
            "ok": False,
            "as_of": as_of,
            "source": "fed_odds",
            "error": zq.get("error") or "futures unavailable",
            "meetings": meetings,
            "reliability": "PROBABLE",
            "reliability_note": (
                "Could not load ZQ=F. Do not invent FedWatch percentages."
            ),
        }

    implied = float(zq["implied_avg_rate_pct"])
    current = None
    current_src = None
    if short.get("ok") and short.get("rate_pct") is not None:
        current = float(short["rate_pct"])
        current_src = short.get("source")
    else:
        # Fallback: treat implied as near current (hold-heavy)
        current = implied
        current_src = "implied_as_current_fallback"

    buckets = _bucket_probs(implied, current)
    next_mtg = meetings[0] if meetings else None
    meeting_rows = []
    for i, m in enumerate(meetings[:3]):
        row = {
            "meeting": m,
            "hold_pct": buckets["hold_pct"] if i == 0 else None,
            "cut_pct": buckets["cut_pct"] if i == 0 else None,
            "hike_pct": buckets["hike_pct"] if i == 0 else None,
            "note": "front ZQ lean" if i == 0 else "date only (no multi-contract tree)",
        }
        meeting_rows.append(row)

    return {
        "ok": True,
        "as_of": as_of,
        "source": "yfinance:ZQ=F+calendar",
        "reliability": "PROBABLE",
        "reliability_note": (
            "Market-implied from 30-Day Fed Funds futures (ZQ=F) vs short-rate proxy. "
            "Not the full multi-contract CME FedWatch tree. Not a Fed commitment."
        ),
        "current_rate_proxy_pct": round(current, 4),
        "current_rate_source": current_src,
        "zq": {
            "symbol": zq.get("symbol"),
            "futures_price": zq.get("futures_price"),
            "implied_avg_rate_pct": implied,
        },
        "next_meeting": next_mtg,
        "meetings": meetings,
        "meeting_odds": meeting_rows,
        "hold_pct": buckets["hold_pct"],
        "cut_pct": buckets["cut_pct"],
        "hike_pct": buckets["hike_pct"],
        "delta_bp": buckets["delta_bp"],
        "method": buckets["method"],
    }


def format_fed_odds_readable(val: dict[str, Any] | None) -> str:
    """One-line summary for tool payload."""
    if not isinstance(val, dict):
        return "Fed odds unavailable"
    if not val.get("ok"):
        return f"Fed odds unavailable: {val.get('error') or 'unknown'}"
    mtg = val.get("next_meeting") or "next FOMC"
    return (
        f"Next {mtg}: hold {val.get('hold_pct')}% / cut {val.get('cut_pct')}% / "
        f"hike {val.get('hike_pct')}% (ZQ implied {((val.get('zq') or {}).get('implied_avg_rate_pct'))}%, "
        f"proxy {val.get('current_rate_proxy_pct')}%)"
    )


def format_fed_odds_block(val: dict[str, Any] | None) -> str:
    """Prefetch / Discord grounding block."""
    if not isinstance(val, dict):
        return "[FED ODDS] unavailable"
    if not val.get("ok"):
        return f"[FED ODDS] unavailable — {val.get('error') or 'no data'} (do not invent %)"
    lines = [
        "[FED ODDS PREFETCH — PROBABLE, futures-implied]",
        format_fed_odds_readable(val),
        f"method={val.get('method')} source={val.get('source')}",
    ]
    note = val.get("reliability_note")
    if note:
        lines.append(str(note)[:240])
    return "\n".join(lines)
