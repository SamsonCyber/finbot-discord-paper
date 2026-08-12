"""Earnings pack: next/last surprise, historical absolute moves, ATM straddle implied move.

Pure math is testable without network. Live fetchers degrade field-by-field.
Implied move convention: 0.85 * (ATM call mid + ATM put mid) / spot.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from datetime import date, datetime
from typing import Any

# Named factor for expected move from ATM straddle (industry short-hand).
IMPLIED_MOVE_FACTOR = 0.85
DEFAULT_EARNINGS_WINDOW_DAYS = 30


def _f(x: Any) -> float | None:
    try:
        if x is None or x == "":
            return None
        v = float(x)
        if v != v:  # NaN
            return None
        return v
    except (TypeError, ValueError):
        return None


def pick_atm_strike(strikes: Sequence[float], spot: float) -> float | None:
    """Return strike closest to spot, or None if empty/invalid."""
    spot_f = _f(spot)
    if spot_f is None or spot_f <= 0:
        return None
    best: float | None = None
    best_dist: float | None = None
    for s in strikes:
        sf = _f(s)
        if sf is None:
            continue
        d = abs(sf - spot_f)
        if best_dist is None or d < best_dist:
            best_dist = d
            best = sf
    return best


def option_mid(
    bid: Any = None,
    ask: Any = None,
    last: Any = None,
) -> float | None:
    """Mid from bid/ask when both usable; else last; else single-sided quote."""
    b = _f(bid)
    a = _f(ask)
    last_f = _f(last)
    if b is not None and a is not None and b >= 0 and a >= 0 and a >= b:
        if a > 0 or b > 0:
            return (b + a) / 2.0
    if last_f is not None and last_f > 0:
        return last_f
    if b is not None and b > 0:
        return b
    if a is not None and a > 0:
        return a
    return None


def _row_mid(row: Mapping[str, Any]) -> float | None:
    return option_mid(
        row.get("bid"),
        row.get("ask"),
        row.get("last") or row.get("lastPrice") or row.get("last_price"),
    )


def atm_straddle_mids(
    calls: Sequence[Mapping[str, Any]],
    puts: Sequence[Mapping[str, Any]],
    spot: float,
) -> dict[str, Any]:
    """Pick ATM strike and return call/put/straddle mids.

    Each row needs at least ``strike`` and bid/ask/last fields.
    """
    spot_f = _f(spot)
    if spot_f is None or spot_f <= 0:
        return {
            "atm_strike": None,
            "call_mid": None,
            "put_mid": None,
            "straddle_mid": None,
            "error": "invalid_spot",
        }

    call_by_strike: dict[float, Mapping[str, Any]] = {}
    for r in calls:
        sk = _f(r.get("strike"))
        if sk is not None:
            call_by_strike[sk] = r
    put_by_strike: dict[float, Mapping[str, Any]] = {}
    for r in puts:
        sk = _f(r.get("strike"))
        if sk is not None:
            put_by_strike[sk] = r

    common = sorted(set(call_by_strike) & set(put_by_strike))
    strikes = common if common else sorted(set(call_by_strike) | set(put_by_strike))
    atm = pick_atm_strike(strikes, spot_f)
    if atm is None:
        return {
            "atm_strike": None,
            "call_mid": None,
            "put_mid": None,
            "straddle_mid": None,
            "error": "no_strikes",
        }

    call_mid = _row_mid(call_by_strike[atm]) if atm in call_by_strike else None
    put_mid = _row_mid(put_by_strike[atm]) if atm in put_by_strike else None
    straddle = None
    if call_mid is not None and put_mid is not None:
        straddle = call_mid + put_mid
    return {
        "atm_strike": atm,
        "call_mid": call_mid,
        "put_mid": put_mid,
        "straddle_mid": straddle,
        "error": None if straddle is not None else "missing_leg",
    }


def implied_move_from_straddle(
    straddle_mid: float | None,
    spot: float,
    *,
    factor: float = IMPLIED_MOVE_FACTOR,
) -> dict[str, Any]:
    """Expected move = factor * straddle / spot.

    Returns percent move, absolute dollar move, and price range around spot.
    """
    sm = _f(straddle_mid)
    spot_f = _f(spot)
    fac = _f(factor)
    if sm is None or sm < 0 or spot_f is None or spot_f <= 0 or fac is None or fac <= 0:
        return {
            "factor": factor,
            "implied_move_pct": None,
            "implied_move_abs": None,
            "range_low": None,
            "range_high": None,
            "error": "invalid_inputs",
        }
    move_abs = fac * sm
    move_pct = (move_abs / spot_f) * 100.0
    return {
        "factor": fac,
        "implied_move_pct": round(move_pct, 4),
        "implied_move_abs": round(move_abs, 4),
        "range_low": round(spot_f - move_abs, 4),
        "range_high": round(spot_f + move_abs, 4),
        "error": None,
    }


def compute_implied_move(
    calls: Sequence[Mapping[str, Any]],
    puts: Sequence[Mapping[str, Any]],
    spot: float,
    *,
    factor: float = IMPLIED_MOVE_FACTOR,
) -> dict[str, Any]:
    """ATM straddle implied move with documented 0.85 factor."""
    legs = atm_straddle_mids(calls, puts, spot)
    move = implied_move_from_straddle(legs.get("straddle_mid"), spot, factor=factor)
    return {
        "atm_strike": legs.get("atm_strike"),
        "call_mid": legs.get("call_mid"),
        "put_mid": legs.get("put_mid"),
        "straddle_mid": legs.get("straddle_mid"),
        "spot": _f(spot),
        **move,
        "convention": f"{factor} × ATM straddle mid / spot",
        "leg_error": legs.get("error"),
    }


def _as_date(d: Any) -> date | None:
    if d is None:
        return None
    if isinstance(d, datetime):
        return d.date()
    if isinstance(d, date):
        return d
    s = str(d).strip()
    if not s:
        return None
    # ISO date or datetime prefix
    try:
        return date.fromisoformat(s[:10])
    except ValueError:
        pass
    for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%Y/%m/%d"):
        try:
            return datetime.strptime(s[:10], fmt).date()
        except ValueError:
            continue
    return None


def historical_absolute_moves(
    closes_by_date: Mapping[Any, float],
    earnings_dates: Iterable[Any],
    *,
    post_days: int = 1,
) -> list[dict[str, Any]]:
    """Absolute % close-to-close moves after each earnings date.

    ``closes_by_date`` maps date-like keys to close prices (sorted chronologically
    is not required; we sort internally). ``post_days`` is the number of
    trading bars after the pre-earnings close used for the post close
    (1 = next bar after the last close on or before the earnings date).
    """
    series: list[tuple[date, float]] = []
    for k, v in closes_by_date.items():
        dd = _as_date(k)
        px = _f(v)
        if dd is None or px is None or px <= 0:
            continue
        series.append((dd, px))
    series.sort(key=lambda x: x[0])
    if len(series) < 2:
        return []

    dates = [d for d, _ in series]
    out: list[dict[str, Any]] = []
    for ed_raw in earnings_dates:
        ed = _as_date(ed_raw)
        if ed is None:
            continue
        # last close on or before earnings date
        pre_idx = None
        for i, d in enumerate(dates):
            if d <= ed:
                pre_idx = i
            else:
                break
        if pre_idx is None:
            continue
        post_idx = pre_idx + max(int(post_days), 1)
        if post_idx >= len(series):
            continue
        pre = series[pre_idx][1]
        post = series[post_idx][1]
        signed = (post - pre) / pre * 100.0
        out.append(
            {
                "earnings_date": ed.isoformat(),
                "pre_close": round(pre, 4),
                "post_close": round(post, 4),
                "move_pct": round(signed, 4),
                "abs_move_pct": round(abs(signed), 4),
                "post_bars": post_idx - pre_idx,
            }
        )
    return out


def summarize_historical_moves(moves: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not moves:
        return {
            "count": 0,
            "avg_abs_move_pct": None,
            "median_abs_move_pct": None,
            "moves": [],
        }
    abs_vals = sorted(_f(m.get("abs_move_pct")) or 0.0 for m in moves)
    n = len(abs_vals)
    mid = n // 2
    if n % 2:
        med = abs_vals[mid]
    else:
        med = (abs_vals[mid - 1] + abs_vals[mid]) / 2.0
    return {
        "count": n,
        "avg_abs_move_pct": round(sum(abs_vals) / n, 4),
        "median_abs_move_pct": round(med, 4),
        "moves": list(moves),
    }


def days_until(target: Any, *, today: date | None = None) -> int | None:
    td = today or date.today()
    d = _as_date(target)
    if d is None:
        return None
    return (d - td).days


def earnings_lean_for_consensus(
    earnings: Mapping[str, Any] | None,
    *,
    today: date | None = None,
) -> dict[str, Any]:
    """Map last/next earnings into a consensus lean fragment (pure, no network).

    Returns drivers the pack/report can surface and a short lean bias:
    bullish / bearish / mixed / neutral (INFERRED).
    """
    out: dict[str, Any] = {
        "lean": "neutral",
        "score": 0.0,
        "drivers": [],
        "labels": [],
        "has_next": False,
        "has_last": False,
        "epistemic": "INFERRED",
    }
    if not isinstance(earnings, Mapping):
        return out

    last = earnings.get("last") if isinstance(earnings.get("last"), Mapping) else {}
    nxt = earnings.get("next") if isinstance(earnings.get("next"), Mapping) else {}
    hist = (
        earnings.get("historical_moves")
        if isinstance(earnings.get("historical_moves"), Mapping)
        else {}
    )
    imp = (
        earnings.get("implied_move")
        if isinstance(earnings.get("implied_move"), Mapping)
        else {}
    )

    score = 0.0
    drivers: list[str] = []
    labels: list[str] = []

    surprise = _f(last.get("surprise_pct"))
    if last.get("date") or surprise is not None or last.get("actual") is not None:
        out["has_last"] = True
        if surprise is not None:
            if surprise >= 10:
                score += 1.0
                drivers.append(f"last surprise +{surprise:.1f}% (beat)")
            elif surprise >= 3:
                score += 0.5
                drivers.append(f"last surprise +{surprise:.1f}%")
            elif surprise <= -10:
                score -= 1.0
                drivers.append(f"last surprise {surprise:.1f}% (miss)")
            elif surprise <= -3:
                score -= 0.5
                drivers.append(f"last surprise {surprise:.1f}%")
            else:
                drivers.append(f"last surprise {surprise:+.1f}% (inline)")
            labels.append(f"last surprise {surprise:+.1f}%")
        elif last.get("date"):
            labels.append(f"last EPS {last.get('date')}")
            drivers.append(f"last print {last.get('date')}")

    dte = nxt.get("days_until")
    if dte is None and nxt.get("date"):
        dte = days_until(nxt.get("date"), today=today)
    if nxt.get("date") or dte is not None:
        out["has_next"] = True
        dte_i = int(dte) if dte is not None else None
        when = nxt.get("date") or "?"
        time_s = nxt.get("time") or nxt.get("hour") or ""
        lab = f"next {when}"
        if time_s:
            lab += f" {time_s}"
        if dte_i is not None:
            lab += f" ({dte_i}d)"
        labels.append(lab)
        if dte_i is not None and 0 <= dte_i <= 7:
            # Event risk dominates near-term; don't force directional lean
            drivers.append(f"earnings in {dte_i}d - event risk / two-way")
            score *= 0.5
        elif dte_i is not None and 0 <= dte_i <= 30:
            drivers.append(f"earnings in {dte_i}d")
        elif dte_i is not None and dte_i < 0:
            drivers.append(f"next date stale ({dte_i}d)")

    impl = _f(imp.get("implied_move_pct"))
    if impl is not None and impl > 0:
        labels.append(f"impl move ~{impl:.1f}%")
        if dte is not None and 0 <= int(dte) <= 14 and impl >= 6:
            drivers.append(f"options price ~{impl:.1f}% move into print")
            # High IV event → mixed unless surprise already directional
            if abs(score) < 0.75:
                score = 0.0
                if "two-way" not in " ".join(drivers):
                    drivers.append("elevated implied move - mixed / event")

    avg_abs = _f(hist.get("avg_abs_move_pct"))
    n_hist = int(hist.get("count") or 0)
    if avg_abs is not None and n_hist > 0:
        drivers.append(f"hist |move| avg {avg_abs:.1f}% (n={n_hist})")

    if score >= 0.75:
        lean = "bullish"
    elif score <= -0.75:
        lean = "bearish"
    elif drivers and abs(score) < 0.25 and any(
        "event" in d.lower() or "two-way" in d.lower() or "mixed" in d.lower()
        for d in drivers
    ):
        lean = "mixed"
    elif abs(score) >= 0.25:
        lean = "mixed"
    else:
        lean = "neutral"

    out["lean"] = lean
    out["score"] = round(score, 3)
    out["drivers"] = drivers[:6]
    out["labels"] = labels[:4]
    out["next"] = nxt or None
    out["last"] = last or None
    return out


def research_expected_move_block(
    earnings: Mapping[str, Any] | None,
    *,
    window_days: int = DEFAULT_EARNINGS_WINDOW_DAYS,
    today: date | None = None,
) -> dict[str, Any] | None:
    """Return expected-move fields for the research card when earnings is near.

    Returns None when next earnings is missing or outside the window so the
    research pack does not force empty implied-move noise.
    """
    if not isinstance(earnings, Mapping):
        return None
    next_e = earnings.get("next") if isinstance(earnings.get("next"), Mapping) else {}
    nxt_date = next_e.get("date") or earnings.get("next_date")
    dte = next_e.get("days_until")
    if dte is None:
        dte = days_until(nxt_date, today=today)
    if dte is None or dte < 0 or dte > int(window_days):
        return None

    imp = earnings.get("implied_move") if isinstance(earnings.get("implied_move"), Mapping) else {}
    pct = imp.get("implied_move_pct")
    lo = imp.get("range_low")
    hi = imp.get("range_high")
    if pct is None and lo is None and hi is None:
        # Still surface that earnings is near even without options
        return {
            "next_earnings_date": nxt_date,
            "days_until_earnings": dte,
            "earnings_time": next_e.get("time") or next_e.get("hour"),
            "implied_move_pct": None,
            "expected_move_range_low": None,
            "expected_move_range_high": None,
            "implied_move_available": False,
            "window_days": int(window_days),
        }
    return {
        "next_earnings_date": nxt_date,
        "days_until_earnings": dte,
        "earnings_time": next_e.get("time") or next_e.get("hour"),
        "implied_move_pct": pct,
        "expected_move_range_low": lo,
        "expected_move_range_high": hi,
        "implied_move_factor": imp.get("factor", IMPLIED_MOVE_FACTOR),
        "atm_strike": imp.get("atm_strike"),
        "straddle_mid": imp.get("straddle_mid"),
        "convention": imp.get("convention")
        or f"{IMPLIED_MOVE_FACTOR} × ATM straddle mid / spot",
        "implied_move_available": pct is not None,
        "window_days": int(window_days),
    }


def assemble_earnings_pack(
    *,
    ticker: str,
    next_event: Mapping[str, Any] | None = None,
    last_event: Mapping[str, Any] | None = None,
    historical_moves: Sequence[Mapping[str, Any]] | None = None,
    implied_move: Mapping[str, Any] | None = None,
    spot: float | None = None,
    source_notes: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Assemble the criterion-1 earnings pack shape from pure pieces."""
    hist = summarize_historical_moves(historical_moves or [])
    nxt = dict(next_event) if isinstance(next_event, Mapping) else None
    last = dict(last_event) if isinstance(last_event, Mapping) else None
    imp = dict(implied_move) if isinstance(implied_move, Mapping) else None

    # Normalize last surprise shape
    if last:
        actual = _f(last.get("actual") if "actual" in last else last.get("reported_eps"))
        estimate = _f(last.get("estimate") if "estimate" in last else last.get("eps_estimate"))
        surprise = last.get("surprise_pct")
        if surprise is None and actual is not None and estimate is not None and estimate != 0:
            surprise = round((actual - estimate) / abs(estimate) * 100.0, 4)
        last = {
            "date": last.get("date"),
            "actual": actual,
            "estimate": estimate,
            "surprise_pct": _f(surprise),
            "time": last.get("time") or last.get("hour"),
        }

    if nxt:
        dte = nxt.get("days_until")
        if dte is None:
            dte = days_until(nxt.get("date"))
        nxt = {
            "date": nxt.get("date"),
            "time": nxt.get("time") or nxt.get("hour"),
            "days_until": dte,
            "estimate": _f(nxt.get("estimate") if "estimate" in nxt else nxt.get("eps_estimate")),
        }

    return {
        "ticker": (ticker or "").upper(),
        "spot": _f(spot),
        "next": nxt,
        "last": last,
        "historical_moves": hist,
        "implied_move": imp,
        "source_notes": list(source_notes or []),
        "fields": {
            "next_date": (nxt or {}).get("date") if nxt else None,
            "next_time": (nxt or {}).get("time") if nxt else None,
            "last_actual": (last or {}).get("actual") if last else None,
            "last_estimate": (last or {}).get("estimate") if last else None,
            "last_surprise_pct": (last or {}).get("surprise_pct") if last else None,
            "historical_abs_moves": hist.get("moves") or [],
            "implied_move_pct": (imp or {}).get("implied_move_pct") if imp else None,
        },
    }


def event_field_richness(ev: Mapping[str, Any] | None) -> int:
    """Score how complete an earnings event row is (pure). Higher is better."""
    if not isinstance(ev, Mapping):
        return 0
    score = 0
    if ev.get("date"):
        score += 2
    if _f(ev.get("actual")) is not None:
        score += 2
    if _f(ev.get("estimate")) is not None:
        score += 1
    if _f(ev.get("surprise_pct")) is not None:
        score += 2
    if ev.get("time") or ev.get("hour"):
        score += 1
    if ev.get("days_until") is not None:
        score += 1
    return score


def merge_earnings_event(
    primary: Mapping[str, Any] | None,
    secondary: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    """Merge two event rows without inventing values.

    Prefer non-null fields. If both have different dates, keep the richer row
    whole (do not mix actuals from different prints).
    """
    a = dict(primary) if isinstance(primary, Mapping) else None
    b = dict(secondary) if isinstance(secondary, Mapping) else None
    if not a and not b:
        return None
    if not a:
        return b
    if not b:
        return a
    da, db = a.get("date"), b.get("date")
    if da and db and str(da) != str(db):
        return a if event_field_richness(a) >= event_field_richness(b) else b
    out = dict(a)
    for k in ("date", "time", "hour", "actual", "estimate", "surprise_pct", "days_until"):
        if out.get(k) is None and b.get(k) is not None:
            out[k] = b[k]
    return out


def last_event_incomplete(ev: Mapping[str, Any] | None) -> bool:
    """True when last is missing or lacks date and any EPS numbers (need fallback)."""
    if not isinstance(ev, Mapping):
        return True
    if not ev.get("date") and _f(ev.get("actual")) is None and _f(ev.get("surprise_pct")) is None:
        return True
    # Date alone is useful; still incomplete if no surprise and no actual/est
    if ev.get("date") and (
        _f(ev.get("surprise_pct")) is not None
        or (_f(ev.get("actual")) is not None and _f(ev.get("estimate")) is not None)
        or _f(ev.get("actual")) is not None
    ):
        return False
    if ev.get("date"):
        return True  # date only → try alternate for surprise
    return True


def _yf_earnings_events(ticker: str) -> tuple[dict[str, Any] | None, dict[str, Any] | None, list[date], list[str]]:
    """Pull next/last from yfinance earnings dates when available."""
    notes: list[str] = []
    try:
        import yfinance as yf
    except Exception as e:
        return None, None, [], [f"yfinance_import: {e}"]

    next_e: dict[str, Any] | None = None
    last_e: dict[str, Any] | None = None
    hist_dates: list[date] = []
    try:
        t = yf.Ticker(ticker)
        ed = None
        try:
            ed = t.get_earnings_dates(limit=12)
        except Exception as e:
            msg = str(e)
            notes.append(f"get_earnings_dates: {type(e).__name__}: {msg[:120]}")
            if "401" in msg or "Unauthorized" in msg:
                notes.append("yfinance_earnings_unauthorized")
        if ed is None or getattr(ed, "empty", True):
            notes.append("no_yfinance_earnings_dates")
            return None, None, [], notes

        today = date.today()
        # Columns vary: EPS Estimate, Reported EPS, Surprise(%)
        for idx, row in ed.iterrows():
            d = _as_date(idx)
            if d is None:
                continue
            actual = None
            estimate = None
            surprise = None
            for col, dest in (
                ("Reported EPS", "actual"),
                ("EPS Actual", "actual"),
                ("EPS Estimate", "estimate"),
                ("Surprise(%)", "surprise"),
            ):
                if col in ed.columns:
                    val = _f(row.get(col))
                    if dest == "actual" and val is not None:
                        actual = val
                    elif dest == "estimate" and val is not None:
                        estimate = val
                    elif dest == "surprise" and val is not None:
                        surprise = val
            # hour if present
            hour = None
            for col in ("Earnings Time", "Hour", "time"):
                if col in ed.columns:
                    hour = row.get(col)
                    if hour is not None and str(hour) not in ("nan", "NaT", ""):
                        hour = str(hour)
                        break
                    hour = None

            if d >= today:
                if next_e is None or d < _as_date(next_e.get("date")):  # type: ignore[operator]
                    next_e = {
                        "date": d.isoformat(),
                        "time": hour,
                        "days_until": (d - today).days,
                        "estimate": estimate,
                    }
            else:
                hist_dates.append(d)
                if last_e is None or d > _as_date(last_e.get("date")):  # type: ignore[operator]
                    last_e = {
                        "date": d.isoformat(),
                        "time": hour,
                        "actual": actual,
                        "estimate": estimate,
                        "surprise_pct": surprise,
                    }
        notes.append("yfinance_earnings_dates")
    except Exception as e:
        notes.append(f"yfinance_earnings_fail: {type(e).__name__}: {e}")
    return next_e, last_e, hist_dates, notes


def _finnhub_next(ticker: str) -> tuple[dict[str, Any] | None, list[str]]:
    notes: list[str] = []
    try:
        from src.feeds.scanner_context import get_earnings_date

        row = get_earnings_date(ticker)
    except Exception as e:
        return None, [f"finnhub_lookup: {type(e).__name__}"]
    if not row:
        notes.append("finnhub_no_next")
        return None, notes
    notes.append("finnhub_calendar_next")
    return {
        "date": row.get("earnings_date"),
        "time": None,
        "days_until": row.get("earnings_days_away"),
        "estimate": None,
    }, notes


def _finnhub_key() -> str:
    try:
        from src.feeds.scanner_context import _get_finnhub_key

        return (_get_finnhub_key() or "").strip()
    except Exception:
        pass
    try:
        from src.feeds.finnhub_news import _get_finnhub_key as _fk

        return (_fk() or "").strip()
    except Exception:
        return ""


def parse_finnhub_stock_earnings_rows(
    rows: Sequence[Mapping[str, Any]] | None,
    *,
    today: date | None = None,
) -> tuple[dict[str, Any] | None, list[date], list[str]]:
    """Pure: map Finnhub /stock/earnings rows → last event + period dates.

    ``period`` is fiscal period end (not always the press-release date). Tagged
    in notes when used. Never invents numbers not present in the row.
    """
    notes: list[str] = []
    if not rows:
        notes.append("finnhub_stock_earnings_empty")
        return None, [], notes
    td = today or date.today()
    best: dict[str, Any] | None = None
    best_d: date | None = None
    hist: list[date] = []
    for raw in rows:
        if not isinstance(raw, Mapping):
            continue
        d = _as_date(raw.get("period") or raw.get("date"))
        if d is None:
            continue
        # Only past / as-of periods for last print
        if d > td:
            continue
        hist.append(d)
        actual = _f(raw.get("actual") if "actual" in raw else raw.get("epsActual"))
        estimate = _f(raw.get("estimate") if "estimate" in raw else raw.get("epsEstimate"))
        surprise = _f(
            raw.get("surprisePercent")
            if "surprisePercent" in raw
            else raw.get("surprise_pct")
        )
        if surprise is None and actual is not None and estimate is not None and estimate != 0:
            surprise = round((actual - estimate) / abs(estimate) * 100.0, 4)
        # Skip empty rows with no numbers
        if actual is None and estimate is None and surprise is None:
            continue
        cand = {
            "date": d.isoformat(),
            "actual": actual,
            "estimate": estimate,
            "surprise_pct": surprise,
            "time": None,
            "period_end": True,
        }
        if best is None or (best_d is not None and d > best_d) or (
            best_d == d and event_field_richness(cand) > event_field_richness(best)
        ):
            best = cand
            best_d = d
    if best is None:
        notes.append("finnhub_stock_earnings_no_past")
        return None, hist, notes
    notes.append("finnhub_stock_earnings_last")
    notes.append("last_date_is_period_end")
    return best, hist, notes


def _finnhub_last(ticker: str) -> tuple[dict[str, Any] | None, list[date], list[str]]:
    """Live Finnhub /stock/earnings for last print when Yahoo is empty/401."""
    notes: list[str] = []
    key = _finnhub_key()
    if not key:
        return None, [], ["finnhub_no_key"]
    try:
        import requests
    except Exception as e:
        return None, [], [f"requests_import: {e}"]
    try:
        url = "https://finnhub.io/api/v1/stock/earnings"
        resp = requests.get(url, params={"symbol": ticker, "token": key}, timeout=8)
        if resp.status_code != 200:
            notes.append(f"finnhub_stock_earnings_http_{resp.status_code}")
            return None, [], notes
        data = resp.json()
        if not isinstance(data, list):
            notes.append("finnhub_stock_earnings_bad_payload")
            return None, [], notes
        last, hist, n2 = parse_finnhub_stock_earnings_rows(data)
        notes.extend(n2)
        return last, hist, notes
    except Exception as e:
        return None, [], [f"finnhub_stock_earnings_fail: {type(e).__name__}: {e}"]


def _yf_spot_and_hist_closes(ticker: str) -> tuple[float | None, dict[date, float], list[str]]:
    notes: list[str] = []
    try:
        import yfinance as yf

        t = yf.Ticker(ticker)
        hist = t.history(period="2y", auto_adjust=True)
        if hist is None or hist.empty:
            notes.append("no_ohlcv")
            return None, {}, notes
        closes: dict[date, float] = {}
        for idx, row in hist.iterrows():
            d = _as_date(idx)
            px = _f(row.get("Close"))
            if d is not None and px is not None:
                closes[d] = px
        spot = closes[max(closes)] if closes else None
        notes.append("yfinance_ohlcv")
        return spot, closes, notes
    except Exception as e:
        return None, {}, [f"ohlcv_fail: {type(e).__name__}: {e}"]


def _yf_option_rows(ticker: str, spot: float | None) -> tuple[list[dict], list[dict], str | None, list[str]]:
    notes: list[str] = []
    try:
        import yfinance as yf

        stock = yf.Ticker(ticker)
        try:
            expirations = stock.options
        except Exception:
            return [], [], None, ["no_options"]
        if not expirations:
            return [], [], None, ["no_options_expirations"]
        nearest = expirations[0]
        chain = stock.option_chain(nearest)
        calls_df = chain.calls
        puts_df = chain.puts

        def _rows(df) -> list[dict]:
            if df is None or getattr(df, "empty", True):
                return []
            out: list[dict] = []
            for _, r in df.iterrows():
                out.append(
                    {
                        "strike": r.get("strike"),
                        "bid": r.get("bid"),
                        "ask": r.get("ask"),
                        "last": r.get("lastPrice"),
                        "impliedVolatility": r.get("impliedVolatility"),
                    }
                )
            return out

        notes.append(f"yfinance_options:{nearest}")
        return _rows(calls_df), _rows(puts_df), nearest, notes
    except Exception as e:
        return [], [], None, [f"options_fail: {type(e).__name__}: {e}"]


def fetch_earnings_pack(
    ticker: str,
    *,
    yf_events_fn: Any = None,
    finnhub_next_fn: Any = None,
    finnhub_last_fn: Any = None,
    spot_fn: Any = None,
    options_fn: Any = None,
) -> dict[str, Any]:
    """Live earnings pack for a ticker. Degrades field-by-field on missing sources.

    Optional ``*_fn`` hooks inject pure-test doubles for offline CI:
    - yf_events_fn(ticker) -> (next, last, hist_dates, notes)
    - finnhub_next_fn(ticker) -> (next, notes)
    - finnhub_last_fn(ticker) -> (last, hist_dates, notes)
    - spot_fn(ticker) -> (spot, closes, notes)
    - options_fn(ticker, spot) -> (calls, puts, expiry, notes)
    """
    t = (ticker or "").strip().upper()
    notes: list[str] = []

    yf_fn = yf_events_fn or _yf_earnings_events
    next_e, last_e, hist_dates, n1 = yf_fn(t)
    notes.extend(n1)

    # Next: Finnhub calendar when Yahoo has no upcoming print
    if next_e is None:
        fh_fn = finnhub_next_fn or _finnhub_next
        fh, n2 = fh_fn(t)
        notes.extend(n2)
        if fh:
            next_e = fh
            notes.append("next_source:finnhub")
    else:
        notes.append("next_source:yfinance")

    # Last: Finnhub stock/earnings when Yahoo empty, 401, or date-only incomplete
    if last_event_incomplete(last_e):
        fl_fn = finnhub_last_fn or _finnhub_last
        fl, hist2, n_last = fl_fn(t)
        notes.extend(n_last)
        if fl:
            merged = merge_earnings_event(last_e, fl)
            if merged and not last_event_incomplete(merged):
                last_e = merged
                notes.append("last_source:finnhub")
            elif merged:
                last_e = merged
                notes.append("last_source:merged_incomplete")
            if hist2 and not hist_dates:
                hist_dates = list(hist2)
        else:
            if last_e is None:
                notes.append("last_source:none")
            else:
                notes.append("last_source:yfinance_incomplete")
    else:
        notes.append("last_source:yfinance")

    spot_call = spot_fn or _yf_spot_and_hist_closes
    spot, closes, n3 = spot_call(t)
    notes.extend(n3)
    moves = historical_absolute_moves(closes, hist_dates, post_days=1) if hist_dates else []

    opt_call = options_fn or _yf_option_rows
    calls, puts, expiry, n4 = opt_call(t, spot)
    notes.extend(n4)
    imp = None
    if calls and puts and spot:
        imp = compute_implied_move(calls, puts, spot)
        if expiry:
            imp["expiration"] = expiry
    elif spot is None:
        imp = {
            "implied_move_pct": None,
            "error": "no_spot",
            "convention": f"{IMPLIED_MOVE_FACTOR} × ATM straddle mid / spot",
        }
    else:
        imp = {
            "implied_move_pct": None,
            "error": "no_options",
            "convention": f"{IMPLIED_MOVE_FACTOR} × ATM straddle mid / spot",
        }

    return assemble_earnings_pack(
        ticker=t,
        next_event=next_e,
        last_event=last_e,
        historical_moves=moves,
        implied_move=imp,
        spot=spot,
        source_notes=notes,
    )
