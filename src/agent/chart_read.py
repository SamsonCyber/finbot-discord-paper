"""Human-readable chart-read formatter.

Discord chart replies should answer: where is price, what setup, what flips it.
Dense tool dumps and infra chatter (image_ready, is_backup) are not the product.
"""

from __future__ import annotations

from typing import Any

# Injected into system prompt and chart prefetch so the model follows one shape.
CHART_READ_INSTRUCTIONS = """
## Chart reads (Discord)

When the user asks for a chart / levels / "how does TICKER look", reply in this
human-readable shape. Aim ~900-1600 chars of useful prose (not a three-line stub).

**Rules**
1. Name the timeframe first (Daily / Weekly / 1-hour / etc.) from the tool's
   timeframe_label. Never make the user zoom the PNG to guess the TF.
2. Lead with a plain-English take (3-5 sentences). Story first: setup, where price
   sits in the range, volume/RSI context, what confirmation you wait for.
3. Numbers as evidence under **Today**, **Structure**, and **Levels** — not a
   single compressed key=value line.
4. Never narrate tool plumbing: no image_ready, is_backup, error=null, host status.
   Discord already attaches the PNG when one exists.
5. Keep True 52-week high/low separate from the 6-month window. Never call window
   extremes "52w".
6. Support levels below price; resistance above (nearest first). Mark invalidation
   and first breakout line in plain English.
7. **What I'm watching**: 2-3 bullets with specific $ levels (not "nearest support").
8. Chase risk: one calm line (low / elevated / high) + one reason from tools.
9. Optional one-line **Bull case** / **Bear case** when the setup is contested.
10. No triple "Want me to" menus. No "tool-grounded wait for confirmation" filler.
11. Tag VERIFIED only on tape numbers from tools. Structure/read is INFERRED.

**Shape**
```
**{TICKER} — {TIMEFRAME_LABEL} chart** at ${price} (up/down X% today)
Timeframe: Daily (1D) / Weekly (1W) / 1-hour / etc. Always name it in the header.

{3-5 sentence read: setup, range location, vol/RSI, what you wait for.}

**Today**
Opened …, high …, low …, closed … — session note.
Volume … vs average (light / normal / heavy).
52-week range: H / L (source).
6-month range: H / L — where price sits in words + %.

**Structure** (INFERRED)
One short para: trend / base / flush / squeeze feel from the tools.

**Levels that matter**
• Support: a, b, c — thesis fails below nearest
• Resistance: a, b, c — first breakout line nearest
• Distance: ~X% to nearest support, ~Y% to nearest resistance

**What I'm watching**
• Upside: specific level + what it opens
• Downside: specific level + what fails
• Optional third: volume / RSI tell

**Bull case** / **Bear case** (one line each when useful)

Chase risk: low|elevated|high — one reason.
```
""".strip()


def _as_float(v: Any) -> float | None:
    try:
        if v is None or v == "":
            return None
        return float(v)
    except (TypeError, ValueError):
        return None


def _fmt_price(v: Any) -> str:
    f = _as_float(v)
    if f is None:
        return " - "
    if abs(f) >= 1000:
        return f"{f:,.2f}"
    if abs(f) >= 10:
        return f"{f:.2f}"
    return f"{f:.2f}" if abs(f) >= 1 else f"{f:.4f}".rstrip("0").rstrip(".")


def _fmt_pct(v: Any) -> str:
    f = _as_float(v)
    if f is None:
        return " - "
    sign = "+" if f > 0 else ""
    return f"{sign}{f:.2f}%"


def _fmt_vol(v: Any) -> str:
    f = _as_float(v)
    if f is None:
        return " - "
    n = abs(f)
    if n >= 1_000_000_000:
        return f"{f / 1_000_000_000:.2f}B"
    if n >= 1_000_000:
        return f"{f / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{f / 1_000:.1f}K"
    return f"{int(f)}"


def _chg_words(chg: float | None) -> str:
    if chg is None:
        return "flat today"
    if chg > 0.05:
        return f"up {_fmt_pct(chg).lstrip('+')} today"
    if chg < -0.05:
        return f"down {_fmt_pct(abs(chg)).lstrip('+')} today"
    return "flat today"


def _vol_words(ratio: float | None, latest: Any, avg: Any) -> str:
    parts = [f"Volume {_fmt_vol(latest)}"]
    if avg is not None:
        parts.append(f"vs recent average {_fmt_vol(avg)}")
    if ratio is None:
        return " ".join(parts) + "."
    if ratio >= 1.5:
        tag = "heavy"
    elif ratio <= 0.85:
        tag = "light"
    else:
        tag = "normal"
    return f"{' '.join(parts)} ({tag}, ~{ratio:.2f}×).".replace("×).", "x).")


def _window_position_words(price: float | None, lo: float | None, hi: float | None) -> str:
    if price is None or lo is None or hi is None or hi <= lo:
        return ""
    pct = (price - lo) / (hi - lo)
    if pct >= 0.85:
        where = "near the top"
    elif pct <= 0.15:
        where = "near the bottom"
    elif pct >= 0.6:
        where = "about three-quarters up"
    elif pct <= 0.4:
        where = "in the lower half"
    else:
        where = "mid-range"
    return f"sitting {where} that window (~{pct * 100:.0f}%)"


def _session_line(ohlcv: dict[str, Any]) -> str:
    bars = ohlcv.get("recent_bars") or []
    last = bars[-1] if bars else {}
    o = last.get("open") if isinstance(last, dict) else None
    h = last.get("high") if isinstance(last, dict) else None
    l = last.get("low") if isinstance(last, dict) else None
    # RTH bar close (daily) - do not confuse with live AH print
    bar_close = last.get("close") if isinstance(last, dict) else ohlcv.get("last_bar_close")
    live = ohlcv.get("current_price")
    label = (ohlcv.get("price_label") or "").strip() or None
    sess = (ohlcv.get("price_session") or "").strip().lower()
    reg = ohlcv.get("regular_market_price")
    post = ohlcv.get("post_market_price")
    pre = ohlcv.get("pre_market_price")
    ext = ohlcv.get("extended_vs_rth_pct")
    chg = ohlcv.get("change_pct")

    bits: list[str] = []
    if o is not None and h is not None and l is not None and bar_close is not None:
        note = ""
        try:
            if float(bar_close) >= float(h) * 0.995:
                note = " - closed near the high"
            elif float(bar_close) <= float(l) * 1.005:
                note = " - closed near the low"
            elif float(bar_close) > float(o):
                note = " - green RTH"
            elif float(bar_close) < float(o):
                note = " - red RTH"
        except (TypeError, ValueError):
            note = ""
        bits.append(
            f"RTH: open {_fmt_price(o)}, high {_fmt_price(h)}, "
            f"low {_fmt_price(l)}, close {_fmt_price(bar_close)}{note}."
        )
    if sess in ("premarket", "afterhours") or (
        label and label.upper() in ("PRE-MARKET", "AFTER-HOURS")
    ):
        tag = label or ("PRE-MARKET" if sess == "premarket" else "AFTER-HOURS")
        bits.append(
            f"{tag} live {_fmt_price(live)} ({_fmt_pct(chg)} vs prior close)."
        )
        if reg is not None and live is not None:
            bits.append(
                f"RTH regular {_fmt_price(reg)}"
                + (f", ext vs RTH {_fmt_pct(ext)}" if ext is not None else "")
                + "."
            )
        if pre is not None and sess == "premarket":
            bits.append(f"Pre-market print {_fmt_price(pre)}.")
        if post is not None and sess in ("afterhours", "closed"):
            bits.append(f"After-hours print {_fmt_price(post)}.")
    elif live is not None:
        bits.append(f"Last {_fmt_price(live)} ({_fmt_pct(chg)}).")
    return " ".join(bits) if bits else f"Last {_fmt_price(live)} ({_fmt_pct(chg)})."


def _filter_levels(
    levels: list[Any] | None,
    price: float | None,
    *,
    side: str,
    n: int = 3,
) -> list[float]:
    out: list[float] = []
    if not levels or price is None:
        # still return sorted raw floats if no price
        for x in levels or []:
            f = _as_float(x)
            if f is not None:
                out.append(f)
        if side == "support":
            out = sorted(out, reverse=True)
        else:
            out = sorted(out)
        return out[:n]
    for x in levels:
        f = _as_float(x)
        if f is None:
            continue
        if side == "support" and f < price * 0.999:
            out.append(f)
        elif side == "resistance" and f > price * 1.001:
            out.append(f)
    if side == "support":
        out = sorted(set(out), reverse=True)
    else:
        out = sorted(set(out))
    return out[:n]


def _join_levels(levels: list[float]) -> str:
    if not levels:
        return " - "
    return ", ".join(_fmt_price(x) for x in levels)


def _rsi_from_chase_or_tech(chase: dict[str, Any] | None, tech: dict[str, Any] | None) -> float | None:
    for bag in (chase or {}, tech or {}):
        if not isinstance(bag, dict):
            continue
        for key in ("rsi", "rsi_14", "RSI"):
            f = _as_float(bag.get(key))
            if f is not None:
                return f
        excerpt = bag.get("technicals_excerpt") if isinstance(bag.get("technicals_excerpt"), dict) else {}
        for key in ("rsi", "rsi_14", "RSI"):
            f = _as_float(excerpt.get(key))
            if f is not None:
                return f
        # nested indicators
        inds = bag.get("indicators") if isinstance(bag.get("indicators"), dict) else {}
        for key in ("rsi", "rsi_14"):
            f = _as_float(inds.get(key))
            if f is not None:
                return f
    return None


def _chase_line(
    chase: dict[str, Any] | None,
    tech: dict[str, Any] | None,
    ohlcv: dict[str, Any],
) -> str:
    risk = "low"
    reason_bits: list[str] = []
    if isinstance(chase, dict):
        cr = str(chase.get("chase_risk") or "").lower().strip()
        if cr in ("low", "elevated", "high"):
            risk = cr
        flags = chase.get("flags") or []
        if isinstance(flags, list) and flags:
            # humanize a couple flags
            pretty = []
            for fl in flags[:2]:
                s = str(fl).replace("_", " ")
                pretty.append(s)
            if pretty:
                reason_bits.append(", ".join(pretty))
    rsi = _rsi_from_chase_or_tech(chase, tech)
    if rsi is not None:
        if rsi >= 70:
            reason_bits.append(f"RSI ~{rsi:.0f} (hot)")
            if risk == "low":
                risk = "elevated"
        elif rsi <= 30:
            reason_bits.append(f"RSI ~{rsi:.0f} (washed out)")
        else:
            reason_bits.append(f"RSI ~{rsi:.0f}")
    vr = _as_float(ohlcv.get("volume_ratio"))
    if vr is not None and vr <= 0.85 and risk == "low":
        reason_bits.append("quiet volume")
    if not reason_bits:
        reason_bits.append("no extension flags from tools")
    return f"Chase risk: {risk} - {'; '.join(reason_bits[:2])}."


def _default_watching(supports: list[float], resistances: list[float]) -> list[str]:
    lines: list[str] = []
    if resistances:
        r0 = resistances[0]
        if len(resistances) > 1:
            lines.append(
                f"Upside: clean hold above ${_fmt_price(r0)} on strong volume "
                f"opens ${_fmt_price(resistances[1])} next"
            )
        else:
            lines.append(
                f"Upside: clean hold above ${_fmt_price(r0)} on strong volume opens the path higher"
            )
    else:
        lines.append("Upside: wait for a volume break of nearest resistance (levels thin).")
    if supports:
        s0 = supports[0]
        if len(supports) > 1:
            lines.append(
                f"Downside: lose ${_fmt_price(s0)} on strong volume "
                f"and next bids sit near ${_fmt_price(supports[1])}"
            )
        else:
            lines.append(
                f"Downside: lose ${_fmt_price(s0)} on strong volume and the base fails"
            )
    else:
        lines.append("Downside: lose nearest support on strong volume (levels thin).")
    return lines


def _is_thin_read(read: str | None) -> bool:
    """True when the 'story' is filler / too short to ship alone."""
    t = (read or "").strip()
    if not t:
        return True
    if len(t) < 120:
        return True
    low = t.lower()
    fillers = (
        "tool-grounded",
        "wait for confirmation at the marked",
        "levels and tape below",
        "write 2-3 plain sentences",
        "replace the italic placeholder",
    )
    if any(f in low for f in fillers):
        return True
    return False


def auto_structure_read(
    ticker: str,
    ohlcv: dict[str, Any] | None = None,
    *,
    chase: dict[str, Any] | None = None,
    tech: dict[str, Any] | None = None,
    timeframe: str = "D",
) -> str:
    """Build a multi-sentence chart story from tools (no model required)."""
    t = (ticker or "").strip().upper() or "TICKER"
    o = ohlcv if isinstance(ohlcv, dict) else {}
    price = _as_float(o.get("current_price"))
    chg = _as_float(o.get("change_pct"))
    wh = _as_float(o.get("window_high"))
    wl = _as_float(o.get("window_low"))
    h52 = _as_float(o.get("high_52w"))
    l52 = _as_float(o.get("low_52w"))
    vr = _as_float(o.get("volume_ratio"))
    rsi = _rsi_from_chase_or_tech(chase, tech)
    supports = _filter_levels(o.get("support_levels"), price, side="support")
    resistances = _filter_levels(o.get("resistance_levels"), price, side="resistance")
    tf = (timeframe or "D").strip()

    sents: list[str] = []

    # Where we are
    pos = _window_position_words(price, wl, wh)
    if price is not None and chg is not None:
        lead = f"**{t}** on the {tf} is ${_fmt_price(price)} ({_chg_words(chg)})"
    elif price is not None:
        lead = f"**{t}** on the {tf} is ${_fmt_price(price)}"
    else:
        lead = f"**{t}** on the {tf}"
    if pos:
        lead += f", {pos} of the 6-month window"
        if wl is not None and wh is not None:
            lead += f" (${_fmt_price(wl)}–${_fmt_price(wh)})"
    lead += "."
    sents.append(lead)

    # 52w context
    if price is not None and h52 is not None and l52 is not None and h52 > l52:
        from_high = (h52 - price) / h52 * 100.0
        from_low = (price - l52) / l52 * 100.0 if l52 else None
        if from_high >= 40:
            sents.append(
                f"Still well off the 52w high (${_fmt_price(h52)}) — about "
                f"{from_high:.0f}% below the peak — with 52w low at ${_fmt_price(l52)}."
            )
        elif from_high <= 10:
            sents.append(
                f"Pressing the top of the 52w range (${_fmt_price(l52)}–${_fmt_price(h52)})."
            )
        else:
            bit = f"~{from_high:.0f}% under the 52w high (${_fmt_price(h52)})"
            if from_low is not None:
                bit += f", ~{from_low:.0f}% off the 52w low (${_fmt_price(l52)})"
            sents.append(bit + ".")

    # Volume + RSI regime
    reg_bits: list[str] = []
    if vr is not None:
        if vr >= 1.5:
            reg_bits.append(f"volume is heavy (~{vr:.2f}x average)")
        elif vr <= 0.85:
            reg_bits.append(f"volume is quiet (~{vr:.2f}x average)")
        else:
            reg_bits.append(f"volume is about average (~{vr:.2f}x)")
    if rsi is not None:
        if rsi >= 70:
            reg_bits.append(f"RSI ~{rsi:.0f} is extended/hot")
        elif rsi <= 35:
            reg_bits.append(f"RSI ~{rsi:.0f} is washed / oversold territory")
        elif rsi <= 45:
            reg_bits.append(f"RSI ~{rsi:.0f} is soft, not washed")
        else:
            reg_bits.append(f"RSI ~{rsi:.0f} is mid-range")
    if reg_bits:
        sents.append("Tape context: " + "; ".join(reg_bits) + ".")

    # Nearest levels + setup label
    if price is not None and supports:
        dist_s = (price - supports[0]) / price * 100.0
        sents.append(
            f"Nearest support sits near ${_fmt_price(supports[0])} "
            f"(~{dist_s:.1f}% below); lose that on volume and the bounce thesis weakens."
        )
    if price is not None and resistances:
        dist_r = (resistances[0] - price) / price * 100.0
        sents.append(
            f"First resistance is ${_fmt_price(resistances[0])} "
            f"(~{dist_r:.1f}% above) — that is the first breakout line to clear."
        )

    # Setup tag
    setup = "range / mean-revert"
    if price is not None and wl is not None and wh is not None and wh > wl:
        pct = (price - wl) / (wh - wl)
        if pct <= 0.2 and (rsi is None or rsi <= 40):
            setup = "lower-range base / potential reclaim"
        elif pct >= 0.85:
            setup = "upper-range / extension risk"
        elif chg is not None and chg <= -3 and (rsi is not None and rsi <= 40):
            setup = "flush into support"
        elif chg is not None and chg >= 3 and (rsi is not None and rsi >= 55):
            setup = "momentum day inside the range"
    sents.append(
        f"Setup read (INFERRED): {setup}. Wait for a volume confirm at the marked "
        f"break/fail lines — do not front-run a dead bounce."
    )

    return " ".join(sents)


def _structure_paragraph(
    ohlcv: dict[str, Any],
    *,
    chase: dict[str, Any] | None,
    tech: dict[str, Any] | None,
    price: float | None,
    supports: list[float],
    resistances: list[float],
) -> str:
    """One short structure para for the Structure section."""
    bits: list[str] = []
    wh = _as_float(ohlcv.get("window_high"))
    wl = _as_float(ohlcv.get("window_low"))
    chg = _as_float(ohlcv.get("change_pct"))
    rsi = _rsi_from_chase_or_tech(chase, tech)
    if price is not None and wl is not None and wh is not None and wh > wl:
        pct = (price - wl) / (wh - wl) * 100.0
        bits.append(f"price is ~{pct:.0f}% up the 6mo window")
    if supports and resistances and price is not None:
        bits.append(
            f"boxed between ${_fmt_price(supports[0])} support and "
            f"${_fmt_price(resistances[0])} resistance"
        )
    if chg is not None:
        if chg >= 2:
            bits.append("session is a real up-day, not noise")
        elif chg <= -2:
            bits.append("session is a real down-day")
    if rsi is not None:
        bits.append(f"momentum (RSI ~{rsi:.0f}) " + (
            "is oversold-ish" if rsi <= 35 else "is extended" if rsi >= 70 else "is neutral-to-soft"
        ))
    if not bits:
        return "Structure from tools is thin — lean on the chart swings more than the labels."
    return "Structure (INFERRED): " + "; ".join(bits) + "."


def _bull_bear_lines(
    price: float | None,
    supports: list[float],
    resistances: list[float],
    rsi: float | None,
) -> tuple[str, str]:
    if resistances and price is not None:
        bull = (
            f"Bull: reclaim/hold above ${_fmt_price(resistances[0])} on volume "
            f"and the path opens toward "
            f"${_fmt_price(resistances[1]) if len(resistances) > 1 else 'the next swing high'}."
        )
    else:
        bull = "Bull: volume break of nearest resistance turns this into a trend day, not a scalp."
    if supports and price is not None:
        bear = (
            f"Bear: lose ${_fmt_price(supports[0])} on volume "
            f"and the next bid is near "
            f"${_fmt_price(supports[1]) if len(supports) > 1 else 'the window floor'}."
        )
    else:
        bear = "Bear: lose nearest support on volume and the base is done."
    if rsi is not None and rsi <= 35:
        bull = bull.rstrip(".") + " (oversold RSI keeps a bounce live until support breaks)."
    if rsi is not None and rsi >= 70:
        bear = bear.rstrip(".") + " (hot RSI raises chase/extension risk)."
    return bull, bear


def format_chart_read(
    ticker: str,
    ohlcv: dict[str, Any] | None = None,
    *,
    chase: dict[str, Any] | None = None,
    tech: dict[str, Any] | None = None,
    read: str | None = None,
    watching: list[str] | None = None,
    invalidation: float | None = None,
    breakout: float | None = None,
    include_placeholder_read: bool = False,
    timeframe: str = "D",
    auto_read: bool = True,
) -> str:
    """Build a human-readable chart read from tool payloads.

    When ``read`` is missing or thin and ``auto_read`` is True, synthesizes a
    multi-sentence structure take from OHLCV/tech so Discord is never a stub.
    """
    t = (ticker or "").strip().upper() or "TICKER"
    o = ohlcv if isinstance(ohlcv, dict) else {}
    price = _as_float(o.get("current_price"))
    chg = _as_float(o.get("change_pct"))
    rsi = _rsi_from_chase_or_tech(chase, tech)

    supports = _filter_levels(o.get("support_levels"), price, side="support")
    resistances = _filter_levels(o.get("resistance_levels"), price, side="resistance")
    inv = _as_float(invalidation) or (supports[0] if supports else None)
    brk = _as_float(breakout) or (resistances[0] if resistances else None)

    # Prefer model/read if it has substance; else auto-generate
    story = (read or "").strip()
    if auto_read and _is_thin_read(story):
        story = auto_structure_read(
            t, o, chase=chase, tech=tech, timeframe=timeframe
        )
    elif not story and include_placeholder_read and not auto_read:
        story = (
            "_Write 3-5 plain sentences: setup, where price sits in the range, "
            "volume/RSI context, what confirmation you wait for._"
        )

    lines: list[str] = []
    header_price = _fmt_price(price) if price is not None else " - "
    # Always name the timeframe so Discord users don't reverse-engineer the TF.
    try:
        from src.agent.chart_tools import timeframe_label

        tf_lab = timeframe_label(timeframe)
    except Exception:
        tf_lab = str(timeframe or "D")
    tf_code = str(timeframe or "D").strip().upper() or "D"
    lines.append(
        f"**{t} — {tf_lab} ({tf_code}) chart** at ${header_price} ({_chg_words(chg)})"
    )
    lines.append("")

    if story:
        lines.append(story)
        lines.append("")

    # Today
    lines.append("**Today**")
    lines.append(_session_line(o))
    lines.append(
        _vol_words(
            _as_float(o.get("volume_ratio")),
            o.get("volume_latest") or o.get("volume"),
            o.get("volume_avg_20d") or o.get("volume_avg"),
        )
    )
    h52 = o.get("high_52w")
    l52 = o.get("low_52w")
    src52 = o.get("high_52w_source") or "tool"
    lines.append(f"52-week range: ${_fmt_price(h52)} / ${_fmt_price(l52)} ({src52}).")
    wh = o.get("window_high")
    wl = o.get("window_low")
    pos = _window_position_words(price, _as_float(wl), _as_float(wh))
    if wh is not None or wl is not None:
        tail = f" — {pos}" if pos else " (period window only, not 52w)"
        lines.append(f"6-month range: ${_fmt_price(wh)} / ${_fmt_price(wl)}{tail}.")
    if rsi is not None:
        lines.append(f"RSI ~{rsi:.1f} (from technicals this turn).")
    lines.append("")

    # Structure
    lines.append("**Structure**")
    lines.append(
        _structure_paragraph(
            o,
            chase=chase,
            tech=tech,
            price=price,
            supports=supports,
            resistances=resistances,
        )
    )
    lines.append("")

    # Levels
    lines.append("**Levels that matter**")
    if supports:
        fail = (
            f" — **below ${_fmt_price(inv)} the setup is broken**"
            if inv is not None
            else ""
        )
        lines.append(f"• Support: {_join_levels(supports)}{fail}")
    else:
        lines.append("• Support: thin from tools — use swing lows on the chart")
    if resistances:
        bo = (
            f" — **first breakout line ${_fmt_price(brk)}**"
            if brk is not None
            else ""
        )
        lines.append(f"• Resistance: {_join_levels(resistances)}{bo}")
    else:
        lines.append("• Resistance: thin from tools — use swing highs on the chart")
    if price is not None and supports and resistances:
        ds = (price - supports[0]) / price * 100.0
        dr = (resistances[0] - price) / price * 100.0
        lines.append(
            f"• Distance: ~{ds:.1f}% to nearest support, ~{dr:.1f}% to nearest resistance"
        )
    lines.append("")

    # Watching
    lines.append("**What I'm watching**")
    watch = watching if watching else _default_watching(supports, resistances)
    for w in watch[:3]:
        lines.append(f"• {w.lstrip('• ').strip()}")
    lines.append("")

    # Bull / bear
    bull, bear = _bull_bear_lines(price, supports, resistances, rsi)
    lines.append(f"**{bull}**")
    lines.append(f"**{bear}**")
    lines.append("")

    lines.append(_chase_line(chase if isinstance(chase, dict) else None, tech, o))
    return "\n".join(lines).strip() + "\n"


def chart_prefetch_grounding_message(
    ticker: str,
    timeframe: str,
    chart_meta: dict[str, Any],
    ohlcv: dict[str, Any] | None = None,
    chase: dict[str, Any] | None = None,
    tech: dict[str, Any] | None = None,
) -> str:
    """User-role message after chart prefetch: skeleton + rules, no infra dump."""
    t = (ticker or "").strip().upper()
    tf = (timeframe or "D").strip()
    ready = bool(chart_meta.get("image_ready") or chart_meta.get("attachment_path"))
    source = chart_meta.get("source") or "none"

    skeleton = format_chart_read(
        t,
        ohlcv or {},
        chase=chase,
        tech=tech,
        timeframe=tf,
        auto_read=True,
        include_placeholder_read=False,
    )

    if ready:
        attach_note = (
            "A chart PNG is attached this turn. Do not claim the chart failed. "
            "Do not write image_ready, is_backup, queued, or host status. "
            "Do not open with a tool-status line."
        )
    else:
        attach_note = (
            "No chart PNG attached this turn (fetch failed or file missing). "
            "Still write the full tape/levels read from numbers below. "
            "Do not invent image_ready=true or claim a chart was queued."
        )
    source_note = ""
    if ready and source and source not in ("none", "tv"):
        source_note = f" Source={source} (optional one-word mention only)."

    try:
        from src.agent.chart_tools import timeframe_label

        tf_lab = chart_meta.get("timeframe_label") or timeframe_label(tf)
    except Exception:
        tf_lab = chart_meta.get("timeframe_label") or tf

    return (
        f"[CHART READ] {t} @ {tf_lab} ({tf}). {attach_note}{source_note}\n\n"
        "Write the Discord reply in the full human-readable chart shape "
        "(header WITH timeframe label, 3-5 sentence take, Today, Structure, Levels, "
        "Watching, bull/bear, chase). Always state the timeframe in the first line. "
        "You may tighten the grounded skeleton below but do NOT collapse it into a "
        "3-line stub. No 'tool-grounded wait for confirmation' filler. "
        "No Live tape / Want me to menus. No inventing prices.\n\n"
        "Grounded skeleton (numbers VERIFIED from tools — ship at least this substance):\n"
        f"{skeleton}"
    )


def unwrap_tool_value(result: dict[str, Any] | None) -> dict[str, Any]:
    """Pull the inner value dict from a tool envelope."""
    if not isinstance(result, dict):
        return {}
    val = result.get("value")
    if isinstance(val, dict):
        return val
    # Some paths return flat dicts
    if "current_price" in result or "support_levels" in result:
        return result
    return {}
