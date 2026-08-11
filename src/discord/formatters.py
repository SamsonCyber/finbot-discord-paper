"""
Raven Discord Bot — Embed Formatters

Every type of Discord embed is built here. To change how any alert looks,
edit the relevant function. Each returns a discord.Embed ready to send.
"""

from __future__ import annotations

import html as _html
from datetime import datetime

import discord

from .config import (
    BOT_FOOTER,
    BRAND_COLOR,
    DANGER_COLOR,
    DIRECTION_EMOJI,
    FILING_COLORS,
    FILING_EMOJI,
    IMPACT_EMOJI,
    LEVEL_CONFIG,
    MUTED_COLOR,
    QUANT_ALERT_CONFIG,
    SENTIMENT_CONFIG,
    SEVERITY_COLORS,
    SUCCESS_COLOR,
    WARNING_COLOR,
)
from .utils import bar

# ── Real-Time Scanner ─────────────────────────────────────────────────

_RT_ROUTE_STYLE = {
    "high":   {"color": 0xC9A227, "tag": "HIGH CONVICTION"},
    "medium": {"color": BRAND_COLOR, "tag": "WATCH"},
    "low":    {"color": MUTED_COLOR, "tag": "RADAR"},
}
_RT_SIGNAL_LABELS = {
    "BREAKOUT": "Breakout", "RVOL_SPIKE": "Volume Surge", "GAP_AND_GO": "Gap & Go",
    "MOMENTUM_ACCEL": "Momentum", "OPTIONS_FLOW": "Options Flow", "UW_FLOW": "UW Flow",
    "INSIDER_BUY": "Insider Buy", "CONGRESS": "Congress", "DARK_POOL": "Dark Pool",
    "OVERSOLD_RECLAIM": "Oversold Reclaim", "FIRST_LEG_RECOVERY": "First-Leg Recovery",
    "QULLA_PULLBACK": "Qullamaggie Pullback", "EPISODIC_PIVOT": "Episodic Pivot",
    "VCP_BREAKOUT": "Coil Breakout", "HIGH_52W_BREAKOUT": "52-Week High Breakout",
    "FLOW_ACCUMULATION": "Flow Cluster", "SQUEEZE_SETUP": "Squeeze Setup",
    "STEALTH_ACCUMULATION": "Stealth Accumulation",
}
_RT_TIER_LABELS = {
    "tier1_core": "Tier 1 · Core", "tier2_watch": "Tier 2 · Watch",
    "tier3_radar": "Tier 3 · Radar",
}


def format_realtime_alert(alert: dict) -> discord.Embed:
    """Build the confluence card for a real-time scanner alert (dict from the engine)."""
    symbol = alert.get("symbol", "?")
    route = alert.get("route", "low")
    style = _RT_ROUTE_STYLE.get(route, _RT_ROUTE_STYLE["low"])
    sentiment = (alert.get("sentiment") or "BULLISH").upper()
    sent = SENTIMENT_CONFIG.get(sentiment, SENTIMENT_CONFIG["NEUTRAL"])
    primary = alert.get("primary", "") or ""
    primary_label = _RT_SIGNAL_LABELS.get(primary, primary.replace("_", " ").title())
    conv = float(alert.get("conviction", 0) or 0)

    n_sig = len(alert.get("signals", []))
    title_tag = " · PREMIUM" if alert.get("premium") else ""
    e = discord.Embed(title=f"{sent['emoji']} {symbol} — {primary_label}{title_tag}",
                      color=style["color"])

    lines = []
    for s in alert.get("signals", []):
        lab = _RT_SIGNAL_LABELS.get(s.get("type", ""), s.get("type", ""))
        det = s.get("detail", "")
        lines.append(f"• **{lab}** — {det}" if det else f"• **{lab}**")
    head = f"{style['tag']} · conviction {conv:.2f}"
    if n_sig > 1:
        head += f" · {n_sig} signals aligned"
    e.add_field(name=head, value="\n".join(lines) or "—", inline=False)

    # Edge tags (consolidated confluence flags)
    edge = []
    if alert.get("premium"):
        edge.append("PREMIUM pair (first-leg + Qulla)")
    if alert.get("flow_confirmed"):
        edge.append("smart-money flow confirmed")
    if alert.get("flow_conflict"):
        edge.append("⚠️ flow disagrees — capped")
    if alert.get("demoted_chase"):
        edge.append("⚠️ extended — wait for pullback")
    if edge:
        e.add_field(name="Edge", value=" · ".join(edge), inline=False)

    price = float(alert.get("price", 0) or 0)
    chg = float(alert.get("change_pct", 0) or 0)
    rvol = float(alert.get("rvol", 0) or 0)
    rsi = float(alert.get("rsi", 0) or 0)
    snap = []
    if price:
        snap.append(f"${price:,.2f}")
    if chg:
        snap.append(f"{chg:+.1f}%")
    if rvol:
        snap.append(f"RVOL {rvol:.1f}x")
    if rsi:
        snap.append(f"RSI {rsi:.0f}")
    if snap:
        e.add_field(name="Snapshot", value=" · ".join(snap), inline=True)

    meta = " · ".join(x for x in [
        alert.get("sector") or "", _RT_TIER_LABELS.get(alert.get("tier", ""), "")
    ] if x)
    if meta:
        e.add_field(name="Context", value=meta, inline=True)
    if not alert.get("bias_ok", True):
        e.add_field(name="⚠️ Off-profile",
                    value="Outside your tech-bias filter", inline=True)

    e.set_footer(text=BOT_FOOTER)
    return e


# ── Plain English Translator ─────────────────────────────────────────

def translate_alert(alert) -> dict:
    """Turn a QuantAlert into plain English.

    Returns dict with: title, what, why_care, action_hint, severity_word
    """
    d = alert.details
    sym = alert.symbol
    price = d.get("price", 0)
    chg = d.get("price_change_pct", 0)
    direction = alert.direction
    conf = alert.confidence

    if direction in ("LONG", "BULLISH"):
        dir_word, dir_action = "bullish", "buying"
    elif direction in ("SHORT", "BEARISH"):
        dir_word, dir_action = "bearish", "selling"
    else:
        dir_word, dir_action = "mixed", "moving"

    sev_map = {"LOW": "heads up", "MEDIUM": "notable", "HIGH": "important", "CRITICAL": "urgent"}
    sev_word = sev_map.get(alert.severity, "notable")

    result = {"severity_word": sev_word, "title": "", "what": "", "why_care": "", "action_hint": ""}

    if alert.alert_type == "VOLUME_SPIKE":
        mult = d.get("multiplier", 0)
        result["title"] = f"{sym} is trading {mult:.0f}x its normal volume"
        result["what"] = f"Way more shares than usual are changing hands on {sym} right now \u2014 {mult:.1f} times the average."
        if mult >= 5:
            result["why_care"] = "This level of volume usually means a big event \u2014 earnings, news, or institutional repositioning. Expect a move."
        elif mult >= 3:
            result["why_care"] = "This much volume often precedes a significant price move. Big players are active."
        else:
            result["why_care"] = "Something is stirring. Worth watching to see if it accelerates."
        if chg > 0:
            result["action_hint"] = f"Price is up {chg:+.1f}% and volume confirms \u2014 buyers are in control."
        elif chg < 0:
            result["action_hint"] = f"Price is down {chg:.1f}% with heavy selling volume \u2014 watch your positions."
        else:
            result["action_hint"] = "Price hasn't moved much yet despite volume \u2014 the move might be coming."

    elif alert.alert_type == "VPIN_WARNING":
        vpin = d.get("vpin", 0)
        result["title"] = f"Smart money is active on {sym}"
        result["what"] = f"Our informed-trading detector (VPIN) just spiked to {vpin:.0%}. This means traders with better information are likely making moves."
        result["why_care"] = "When smart money trades heavily, price usually follows within minutes. They know something the market hasn't priced in yet."
        result["action_hint"] = f"The signal is {dir_word}. If you're holding {sym}, stay alert for a quick move."

    elif alert.alert_type == "FLOW_SHIFT":
        trend = d.get("trend", "")
        prev = d.get("prev_trend", "")
        result["title"] = f"{sym} order flow just flipped"
        result["what"] = f"The balance of buying vs selling on {sym} just shifted \u2014 was {prev.lower()}, now {trend.lower()}."
        if "ACCUMULATING" in trend.upper():
            result["why_care"] = "Buyers are stepping in. This often signals the start of an upward move."
            result["action_hint"] = "Consider watching for a breakout above recent highs."
        elif "DISTRIBUTING" in trend.upper():
            result["why_care"] = "Sellers are taking over. This can precede a drop."
            result["action_hint"] = "If you're long, consider tightening your stop-loss."
        else:
            result["why_care"] = "Flow is now balanced \u2014 previous trend may be losing steam."
            result["action_hint"] = "Wait for a clearer signal before acting."

    elif alert.alert_type == "MOMENTUM_BREAK":
        mom = d.get("momentum", "").replace("_", " ").lower()
        prev = d.get("prev_momentum", "").replace("_", " ").lower()
        result["title"] = f"{sym} momentum just shifted to {mom}"
        result["what"] = f"Price momentum on {sym} changed from {prev} to {mom}."
        if "strong up" in mom:
            result["why_care"] = "Strong upward momentum \u2014 price is accelerating higher."
            result["action_hint"] = "Trend is your friend. Consider riding it with a trailing stop."
        elif "strong down" in mom:
            result["why_care"] = "Strong downward momentum \u2014 selling is accelerating."
            result["action_hint"] = "Not the time to catch a falling knife. Wait for stabilization."
        else:
            result["why_care"] = "Momentum is shifting \u2014 the previous trend may be weakening."
            result["action_hint"] = "Watch for confirmation before making a move."

    elif alert.alert_type == "MEAN_REV_EXTREME":
        z = d.get("z_score", 0)
        result["title"] = f"{sym} price is stretched to an extreme"
        if z > 0:
            result["what"] = f"{sym} has moved unusually far above its average price (z-score: {z:+.1f})."
            result["why_care"] = "When price gets this extended, it often snaps back. Think of a rubber band \u2014 the further it stretches, the harder it pulls back."
            result["action_hint"] = "If you're long, consider taking some profit. New longs here are risky."
        else:
            result["what"] = f"{sym} has dropped unusually far below its average price (z-score: {z:+.1f})."
            result["why_care"] = "Oversold conditions like this often lead to a bounce. Could be a buying opportunity \u2014 but confirm the selling has actually stopped first."
            result["action_hint"] = "Watch for a reversal candle or volume dry-up before buying the dip."

    elif alert.alert_type == "SIGNAL_FLIP":
        new_d = d.get("new_direction", "")
        score = d.get("score", 50)
        result["title"] = f"{sym} overall signal just flipped to {new_d.lower()}"
        result["what"] = f"Our composite analysis of {sym} (combining volume, flow, momentum, and more) just changed direction. Confidence: {score:.0f}%."
        if "LONG" in new_d or "BULLISH" in new_d:
            result["why_care"] = "Multiple indicators are now pointing up together. This is a stronger signal than any single metric."
            result["action_hint"] = f"Bullish setup forming on {sym}. Consider entries on pullbacks."
        else:
            result["why_care"] = "Multiple indicators are now pointing down together. Caution warranted."
            result["action_hint"] = f"Bearish setup on {sym}. Not ideal for new long positions."

    elif alert.alert_type == "NEWS_CATALYST":
        headline = d.get("news_headline", "")
        mult = d.get("volume_multiplier", 0)
        result["title"] = f"News breaking on {sym}"
        result["what"] = f'"{headline[:120]}"'
        if mult >= 1.5:
            result["why_care"] = f"Volume is {mult:.1f}x normal alongside this headline \u2014 the market is reacting. News + volume = high conviction signal."
            result["action_hint"] = f"This is a catalyzed move. Direction is {dir_word} \u2014 trade with the flow, not against it."
        else:
            result["why_care"] = "News just dropped but volume hasn't reacted yet. Could be a nothing-burger, or the move hasn't started."
            result["action_hint"] = "Wait to see if volume picks up before acting on the headline alone."

    else:
        result["title"] = f"{sym} \u2014 {alert.alert_type.replace('_', ' ').title()}"
        result["what"] = alert.headline
        result["why_care"] = f"Confidence: {conf:.0f}%. Direction: {dir_word}."
        result["action_hint"] = "Monitor this ticker for follow-through."

    # Add VIX context to the "why_care" section
    vix = d.get('vix_current', 0)
    if vix > 30:
        result["why_care"] += f'\n\U0001f4b0 **VIX at {vix:.0f} \u2014 historically a contrarian buy zone.** Extreme fear often marks the bottom.'
    elif vix > 20:
        result["why_care"] += f'\n\u26a0\ufe0f VIX at {vix:.0f} (elevated) \u2014 signals less reliable in volatile markets. Size down.'
    elif 0 < vix < 12:
        result["why_care"] += f'\n\U0001f634 VIX at {vix:.0f} (calm) \u2014 mean reversion signals strengthened in this environment.'

    return result


# ── Simple Alert (plain English, no jargon) ───────────────────────────

def format_simple_alert(alert) -> discord.Embed:
    """Format an alert for 'simple' tier users."""
    t = translate_alert(alert)
    d = alert.details

    if alert.direction in ("LONG", "BULLISH"):
        color = SUCCESS_COLOR
    elif alert.direction in ("SHORT", "BEARISH"):
        color = DANGER_COLOR
    else:
        color = WARNING_COLOR

    conf = alert.confidence
    conf_text = "High confidence" if conf >= 75 else "Moderate confidence" if conf >= 55 else "Low confidence"

    e = discord.Embed(title=t["title"], color=color, timestamp=datetime.fromtimestamp(alert.timestamp))
    e.description = f"{t['what']}\n\n**Why this matters:** {t['why_care']}\n\n\U0001f4a1 {t['action_hint']}"

    price = d.get("price", 0)
    chg = d.get("price_change_pct", 0)
    footer_parts = [conf_text]
    if price:
        arrow = "+" if chg >= 0 else ""
        footer_parts.append(f"${price:.2f} ({arrow}{chg:.1f}%)")
    footer_parts.append(BOT_FOOTER)
    e.set_footer(text="  \u2022  ".join(footer_parts))

    if alert.alert_type == "NEWS_CATALYST":
        url = d.get("news_url", "")
        source = d.get("news_source", "")
        if url:
            e.add_field(name="Source", value=f"[{source or 'Read article'}]({url})", inline=True)

    return e


# ── Full Quant Alert ──────────────────────────────────────────────────

def format_quant_alert(alert) -> discord.Embed:
    """Rich embed for a multi-signal quant alert."""
    cfg = QUANT_ALERT_CONFIG.get(alert.alert_type, {"emoji": "\U0001f4ca", "color": BRAND_COLOR, "label": alert.alert_type})
    color = SEVERITY_COLORS.get(alert.severity, cfg["color"])
    dir_emoji = DIRECTION_EMOJI.get(alert.direction, "\u26aa")

    e = discord.Embed(color=color, timestamp=datetime.fromtimestamp(alert.timestamp))
    e.set_author(name=f"{cfg['emoji']}  {alert.symbol}  \u2022  {cfg['label']}")
    e.description = alert.headline

    d = alert.details
    price = d.get("price", 0)
    chg = d.get("price_change_pct", 0)
    if price > 0:
        e.add_field(name="Price", value=f"**${price:.2f}**\n`{chg:+.2f}%`", inline=True)

    conf = alert.confidence
    vix_note = ""
    vix_val = d.get('vix_current', 0)
    if vix_val > 30:
        vix_note = "\n*VIX spike \u2014 contrarian edge*"
    elif vix_val > 20:
        vix_note = "\n*VIX elevated \u2014 lower reliability*"
    e.add_field(name="Confidence", value=f"**{conf:.0f}%** {bar(conf, 100, 8)}{vix_note}", inline=True)
    e.add_field(name="Signal", value=f"{dir_emoji} **{alert.direction}**", inline=True)

    if alert.alert_type == "VOLUME_SPIKE":
        mult = d.get("multiplier", 0)
        vol = d.get("volume", 0)
        base = d.get("baseline", 0)
        e.add_field(name="Volume", value=f"**{mult:.1f}x** normal\n{vol:,} vs {base:,} avg\n{bar(mult, 6.0, 12)}", inline=False)
    elif alert.alert_type == "VPIN_WARNING":
        vpin = d.get("vpin", 0)
        level = d.get("vpin_level", "")
        e.add_field(name="VPIN (Informed Trading)", value=f"**{vpin:.3f}** \u2014 {level}\n{bar(vpin, 1.0, 12)}\n*Smart money is moving*", inline=False)
    elif alert.alert_type == "FLOW_SHIFT":
        trend = d.get("trend", "")
        delta = d.get("cumulative_delta", 0)
        prev = d.get("prev_trend", "")
        e.add_field(name="Order Flow", value=f"**{prev}** \u2192 **{trend}**\nCumulative delta: `{delta:+,.0f}`", inline=False)
    elif alert.alert_type == "MOMENTUM_BREAK":
        mom = d.get("momentum", "").replace("_", " ")
        prev = d.get("prev_momentum", "").replace("_", " ")
        e.add_field(name="Momentum", value=f"**{prev}** \u2192 **{mom}**", inline=False)
    elif alert.alert_type == "MEAN_REV_EXTREME":
        z = d.get("z_score", 0)
        sig = d.get("signal", "")
        e.add_field(name="Mean Reversion", value=f"Z-score: **{z:+.2f}**\nSignal: {sig}\n*Price extended \u2014 reversion likely*", inline=False)
    elif alert.alert_type == "SIGNAL_FLIP":
        prev_d = d.get("prev_direction", "")
        new_d = d.get("new_direction", "")
        score = d.get("score", 50)
        prev_emoji = DIRECTION_EMOJI.get(prev_d, "\u26aa")
        new_emoji = DIRECTION_EMOJI.get(new_d, "\u26aa")
        e.add_field(name="Direction Change", value=f"{prev_emoji} {prev_d} \u2192 {new_emoji} **{new_d}**\nComposite score: **{score:.0f}%**", inline=False)
    elif alert.alert_type == "NEWS_CATALYST":
        headline = d.get("news_headline", "")
        url = d.get("news_url", "")
        source = d.get("news_source", "")
        summary = d.get("news_summary", "")
        mult = d.get("volume_multiplier", 0)
        price_chg = d.get("price_change_pct", 0)
        headline_text = f"[{headline}]({url})" if url else f"*{headline}*"
        e.add_field(name="\U0001f4f0 Headline", value=f"{headline_text}\nSource: {source}", inline=False)
        if summary:
            e.add_field(name="Summary", value=summary[:300], inline=False)
        if mult >= 1.5:
            e.add_field(name="Volume", value=f"**{mult:.1f}x** during news", inline=True)
        if price_chg:
            arrow = "+" if price_chg >= 0 else ""
            e.add_field(name="Price Move", value=f"**{arrow}{price_chg:.1f}%**", inline=True)

    # VIX-adjusted footer — bake market context into every alert
    vix = d.get('vix_current', 0)
    footer_parts = [BOT_FOOTER, alert.severity]
    if vix > 35:
        footer_parts.append(f"VIX {vix:.0f} \u2014 CONTRARIAN BUY ZONE")
    elif vix > 25:
        footer_parts.append(f"VIX {vix:.0f} \u2014 size down, signals noisy")
    elif vix > 18:
        footer_parts.append(f"VIX {vix:.0f}")
    elif 0 < vix < 13:
        footer_parts.append(f"VIX {vix:.0f} \u2014 calm, MR signals strong")

    e.set_footer(text="  \u2022  ".join(footer_parts))
    return e


# ── Legacy Volume Alert ───────────────────────────────────────────────

def format_volume_alert(alert) -> discord.Embed:
    """Rich embed for a volume spike alert (legacy VolumeAlert type)."""
    cfg = LEVEL_CONFIG.get(alert.level, LEVEL_CONFIG["ELEVATED"])
    e = discord.Embed(color=cfg["color"], timestamp=datetime.fromtimestamp(alert.timestamp))
    e.set_author(name=f"{cfg['emoji']}  {alert.symbol}  \u2022  {cfg['label']}")
    e.add_field(name="Volume", value=f"**{alert.current_volume:,}**\nvs {alert.baseline_volume:,} avg", inline=True)
    e.add_field(name="Multiplier", value=f"**{alert.multiplier:.1f}x** normal\n{bar(alert.multiplier, 6.0, 10)}", inline=True)
    e.add_field(name="Price", value=f"**${alert.price:.2f}**\n`{alert.price_change_pct:+.2f}%` today", inline=True)
    e.set_footer(text=BOT_FOOTER)
    return e


# ── News Embed ────────────────────────────────────────────────────────

def format_news_embed(news: dict, analysis: dict, tier: str = "normal") -> discord.Embed:
    """Format a news item for the #stock-news channel."""
    sentiment = analysis.get("sentiment", "NEUTRAL")
    impact = analysis.get("impact", "MEDIUM")
    scfg = SENTIMENT_CONFIG.get(sentiment, SENTIMENT_CONFIG["NEUTRAL"])
    imp_emoji = IMPACT_EMOJI.get(impact, "\U0001f4cc")

    headline = news.get("headline", "")
    url = news.get("url", "")
    source = news.get("source", "unknown")
    symbols = news.get("symbols", [])
    tickers_str = "  ".join(f"**${s}**" for s in symbols)

    e = discord.Embed(color=scfg["color"])
    e.set_author(name=f"{scfg['emoji']} {scfg['word']}  \u2022  {imp_emoji} {impact} impact  \u2022  {tickers_str}")
    e.title = headline[:256]
    if url:
        e.url = url

    if tier == "simple":
        ai_summary = analysis.get("summary", "")
        action = analysis.get("action", "")
        e.description = f"{ai_summary}\n\n\U0001f4a1 {action}" if action else ai_summary
    elif tier == "pro":
        ai_summary = analysis.get("summary", "")
        action = analysis.get("action", "")
        raw_summary = news.get("summary", "")
        e.description = f"**AI Take:** {ai_summary}"
        if action:
            e.add_field(name="\U0001f4a1 Action", value=action, inline=False)
        if raw_summary:
            e.add_field(name="Raw Summary", value=raw_summary[:400], inline=False)
        e.add_field(name="Source", value=source, inline=True)
        e.add_field(name="Sentiment", value=f"{scfg['emoji']} {sentiment}", inline=True)
        e.add_field(name="Impact", value=f"{imp_emoji} {impact}", inline=True)
    else:
        ai_summary = analysis.get("summary", "")
        action = analysis.get("action", "")
        e.description = f"{ai_summary}\n\n\U0001f4a1 {action}" if action else ai_summary

    # Add VIX-aware footer for news
    footer_parts = [source, BOT_FOOTER]
    try:
        from .feeds import _get_cached_vix
        vd = _get_cached_vix()
        vv = vd.get('vix_current', 0)
        if vv > 30:
            footer_parts.insert(0, f"VIX {vv:.0f} CONTRARIAN")
        elif vv > 20:
            footer_parts.insert(0, f"VIX {vv:.0f}")
    except Exception:
        pass
    e.set_footer(text="  \u2022  ".join(footer_parts))
    return e


# ── SEC Filing Embed ──────────────────────────────────────────────────

def format_filing_embed(filing: dict) -> discord.Embed:
    """Format an SEC filing with auto-parsed details."""
    form_type = filing.get("form_type", "")
    symbol = filing.get("symbol", "")
    company = filing.get("company_name", symbol)
    date = filing.get("filing_date", "")
    url = filing.get("url", "")
    form_desc = filing.get("form_description", "")
    importance = filing.get("importance", "medium")
    parsed = filing.get("parsed")

    color = FILING_COLORS.get(form_type, 0x374151)
    emoji = FILING_EMOJI.get(form_type, "\U0001f4c4")

    e = discord.Embed(color=color)
    e.set_author(name=f"{emoji}  SEC Filing  \u2022  ${symbol}  \u2022  {form_type}")
    e.title = f"{company} \u2014 {form_type}"
    if url:
        e.url = url

    if form_type == "4" and parsed:
        name = parsed.get("insider_name", "Unknown")
        title = parsed.get("insider_title", "")
        net = parsed.get("net_shares", 0)
        net_val = parsed.get("net_value", 0)
        shares_after = parsed.get("shares_after", 0)
        txns = parsed.get("transactions", [])
        if net > 0:
            e.color = 0x059669
            action_word = "BOUGHT"
            sentiment = "Bullish signal \u2014 insiders buy when they believe the stock is undervalued."
        elif net < 0:
            e.color = 0xDC2626
            action_word = "SOLD"
            sentiment = "Could be routine (tax, diversification) or a concern. Check if multiple insiders are selling."
        else:
            action_word = "TRANSACTED"
            sentiment = ""
        e.description = f"**{name}** ({title}) {action_word} shares of **{company}**\n\n**Net: {net:+,} shares (${abs(net_val):,.0f})**"
        txn_lines = []
        for t in txns[:5]:
            txn_lines.append(f"{t['type']}: **{t['shares']:,}** shares @ **${t['price']:.2f}** = ${t['total_value']:,.0f}")
        if txn_lines:
            e.add_field(name="Transactions", value="\n".join(txn_lines), inline=False)
        if shares_after:
            e.add_field(name="Shares Remaining", value=f"{shares_after:,}", inline=True)
        e.add_field(name="Filing Date", value=date, inline=True)
        if sentiment:
            e.add_field(name="What it means", value=sentiment, inline=False)

    elif form_type == "8-K" and parsed:
        items = parsed.get("items", [])
        has_red_flag = parsed.get("has_red_flag", False)
        snippet = parsed.get("text_snippet", "")
        if has_red_flag:
            e.color = 0xDC2626
            e.description = f"**RED FLAG** \u2014 {company} filed a material event with critical items."
        else:
            item_names = ", ".join(i["title"] for i in items if i["number"] != "9.01")
            e.description = f"**{company}** filed a material event: **{item_names or 'Other Events'}**"
        for item in items:
            if item["number"] == "9.01":
                continue
            impact_emoji = "\U0001f6a8" if item["impact"] == "critical" else "\U0001f525" if item["impact"] == "high" else "\U0001f4cc"
            e.add_field(name=f"{impact_emoji} Item {item['number']}: {item['title']}", value=item["description"], inline=False)
        if snippet:
            clean_snippet = _html.unescape(snippet)[:300]
            e.add_field(name="From the filing", value=f"*{clean_snippet}...*", inline=False)
        e.add_field(name="Filing Date", value=date, inline=True)

    elif form_type in ("SC 13D", "SC 13G", "SCHEDULE 13G/A", "SC 13D/A", "SC 13G/A") and parsed:
        filer = parsed.get("filer_name", "Unknown Institution")
        pct = parsed.get("percent_owned")
        shares = parsed.get("shares_held")
        is_amend = parsed.get("is_amendment", False)
        if "13D" in form_type:
            e.description = f"**{filer}** disclosed an activist stake in **{company}**.\n13D filings mean the investor intends to influence the company \u2014 board seats, strategy changes, or M&A pressure."
        else:
            action = "updated their" if is_amend else "disclosed a"
            e.description = f"**{filer}** {action} passive stake in **{company}**."
        if pct is not None:
            e.add_field(name="Ownership", value=f"**{pct:.1f}%** of outstanding shares", inline=True)
        if shares is not None:
            e.add_field(name="Shares Held", value=f"{shares:,}", inline=True)
        e.add_field(name="Filing Date", value=date, inline=True)
    else:
        if form_type == "4":
            e.description = f"An insider at **{company}** filed a trade disclosure."
        elif form_type == "8-K":
            e.description = f"**{company}** filed a material event report."
        elif form_type in ("10-Q", "10-K"):
            period = "quarterly" if form_type == "10-Q" else "annual"
            e.description = f"**{company}** filed their {period} earnings report."
        elif form_type in ("S-3", "424B5"):
            e.description = f"**{company}** is conducting a stock offering. This means dilution."
        else:
            e.description = f"**{company}** filed: {form_desc}"
        e.add_field(name="Filing Date", value=date, inline=True)
        e.add_field(name="Type", value=f"`{form_type}`", inline=True)

    if importance == "high":
        e.add_field(name="Priority", value="\U0001f525 **High** \u2014 likely to move the stock", inline=True)
    if url:
        e.add_field(name="View Filing", value=f"[Open on SEC.gov]({url})", inline=False)
    e.set_footer(text=f"SEC EDGAR  \u2022  {BOT_FOOTER}")
    return e


# ── Congress Trade ────────────────────────────────────────────────────

def format_congress_trade(trade: dict) -> discord.Embed:
    politician = trade.get("politician", "Unknown")
    party = trade.get("party", "")
    chamber = trade.get("chamber", "")
    ticker = trade.get("ticker", "")
    txn_type = trade.get("transaction_type", "")
    amount = trade.get("amount_range", "")
    txn_date = trade.get("transaction_date", "")
    disclosure = trade.get("disclosure_date", "")

    party_emoji = {"Democrat": "\U0001f535", "Republican": "\U0001f534", "Independent": "\u26aa"}.get(party, "\u26aa")
    color = 0x059669 if "purchase" in txn_type.lower() else 0xDC2626

    e = discord.Embed(color=color)
    e.set_author(name=f"\U0001f3db\ufe0f  Congress Trade  \u2022  ${ticker}")
    e.title = f"{politician} ({party_emoji} {party[0] if party else '?'}) \u2014 {txn_type}"
    e.description = (
        f"**{politician}** ({chamber}) {txn_type.lower()}d **${ticker}**\n"
        f"Amount: **{amount}**\n\n"
        f"Congress members must disclose trades within 45 days. "
        f"They have access to non-public briefings and committee information."
    )
    e.add_field(name="Transaction Date", value=txn_date, inline=True)
    e.add_field(name="Disclosed", value=disclosure, inline=True)
    e.add_field(name="Amount", value=amount, inline=True)
    e.set_footer(text=f"STOCK Act Disclosure  \u2022  {BOT_FOOTER}")
    return e


# ── Earnings Alert ────────────────────────────────────────────────────

def format_earnings(earnings: dict) -> discord.Embed:
    sym = earnings.get("symbol", "")
    days = earnings.get("days_until", 0)
    date = earnings.get("earnings_date", "")
    eps_est = earnings.get("eps_estimate")
    rev_est = earnings.get("revenue_estimate")

    if days == 0:
        color, urgency = 0xDC2626, "EARNINGS TODAY"
    elif days <= 1:
        color, urgency = 0xFF8C00, "EARNINGS TOMORROW"
    elif days <= 3:
        color, urgency = 0xD97706, f"EARNINGS IN {days} DAYS"
    else:
        color, urgency = 0x6B7280, f"EARNINGS IN {days} DAYS"

    e = discord.Embed(color=color)
    e.set_author(name=f"\U0001f4c5  Earnings Alert  \u2022  ${sym}")
    e.title = urgency
    desc = f"**${sym}** reports earnings on **{date}**."
    if eps_est:
        desc += f"\nEPS estimate: **${eps_est:.2f}**"
    if rev_est and rev_est > 1e6:
        desc += f"\nRevenue estimate: **${rev_est/1e9:.1f}B**"
    e.description = desc
    e.set_footer(text=BOT_FOOTER)
    return e


# ── Economic Event ────────────────────────────────────────────────────

def format_economic_event(event: dict) -> discord.Embed:
    event_type = event.get("event_type", "")
    name = event.get("event_name", "")
    date = event.get("event_date", "")
    days = event.get("days_until", 0)
    prev = event.get("previous_value", "")
    impact = event.get("expected_impact", "MEDIUM")
    desc = event.get("description", "")

    type_emoji = {"FOMC": "\U0001f3e6", "CPI": "\U0001f4ca", "NFP": "\U0001f477", "GDP": "\U0001f4c8"}.get(event_type, "\U0001f4c5")
    color = 0xDC2626 if impact == "HIGH" else 0xD97706

    e = discord.Embed(color=color)
    e.set_author(name=f"{type_emoji}  Economic Event  \u2022  {event_type}")
    e.title = name
    e.description = desc
    if days == 0:
        e.add_field(name="When", value="**TODAY**", inline=True)
    else:
        e.add_field(name="When", value=f"In {days} day{'s' if days > 1 else ''} ({date})", inline=True)
    e.add_field(name="Impact", value=f"**{impact}**", inline=True)
    if prev:
        e.add_field(name="Previous", value=str(prev), inline=True)
    e.set_footer(text=BOT_FOOTER)
    return e


# ── Options Unusual Activity ──────────────────────────────────────────

def format_options_unusual(alert_data: dict) -> discord.Embed:
    sym = alert_data.get("symbol", "")
    strike = alert_data.get("strike", 0)
    exp = alert_data.get("expiration", "")
    opt_type = alert_data.get("option_type", "")
    volume = alert_data.get("volume", 0)
    oi = alert_data.get("open_interest", 0)
    ratio = alert_data.get("vol_oi_ratio", 0)
    premium = alert_data.get("premium_total", 0)
    sentiment = alert_data.get("sentiment", "NEUTRAL")

    sent_emoji = {"BULLISH": "\U0001f7e2", "BEARISH": "\U0001f534"}.get(sentiment, "\u26aa")
    color = 0x059669 if sentiment == "BULLISH" else 0xDC2626 if sentiment == "BEARISH" else 0xD97706

    e = discord.Embed(color=color)
    e.set_author(name=f"\U0001f52e  Options Flow  \u2022  ${sym}")
    e.title = f"Unusual {opt_type.upper()} activity \u2014 ${strike} {exp}"
    e.description = (
        f"{sent_emoji} **{sentiment}** \u2014 someone just loaded a big {opt_type} position.\n"
        f"Volume is **{ratio:.1f}x** the open interest \u2014 this is a NEW bet, not old positions."
    )
    e.add_field(name="Volume", value=f"{volume:,}", inline=True)
    e.add_field(name="Open Interest", value=f"{oi:,}", inline=True)
    e.add_field(name="Premium", value=f"${premium:,.0f}", inline=True)
    e.set_footer(text=BOT_FOOTER)
    return e


# ── Institutional Holdings ────────────────────────────────────────────

def format_institutional(change: dict) -> discord.Embed:
    inst = change.get("institution", "")
    sym = change.get("symbol", "")
    action = change.get("action", "")
    shares_now = change.get("shares_current", 0)
    shares_prev = change.get("shares_previous", 0)
    chg_pct = change.get("change_pct", 0)
    value = change.get("value_current", 0)
    filing_date = change.get("filing_date", "")

    action_emoji = {"NEW_POSITION": "\U0001f195", "INCREASED": "\U0001f4c8", "DECREASED": "\U0001f4c9", "CLOSED": "\U0001f6aa"}.get(action, "\U0001f4ca")
    color = 0x059669 if action in ("NEW_POSITION", "INCREASED") else 0xDC2626

    e = discord.Embed(color=color)
    e.set_author(name=f"\U0001f3e6  Institutional Move  \u2022  ${sym}")
    e.title = f"{inst} \u2014 {action.replace('_', ' ').title()}"

    if action == "NEW_POSITION":
        e.description = f"**{inst}** opened a NEW position in **${sym}** \u2014 {shares_now:,} shares (${value/1e6:,.0f}M)."
    elif action == "CLOSED":
        e.description = f"**{inst}** completely EXITED **${sym}** \u2014 sold all {shares_prev:,} shares."
    else:
        direction = "increased" if action == "INCREASED" else "decreased"
        e.description = f"**{inst}** {direction} their **${sym}** position by **{abs(chg_pct):.0f}%** \u2014 now holds {shares_now:,} shares."

    if value:
        e.add_field(name="Position Value", value=f"${value/1e6:,.0f}M" if value > 1e6 else f"${value:,.0f}", inline=True)
    e.add_field(name="13F Filing Date", value=filing_date, inline=True)
    e.set_footer(text=f"SEC 13F Filing  \u2022  {BOT_FOOTER}")
    return e


# ── Price Alert (NEW) ─────────────────────────────────────────────────

def format_price_alert(symbol: str, target: float, current: float, direction: str) -> discord.Embed:
    """Format a triggered price alert."""
    hit_word = "above" if direction == "above" else "below"
    color = SUCCESS_COLOR if direction == "above" else DANGER_COLOR

    e = discord.Embed(color=color, timestamp=datetime.utcnow())
    e.set_author(name=f"\U0001f3af  Price Alert  \u2022  ${symbol}")
    e.title = f"{symbol} hit ${target:.2f}"
    e.description = (
        f"**${symbol}** is now **${current:.2f}** \u2014 {hit_word} your target of ${target:.2f}.\n\n"
        f"This alert has been removed. Use `!price {symbol} {target}` to set a new one."
    )
    e.set_footer(text=BOT_FOOTER)
    return e


# ── Portfolio Milestone (NEW) ─────────────────────────────────────────

def format_portfolio_milestone(user_id: int, symbol: str, pnl_pct: float, pnl_dollars: float) -> discord.Embed:
    """Format a portfolio P&L milestone alert."""
    color = SUCCESS_COLOR if pnl_pct >= 0 else DANGER_COLOR
    direction = "up" if pnl_pct >= 0 else "down"
    emoji = "\U0001f680" if pnl_pct >= 10 else "\U0001f4c8" if pnl_pct > 0 else "\U0001f4c9" if pnl_pct > -10 else "\U0001f6a8"

    e = discord.Embed(color=color, timestamp=datetime.utcnow())
    e.set_author(name=f"{emoji}  Portfolio Alert")
    e.title = f"{symbol} is {direction} {abs(pnl_pct):.1f}%"
    e.description = (
        f"<@{user_id}> Your **{symbol}** position is {'+'if pnl_pct>=0 else ''}{pnl_pct:.1f}% "
        f"(**{'+'if pnl_dollars>=0 else ''}{pnl_dollars:,.2f}**).\n\n"
        f"Use `!portfolio` to see all positions."
    )
    e.set_footer(text=BOT_FOOTER)
    return e


# ── Rumor Embed ───────────────────────────────────────────────────────

def format_rumor_embed(ticker: str, rumors: list, full_result: dict) -> discord.Embed:
    """Format rumor scan results."""
    sentiment = full_result.get("sentiment", {})
    overall = sentiment.get("overall", "NEUTRAL")
    color = SUCCESS_COLOR if overall == "BULLISH" else DANGER_COLOR if overall == "BEARISH" else WARNING_COLOR

    e = discord.Embed(color=color, timestamp=datetime.utcnow())
    e.set_author(name=f"\U0001f50d  Rumor Intel  \u2022  ${ticker}")
    e.title = f"Active rumors for {ticker}"

    if not rumors:
        e.description = "No active rumors detected."
        return e

    lines = []
    for r in rumors[:5]:
        credibility = r.get("credibility", "unknown")
        cred_emoji = {
            "high": "\U0001f7e2", "medium": "\U0001f7e1", "low": "\U0001f534", "unknown": "\u26aa"
        }.get(credibility, "\u26aa")
        lines.append(f"{cred_emoji} **{r.get('title', 'Untitled')}**\n{r.get('summary', '')[:200]}")

    e.description = "\n\n".join(lines)

    velocity = full_result.get("velocity", {})
    if velocity:
        e.add_field(name="Sentiment Velocity", value=f"**{velocity.get('direction', 'flat')}** ({velocity.get('rate', 0):+.1f}/hr)", inline=True)
    e.add_field(name="Source Count", value=str(len(rumors)), inline=True)
    e.set_footer(text=f"Rumor Scanner  \u2022  {BOT_FOOTER}")
    return e


def format_intel_embed(ticker: str, intel: dict) -> discord.Embed:
    """Format social intelligence results."""
    sentiment = intel.get("sentiment", "NEUTRAL")
    color = SUCCESS_COLOR if sentiment == "BULLISH" else DANGER_COLOR if sentiment == "BEARISH" else WARNING_COLOR

    e = discord.Embed(color=color, timestamp=datetime.utcnow())
    e.set_author(name=f"\U0001f4e1  Social Intel  \u2022  ${ticker}")
    e.title = f"Intelligence summary for {ticker}"

    volume_desc = intel.get("volume_description", "Normal mention volume")
    e.description = volume_desc

    if intel.get("key_themes"):
        themes = ", ".join(intel["key_themes"][:5])
        e.add_field(name="Key Themes", value=themes, inline=False)

    if intel.get("notable_accounts"):
        accts = ", ".join(intel["notable_accounts"][:5])
        e.add_field(name="Notable Mentions", value=accts, inline=False)

    e.add_field(name="Sentiment", value=f"**{sentiment}** ({intel.get('confidence', 0):.0f}%)", inline=True)
    e.set_footer(text=f"Social Intelligence  \u2022  {BOT_FOOTER}")
    return e


# ── User Feedback ─────────────────────────────────────────────────────

_FEEDBACK_TYPE_EMOJI = {
    "bug": "\U0001f41b",        # bug
    "suggestion": "\U0001f4a1", # lightbulb
    "other": "\U0001f4ac",      # speech bubble
}

_STATUS_COLORS = {
    "open": 0x6B7280,
    "acknowledged": 0x3B82F6,
    "investigating": 0xD97706,
    "auto-fixed": 0x059669,
    "needs-human": 0xF97316,
    "done": 0x22C55E,
    "wont-fix": 0xEF4444,
}


def format_feedback_embed(feedback: dict) -> discord.Embed:
    """Format a new feedback submission for Discord notification."""
    fb_type = feedback.get("type", "other")
    emoji = _FEEDBACK_TYPE_EMOJI.get(fb_type, "\U0001f4ac")
    color = DANGER_COLOR if fb_type == "bug" else BRAND_COLOR

    e = discord.Embed(color=color, timestamp=datetime.utcnow())
    e.set_author(name=f"{emoji}  New {fb_type.title()} Report  \u2022  #{feedback.get('id', '?')}")
    e.title = feedback.get("title", "Untitled")
    e.description = feedback.get("description", "")[:1000]

    e.add_field(name="Submitted by", value=feedback.get("username", "Unknown"), inline=True)
    e.add_field(name="Type", value=fb_type.title(), inline=True)
    e.add_field(name="Status", value=feedback.get("status", "open"), inline=True)

    if fb_type == "bug":
        e.add_field(
            name="\U0001f916 Auto-Fix Agent",
            value="Spawning investigator... results will be posted here.",
            inline=False,
        )

    e.set_footer(text=f"!feedback ack {feedback.get('id', '?')} to acknowledge  \u2022  {BOT_FOOTER}")
    return e


def format_bugfix_result_embed(result: dict) -> discord.Embed:
    """Format the bugfix agent's result for Discord."""
    status = result.get("status", "needs-human")
    color = _STATUS_COLORS.get(status, WARNING_COLOR)

    status_emoji = {
        "auto-fixed": "\u2705",
        "needs-human": "\u26a0\ufe0f",
        "unfixable": "\u274c",
    }.get(status, "\u2753")

    e = discord.Embed(color=color, timestamp=datetime.utcnow())
    e.set_author(name=f"{status_emoji}  Bugfix Agent Result  \u2022  #{result.get('feedback_id', '?')}")
    e.title = f"{status.replace('-', ' ').title()}: {result.get('title', '')}"
    e.description = result.get("diagnosis", "No diagnosis available.")

    if result.get("recommendation"):
        e.add_field(name="\U0001f4a1 Recommendation", value=result["recommendation"], inline=False)

    files_changed = result.get("files_changed", [])
    if files_changed:
        e.add_field(
            name="\U0001f4dd Files Changed",
            value="\n".join(f"`{f}`" for f in files_changed[:10]),
            inline=False,
        )

    e.set_footer(text=f"Bugfix Agent  \u2022  {BOT_FOOTER}")
    return e


# ── Signal Predictions ──────────���─────────────────────────────────────


def format_signal_prediction(pred: dict) -> discord.Embed:
    """Format a Wave14 ensemble signal prediction as a Discord embed.

    Shows: direction, price, Wilson CI on training accuracy, VIX regime,
    signal composition with IC values, sector tag.
    """
    is_long = pred['direction'] == 'LONG'
    conf = pred['confidence']

    # Color by confidence tier
    if conf >= 0.85:
        color = 0xC9A227  # gold
    elif conf >= 0.75:
        color = SUCCESS_COLOR
    else:
        color = BRAND_COLOR

    arrow = "\u25b2" if is_long else "\u25bc"

    # Training accuracy with Wilson CI
    ci = pred.get('training_ci', [0, 1])
    train_text = (
        f"**{pred['training_hr']:.0%}** on {pred['training_n']} windows\n"
        f"95% CI: [{ci[0]:.0%}, {ci[1]:.0%}]"
    )

    # VIX context
    vix = pred.get('vix', 0)
    vix_regime = pred.get('vix_regime', '?')
    vix_text = f"{vix:.1f} ({vix_regime})"

    # Signal breakdown with IC values
    sig_ics = pred.get('signal_ics', {})
    agreeing = pred.get('signals_used', [])
    if sig_ics:
        sig_lines = []
        for sn in agreeing:
            ic = sig_ics.get(sn, 0)
            sig_lines.append(f"`{sn}` IC={ic:+.3f}")
        sig_text = " | ".join(sig_lines) if sig_lines else "N/A"
    else:
        sig_text = ", ".join(agreeing)

    sector = pred.get('sector', 'N/A')

    e = discord.Embed(
        title=f"{arrow} {pred['symbol']}  {pred['direction']}  ({conf:.0%})",
        color=color,
        timestamp=datetime.utcnow(),
    )

    e.add_field(name="Price", value=f"${pred['price']:.2f}", inline=True)
    e.add_field(name="Agreement", value=pred['agreement'], inline=True)
    e.add_field(name="VIX", value=vix_text, inline=True)
    e.add_field(name="Training Accuracy", value=train_text, inline=True)
    e.add_field(name="Sector", value=f"{pred['category']} / {sector}", inline=True)
    e.add_field(name="Horizon", value="21 trading days", inline=True)
    e.add_field(name="Signal Composition", value=sig_text, inline=False)

    e.set_footer(text=f"Wave14 Ensemble (IC-weighted, VoV-gated)  \u2022  {BOT_FOOTER}")
    return e


def format_signal_briefing(predictions: list[dict]) -> discord.Embed:
    """Format the daily Wave14 signal briefing with regime context and sector distribution."""
    n = len(predictions)
    longs = [p for p in predictions if p['direction'] == 'LONG']
    shorts = [p for p in predictions if p['direction'] == 'SHORT']

    if n == 0:
        e = discord.Embed(
            title="Wave14 Daily Signals",
            description=(
                "No high-confidence signals today.\n"
                "All symbols rejected by gates (VIX, VoV, conviction, sector, confidence)."
            ),
            color=MUTED_COLOR,
            timestamp=datetime.utcnow(),
        )
        e.set_footer(text=f"Wave14 Ensemble  \u2022  {BOT_FOOTER}")
        return e

    # VIX regime header
    first_vix = predictions[0].get('vix', 0)
    first_regime = predictions[0].get('vix_regime', '?')

    lines = []
    for p in sorted(predictions, key=lambda x: -x['confidence']):
        arrow = "\u25b2" if p['direction'] == 'LONG' else "\u25bc"
        ci = p.get('training_ci', [0, 1])
        lines.append(
            f"{arrow} **{p['symbol']}** {p['direction']}  "
            f"{p['confidence']:.0%}  "
            f"train {p['training_hr']:.0%} [{ci[0]:.0%},{ci[1]:.0%}]  "
            f"n={p['training_n']}"
        )

    # Sector distribution
    sectors = {}
    for p in predictions:
        s = p.get('sector', 'N/A')
        sectors[s] = sectors.get(s, 0) + 1
    sector_text = " | ".join(f"{s}: {c}" for s, c in sorted(sectors.items(), key=lambda x: -x[1]))

    e = discord.Embed(
        title=f"Wave14 Daily Signals  \u2014  {n} prediction{'s' if n != 1 else ''}",
        description=(
            f"VIX: {first_vix:.1f} ({first_regime})  |  "
            f"14 signals, IC-weighted, VoV-gated\n\n"
            + "\n".join(lines)
        ),
        color=BRAND_COLOR,
        timestamp=datetime.utcnow(),
    )

    if longs:
        e.add_field(name=f"Long ({len(longs)})", value=", ".join(p['symbol'] for p in longs), inline=True)
    if shorts:
        e.add_field(name=f"Short ({len(shorts)})", value=", ".join(p['symbol'] for p in shorts), inline=True)
    e.add_field(name="Sectors", value=sector_text, inline=False)

    # Rolling accuracy from tracking (if available)
    try:
        from src.tracking import get_rolling_accuracy
        rolling = get_rolling_accuracy(lookback_days=30)
        if rolling and rolling['total'] >= 5:
            e.add_field(
                name="Rolling 30d Accuracy",
                value=f"{rolling['hit_rate']:.0%} on {rolling['total']} resolved signals",
                inline=False,
            )
    except Exception:
        pass

    e.set_footer(text=f"21-day horizon  \u2022  {BOT_FOOTER}")
    return e


def format_weekly_scoreboard(stats: dict) -> discord.Embed:
    """Format weekly performance scoreboard for Discord."""
    total = stats.get('total', 0)
    correct = stats.get('correct', 0)
    hr = correct / total if total > 0 else 0

    if total == 0:
        e = discord.Embed(
            title="Weekly Scoreboard",
            description="No resolved signals this week.",
            color=MUTED_COLOR,
            timestamp=datetime.utcnow(),
        )
        e.set_footer(text=BOT_FOOTER)
        return e

    from src.production_signals import wilson_ci
    ci_lo, ci_hi = wilson_ci(correct, total)

    color = SUCCESS_COLOR if hr >= 0.60 else (WARNING_COLOR if hr >= 0.55 else DANGER_COLOR)

    lines = [
        f"**{correct}/{total}** correct ({hr:.0%})",
        f"95% CI: [{ci_lo:.0%}, {ci_hi:.0%}]",
    ]

    # Per-sector breakdown
    by_sector = stats.get('by_sector', {})
    if by_sector:
        lines.append("")
        for sector, s in sorted(by_sector.items(), key=lambda x: -x[1].get('total', 0)):
            s_hr = s['correct'] / s['total'] if s['total'] > 0 else 0
            lines.append(f"{sector}: {s['correct']}/{s['total']} ({s_hr:.0%})")

    # Best/worst calls
    best = stats.get('best_calls', [])
    worst = stats.get('worst_calls', [])
    if best:
        lines.append("\nBest: " + ", ".join(f"{c['symbol']} {c['ret']:+.1%}" for c in best[:3]))
    if worst:
        lines.append("Worst: " + ", ".join(f"{c['symbol']} {c['ret']:+.1%}" for c in worst[:3]))

    # SPY comparison
    spy_ret = stats.get('spy_return')
    if spy_ret is not None:
        lines.append(f"\nSPY same period: {spy_ret:+.1%}")

    e = discord.Embed(
        title=f"Weekly Scoreboard  \u2014  {hr:.0%} hit rate",
        description="\n".join(lines),
        color=color,
        timestamp=datetime.utcnow(),
    )
    e.set_footer(text=f"Wave14 Ensemble  \u2022  {BOT_FOOTER}")
    return e


def format_pead_signal(pred: dict) -> discord.Embed:
    """Format a PEAD (post-earnings drift) signal."""
    is_long = pred['direction'] == 'LONG'
    color = SUCCESS_COLOR if is_long else DANGER_COLOR
    beat_miss = "BEAT" if is_long else "MISS"

    e = discord.Embed(
        title=f"Earnings {beat_miss}: {pred['symbol']}",
        description=(
            f"Surprise: **{pred.get('surprise_pct', 0):+.1f}%**\n"
            f"Direction: **{pred['direction']}** (post-earnings drift)\n"
            f"Earnings date: {pred.get('earnings_date', '?')}"
        ),
        color=color,
        timestamp=datetime.utcnow(),
    )
    e.add_field(name="Price", value=f"${pred['price']:.2f}", inline=True)
    e.add_field(name="Horizon", value="60 trading days", inline=True)
    e.add_field(
        name="Basis",
        value="Bernard & Thomas (1989): large surprises drift 57% of the time",
        inline=False,
    )
    e.set_footer(text=f"PEAD Signal  \u2022  {BOT_FOOTER}")
    return e


# ── Insider Trades (Form 4) ─────────────────────────────────────────

def format_insider_trade(trade: dict) -> discord.Embed:
    """Format an insider trade alert from SEC Form 4 data."""
    sym = trade.get("symbol", "")
    alert_type = trade.get("alert_type", "INSIDER_BUY")
    name = trade.get("insider_name", "Unknown")
    title = trade.get("insider_title", "")
    tx_date = trade.get("transaction_date", "")
    shares = trade.get("shares", 0)
    price = trade.get("price_per_share", 0)
    total = trade.get("total_value", 0)
    owned_after = trade.get("shares_owned_after", 0)

    is_buy = alert_type in ("INSIDER_BUY", "LARGE_BUY", "CLUSTER_BUY")

    color_map = {
        "INSIDER_BUY": SUCCESS_COLOR,
        "LARGE_BUY": 0xF59E0B,     # gold for large
        "CLUSTER_BUY": 0x8B5CF6,   # purple for cluster
        "INSIDER_SELL": DANGER_COLOR,
        "LARGE_SELL": DANGER_COLOR,
    }
    color = color_map.get(alert_type, MUTED_COLOR)

    icon_map = {
        "INSIDER_BUY": "\U0001f4b5",
        "LARGE_BUY": "\U0001f4b0",
        "CLUSTER_BUY": "\U0001f465",
        "INSIDER_SELL": "\U0001f4e4",
        "LARGE_SELL": "\U0001f4e4",
    }
    icon = icon_map.get(alert_type, "\U0001f4ca")

    e = discord.Embed(color=color, timestamp=datetime.utcnow())
    e.set_author(name=f"{icon}  Insider Trade  \u2022  ${sym}")

    if alert_type == "CLUSTER_BUY":
        e.title = "Cluster Buying Detected"
        e.description = (
            f"**3+ insiders** bought **${sym}** within the past 7 days. "
            f"Cluster buying by officers and directors is one of the strongest "
            f"insider signals in academic literature (Lakonishok & Lee 2001)."
        )
    elif alert_type == "LARGE_BUY":
        e.title = f"{name} \u2014 Large Purchase"
        e.description = (
            f"**{name}**"
            + (f" ({title})" if title else "")
            + f" bought **{shares:,}** shares of **${sym}** "
            + (f"at **${price:,.2f}**/sh " if price else "")
            + f"for **${total:,.0f}**."
        )
    elif alert_type == "LARGE_SELL":
        e.title = f"{name} \u2014 Large Sale"
        e.description = (
            f"**{name}**"
            + (f" ({title})" if title else "")
            + f" sold **{shares:,}** shares of **${sym}** "
            + (f"at **${price:,.2f}**/sh " if price else "")
            + f"for **${total:,.0f}**."
        )
    else:
        action = "bought" if is_buy else "sold"
        e.title = f"{name} \u2014 {'Purchase' if is_buy else 'Sale'}"
        e.description = (
            f"**{name}**"
            + (f" ({title})" if title else "")
            + f" {action} **{shares:,}** shares of **${sym}**"
            + (f" at **${price:,.2f}**/sh" if price else "")
            + "."
        )

    if total and alert_type != "CLUSTER_BUY":
        val_str = f"${total/1e6:,.1f}M" if total >= 1e6 else f"${total:,.0f}"
        e.add_field(name="Transaction Value", value=val_str, inline=True)
    if owned_after and alert_type != "CLUSTER_BUY":
        e.add_field(name="Shares After", value=f"{owned_after:,}", inline=True)
    if tx_date:
        e.add_field(name="Transaction Date", value=tx_date, inline=True)

    e.set_footer(text=f"SEC Form 4  \u2022  {BOT_FOOTER}")
    return e


# ── Scanner Setup Alert ─────────────────────────────────────────────


def format_scanner_setup(ticker: str, setup_type: str, price: float,
                         change_pct: float, rsi: float, rel_volume: float,
                         market_cap: float, verdict: str, summary: str,
                         entry: str = None, stop: str = None, target: str = None,
                         perf_week: float = None, perf_month: float = None,
                         smart_score: float = None, entry_timing: str = None,
                         wf_consistency: float = None, convergence_score: int = None,
                         eps: float = None, roe: float = None) -> dict:
    """Format a scanner setup alert for Discord."""

    # Color by verdict
    colors = {
        'EDGE': 0x44FF44,    # green
        'NEUTRAL': 0xFFAA00, # orange
        'TRAP': 0xFF4444,    # red
    }
    color = colors.get(verdict, 0x4488FF)

    # Setup type icons
    icons = {
        'coiling': '\U0001f3af',
        'basing': '\U0001f3d7\ufe0f',
        'accumulation': '\U0001f40b',
        'oversold': '\U0001f50b',
        'overbought': '\u26a0\ufe0f',
        'breakout': '\U0001f680',
        'reversal': '\U0001f504',
        'momentum': '\U0001f4a8',
        'qullamaggie': '\U0001f4c8',
        'pullback_8w': '\U0001fa83',
    }
    icon = icons.get(setup_type, '\U0001f4ca')

    mcap_str = f"${market_cap/1e9:.1f}B" if market_cap > 1e9 else f"${market_cap/1e6:.0f}M"

    fields = [
        {'name': 'Price', 'value': f"${price:.2f} ({change_pct:+.1f}%)", 'inline': True},
        {'name': 'RSI', 'value': f"{rsi:.1f}", 'inline': True},
        {'name': 'Rel Volume', 'value': f"{rel_volume:.1f}x", 'inline': True},
        {'name': 'Market Cap', 'value': mcap_str, 'inline': True},
        {'name': 'Verdict', 'value': f"**{verdict}**", 'inline': True},
    ]

    if perf_week is not None:
        fields.append({'name': '1W / 1M', 'value': f"{perf_week:+.1f}% / {perf_month:+.1f}%", 'inline': True})

    if smart_score is not None:
        score_bar = '█' * int(smart_score / 10) + '░' * (10 - int(smart_score / 10))
        fields.append({'name': 'Smart Score', 'value': f"{smart_score:.0f}/100 {score_bar}", 'inline': True})

    if entry_timing:
        fields.append({'name': 'Entry', 'value': entry_timing, 'inline': True})

    if wf_consistency is not None and wf_consistency > 0:
        fields.append({'name': 'WF Consistency', 'value': f"{wf_consistency:.0f}%", 'inline': True})

    if convergence_score and convergence_score > 1:
        fields.append({'name': 'Convergence', 'value': f"{convergence_score} screens", 'inline': True})

    if eps and eps > 0 and roe:
        fields.append({'name': 'Quality', 'value': f"EPS ${eps:.2f} | ROE {roe:.0f}%", 'inline': True})

    fields.append({'name': 'Backtest', 'value': summary, 'inline': False})

    if entry and stop and target:
        fields.append({
            'name': 'Trade Idea',
            'value': f"Entry: {entry} | Stop: {stop} | Target: {target}",
            'inline': False
        })

    return {
        'embeds': [{
            'title': f"{icon} {ticker} — {setup_type.upper()}",
            'color': color,
            'fields': fields,
            'footer': {'text': 'Raven Scanner \u2022 Setup Validator'},
        }]
    }
