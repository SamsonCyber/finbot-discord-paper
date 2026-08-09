"""
UnusualWhales -> agent flow bridge (bot-to-bot, ToS-legit).

The $50 UnusualWhales Premium tier has NO usable API and does NOT export flow.
The legit path: the UW *Premium Discord bot* streams live option flow into a
channel on OUR OWN server. agent (already in that server) reads those messages
via on_message - reading your own server's channel is fully within Discord ToS.
No scraping, no self-bot, no API.

This module turns a UW flow message into a normalized event and hands it to
RealtimeScanner.ingest_flow(), where it joins the confluence engine (a UW sweep
on a ticker the TV scanner also flagged escalates the conviction tier).

parse_uw_embed() is pure (takes a plain dict) so it is unit-testable without
discord objects. The parser is intentionally defensive: UW embed layouts change,
so it extracts best-effort from title + description + fields and returns None
when it can't even find a ticker.
"""

from __future__ import annotations

import logging
import re
from typing import Optional

log = logging.getLogger("raven.uw_bridge")

# Unit must be immediately adjacent to the number and end on a word boundary, so
# "$2.5M" parses but "15 Block" does not treat the leading "B" as billions.
_PREM_RE = re.compile(r"\$?\s*([\d][\d,]*\.?\d*)([KMB])?\b", re.IGNORECASE)
_CONTRACT_RE = re.compile(r"\b([A-Z]{1,6})\s*\$?\s*(\d+(?:\.\d+)?)\s*([CP])\b")
_TICKER_DOLLAR_RE = re.compile(r"\$([A-Z]{1,6})\b")
_TICKER_BARE_RE = re.compile(r"\b([A-Z]{2,6})\b")
_EXPIRY_RE = re.compile(r"\b(\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?)\b")

# Words that look like tickers but aren't, so the bare-ticker fallback skips them.
_STOPWORDS = {
    "CALL", "PUT", "CALLS", "PUTS", "SWEEP", "BLOCK", "SPLIT", "ASK", "BID",
    "OTM", "ITM", "ATM", "OI", "IV", "VOL", "FLOW", "BULLISH", "BEARISH",
    "UW", "ETF", "USD", "AGG", "SPX", "BUY", "SELL", "NEW", "DTE", "EXP",
}


def _to_premium(num: str, unit: str | None) -> float:
    try:
        val = float(num.replace(",", ""))
    except ValueError:
        return 0.0
    mult = {"K": 1e3, "M": 1e6, "B": 1e9}.get((unit or "").upper(), 1.0)
    return val * mult


def _extract_premium(text: str) -> float:
    """Largest $ amount in the text - UW prints premium as the headline figure."""
    best = 0.0
    for m in _PREM_RE.finditer(text):
        # only count matches that had a $ or a K/M/B unit (avoid bare strikes/OI)
        raw = m.group(0)
        if "$" not in raw and not m.group(2):
            continue
        best = max(best, _to_premium(m.group(1), m.group(2)))
    return best


def _detect_side(text: str, option_type: str) -> str:
    t = text.upper()
    if "BEARISH" in t:
        return "BEARISH"
    if "BULLISH" in t:
        return "BULLISH"
    # ask-side buying = aggressive long; bid-side = aggressive short
    if re.search(r"\bASK\b|ABOVE ASK|AT ASK|A/A", t):
        return "BULLISH" if option_type != "put" else "BEARISH"
    if re.search(r"\bBID\b|BELOW BID|AT BID", t):
        return "BEARISH" if option_type != "put" else "BULLISH"
    # fall back to contract type
    if option_type == "put":
        return "BEARISH"
    return "BULLISH"


def embed_to_dict(embed) -> dict:
    """Convert a discord.Embed to the plain dict parse_uw_embed expects."""
    fields = []
    for f in getattr(embed, "fields", []) or []:
        fields.append({"name": getattr(f, "name", "") or "",
                       "value": getattr(f, "value", "") or ""})
    author = getattr(embed, "author", None)
    footer = getattr(embed, "footer", None)
    return {
        "title": getattr(embed, "title", "") or "",
        "description": getattr(embed, "description", "") or "",
        "fields": fields,
        "author": getattr(author, "name", "") if author else "",
        "footer": getattr(footer, "text", "") if footer else "",
    }


def parse_uw_embed(embed: dict) -> Optional[dict]:
    """Parse a UW flow embed (plain dict) into a normalized flow event, or None.

    Returns a dict shaped for RealtimeScanner.ingest_flow():
        {symbol, source:"unusualwhales", option_type, premium_total,
         sentiment, kind, strike, expiry, detail}
    """
    parts = [embed.get("title", ""), embed.get("description", ""),
             embed.get("author", ""), embed.get("footer", "")]
    field_map = {}
    for f in embed.get("fields", []) or []:
        name = (f.get("name") or "").strip()
        val = (f.get("value") or "").strip()
        field_map[name.lower()] = val
        parts.append(f"{name} {val}")
    text = "  ".join(p for p in parts if p)
    if not text.strip():
        return None
    upper = text.upper()

    # option type
    option_type = ""
    contract = _CONTRACT_RE.search(upper)
    bare_cp = re.search(r"\$?(\d+(?:\.\d+)?)([CP])\b", upper)  # "$230C" with no ticker prefix
    if contract:
        option_type = "call" if contract.group(3) == "C" else "put"
    elif re.search(r"\bCALLS?\b", upper) and not re.search(r"\bPUTS?\b", upper):
        option_type = "call"
    elif re.search(r"\bPUTS?\b", upper) and not re.search(r"\bCALLS?\b", upper):
        option_type = "put"
    elif bare_cp:
        option_type = "call" if bare_cp.group(2) == "C" else "put"

    # ticker: prefer contract match, then explicit "Ticker" field, then $TICKER, then bare
    symbol = ""
    if contract:
        symbol = contract.group(1)
    for key in ("ticker", "symbol", "underlying"):
        if not symbol and field_map.get(key):
            cand = re.sub(r"[^A-Za-z]", "", field_map[key]).upper()
            if cand:
                symbol = cand
    if not symbol:
        m = _TICKER_DOLLAR_RE.search(text)
        if m:
            symbol = m.group(1)
    if not symbol:
        for m in _TICKER_BARE_RE.finditer(upper):
            cand = m.group(1)
            if cand not in _STOPWORDS:
                symbol = cand
                break
    if not symbol:
        return None

    premium = _extract_premium(text)
    if field_map.get("premium"):
        pm = _PREM_RE.search(field_map["premium"])
        if pm:
            premium = max(premium, _to_premium(pm.group(1), pm.group(2)))

    sentiment = _detect_side(text, option_type)

    kind = "flow"
    if "SWEEP" in upper:
        kind = "sweep"
    elif "BLOCK" in upper:
        kind = "block"
    elif "SPLIT" in upper:
        kind = "split"

    # Reject non-flow messages (news, status posts): a real flow alert has a
    # contract type, a dollar premium, or an explicit sweep/block/split tag.
    if not option_type and premium <= 0 and kind == "flow":
        return None

    if contract:
        strike = contract.group(2)
    elif bare_cp:
        strike = bare_cp.group(1)
    else:
        strike = field_map.get("strike") or ""
    exp_m = _EXPIRY_RE.search(text)
    expiry = exp_m.group(1) if exp_m else (field_map.get("expiry") or field_map.get("expiration") or "")

    bits = [symbol]
    if strike and option_type:
        bits.append(f"${strike}{option_type[0].upper()}")
    if expiry:
        bits.append(expiry)
    bits.append(kind)
    if premium:
        bits.append(f"${premium:,.0f}")
    detail = " ".join(bits)

    return {
        "symbol": symbol,
        "source": "unusualwhales",
        "source_type": "uw",
        "option_type": option_type,
        "premium_total": premium,
        "premium": premium,
        "sentiment": sentiment,
        "kind": kind,
        "strike": strike,
        "expiry": expiry,
        "detail": detail,
    }


def parse_uw_message(message) -> list[dict]:
    """Parse all UW flow events out of a discord Message (embeds + content)."""
    events: list[dict] = []
    for embed in getattr(message, "embeds", []) or []:
        try:
            ev = parse_uw_embed(embed_to_dict(embed))
        except Exception as ex:
            log.debug("UW embed parse error: %s", ex)
            ev = None
        if ev:
            events.append(ev)
    # Some UW posts are plain text, not embeds.
    content = getattr(message, "content", "") or ""
    if not events and content.strip():
        try:
            ev = parse_uw_embed({"description": content})
            if ev:
                events.append(ev)
        except Exception:
            pass
    return events


class UWFlowBridge:
    """Routes UnusualWhales Premium bot messages from one channel into the engine."""

    def __init__(self, scanner, channel_id: int, min_premium: float = 0.0):
        self.scanner = scanner
        self.channel_id = int(channel_id or 0)
        self.min_premium = float(min_premium or 0)
        self.parsed = 0
        self.ingested = 0

    def matches(self, message) -> bool:
        ch = getattr(message, "channel", None)
        return bool(self.channel_id) and getattr(ch, "id", None) == self.channel_id

    async def handle_message(self, message) -> int:
        """Parse a UW message and feed qualifying events to the scanner. Returns
        the number of events ingested. Safe to call on every on_message."""
        if not self.matches(message):
            return 0
        events = parse_uw_message(message)
        n = 0
        for ev in events:
            self.parsed += 1
            if ev.get("premium_total", 0) and ev["premium_total"] < self.min_premium:
                continue
            try:
                await self.scanner.ingest_flow(ev)
                self.ingested += 1
                n += 1
            except Exception as ex:
                log.warning("UW ingest failed for %s: %s", ev.get("symbol"), ex)
        return n


__all__ = ["parse_uw_embed", "parse_uw_message", "embed_to_dict", "UWFlowBridge"]
