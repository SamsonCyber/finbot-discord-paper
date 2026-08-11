"""Local slash/control commands (no Grok). Shared by gateway + legacy dm_chat."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from typing import Any

log = logging.getLogger("equity_research.local_commands")


def _scrub(text: str | None) -> str | None:
    """Outbound local-command replies: never ship em dashes."""
    if text is None:
        return None
    try:
        from src.agent.security import strip_em_dashes

        return strip_em_dashes(text)
    except Exception:
        t = text
        for ch in ("\u2014", "\u2015", "\u2e3a", "\u2e3b"):
            t = t.replace(ch, " - ")
        return t


_KILL = frozenset({"/kill", "!kill", "/pause", "!pause"})
_RESUME = frozenset({"/unkill", "!unkill", "/resume", "!resume"})
_STATUS = frozenset({"/status", "!status"})
_LOCK = frozenset({"/lock", "!lock", "/logout", "!logout"})
_AUTH_BARE = frozenset({"/auth", "!auth"})
_RESET = frozenset({"/reset", "!reset", "reset chat", "/clear", "!clear"})
_METRICS = frozenset({"/metrics", "!metrics"})
_AUTH_RE = re.compile(r"^[/!]auth\s+(\S+)\s*$", re.I)
# /help, !help, help, /help charts, help thesis, ...
_HELP_RE = re.compile(r"^[/!]?help(?:\s+(\S+))?\s*$", re.I)

# Topic aliases → canonical section key
_TOPIC_ALIASES: dict[str, str] = {
    "all": "all",
    "full": "all",
    "overview": "overview",
    "start": "overview",
    "talk": "talk",
    "chat": "talk",
    "examples": "talk",
    "deep": "deep",
    "research": "deep",
    "dossier": "deep",
    "charts": "charts",
    "chart": "charts",
    "tv": "charts",
    "prefs": "prefs",
    "pref": "prefs",
    "preferences": "prefs",
    "settings": "prefs",
    "thesis": "thesis",
    "notes": "thesis",
    "board": "thesis",
    "pine": "pine",
    "script": "pine",
    "scripts": "pine",
    "scan": "scan",
    "scanner": "scan",
    "screener": "scan",
    "session": "session",
    "auth": "session",
    "reset": "session",
    "owners": "owners",
    "owner": "owners",
    "admin": "owners",
    "ops": "owners",
    "topics": "topics",
    "index": "topics",
}

_SECTION_ORDER = (
    "overview",
    "talk",
    "deep",
    "charts",
    "prefs",
    "thesis",
    "pine",
    "scan",
    "session",
    "owners",
    "topics",
)


def _section_overview(*, is_owner: bool) -> str:
    owner_line = (
        "\nOwners: `/status` · `/kill` · `/unkill` · `/metrics` · `/help owners`"
        if is_owner
        else ""
    )
    return (
        "**agent** — stock research buddy (Grok + live tools).\n"
        "Just talk. No tool names. No pref menus.\n"
        "\n"
        "**Quick start**\n"
        "· `nvda?` · `why is IREN up` · `chart SPY` · `market today?`\n"
        "· Depth: `dig into ONDS` · `full picture on SMCI` · `tear it apart`\n"
        "· Prefs in plain English: `keep answers short` · `always use 15m charts`\n"
        "\n"
        "**Session**\n"
        "`/reset` clear chat · `/auth <pin>` · `/lock` · `/bug <issue>` report to Solo"
        f"{owner_line}\n"
        "\n"
        "**Full help by topic**\n"
        "`/help talk` · `deep` · `charts` · `prefs` · `thesis` · `pine` · "
        "`scan` · `session`" + (" · `owners`" if is_owner else "") + " · `all`\n"
        "Also: `!help` or bare `help`."
    )


def _section_talk() -> str:
    return (
        "**Talk** — natural language only\n"
        "I pick tools. You never type tool names.\n"
        "\n"
        "**Casual**\n"
        "· `nvda` / `nvda?` / `thoughts on SMCI`\n"
        "· `why is IREN up` · `short interest on ONDS`\n"
        "· `market today?` · `session?` · `VIX`\n"
        "· `compare NVDA AMD` · `is this extended?`\n"
        "· `what did I miss` / `gm` after a long gap\n"
        "· banter is fine (one short line, no tools)\n"
        "\n"
        "**Follow-ups**\n"
        "Prior ticker sticks: `what about shorts?` · `levels?` · "
        "`same chart as last time`\n"
        "\n"
        "Live facts come from tools (price, SI, filings, news). "
        "Opinions are research takes, not orders or promises."
    )


def _section_deep() -> str:
    return (
        "**Deep research** — one planned pack\n"
        "Say depth language; I call the deep pack once and deliver a summary-first report.\n"
        "\n"
        "**Triggers** (examples)\n"
        "· dig in / dig into TICKER\n"
        "· deep dive / deep research / full research\n"
        "· full picture / full rundown / full dossier\n"
        "· tear it apart / thorough / give me the works\n"
        "· everything on TICKER / complete analysis / break it down fully\n"
        "\n"
        "**Pack covers**\n"
        "OHLCV, technicals, fundamentals, short interest, news, SEC, chart, thesis notes.\n"
        "Casual ask → light pack. Depth language → full pack (not six manual tools)."
    )


def _section_charts() -> str:
    return (
        "**Charts**\n"
        "· `chart SPY` · `chart NVDA 15m` · `1h chart on SMCI`\n"
        "· `same chart as last time` · support / resistance / levels\n"
        "· Default: TradingView capture (matplotlib if TV is down)\n"
        "· Pref: `prefer TradingView` or `matplotlib is fine`\n"
        "· Default TF: `always use 15m charts` / `use 1h charts`\n"
        "\n"
        "I name the chart source. No base64 paste. Image attaches when available."
    )


def _section_prefs() -> str:
    return (
        "**Preferences** — say it; I save it\n"
        "Never type `/pref`. Natural language only.\n"
        "\n"
        "· `keep it short` / less essay → brief answers\n"
        "· `go deep` / full detail → detailed answers\n"
        "· `use bullets` → bullet format\n"
        "· `be more quant` / coach / terse → persona\n"
        "· `always use 15m charts` / 1h → chart timeframe\n"
        "· `prefer TradingView` / matplotlib is fine → chart backend\n"
        "· `I'm risk-averse` / 2R only → risk style\n"
        "· `watchlist is AAPL SMCI` → watchlist\n"
        "· `when I say it I mean NVDA` → default ticker\n"
        "\n"
        "Ask: `how do I like charts?` / `what are my prefs?`\n"
        "Prefs are per-user. Other users never see yours."
    )


def _section_thesis() -> str:
    return (
        "**Thesis, notes, board**\n"
        "· `add that to my thesis` / `note this` / `remember that point`\n"
        "· `what notes do I have on NVDA`\n"
        "· `full report on NVDA` / `put my thesis together` / `write it up`\n"
        "· `what was my ONDS thesis` · `show my theses`\n"
        "· `drop the SMCI thesis`\n"
        "\n"
        "Notes are your scrapbook (auto-created card on first note).\n"
        "After deep research I may save stance, invalidation, levels.\n"
        "Shared board: multi-session thesis memory (owners write live; "
        "friends dry-run by default)."
    )


def _section_pine() -> str:
    return (
        "**Pine scripts** — English only\n"
        "You describe the indicator. I write Pine. Never paste raw code.\n"
        "\n"
        "· `write me a VWAP pine and save as my_vwap`\n"
        "· `save a 15m RSI script as my_rsi`\n"
        "· `show my vwap script` / `pull my_vwap`\n"
        "· `what scripts do I have`\n"
        "· `forget that script` / delete by name\n"
        "\n"
        "Scripts are this user only."
    )


def _section_scan() -> str:
    return (
        "**Scans / screener**\n"
        "· `what scan presets exist`\n"
        "· `screen for oversold` · `volume surge` · `breakouts`\n"
        "· custom: RVOL / RSI / % change / min market cap filters\n"
        "\n"
        "After a scan I can chart or quick-dossier the hits."
    )


def _section_session() -> str:
    return (
        "**Session controls**\n"
        "· `/reset` · `!reset` · `/clear` · `reset chat`\n"
        "  Clear this chat. Prefs, notes, pine, theses stay.\n"
        "· `/forget all` · `!forget all`\n"
        "  Wipe chat + notes + prefs + pine + thesis cards.\n"
        "· `/auth <pin>` unlock after idle/lock\n"
        "· `/lock` lock session now\n"
        "· `/bug <what broke>` · `!bug` · `/report` — file a bug; Solo gets a DM\n"
        "· `/help [topic]` this reference\n"
        "\n"
        "Research is DM-only on the allowlist. No guild channel agent chat."
    )


def _section_owners() -> str:
    return (
        "**Owner controls** (allowlist owners only)\n"
        "· `/status` kill flag, pin, allowlist size, model, chart auth, cache, metrics\n"
        "· `/kill` · `/pause` — pause agent for everyone\n"
        "· `/unkill` · `/resume` — resume agent\n"
        "· `/metrics` raw metrics snapshot\n"
        "\n"
        "Kill is global. Friends cannot toggle it."
    )


def _section_topics(*, is_owner: bool) -> str:
    topics = "talk · deep · charts · prefs · thesis · pine · scan · session · all"
    if is_owner:
        topics += " · owners"
    return (
        f"**Help topics**\n"
        f"`/help <topic>` with: {topics}\n"
        f"\n"
        f"Examples: `/help deep` · `!help charts` · `help prefs` · `/help all`"
    )


def _section(key: str, *, is_owner: bool) -> str | None:
    """Dispatch help section by canonical key."""
    if key == "owners":
        if not is_owner:
            return (
                "Owner controls are for allowlist owners only.\n"
                "Try `/help session` for auth/reset, or `/help` for the index."
            )
        return _section_owners()

    builders: dict[str, Callable[[], str]] = {
        "overview": lambda: _section_overview(is_owner=is_owner),
        "talk": _section_talk,
        "deep": _section_deep,
        "charts": _section_charts,
        "prefs": _section_prefs,
        "thesis": _section_thesis,
        "pine": _section_pine,
        "scan": _section_scan,
        "session": _section_session,
        "topics": lambda: _section_topics(is_owner=is_owner),
    }
    build = builders.get(key)
    return build() if build else None


def build_help(topic: str | None = None, *, is_owner: bool = False) -> str:
    """Full help text. topic=None → overview; 'all' → every section."""
    raw = (topic or "").strip().lower()
    if not raw:
        return _scrub(_section_overview(is_owner=is_owner)) or ""

    key = _TOPIC_ALIASES.get(raw)
    if key is None:
        known = ", ".join(
            t
            for t in (
                "talk",
                "deep",
                "charts",
                "prefs",
                "thesis",
                "pine",
                "scan",
                "session",
                "all",
            )
            + (("owners",) if is_owner else ())
        )
        return _scrub(
            f"Unknown help topic `{raw}`.\nTopics: {known}\nOr `/help` for the index."
        ) or ""

    if key == "all":
        parts: list[str] = []
        for sec in _SECTION_ORDER:
            if sec == "owners" and not is_owner:
                continue
            if sec == "overview":
                continue  # full dump starts with talk; topics at end
            body = _section(sec, is_owner=is_owner)
            if body:
                parts.append(body)
        header = (
            "**agent — full help**\n"
            "Stock research buddy. Just talk; I run tools.\n"
            "Slash surface is session/control only (`/reset` `/auth` `/lock` `/help`).\n"
        )
        return _scrub(header + "\n\n".join(parts)) or ""

    body = _section(key, is_owner=is_owner)
    return _scrub(body if body else _section_overview(is_owner=is_owner)) or ""


# Backward-compatible default (overview, friend tier). Prefer build_help().
HELP_TEXT = build_help(None, is_owner=False)


def parse_help_topic(text: str) -> str | None:
    """Return topic string (possibly empty) if text is a help command, else None."""
    m = _HELP_RE.match((text or "").strip())
    if not m:
        return None
    return (m.group(1) or "").strip().lower()


def _norm(text: str) -> str:
    return (text or "").lower().strip()


def owner_control_reply(
    text: str,
    user_id: int,
    *,
    security: Any,
    allowlist_size: int,
    model: str | None,
    metrics_snapshot: Callable[[], dict[str, Any]] | None = None,
) -> str | None:
    """Owner-only kill / resume / status. Returns reply or None if not a match."""
    from src.agent.security import audit_log, kill_switch_active, set_kill_switch

    low = _norm(text)
    if low in _KILL:
        set_kill_switch(True)
        audit_log("kill_on", user_id=user_id)
        return "Kill switch ON. Agent paused for everyone."
    if low in _RESUME:
        set_kill_switch(False)
        audit_log("kill_off", user_id=user_id)
        return "Kill switch OFF. Agent live."
    if low in _STATUS:
        pin_ok = bool(security and security.sessions.pin_configured())
        snap = metrics_snapshot() if metrics_snapshot else {}
        provider, remote_chart = _auth_chart_probe()
        cache_bits = _cache_status_bits()
        return (
            f"kill={kill_switch_active()} pin_configured={pin_ok} "
            f"allowlist={allowlist_size} model={model} "
            f"auth={provider} remote_chart={remote_chart}{cache_bits} "
            f"turns={snap.get('turns_started')} grok_calls={snap.get('grok_http_calls')} "
            f"idle_s={snap.get('idle_since_turn_s')}"
        )
    return None


def session_control_reply(text: str, user_id: int, *, security: Any) -> str | None:
    """Lock / auth for any allowlisted user."""
    from src.agent.security import audit_log

    low = _norm(text)
    if low in _LOCK:
        if security:
            security.sessions.lock(user_id)
        audit_log("session_lock", user_id=user_id)
        return "Session locked. Use `/auth <pin>` to unlock."

    m = _AUTH_RE.match((text or "").strip())
    if m and security:
        ok, msg = security.sessions.try_auth(user_id, m.group(1))
        audit_log("auth_attempt", user_id=user_id, detail={"ok": ok})
        return msg
    if low in _AUTH_BARE:
        return "Usage: `/auth <pin>`"
    return None


def banter_fast_reply(text: str) -> str:
    """One-line local reply for BANTER intent. Never call the model."""
    low = _norm(text or "")
    if low in {"gm", "good morning", "morning"}:
        return "gm. What are we looking at?"
    if low in {"gn", "good night", "night"}:
        return "gn. Market will still be cursed tomorrow."
    if low in {"hey", "hi", "hello", "yo", "sup", "what's up", "whats up", "howdy"}:
        return "hey. Ticker, chart, or dig?"
    if low in {"thanks", "thank you", "ty", "thx"}:
        return "np."
    if low in {"ok", "okay", "k", "cool", "nice", "got it", "bet"}:
        return "ok."
    if low in {"lol", "lmao", "haha", "heh"}:
        return "yeah."
    # Generic short ack — keep it tool-free so banter never burns tokens
    return "here. What do you want on the tape?"


def handle_local_command(
    text: str,
    user_id: int,
    *,
    is_owner: bool,
    security: Any,
    allowlist_size: int,
    model: str | None = None,
    metrics_snapshot: Callable[[], dict[str, Any]] | None = None,
    reset_session: Callable[[int], None] | None = None,
    display_name: str | None = None,
) -> str | None:
    """Full gateway slash surface. Returns reply text or None (fall through to agent)."""
    if is_owner:
        owner = owner_control_reply(
            text,
            user_id,
            security=security,
            allowlist_size=allowlist_size,
            model=model,
            metrics_snapshot=metrics_snapshot,
        )
        if owner is not None:
            return _scrub(owner)

    session = session_control_reply(text, user_id, security=security)
    if session is not None:
        return _scrub(session)

    # Bug reports: any allowlisted user; DMs owners (before help so "/bug help" works)
    try:
        from src.agent.bug_report_cmd import handle_bug_command

        bug_reply = handle_bug_command(
            text, user_id, display_name=display_name or str(user_id)
        )
        if bug_reply is not None:
            return _scrub(bug_reply)
    except Exception as e:
        log.warning("bug command failed user=%s: %s", user_id, e)

    topic = parse_help_topic(text)
    if topic is not None:
        return build_help(topic or None, is_owner=is_owner)

    low = _norm(text)
    if low in _RESET:
        if reset_session is None:
            return _scrub("Reset unavailable.")
        try:
            reset_session(user_id)
        except Exception as e:
            log.warning("session reset failed user=%s: %s", user_id, e)
            return _scrub(f"Reset failed ({type(e).__name__}). Try again.")
        return _scrub("Session cleared. Fresh start.")

    if low in _METRICS and is_owner and metrics_snapshot is not None:
        return _scrub(str(metrics_snapshot()))

    return None


def _auth_chart_probe() -> tuple[str, bool]:
    try:
        from src.agent.chart_tools import remote_chart_enabled
        from src.agent.grok_client import resolve_grok_credentials

        return resolve_grok_credentials().provider, remote_chart_enabled()
    except Exception as e:
        return f"err:{type(e).__name__}", False


def _cache_status_bits() -> str:
    try:
        from src.agent.tool_cache import get_shared_cache

        st = get_shared_cache().stats()
        return (
            f" cache=on hits={st.get('hits')} misses={st.get('misses')} entries={st.get('entries')}"
        )
    except Exception:
        return " cache=?"
