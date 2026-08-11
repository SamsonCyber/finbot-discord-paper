"""Follow-up action buttons after light agent replies.

Maps intent + user text + sticky ticker → ranked Discord button rows +
synthetic agent prompts. Pure logic (no Discord client) for cheap tests.

Breadth: wide tool surface (chart, deep, catalysts, SEC, news, shorts,
earnings, options, X, heat, scan, macro, market, thesis, size, help).
Relevancy: score by kind + keyword cues; de-rank tools already implied
by the last ask; max 2 rows × 5 buttons.
"""

from __future__ import annotations

import re
from typing import Any

from src.agent.intent import (
    BANTER,
    CASUAL,
    CHART,
    COMPARE,
    DEEP,
    MEMORY,
    REPORT,
    RESEARCH,
    RETURN,
    SCAN,
    SEC_CLAIM,
    WHY_MOVE,
)

# custom_id: fu:{action}:{user_id}:{ticker_or_}
_FU_RE = re.compile(r"^fu:([a-z0-9_]+):(\d+):([A-Za-z0-9._]{1,12}|_)$")

_OFFER_KINDS = frozenset(
    {BANTER, CASUAL, CHART, RESEARCH, RETURN, WHY_MOVE, COMPARE, SCAN}
)
_SKIP_KINDS = frozenset({DEEP, REPORT, MEMORY, SEC_CLAIM})
_MAX_TOOLS_FOR_OFFER = 5

# Discord: 5 buttons / row, we use up to 2 rows for breadth without spam.
_MAX_BUTTONS = 10
_BUTTONS_PER_ROW = 5

# Action id → (default label, style)
# style: 1 primary, 2 secondary, 3 success, 4 danger
_ACTION_META: dict[str, tuple[str, int]] = {
    "chart": ("Chart", 1),
    "deep": ("Deep dive", 1),
    "catalyst": ("Catalysts", 1),
    "sec": ("SEC filings", 2),
    "news": ("News", 2),
    "short": ("Short interest", 2),
    "earn": ("Earnings", 2),
    "opts": ("Options", 2),
    "xsocial": ("X sentiment", 2),
    "fund": ("Fundamentals", 2),
    "size": ("Position size", 2),
    "thesis": ("Thesis note", 2),
    "compare": ("Compare", 2),
    "heat": ("Heatmap", 2),
    "scan": ("Scanners", 2),
    "macro": ("Macro / Fed", 2),
    "market": ("Market pulse", 3),
    "help": ("What can you do", 2),
}

# Actions that need a ticker (skip if none).
_TICKER_ACTIONS = frozenset(
    {
        "chart",
        "deep",
        "catalyst",
        "sec",
        "news",
        "short",
        "earn",
        "opts",
        "xsocial",
        "fund",
        "size",
        "thesis",
        "compare",
    }
)

# Keyword cues in the *last user ask* → boost related next steps.
# If the user already asked for X, we *de-rank* X (already covered) and boost
# complementary tools instead.
_CUE_BOOST: list[tuple[re.Pattern[str], dict[str, float]]] = [
    (
        re.compile(r"\b(chart|levels?|support|resistance|vwap)\b", re.I),
        {
            "chart": -3.0,
            "deep": 2.0,
            "catalyst": 1.5,
            "short": 1.0,
            "opts": 1.0,
            "sec": 0.5,
        },
    ),
    (
        re.compile(r"\b(why|catalyst|moving|ripping|dumping|spike|drop)\b", re.I),
        {
            "catalyst": -3.0,
            "news": -1.5,
            "chart": 2.0,
            "sec": 2.0,
            "xsocial": 1.5,
            "deep": 1.0,
        },
    ),
    (
        re.compile(r"\b(filing|filings|edgar|10-?[kq]|8-?k|sec)\b", re.I),
        {
            "sec": -3.0,
            "deep": 1.5,
            "catalyst": 1.0,
            "fund": 1.0,
            "news": 0.5,
        },
    ),
    (
        re.compile(r"\b(news|headline|article|press)\b", re.I),
        {"news": -3.0, "catalyst": 1.5, "xsocial": 1.5, "sec": 1.0, "chart": 0.5},
    ),
    (
        re.compile(r"\b(short\s+interest|borrow|days?\s+to\s+cover|si\s*%|squeeze)\b", re.I),
        {"short": -3.0, "chart": 1.5, "opts": 1.5, "catalyst": 1.0, "xsocial": 1.0},
    ),
    (
        re.compile(r"\b(earnings|eps|report\s+date|implied\s+move)\b", re.I),
        {
            "earn": -3.0,
            "opts": 2.0,
            "chart": 1.5,
            "sec": 1.0,
            "deep": 1.0,
            "catalyst": 0.5,
        },
    ),
    (
        re.compile(r"\b(options?|iv|implied|puts?|calls?|skew|flow)\b", re.I),
        {"opts": -3.0, "chart": 1.5, "earn": 1.0, "short": 0.5, "deep": 0.5},
    ),
    (
        re.compile(r"\b(twitter|x\.com|\bx\b\s+sentiment|social|reddit)\b", re.I),
        {"xsocial": -3.0, "news": 1.5, "catalyst": 1.5, "chart": 0.5},
    ),
    (
        re.compile(r"\b(fundamentals?|valuation|revenue|margin|pe\b|balance\s+sheet)\b", re.I),
        {"fund": -3.0, "deep": 2.0, "sec": 1.5, "earn": 1.0},
    ),
    (
        re.compile(r"\b(macro|fed|fomc|rates?|inflation|powell)\b", re.I),
        {"macro": -3.0, "market": 2.0, "heat": 1.5, "scan": 0.5},
    ),
    (
        re.compile(r"\b(scan|screener|presets?|volume\s+surge|oversold)\b", re.I),
        {"scan": -2.0, "heat": 1.5, "market": 1.5, "macro": 1.0, "chart": 0.5},
    ),
    (
        re.compile(r"\b(heat\s*map|heatmap|sector|rotation)\b", re.I),
        {"heat": -3.0, "market": 1.5, "scan": 1.5, "macro": 1.0},
    ),
    (
        re.compile(r"\b(compare|vs\.?|versus)\b", re.I),
        {"compare": -2.0, "chart": 1.0, "deep": 1.0, "fund": 1.0},
    ),
    (
        re.compile(r"\b(size|position|risk\s*%|1\s*r)\b", re.I),
        {"size": -3.0, "chart": 2.0, "opts": 0.5},
    ),
    (
        re.compile(r"\b(thesis|note|remember|save)\b", re.I),
        {"thesis": -2.0, "deep": 1.0, "chart": 0.5},
    ),
]

# Base scores by intent kind (before text cues). Higher = more relevant next step.
_KIND_BASE: dict[str, dict[str, float]] = {
    BANTER: {
        "market": 5.0,
        "scan": 4.0,
        "macro": 4.0,
        "heat": 3.5,
        "help": 3.0,
        "news": 1.0,
    },
    RETURN: {
        "market": 5.0,
        "macro": 4.5,
        "scan": 3.5,
        "heat": 3.0,
        "help": 2.0,
    },
    SCAN: {
        "market": 4.0,
        "heat": 4.0,
        "macro": 3.5,
        "scan": 2.0,  # catalog again is ok but lower
        "help": 2.0,
        "chart": 3.0,  # if ticker present from hits
        "deep": 2.5,
    },
    CHART: {
        "deep": 5.0,
        "catalyst": 4.5,
        "sec": 3.5,
        "news": 3.5,
        "short": 3.0,
        "opts": 3.0,
        "earn": 2.5,
        "xsocial": 2.0,
        "size": 2.0,
        "fund": 1.5,
        "thesis": 1.0,
    },
    WHY_MOVE: {
        "chart": 5.0,
        "sec": 4.5,
        "deep": 4.0,
        "news": 3.5,
        "xsocial": 3.5,
        "short": 2.5,
        "opts": 2.0,
        "earn": 2.0,
    },
    COMPARE: {
        "chart": 4.5,
        "deep": 4.0,
        "fund": 3.5,
        "catalyst": 3.0,
        "news": 2.5,
        "sec": 2.0,
        "compare": 1.5,
    },
    RESEARCH: {
        "chart": 4.0,
        "deep": 4.5,
        "catalyst": 4.0,
        "sec": 3.5,
        "news": 3.0,
        "fund": 3.0,
        "short": 2.5,
        "earn": 2.5,
        "opts": 2.0,
        "xsocial": 2.0,
        "macro": 1.5,
    },
    CASUAL: {
        "chart": 5.0,
        "deep": 4.5,
        "catalyst": 4.0,
        "sec": 3.5,
        "news": 3.0,
        "short": 2.5,
        "earn": 2.5,
        "fund": 2.0,
        "opts": 2.0,
        "xsocial": 1.5,
        "size": 1.0,
        "thesis": 1.0,
        "macro": 0.5,
        "market": 0.5,
    },
}


def parse_followup_id(custom_id: str) -> tuple[str, int, str] | None:
    """Return (action, user_id, ticker) or None. ticker is '' when none."""
    m = _FU_RE.match((custom_id or "").strip())
    if not m:
        return None
    action, uid_s, sym = m.group(1), m.group(2), m.group(3)
    ticker = "" if sym == "_" else sym.upper()
    return action, int(uid_s), ticker


def make_followup_id(action: str, user_id: int, ticker: str = "") -> str:
    act = re.sub(r"[^a-z0-9_]", "", (action or "").lower())[:16]
    sym = (ticker or "").strip().upper()
    if not re.fullmatch(r"[A-Z0-9._]{1,12}", sym or ""):
        sym = "_"
    return f"fu:{act}:{int(user_id)}:{sym}"


def should_offer_followups(
    *,
    kind: str,
    tickers: list[str] | None = None,
    tool_count: int = 0,
    stage: str = "agent_ok",
) -> bool:
    """True when the bot should attach a continue-with-tools strip."""
    if stage != "agent_ok":
        return False
    if kind in _SKIP_KINDS:
        return False
    if kind not in _OFFER_KINDS:
        return False
    if int(tool_count or 0) > _MAX_TOOLS_FOR_OFFER:
        return False
    _ = tickers
    return True


def _score_actions(
    kind: str,
    tickers: list[str],
    user_text: str = "",
) -> list[tuple[str, str, float]]:
    """
    Rank (action, ticker_arg, score). ticker_arg is primary or '' for market tools.
    """
    primary = tickers[0] if tickers else ""
    secondary = tickers[1] if len(tickers) > 1 else ""
    base = dict(_KIND_BASE.get(kind, _KIND_BASE[CASUAL]))

    # No ticker: only market-wide tools (and help).
    if not primary:
        market_ids = {
            "market",
            "scan",
            "macro",
            "heat",
            "help",
            "news",
        }
        scored: list[tuple[str, str, float]] = []
        for act, sc in base.items():
            if act not in market_ids and act in _TICKER_ACTIONS:
                continue
            scored.append((act, "", float(sc)))
        # Always ensure floor set for empty ticker
        for floor_act, floor_sc in (
            ("market", 5.0),
            ("scan", 4.0),
            ("macro", 4.0),
            ("heat", 3.5),
            ("help", 3.0),
        ):
            if not any(a == floor_act for a, _, _ in scored):
                scored.append((floor_act, "", floor_sc))
    else:
        scored = []
        for act, sc in base.items():
            if act in _TICKER_ACTIONS:
                scored.append((act, primary, float(sc)))
            else:
                scored.append((act, "", float(sc)))
        # Second ticker → compare is relevant
        if secondary:
            scored.append(("compare", primary, 3.5))

    # Apply text cues (boost complementary, sink already-asked)
    raw = user_text or ""
    for pat, deltas in _CUE_BOOST:
        if not pat.search(raw):
            continue
        by_act = {a: (a, t, s) for a, t, s in scored}
        for act, delta in deltas.items():
            if act in by_act:
                a, t, s = by_act[act]
                by_act[act] = (a, t, s + delta)
            elif act not in _TICKER_ACTIONS or primary:
                t = primary if act in _TICKER_ACTIONS else ""
                if act in _TICKER_ACTIONS and not primary:
                    continue
                by_act[act] = (act, t, delta)
        scored = list(by_act.values())

    # Drop negative / zero-ish noise; keep ordered by score
    scored = [(a, t, s) for a, t, s in scored if s > 0.25 and a in _ACTION_META]
    scored.sort(key=lambda x: (-x[2], x[0]))
    return scored


def pick_actions(
    kind: str,
    tickers: list[str] | None,
    user_text: str = "",
    *,
    max_n: int = _MAX_BUTTONS,
) -> list[tuple[str, str]]:
    """
    Return ordered (action_id, ticker_or_empty) for buttons (breadth + relevancy).
    """
    tks = [t.upper() for t in (tickers or []) if t]
    ranked = _score_actions(kind, tks, user_text)
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    for act, ticker, _sc in ranked:
        if act in seen:
            continue
        seen.add(act)
        out.append((act, ticker))
        if len(out) >= max_n:
            break
    return out


def prompt_for_action(action: str, ticker: str = "") -> str:
    """Synthetic user message that re-enters the agent with the right path."""
    t = (ticker or "").strip().upper()
    act = (action or "").strip().lower()

    if act == "chart" and t:
        return f"chart {t} with key levels"
    if act == "deep" and t:
        return f"deep dive {t}"
    if act == "catalyst" and t:
        return f"why is {t} moving — catalysts and news"
    if act == "sec" and t:
        return f"SEC filings for {t} — list recent EDGAR and key claims"
    if act == "news" and t:
        return f"latest news and headlines on {t}"
    if act == "short" and t:
        return f"short interest and borrow for {t}"
    if act == "earn" and t:
        return f"earnings date, surprise history, and implied move for {t}"
    if act == "opts" and t:
        return f"options summary IV and flow for {t}"
    if act == "xsocial" and t:
        return f"X sentiment and social chatter on {t}"
    if act == "fund" and t:
        return f"fundamentals and valuation snapshot for {t}"
    if act == "size" and t:
        return f"position size example for {t} with 1R risk"
    if act == "thesis" and t:
        return f"add a short thesis note for {t} from this chat"
    if act == "compare" and t:
        return f"compare {t} to its closest peer on tape and fundamentals"
    if act == "heat":
        return "market sector heatmap — what is hot and cold"
    if act == "scan":
        return "what scanners and scan presets do you have"
    if act == "macro":
        return "macro backdrop and fed odds right now"
    if act == "market":
        return "market pulse — index snapshot and session"
    if act == "help":
        return "what tools and research can you run for me"
    if act == "news" and not t:
        return "top market news and catalysts right now"
    if t:
        return f"{act} {t}".strip()
    return act or "market pulse"


def _label_for(action: str, ticker: str) -> str:
    meta = _ACTION_META.get(action)
    if not meta:
        return action[:80]
    label, _style = meta
    if not ticker:
        return label[:80]
    # Short ticker-aware labels (Discord 80 char cap)
    mapping = {
        "chart": f"Chart {ticker}",
        "deep": f"Deep {ticker}",
        "catalyst": f"Catalysts {ticker}",
        "sec": f"SEC {ticker}",
        "news": f"News {ticker}",
        "short": f"Shorts {ticker}",
        "earn": f"Earnings {ticker}",
        "opts": f"Options {ticker}",
        "xsocial": f"X {ticker}",
        "fund": f"Funds {ticker}",
        "size": f"Size {ticker}",
        "thesis": f"Thesis {ticker}",
        "compare": f"Compare {ticker}",
    }
    return (mapping.get(action) or f"{label} {ticker}")[:80]


def followup_components(
    user_id: int,
    kind: str,
    tickers: list[str] | None = None,
    user_text: str = "",
) -> list[dict[str, Any]]:
    """Discord message components (up to 2 ActionRows × 5 buttons)."""
    actions = pick_actions(kind, tickers, user_text, max_n=_MAX_BUTTONS)
    buttons: list[dict[str, Any]] = []
    for action, ticker in actions:
        meta = _ACTION_META.get(action)
        if not meta:
            continue
        _lab, style = meta
        buttons.append(
            {
                "type": 2,
                "style": style,
                "label": _label_for(action, ticker),
                "custom_id": make_followup_id(action, user_id, ticker),
            }
        )
    if not buttons:
        return []
    rows: list[dict[str, Any]] = []
    for i in range(0, len(buttons), _BUTTONS_PER_ROW):
        chunk = buttons[i : i + _BUTTONS_PER_ROW]
        rows.append({"type": 1, "components": chunk})
        if len(rows) >= 2:
            break
    return rows


def build_followup_for_text(
    user_text: str,
    user_id: int,
    *,
    tool_count: int = 0,
    stage: str = "agent_ok",
) -> list[dict[str, Any]]:
    """Classify user_text and return components, or [] if no offer."""
    from src.agent.intent import classify_intent

    intent = classify_intent(user_text or "")
    if not should_offer_followups(
        kind=intent.kind,
        tickers=list(intent.tickers or []),
        tool_count=tool_count,
        stage=stage,
    ):
        return []
    return followup_components(
        user_id,
        intent.kind,
        list(intent.tickers or []),
        user_text=user_text or "",
    )
