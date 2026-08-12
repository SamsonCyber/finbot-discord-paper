"""Intent router: path-first tool subsets for cheaper, cleaner turns.

Classifies user text BEFORE the model loop so we can:
  - map kind → named tool-graph path (casual_ticker, deep, chart, …)
  - cut max tool rounds / tool schema size to path steps + optional
  - tighten tool-result truncation
  - inject board + sticky-ticker context
  - pack-first (dossier_quick / deep_research) over six manual tools
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from src.agent.safe_ticker import extract_tickers, safe_ticker

# ── kinds ─────────────────────────────────────────────────────────────

BANTER = "banter"
CASUAL = "casual"  # single ticker / light ask → path casual_ticker
CHART = "chart"
COMPARE = "compare"
DEEP = "deep"
MEMORY = "memory"  # note / prefs / pine / thesis ops
REPORT = "report"  # full thesis write-up
RETURN = "return"  # handled via idle gap + session_return nudge
RESEARCH = "research"  # mid multi-tool (catalyst / general)
SEC_CLAIM = "sec_claim"
WHY_MOVE = "why_move"
SCAN = "scan"  # TradingView screener presets / custom filters

# Progressive timeout (seconds). Bridge uses this when config has no override.
# Floors calibrated against 2026-07-24 chat log.
_TIMEOUT_BY_KIND: dict[str, int] = {
    BANTER: 90,
    CASUAL: 180,
    CHART: 300,
    COMPARE: 300,
    RESEARCH: 300,
    WHY_MOVE: 300,
    SEC_CLAIM: 360,
    SCAN: 300,
    DEEP: 600,
    REPORT: 600,
    RETURN: 300,
    MEMORY: 180,
}


def timeout_for_text(text: str, default: int = 300) -> int:
    """Recommended turn timeout (seconds) for a user message. Cheap, no model."""
    try:
        intent = classify_intent(text or "")
    except Exception:
        return default
    return _TIMEOUT_BY_KIND.get(intent.kind, default)


@dataclass
class Intent:
    kind: str
    tickers: list[str] = field(default_factory=list)
    max_tool_rounds: int = 4
    max_tokens: int = 2048
    tool_result_chars: int = 8000
    tool_allowlist: set[str] | None = None  # None = full tier schema (avoid)
    path: str = ""  # tool-graph path id (see tool_catalog.PATHS)
    path_steps: tuple[str, ...] = ()
    hint: str = ""
    status_line: str = ""


# Core tools always available when allowlist is used
_CORE = {
    "list_tools",
    "extract_tickers",
    "resolve_company",
    "glossary",
    "market_session",
    "get_user_prefs",
    "set_user_pref",
    "get_macro_context",
    "get_fed_odds",
    "macro_sec_pack",
    "index_snapshot",
}

# kind → catalog path id (must match tool_catalog.PATHS keys when possible)
_KIND_TO_PATH: dict[str, str] = {
    CASUAL: "casual_ticker",
    CHART: "chart",
    COMPARE: "compare",
    DEEP: "deep",
    MEMORY: "note",
    REPORT: "thesis_writeup",
    RETURN: "return",
    RESEARCH: "research_mid",
    SEC_CLAIM: "sec_claim",
    WHY_MOVE: "why_move",
    SCAN: "scan",
    BANTER: "",
}

# Market-wide / meta intents must not inherit sticky ticker from prior turns.
_NO_STICKY_TICKER_KINDS = frozenset({BANTER, SCAN})

# Fallback path defs if catalog import fails (keep in sync with tool_catalog.PATHS).
_PATH_FALLBACK: dict[str, dict[str, Any]] = {
    "casual_ticker": {
        "steps": ["dossier_quick"],
        "optional": [
            "get_ohlcv",
            "get_news",
            "get_technicals",
            "chart",
            "get_short_interest",
            "get_earnings",
            "position_size",
            "get_sec_filings",
            "get_sec_filing_body",
            "audit_claim",
        ],
    },
    "deep": {
        "steps": ["deep_research"],
        "optional": ["board_list", "add_thesis_note", "chart", "get_earnings"],
    },
    "why_move": {
        "steps": ["catalyst_pack", "get_ohlcv", "get_sec_filings"],
        "optional": [
            "x_search",
            "get_news",
            "web_news_search",
            "get_sec_filing_body",
            "audit_claim",
            "get_earnings",
        ],
    },
    "scan": {
        # list first: "what scanners do you have" should not open a market pull
        "steps": ["list_scan_presets", "run_scan"],
        "optional": [
            "run_custom_scan",
            "chart",
            "dossier_quick",
            "index_snapshot",
            "market_session",
            "get_ohlcv",
            "chase_guard",
            "get_technicals",
            "tv_levels",
        ],
    },
    "scan_meta": {
        "steps": ["list_scan_presets"],
        "optional": ["run_scan", "run_custom_scan", "market_session"],
    },
    "chart": {
        "steps": ["chart", "tv_levels", "get_technicals"],
        "optional": [
            "explain_ta",
            "get_chart_history",
            "get_ohlcv",
            "chase_guard",
        ],
    },
    "sec_claim": {
        "steps": ["get_sec_filings", "get_sec_filing_body", "audit_claim"],
        "optional": ["get_news"],
    },
    "compare": {
        "steps": ["compare_tickers"],
        "optional": ["chart", "dossier_quick", "get_ohlcv", "get_short_interest"],
    },
    "return": {
        "steps": ["session_return_brief"],
        "optional": ["index_snapshot", "list_theses", "dossier_quick"],
    },
    "thesis_writeup": {
        "steps": ["compile_thesis_report", "get_ohlcv"],
        "optional": ["chart", "board_list", "deep_research"],
    },
    "note": {
        "steps": ["add_thesis_note"],
        "optional": [
            "board_list",
            "board_addon",
            "board_add",
            "list_thesis_notes",
            "get_thesis",
            "save_thesis",
            "list_theses",
            "delete_thesis_note",
            "delete_thesis",
            "save_pine_script",
            "get_pine_script",
            "list_pine_scripts",
            "delete_pine_script",
            "board_get",
            "board_stale",
            "compile_thesis_report",
        ],
    },
    # Mid research: pack-biased, not full schema
    "earnings": {
        "steps": ["get_earnings"],
        "optional": [
            "dossier_quick",
            "get_options_summary",
            "position_size",
            "get_ohlcv",
            "get_sec_filings",
        ],
    },
    "position_size": {
        "steps": ["position_size"],
        "optional": ["tv_levels", "get_ohlcv", "dossier_quick"],
    },
    "elliott": {
        "steps": ["elliott_wave"],
        "optional": ["get_ohlcv", "tv_levels"],
    },
    "research_mid": {
        "steps": ["dossier_quick", "catalyst_pack"],
        "optional": [
            "get_ohlcv",
            "get_technicals",
            "get_news",
            "get_fundamentals",
            "get_short_interest",
            "get_analyst_ratings",
            "get_options_summary",
            "get_earnings",
            "position_size",
            "get_insider_trades",
            "web_search",
            "web_search",
            "web_news_search",
            "web_fetch",
            "x_search",
            "x_search",
            "get_sec_filings",
            "get_sec_filing_body",
            "audit_claim",
            "chart",
            "compare_tickers",
            "deep_research",
            "dossier_deep",
            "board_list",
            "get_thesis",
            "list_thesis_notes",
            "list_theses",
            "index_snapshot",
            "market_heatmap",
            "list_heatmap_themes",
            "get_macro_context",
            "macro_sec_pack",
            "get_fed_odds",
            "market_session",
            "chase_guard",
            "run_scan",
            "list_scan_presets",
            "run_custom_scan",
        ],
    },
    "macro_fed": {
        "steps": ["get_macro_context", "macro_sec_pack"],
        "optional": [
            "get_fed_odds",
            "index_snapshot",
            "market_heatmap",
            "list_heatmap_themes",
            "market_session",
            "web_search",
            "web_news_search",
            "web_fetch",
            "x_search",
            "get_sec_filings",
            "get_sec_filing_body",
            "audit_claim",
        ],
    },
}


def _path_def(path_id: str) -> dict[str, Any]:
    if not path_id:
        return {"steps": [], "optional": []}
    try:
        from src.agent.tool_catalog import PATHS

        if path_id in PATHS:
            return PATHS[path_id]
    except Exception as e:
        log = __import__("logging").getLogger("equity_research.agent")
        log.debug("path catalog load failed for %s: %s", path_id, e)
    return _PATH_FALLBACK.get(path_id, {"steps": [], "optional": []})


def allowlist_for_path(path_id: str, *, extra: set[str] | None = None) -> set[str]:
    """Build tool allowlist from path steps + optional + core. Pack-first."""
    pdef = _path_def(path_id)
    names: set[str] = set(_CORE)
    for step in pdef.get("steps") or []:
        names.add(str(step))
    for opt in pdef.get("optional") or []:
        names.add(str(opt))
    if extra:
        names |= extra
    return names


def path_steps(path_id: str) -> tuple[str, ...]:
    pdef = _path_def(path_id)
    return tuple(str(s) for s in (pdef.get("steps") or []))


# Memory ops need the full scrapbook surface (path "note" optional is large).
_MEMORY_EXTRA = {
    "list_thesis_notes",
    "compile_thesis_report",
    "delete_thesis_note",
    "get_thesis",
    "save_thesis",
    "list_theses",
    "delete_thesis",
    "board_list",
    "board_add",
    "board_addon",
    "board_get",
    "board_stale",
    "save_pine_script",
    "get_pine_script",
    "list_pine_scripts",
    "delete_pine_script",
}

# kind -> (rounds, tokens, result_chars) — allowlist built from path at make time
# DEEP is pack-only (was full schema / None). RESEARCH is path research_mid.
# kind -> (rounds, tokens, result_chars)
# Token floors leave MiniMax room to reason AND emit tool_calls (not essay-only).
# 2026-07-28: chart "didn't pull" → DIDN was a 1-round failure with a long essay;
# raise CHART/CASUAL so recovery tools still fit after think tokens.
_KIND_BUDGET: dict[str, tuple[int, int, int]] = {
    BANTER: (0, 256, 2000),
    RETURN: (2, 1800, 6000),
    REPORT: (4, 3500, 14000),
    MEMORY: (3, 1600, 5000),
    DEEP: (3, 4096, 20000),  # deep_research + board; room for tool JSON
    COMPARE: (3, 2400, 8000),
    CHART: (4, 4096, 10000),
    CASUAL: (3, 2800, 8000),
    RESEARCH: (4, 3200, 10000),
    SEC_CLAIM: (3, 2400, 8000),
    WHY_MOVE: (3, 2600, 8000),
    SCAN: (3, 2600, 10000),
}

_KIND_HINT: dict[str, str] = {
    BANTER: "Banter only. No tools. One short line.",
    RETURN: (
        "Path return → call session_return_brief first, then a short since-you-were-gone pack."
    ),
    REPORT: (
        "Path thesis_writeup → compile_thesis_report for the ticker "
        "(use active/sticky if omitted). board_list same ticker. "
        "Refresh live price with get_ohlcv. Full Discord report."
    ),
    MEMORY: (
        "Path note → memory op. For 'add that to my thesis' use add_thesis_note "
        "with sticky/active ticker and a short distilled claim. Confirm with saved ✓."
    ),
    DEEP: (
        "Path deep → ONE deep_research call for the primary ticker. "
        "board_list first only if multi-session thesis. "
        "Do not open six manual tools. Deliver value.report nearly verbatim."
    ),
    COMPARE: (
        "Path compare → compare_tickers for a side-by-side table, then 3-6 bullets. No dual essays."
    ),
    CHART: (
        "Path chart → if a [CHART READ] block says image_attached=true, write the "
        "human chart shape (header, take, Today, Levels, Watching) — do not re-call "
        "chart. If image_attached=false, use remaining tool rounds: chart / "
        "get_technicals / resolve_company on the sticky ticker only. "
        "Never invent symbols from English (didn't → DIDN is forbidden). "
        "Never image_ready dumps. No full dossier."
    ),
    CASUAL: (
        "Path casual_ticker → subject is extracted ticker or sticky/active. "
        "You decide tools from the conversational ask: dossier_quick for a light "
        "pack, get_technicals for overbought/RSI/extended, chart for shape/levels, "
        "ohlcv/news only if needed. Pronouns (it/its/this/that) mean sticky. "
        "Never invent a ticker from English. Never claim a chart queued without "
        "a real attach. board_list only if thesis talk starts."
    ),
    RESEARCH: (
        "Path research_mid → prefer dossier_quick or catalyst_pack, then 1-2 tools. "
        "Ground numbers. Cite EDGAR form+filed when pack has filings. "
        "No pine / no full board writes."
    ),
    SEC_CLAIM: (
        "Path sec_claim → get_sec_filings → get_sec_filing_body → audit_claim. "
        "Cite each filing as [FORM date — brief](edgar url) [PROBABLE]. "
        "Do not invent filing text."
    ),
    WHY_MOVE: (
        "Path why_move → catalyst_pack + get_ohlcv + get_sec_filings. "
        "Explain the move in 4-8 bullets; cite any 8-K/10-Q that maps to the move."
    ),
    SCAN: (
        "Path scan → TradingView screener tools. "
        "If user asks what scanners/presets you have: call list_scan_presets only, "
        "list real preset ids (e.g. volume_surge, oversold) by category. "
        "Never print tool plumbing like 'list_scan_presets → list_tool'. "
        "Do NOT open a ticker dossier. "
        "If user wants a market screen: run_scan with a preset (or run_custom_scan). "
        "Return top hits with price/change/RVOL/RSI. Chart 1-2 best names if useful."
    ),
}

# Greetings + light chat. Allow trailing punctuation and short tail ("hey there").
_BANTER_RE = re.compile(
    r"^(?:"
    r"gm|gn|good\s+morning|good\s+night|good\s+evening|"
    r"hey(?:\s+(?:there|man|dude|bro|y'?all|friend))?|"
    r"hi(?:\s+(?:there|man|dude|bro))?|"
    r"hello(?:\s+(?:there|man|dude|bro|friend))?|"
    r"howdy|yo|sup|what'?s\s+up|whats\s+up|"
    r"thanks|thank\s+you|ty|thx|"
    r"lol|lmao|nice|cool|ok|okay|k|np|yep|yeah|yup|naw|nah|bruh|gg|"
    r"fuck\s+yeah|lets\s+go|let'?s\s+go|lfg|based|true|fair|same|mood|"
    r"bye|later|cya|ping|test"
    r")[.!?,…\s]*$",
    re.I,
)
_DEEP_RE = re.compile(
    r"\b(deep\s*dive|dig\s+in(?:to)?|full\s+picture|full\s+rundown|tear\s+it\s+apart|"
    r"thorough|everything\s+on|go\s+deep|full\s+research|full\s+dossier|"
    r"deep\s+research|give\s+me\s+the\s+works|complete\s+analysis|"
    r"break\s+it\s+down\s+fully)\b",
    re.I,
)
_CHART_RE = re.compile(
    r"\b(chart|charts|levels?|support|resistance|vwap|orb|same\s+chart|last\s+chart)\b",
    re.I,
)
# User complaining chart never attached — re-fire sticky, never invent DIDN from "didn't"
# Accept ASCII + curly apostrophes (Discord mobile: U+2019 in "didn't").
_CHART_RETRY_RE = re.compile(
    r"(?ix)"
    r"("
    r"chart\s+(didn['\u2019\u2018]?t|did\s+not|doesn['\u2019\u2018]?t|failed|missing|broken|empty)|"
    r"(didn['\u2019\u2018]?t|did\s+not|doesn['\u2019\u2018]?t)\s+(pull|attach|send|show|post|queue)|"
    r"no\s+chart|"
    r"where['\u2019\u2018]?s\s+the\s+chart|"
    r"chart\s+\?|"
    r"still\s+no\s+chart|"
    r"image\s+(didn['\u2019\u2018]?t|did\s+not)\s+(pull|attach|send)"
    r")"
)
_COMPARE_RE = re.compile(
    r"\b(vs\.?|versus|compare|comparison|side\s*by\s*side|relative\s+to)\b",
    re.I,
)
_MEMORY_RE = re.compile(
    r"\b(add\s+that|note\s+that|note\s+this|save\s+this\s+point|remember\s+that|"
    r"add\s+to\s+(my\s+)?thesis|thesis\s+note|forget\s+that\s+script|"
    r"save\s+(this\s+)?pine|write\s+me\s+a\s+pine|my\s+scripts|"
    r"keep\s+(it\s+)?short|always\s+use\s+\d|prefer\s+tradingview|"
    r"set\s+pref|watchlist\s+is)\b",
    re.I,
)
_REPORT_RE = re.compile(
    r"\b(full\s+report|put\s+(it|my\s+thesis)\s+together|write\s+(it|that)\s+up|"
    r"thesis\s+report|compile\s+(my\s+)?thesis|summarize\s+(all\s+)?my\s+notes|"
    r"everything\s+I\s+(said|noted)\s+on)\b",
    re.I,
)
_RETURN_RE = re.compile(
    r"\b(what\s+did\s+I\s+miss|catch\s+me\s+up|since\s+I\s+(was|left)|"
    r"back\s+after|while\s+I\s+was\s+gone)\b",
    re.I,
)
_CASUAL_ASK_RE = re.compile(
    r"\b("
    r"thoughts?|thoughts\s+on|what\s+about|how'?s|update|"
    r"what\s+do\s+you\s+think|think\s+(about|of)|opinion\s+on|take\s+on|"
    r"looks?\s+(like|ok|good)|any\s+good|worth\s+(it|a\s+look)|"
    r"hot\s+take|quick\s+(take|look|read)"
    r")\b",
    re.I,
)
_WHY_MOVE_RE = re.compile(
    r"\b("
    r"why\s+is\s+(it|\$?[A-Za-z]{1,5})\s+(up|down|moving|ripping|dumping|running)|"
    r"why\s+(it'?s|'?s)\s+(up|down|moving|ripping|dumping|running)|"
    r"what'?s\s+(driving|moving)|catalyst\s+for|why\s+the\s+(move|spike|drop)"
    r")\b",
    re.I,
)
_SEC_CLAIM_RE = re.compile(
    r"\b("
    r"filing|filings|edgar|10-?[kq]|8-?k|s-1|s-3|424b|def\s*14|proxy|"
    r"does\s+the\s+filing|sec\s+(say|support|filing|docs?)|"
    r"audit\s+(this\s+)?claim|in\s+the\s+10-?[kq]|"
    r"warrant(s)?\s+(terms?|agreement|coverage|exercise)|"
    r"warrant\s+dilution|registered\s+direct|shelf\s+registration|"
    r"prospectus\s+supplement|what\s+does\s+the\s+(8-?k|s-1|filing)\s+say"
    r")\b",
    re.I,
)
# Sector / book heatmap (not single-ticker research).
# Also catches "how's the space sector doing" → theme heatmap, not multi-name tape essay.
_HEATMAP_RE = re.compile(
    r"\b("
    r"heat\s*map|heatmap|treemap|tree\s*map|"
    r"sector\s+(map|heatmap|treemap|rotation\s+map|tape|overview|scan)|"
    r"market\s+heatmap|"
    r"what.?s\s+hot\s+(in\s+)?(the\s+)?(market|sectors?)|"
    r"show\s+(me\s+)?(the\s+)?(market\s+)?(sector\s+)?heatmap|"
    r"theme\s+heatmap|book\s+heatmap|"
    # how(')?s? (the)? <theme> sector (doing|looking|today|performing)?
    r"how(?:'?s|\s+is)\s+(?:the\s+)?("
    r"space|quantum|nuclear|meme|lidar|drone|drones|"
    r"crypto|mining|semis?|photonics|defense|battery|"
    r"hydrogen|aviation|rare\s*earth|ai\s*infra|"
    r"tech|energy|financial|healthcare|market"
    r")\s+sector\b|"
    # <theme> sector doing / looking / tape
    r"("
    r"space|quantum|nuclear|meme|lidar|drone|drones|"
    r"crypto|mining|semis?|photonics|defense|battery|"
    r"hydrogen|aviation|rare\s*earth|ai\s*infra"
    r")\s+sector\s+(doing|looking|today|performing|tape|overview|heatmap)\b|"
    r"sector\s+rotation|rotation\s+map"
    r")\b",
    re.I,
)

# Theme aliases in free text → watchlists.yaml theme keys
_THEME_ALIASES: dict[str, str] = {
    "space": "space",
    "quantum": "quantum",
    "nuclear": "nuclear",
    "meme": "meme",
    "lidar": "lidar",
    "drone": "drones",
    "drones": "drones",
    "crypto": "crypto_mining",
    "mining": "crypto_mining",
    "crypto mining": "crypto_mining",
    "semis": "spec_semis_photonics",
    "semi": "spec_semis_photonics",
    "photonics": "spec_semis_photonics",
    "defense": "defense_ai",
    "battery": "ev_battery",
    "ev": "ev_battery",
    "hydrogen": "hydrogen_fuel_cells",
    "aviation": "private_aviation",
    "rare earth": "rare_earth_metals",
    "rareearth": "rare_earth_metals",
    "ai infra": "ai_infra_compute",
    "ai_infra": "ai_infra_compute",
}
# Fed / FOMC / rate-odds asks (no ticker required)
_FED_ODDS_RE = re.compile(
    r"\b("
    r"fed\s+(will\s+)?(raise|hike|cut|hold|pause)|"
    r"(raise|hike|cut|raising)\s+(rates?|interest)|"
    r"rate\s+(hike|cut|decision|odds|probability)|"
    r"odds?\s+.*(fed|fomc|hike|cut|raise)|"
    r"will\s+the\s+fed|"
    r"fomc|"
    r"fedwatch|"
    r"fed\s+funds|"
    r"federal\s+funds|"
    r"powell\s+(hike|cut|hold)|"
    r"what.*(odds|chance|probability).*(hike|cut|raise|fed)"
    r")\b",
    re.I,
)
# Broader macro / rates / monetary language (always pull macro_sec_pack)
_MACRO_RATES_RE = re.compile(
    r"\b("
    r"macro(\s+(backdrop|tape|environment|regime|view|take))?|"
    r"interest\s+rates?|"
    r"rate\s+environment|"
    r"rates?\s+(and\s+)?(inflation|macro|path|risk)|"
    r"monetary\s+policy|"
    r"central\s+banks?|"
    r"yield\s+curve|"
    r"\bfed\b|"
    r"the\s+feds?\b|"
    r"feds?\s+raising|"
    r"sec\s+filings?\s+.*(rate|fed|hike|interest)|"
    r"filings?\s+.*(rate|fed|hike|interest|monetary)|"
    r"rate.?sensitive|"
    r"nii\b|"
    r"net\s+interest"
    r")\b",
    re.I,
)
# Earnings pack (next date, surprise, implied move)
_EARNINGS_RE = re.compile(
    r"\b("
    r"earnings|"
    r"eps\s+(surprise|beat|miss|estimate)|"
    r"implied\s+move|"
    r"expected\s+move|"
    r"next\s+(earnings|report)|"
    r"post[- ]earnings|"
    r"earnings\s+date|"
    r"atm\s+straddle"
    r")\b",
    re.I,
)
# Position size / 1R
_POSITION_SIZE_RE = re.compile(
    r"\b("
    r"position\s+size|"
    r"size\s+a\s+(long|short|position)|"
    r"how\s+many\s+shares|"
    r"\b1\s*r\b|"
    r"risk\s*%|"
    r"risk\s+percent|"
    r"invalidation\b.*\brisk|"
    r"risk\b.*\binvalidation"
    r")\b",
    re.I,
)
# Elliott Wave (optional module only)
_ELLIOTT_RE = re.compile(
    r"\b(elliott(\s+wave)?|wave\s+count)\b",
    re.I,
)


def is_fed_odds_text(text: str) -> bool:
    """True when the user is asking about Fed hike/cut probabilities."""
    return bool(_FED_ODDS_RE.search((text or "").strip()))


def is_macro_rates_text(text: str) -> bool:
    """True for macro / rates / Fed / rate-sensitive SEC asks.

    Broader than is_fed_odds_text: any rates/macro question should force
    macro_sec_pack + tape context into the answer path.
    """
    raw = (text or "").strip()
    if not raw:
        return False
    if is_fed_odds_text(raw):
        return True
    return bool(_MACRO_RATES_RE.search(raw))


_SCAN_RE = re.compile(
    r"(?ix)\b("
    r"run\s+(a\s+)?scan|market\s+scan|scan\s+the\s+market|screen\s+the\s+market|"
    r"screener|screeners|scanners?|scans?\b|"
    r"list\s+scan\s+presets|scan\s+presets|scanner\s+presets|"
    r"what\s+(scanners?|scans?|screens?|presets?)\b|"
    r"which\s+(scanners?|scans?|screens?|presets?)\b|"
    r"scanners?\s+do\s+you|scans?\s+do\s+you|"
    r"available\s+(scans?|scanners?|presets?)|"
    r"volume\s+surge|unusual\s+volume|"
    r"find\s+(me\s+)?(oversold|overbought|movers|gappers?|squeeze)|"
    # Market-wide TA screens (not single-name "is AAPL oversold")
    r"what'?s\s+(oversold|overbought)\b|"
    r"whats\s+(oversold|overbought)\b|"
    r"what\s+is\s+(oversold|overbought)\b|"
    r"(?:any|show|list|screen|scan)\s+(?:\w+\s+){0,3}(oversold|overbought)\b|"
    r"(oversold|overbought)\s+(rn|right\s+now|now|today|names?|stocks?|setups?|candidates?)\b|"
    r"(names?|stocks?|tickers?)\s+(that\s+are\s+)?(oversold|overbought)\b|"
    r"what'?s\s+(moving|surging)|top\s+(gainers|losers)|"
    r"gap\s*ups?|gap\s*downs?|short\s+squeeze\s+candidates|"
    r"golden\s+cross\s+scan|death\s+cross\s+scan|"
    r"scan\s+for|preset\s+scan|custom\s+scan"
    r")\b"
)
# "what scanners do you have" / "list presets" → list only, do not run a market scan
_SCAN_META_RE = re.compile(
    r"\b("
    r"what\s+(scanners?|scans?|screens?|presets?)\b|"
    r"which\s+(scanners?|scans?|screens?|presets?)\b|"
    r"scanners?\s+do\s+you|scans?\s+do\s+you|"
    r"list\s+(scan|scanner|screen)\s*presets?|"
    r"list\s+(your\s+)?(scans?|scanners?|presets?)|"
    r"available\s+(scans?|scanners?|presets?)|"
    r"scan\s+presets?|scanner\s+presets?"
    r")\b",
    re.I,
)
_SCAN_BARE_RE = re.compile(
    r"^(?:!?)scan(?:\s+\w[\w\s\-]{0,40})?$",
    re.I,
)
# Restore primary session sticky after a digression
_STICKY_RESTORE_RE = re.compile(
    r"(?ix)"
    r"("
    r"go\s+back\s+to\s+(the\s+)?sticky(\s+(one|ticker|name))?"
    r"|back\s+to\s+(the\s+)?sticky(\s+(one|ticker|name))?"
    r"|sticky\s+(one|ticker|name)"
    r"|same\s+ticker\s+again"
    r"|back\s+to\s+(the\s+)?(main|primary)\s+ticker"
    r"|restore\s+sticky"
    r")"
)
_LIGHT_PREFIX_RE = re.compile(
    r"^(lol|lmao|haha|bruh|yo|ok|okay|hmm+|idk)\b",
    re.I,
)
_RETURN_GREET_RE = re.compile(r"\b(gm|hey|hi|what's up|whats up|sup)\b", re.I)
_BARE_TICKER_RE = re.compile(r"^\$?[A-Za-z]{1,5}\??$")


def _make_intent(kind: str, tickers: list[str], **overrides: Any) -> Intent:
    rounds, tokens, result_chars = _KIND_BUDGET[kind]
    path_id = overrides.get("path", _KIND_TO_PATH.get(kind, ""))
    if kind == BANTER:
        allow: set[str] | None = set()
        steps: tuple[str, ...] = ()
    else:
        extra = _MEMORY_EXTRA if kind == MEMORY else None
        allow = overrides.get("tool_allowlist")
        if allow is None:
            allow = allowlist_for_path(path_id, extra=extra)
        steps = path_steps(path_id)
    return Intent(
        kind=kind,
        tickers=tickers,
        max_tool_rounds=overrides.get("max_tool_rounds", rounds),
        max_tokens=overrides.get("max_tokens", tokens),
        tool_result_chars=overrides.get("tool_result_chars", result_chars),
        tool_allowlist=allow,
        path=path_id or "",
        path_steps=steps,
        hint=overrides.get("hint", _KIND_HINT.get(kind, "")),
        status_line=overrides.get("status_line", ""),
    )


def is_sticky_restore_text(text: str) -> bool:
    """True when the user asks to return to the session sticky ticker."""
    return bool(_STICKY_RESTORE_RE.search((text or "").strip()))


def is_scan_meta_text(text: str) -> bool:
    """True for scanner catalog asks (list presets / what scanners)."""
    raw = (text or "").strip()
    return bool(_SCAN_META_RE.search(raw))


def classify_intent(
    text: str,
    *,
    active_ticker: str | None = None,
    idle_gap_s: float | None = None,
) -> Intent:
    from src.agent.safe_ticker import normalize_user_text
    from src.agent.subject_resolve import resolve_subject

    # Curly apostrophe normalize BEFORE chart-retry + ticker extract
    # ("didn't" with U+2019 used to miss retry regex and become DIDN).
    raw = normalize_user_text(text or "").strip()
    low = raw.lower()
    from src.agent.safe_ticker import is_hard_stop_ticker, is_stop_ticker

    # Scope-first subject resolution (see subject_resolve.py). Sticky only
    # binds for name-level discourse — never for market-universe asks.
    subject = resolve_subject(raw, active_ticker=active_ticker)
    tickers = list(subject.tickers)

    # Company names as belt if resolve extract missed multi-word aliases
    if not tickers:
        try:
            from src.agent.safe_ticker import extract_company_tickers

            for ct in extract_company_tickers(raw, max_n=4):
                if not ct or is_hard_stop_ticker(ct) or is_stop_ticker(ct):
                    continue
                if ct not in tickers:
                    tickers.append(ct)
                if len(tickers) >= 6:
                    break
        except Exception as e:
            __import__("logging").getLogger("equity_research.agent").debug(
                "company ticker extract skipped: %s", e
            )

    # Sticky:
    #  - bound by resolve_subject (name-level anaphora / short TA) → sticky
    #  - optional fill for chart/deep/report when extract empty → sticky_optional
    # Market/macro/banter: neither.
    sticky: str | None = None
    sticky_optional: str | None = None
    cand_active = safe_ticker(active_ticker or "")
    if cand_active and (
        is_stop_ticker(cand_active) or is_hard_stop_ticker(cand_active)
    ):
        cand_active = ""
    if subject.scope not in ("market", "macro", "banter"):
        if subject.sticky_bound and subject.primary:
            sticky = subject.primary
        if cand_active:
            sticky_optional = cand_active
            # chart/deep/report may fill empty extract; casual follow_up needs sticky_bound
            if sticky is None:
                sticky = cand_active

    if subject.scope == "banter" or not raw or _BANTER_RE.match(raw):
        # Never carry greeting false-positives as tickers on banter
        return _make_intent(BANTER, [])

    long_idle = idle_gap_s is not None and idle_gap_s >= 6 * 3600
    if _RETURN_RE.search(raw) or (long_idle and _RETURN_GREET_RE.search(low)):
        if sticky:
            tickers = [sticky]
        return _make_intent(RETURN, tickers)

    if _REPORT_RE.search(raw):
        if sticky:
            tickers = [sticky]
        return _make_intent(REPORT, tickers)
    if _MEMORY_RE.search(raw):
        if sticky:
            tickers = [sticky]
        return _make_intent(MEMORY, tickers)
    if _DEEP_RE.search(raw):
        if sticky:
            tickers = [sticky]
        return _make_intent(DEEP, tickers)
    # Filings + rates/Fed with no ticker → macro SEC aggregate, not per-name sec_claim
    if _SEC_CLAIM_RE.search(raw) and is_macro_rates_text(raw) and not tickers:
        return _make_intent(
            RESEARCH,
            [],
            path="macro_fed",
            max_tool_rounds=3,
            max_tokens=2200,
            tool_result_chars=10000,
            hint=(
                "MACRO + SEC: call macro_sec_pack (required) and get_macro_context. "
                "Aggregate issuer EDGAR on rate risk (banks/mREITs/etc). "
                "Fed does not file with the SEC. Ground bullets on pack snippets."
            ),
        )
    if _SEC_CLAIM_RE.search(raw):
        if sticky:
            tickers = [sticky]
        return _make_intent(SEC_CLAIM, tickers)
    # "The chart didn't pull" → chart sticky ticker, never DIDN from "didn't"
    if _CHART_RETRY_RE.search(raw):
        from src.agent.safe_ticker import is_stop_ticker as _istop

        tks = [t for t in tickers if t and not _istop(t)] if tickers else []
        if not tks and sticky:
            tks = [sticky]
        # Also use active_ticker when extract only had garbage (DIDN)
        if not tks and active_ticker:
            cand = safe_ticker(active_ticker)
            if cand and not _istop(cand):
                tks = [cand]
        return _make_intent(
            CHART,
            tks,
            max_tool_rounds=4,
            max_tokens=4096,
            hint=(
                "CHART RETRY: prior turn claimed a chart but user got no PNG. "
                "Call chart for the sticky/active ticker NOW. "
                "You have tool rounds left — use them. "
                "Do not invent a new symbol from words like didn't/failed/pull (DIDN is not a ticker). "
                "If pull fails again: one short fail line, no multi-section essay."
            ),
        )
    if _HEATMAP_RE.search(raw):
        # Sector / book treemap PNG — not a multi-name tape essay without image
        theme = ""
        m_th = re.search(
            r"\b(theme|book|watchlist)\s*[:=]?\s*([a-z0-9_]+)\b",
            low,
        )
        if m_th:
            theme = m_th.group(2)
        else:
            # Prefer longest alias match (rare earth before earth, etc.)
            for alias in sorted(_THEME_ALIASES.keys(), key=len, reverse=True):
                if re.search(rf"\b{re.escape(alias)}\b", low):
                    theme = _THEME_ALIASES[alias]
                    break
        # GICS-named "tech sector" / "energy sector" → sector ETF bars, not themes
        gics_words = (
            "technology",
            "tech",
            "financial",
            "energy",
            "healthcare",
            "industrial",
            "utilities",
            "materials",
            "communication",
            "staples",
            "discretionary",
            "real estate",
            "market",
        )
        mode = "themes" if theme else "market"
        if re.search(r"\b(gics|sector\s+etf|sector\s+bar|all\s+sectors)\b", low):
            mode = "sectors"
            theme = ""
        elif theme in (
            "space",
            "quantum",
            "nuclear",
            "meme",
            "lidar",
            "drones",
            "crypto_mining",
            "spec_semis_photonics",
            "defense_ai",
            "ev_battery",
            "hydrogen_fuel_cells",
            "private_aviation",
            "rare_earth_metals",
            "ai_infra_compute",
        ):
            mode = "themes"
        elif any(re.search(rf"\b{re.escape(w)}\s+sector\b", low) for w in gics_words):
            mode = "sectors"
            theme = ""
        if re.search(r"\b(theme|book|watchlist|my\s+list)\b", low) and theme:
            mode = "themes"
        return _make_intent(
            RESEARCH,
            [],
            path="heatmap",
            max_tool_rounds=3,
            max_tokens=2200,
            tool_allowlist={
                "market_heatmap",
                "list_heatmap_themes",
                "index_snapshot",
                "market_session",
                "list_tools",
                "extract_tickers",
                "get_ohlcv",
                "get_short_interest",
            },
            hint=(
                "HEATMAP: call market_heatmap FIRST (required). "
                f"Use mode={mode}"
                + (f" theme={theme}" if theme and mode == "themes" else "")
                + ". Attach the PNG. Then 3-6 bullets from leaders/laggards in the tool "
                "result. Do not invent prices or % without tool data. "
                "Do not replace the heatmap with a free multi-name tape essay."
            ),
        )
    if is_macro_rates_text(raw):
        # Macro / rates / Fed: always SEC aggregate + tape; odds when available
        return _make_intent(
            RESEARCH,
            [],
            path="macro_fed",
            max_tool_rounds=3,
            max_tokens=2200,
            tool_result_chars=10000,
            hint=(
                "MACRO/RATES: ALWAYS call macro_sec_pack (issuer EDGAR rate-risk aggregate) "
                "and get_macro_context. If get_fed_odds is available, quote hold/hike/cut %. "
                "Always bull (hike) + bear (hold/cut) cases. Never invent FedWatch numbers. "
                "Never invent filing text; use pack snippets. Fed has no SEC filing of its own."
            ),
        )
    if _WHY_MOVE_RE.search(raw):
        if sticky:
            tickers = [sticky]
        return _make_intent(WHY_MOVE, tickers)
    # Earnings / implied move / EPS pack (dedicated tool, not catalyst_pack)
    if _EARNINGS_RE.search(raw):
        if sticky:
            tickers = [sticky]
        return _make_intent(
            RESEARCH,
            tickers,
            path="earnings",
            max_tool_rounds=3,
            max_tokens=2800,
            tool_result_chars=10000,
            hint=(
                "EARNINGS: call get_earnings first. Surface next date/time, last actual vs "
                "estimate + surprise, historical abs moves, and 0.85× ATM straddle implied "
                "move. Prefer get_earnings over catalyst_pack for this ask."
            ),
            status_line="earnings pack...",
        )
    # Position size / 1R from invalidation + risk %
    if _POSITION_SIZE_RE.search(raw):
        if sticky:
            tickers = [sticky]
        return _make_intent(
            RESEARCH,
            tickers,
            path="position_size",
            max_tool_rounds=3,
            max_tokens=2200,
            tool_result_chars=6000,
            hint=(
                "SIZE: call position_size with entry, invalidation (or levels), risk_pct, "
                "account_equity. Do not invent a demo stop. Report shares and 1R dollars."
            ),
            status_line="position size...",
        )
    # Elliott Wave: optional low-confidence only — never invent a count
    if _ELLIOTT_RE.search(raw):
        if sticky:
            tickers = [sticky]
        return _make_intent(
            RESEARCH,
            tickers,
            path="elliott",
            max_tool_rounds=2,
            max_tokens=1800,
            tool_result_chars=5000,
            hint=(
                "ELLIOTT: call elliott_wave only. If skipped/flag off or no clean count, "
                "say so plainly. Label low-confidence. NEVER invent wave labels without "
                "the tool returning a pass."
            ),
            status_line="elliott (optional)...",
        )
    if _COMPARE_RE.search(raw) and len(tickers) >= 2:
        return _make_intent(COMPARE, tickers)
    if _CHART_RE.search(raw):
        if sticky:
            tickers = [sticky]
        return _make_intent(CHART, tickers)
    # Market scan / scanner catalog before casual (do NOT attach sticky ticker)
    if subject.scope == "market" or _SCAN_META_RE.search(raw) or _SCAN_RE.search(raw) or _SCAN_BARE_RE.match(raw):
        if _SCAN_META_RE.search(raw):
            return _make_intent(SCAN, [], path="scan_meta", max_tool_rounds=2)
        # Market-universe: never inherit sticky (poisoned ITS, digression residue)
        return _make_intent(SCAN, list(tickers) if tickers else [])
    # Restore session sticky (before casual so digression can be undone)
    if _STICKY_RESTORE_RE.search(raw):
        restore = sticky or sticky_optional
        return _make_intent(
            CASUAL,
            tickers if tickers else ([restore] if restore else []),
            path="casual_ticker",
            max_tool_rounds=3,
            hint=(
                "STICKY RESTORE: user wants the session sticky research ticker back. "
                "Use the restored sticky ticker (not the last digression). "
                "Pull a fresh light pack if useful."
            ),
        )

    # Name-level sticky: only when resolve_subject bound sticky (anaphora / short TA).
    # Do NOT auto-bind sticky on empty extract alone (that was the ITS / oversold bug).
    follow_up = bool(subject.sticky_bound and (sticky or sticky_optional))
    if follow_up:
        bind = sticky or sticky_optional
        if bind and not tickers:
            tickers = [bind]
        sticky = bind

    # Bare ticker, opinion ask, sticky follow-up, or banter-prefix + one ticker
    if tickers and (
        follow_up
        or len(raw) <= 28
        or _BARE_TICKER_RE.match(raw)
        or _CASUAL_ASK_RE.search(low)
        or (
            len(tickers) == 1
            and len(raw) <= 100
            and _LIGHT_PREFIX_RE.search(low)
            and not _DEEP_RE.search(raw)
            and not _CHART_RE.search(raw)
        )
    ):
        hint = ""
        if follow_up:
            hint = (
                "CONVERSATIONAL FOLLOW-UP: no new ticker in this message. "
                f"Subject is sticky/active {sticky}. Pronouns (it/its/this/that) "
                "refer to that name. You decide tools from the ask "
                "(get_technicals for RSI/overbought/extended, chart for shape, "
                "dossier_quick for a light pack). Never invent a ticker from English."
            )
        if hint:
            return _make_intent(CASUAL, tickers, hint=hint)
        return _make_intent(CASUAL, tickers)

    if tickers:
        return _make_intent(RESEARCH, tickers)

    # Open-ended research without a ticker (still lean budget)
    return _make_intent(
        RESEARCH,
        tickers,
        max_tool_rounds=3,
        max_tokens=1800,
        tool_result_chars=8000,
        hint=(
            "No ticker extracted and no sticky subject. If the ask needs a name, "
            "ask which symbol — do not invent one from English. "
            "Otherwise answer from macro/session tools only."
        ),
    )


def filter_tools_schema(
    schemas: list[dict[str, Any]],
    allowlist: set[str] | None,
) -> list[dict[str, Any]]:
    if allowlist is None:
        return list(schemas)
    if not allowlist:
        return []
    out = []
    for schema in schemas:
        name = (schema.get("function") or {}).get("name") or ""
        if name in allowlist:
            out.append(schema)
    return out


def build_intent_context(
    intent: Intent,
    *,
    board_snippet: str = "",
    active_ticker: str | None = None,
) -> str:
    lines = [
        f"INTENT: {intent.kind} | tickers={intent.tickers or ' - '} | "
        f"max_tool_rounds={intent.max_tool_rounds}",
    ]
    if intent.path:
        steps = " → ".join(intent.path_steps) if intent.path_steps else "(see graph)"
        lines.append(f"PATH: {intent.path} | steps: {steps}")
        lines.append(
            "PATH_RULE: follow PATH steps first (pack-first). "
            "Do not fan out to tools outside the path unless a step fails."
        )
    if active_ticker and intent.kind != BANTER:
        from src.agent.safe_ticker import is_stop_ticker

        cand = safe_ticker(active_ticker)
        if cand and not is_stop_ticker(cand):
            lines.append(f"ACTIVE_TICKER (sticky): {cand}")
    if intent.hint:
        lines.append(f"INTENT_HINT: {intent.hint}")
    if board_snippet:
        lines.append(board_snippet)
    return "\n".join(lines)
