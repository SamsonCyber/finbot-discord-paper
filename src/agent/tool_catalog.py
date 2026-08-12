"""
agent tool catalog + graph for agent accessibility.

Single source of truth for:
  - OpenAI function descriptions (schema_description)
  - list_tools payload (families, paths, edges)
  - compact system-prompt TOOL GRAPH block

Graph engineering (agent-facing, not a DB):
  nodes  = tools
  families = communities (price, chart, sec, …)
  edges  = next / pairs / prefer_over / requires_before
  paths  = named playbooks the model can follow in one glance

Keep strings short: Discord context is scarce; Grok reads descriptions first.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

# ── families (communities) ────────────────────────────────────────────

FAM_META = "meta"
FAM_PRICE = "price"
FAM_TECH = "tech"
FAM_FUND = "fund"
FAM_FLOW = "flow"
FAM_NEWS = "news"
FAM_SEC = "sec"
FAM_CHART = "chart"
FAM_WEB = "web"
FAM_X = "x"
FAM_MACRO = "macro"
FAM_SCAN = "scan"
FAM_PACK = "pack"
FAM_MEMORY = "memory"
FAM_THESIS = "thesis"
FAM_BOARD = "board"
FAM_PINE = "pine"


@dataclass(frozen=True)
class ToolNode:
    """One tool as a graph node."""

    family: str
    when: str  # user vibe (short)
    how: str  # what it returns / does (schema core)
    next: tuple[str, ...] = ()  # recommended follow-ups
    pairs: tuple[str, ...] = ()  # safe parallel
    requires_before: tuple[str, ...] = ()  # hard/soft prereq tools
    prefer_over: tuple[str, ...] = ()  # use this instead of …
    avoid: str = ""  # anti-pattern one-liner


# name -> node. Missing names still register with legacy registry strings.
NODES: dict[str, ToolNode] = {
    # ── meta ──
    "list_tools": ToolNode(
        FAM_META,
        when="unsure which tool / map the graph",
        how="Return tool graph: families, paths, short when/next for each tool.",
        avoid="Do not call every turn; prefer TOOL GRAPH in system prompt first.",
    ),
    "extract_tickers": ToolNode(
        FAM_META,
        when="messy free text may hide symbols",
        how="Extract US equity tickers from free text.",
        next=("resolve_company", "dossier_quick"),
    ),
    "resolve_company": ToolNode(
        FAM_META,
        when="company name, no ticker",
        how="Map company name → liquid US ticker.",
        next=("dossier_quick", "get_ohlcv"),
    ),
    "glossary": ToolNode(
        FAM_META,
        when="user asks what a trading term means",
        how="Local glossary definition for a term.",
    ),
    # ── price ──
    "get_ohlcv": ToolNode(
        FAM_PRICE,
        when="price / volume / range",
        how="OHLCV snapshot (price, volume, window high/low). True 52w only if fields say so.",
        next=("get_technicals", "chase_guard"),
        pairs=("get_news", "get_short_interest"),
    ),
    "chase_guard": ToolNode(
        FAM_PRICE,
        when="is this extended / chase risk?",
        how="Extension and chase flags from recent move + RSI-style stress.",
        pairs=("get_ohlcv", "get_technicals"),
    ),
    "project_price": ToolNode(
        FAM_PRICE,
        when="what if / projection",
        how="Monte Carlo price projection (research, not a promise).",
        pairs=("get_ohlcv", "get_technicals"),
        avoid="Never present as guaranteed outcome.",
    ),
    # ── tech ──
    "get_technicals": ToolNode(
        FAM_TECH,
        when="RSI / MACD / structure / quant flags",
        how="Technicals + Raven model scalars (no full series dumps).",
        pairs=("get_ohlcv", "tv_levels"),
        next=("chart", "explain_ta"),
    ),
    "explain_ta": ToolNode(
        FAM_TECH,
        when="explain the tape / TA bullets",
        how="Short TA bullets grounded in OHLCV + technicals.",
        pairs=("chart", "tv_levels"),
        requires_before=("get_ohlcv",),
    ),
    # ── fund ──
    "get_fundamentals": ToolNode(
        FAM_FUND,
        when="valuation / earnings quality / company ask",
        how=(
            "Fundamentals pack: revenue, gross profit, margins, FCF, leverage, YoY growth, "
            "dual-layer balance sheet (technical + plain). PROBABLE until EDGAR confirms. "
            "Use on every company query; paste discord_fund_block when present."
        ),
        pairs=("get_customer_concentration", "get_analyst_ratings", "get_short_interest"),
        next=("get_customer_concentration", "get_sec_filings"),
    ),
    "get_customer_concentration": ToolNode(
        FAM_FUND,
        when="customer concentration / major customer risk / 10-K dependence",
        how=(
            "Scan latest 10-K (else 10-Q) for customer concentration % language. "
            "PROBABLE text match. Prefer after get_fundamentals or inside dossier_quick."
        ),
        pairs=("get_fundamentals", "get_sec_filings"),
        next=("get_sec_filing_body",),
    ),
    "get_analyst_ratings": ToolNode(
        FAM_FUND,
        when="street targets / consensus",
        how="Analyst consensus and price targets.",
        pairs=("get_fundamentals",),
    ),
    "get_value_factor": ToolNode(
        FAM_FUND,
        when="value factor / cheap-expensive",
        how="Value-factor scores for the ticker.",
        pairs=("get_fundamentals",),
    ),
    # ── flow ──
    "get_short_interest": ToolNode(
        FAM_FLOW,
        when="short / squeeze / SI%",
        how="Short % float and days-to-cover style fields (PROBABLE).",
        pairs=("get_ohlcv", "get_options_summary"),
    ),
    "get_options_summary": ToolNode(
        FAM_FLOW,
        when="options / put-call",
        how="Options summary and put-call bias.",
        pairs=("get_gex_profile", "get_short_interest", "get_earnings"),
    ),
    "get_earnings": ToolNode(
        FAM_NEWS,
        when="earnings / next report / implied move / EPS surprise",
        how=(
            "Dedicated earnings pack: next date/time, last actual vs estimate + surprise, "
            "historical absolute post-earnings moves, ATM straddle implied move (0.85×). "
            "Feed last/next into consensus lean (earnings_lean_for_consensus / pack consensus)."
        ),
        pairs=("get_options_summary", "dossier_quick"),
        prefer_over=("catalyst_pack",),
        next=("position_size", "get_options_summary"),
    ),
    "position_size": ToolNode(
        FAM_TECH,
        when="position size / 1R / risk % / shares for stop",
        how=(
            "Shares and dollar 1R from entry + invalidation (or tv_levels support/resistance) "
            "and risk % of equity. No hardcoded demo stop."
        ),
        pairs=("tv_levels", "dossier_quick"),
        requires_before=(),
        next=("tv_levels",),
    ),
    "elliott_wave": ToolNode(
        FAM_TECH,
        when="elliott wave (optional, low-confidence only)",
        how=(
            "Optional Elliott impulse count. Flag-gated (FINBOT_ELLIOTT_WAVE or enable=true). "
            "Surfaces only when rules + tight Fib pass. Low-confidence label always."
        ),
        avoid="Never add to default research card. Most counts are garbage.",
    ),
    "get_gex_profile": ToolNode(
        FAM_FLOW,
        when="dealer gamma / GEX",
        how="Dealer gamma / GEX estimate.",
        pairs=("get_options_summary",),
    ),
    "get_insider_trades": ToolNode(
        FAM_FLOW,
        when="insider / Form 4",
        how="Recent insider (Form 4 style) trades.",
        pairs=("get_congressional_trades", "get_sec_filings"),
    ),
    "get_congressional_trades": ToolNode(
        FAM_FLOW,
        when="congress trading",
        how="Congressional trades linked to ticker.",
        pairs=("get_insider_trades",),
    ),
    # ── news ──
    "get_news": ToolNode(
        FAM_NEWS,
        when="headlines / why moving",
        how="Recent headlines for ticker (PROBABLE).",
        pairs=("get_ohlcv", "catalyst_pack"),
        next=("web_search", "x_search"),
    ),
    "catalyst_pack": ToolNode(
        FAM_NEWS,
        when="why is it moving / catalyst stack",
        how="Catalyst pack (news / SEC / X signals when available).",
        pairs=("get_ohlcv", "get_news"),
        prefer_over=("get_news",),
    ),
    "web_news_search": ToolNode(
        FAM_NEWS,
        when="broad news query (not only ticker)",
        how="Google News RSS search (keyless).",
        pairs=("web_search",),
    ),
    # ── sec ──
    "get_sec_filings": ToolNode(
        FAM_SEC,
        when="filings list / 8-K / 10-Q",
        how="Recent EDGAR filings list for ticker.",
        next=("get_sec_filing_body", "audit_claim"),
    ),
    "get_sec_filing_body": ToolNode(
        FAM_SEC,
        when="read the actual filing text",
        how="Fetch EDGAR body (sec.gov URL or latest form for ticker).",
        next=("audit_claim",),
        requires_before=("get_sec_filings",),
        avoid="URL must be https://…sec.gov…",
    ),
    "audit_claim": ToolNode(
        FAM_SEC,
        when="does the 8-K support this claim?",
        how="Phrase-match a claim against filing body. Prefer after get_sec_filing_body.",
        requires_before=("get_sec_filing_body",),
    ),
    # ── chart ──
    "chart": ToolNode(
        FAM_CHART,
        when="chart / picture / levels visual",
        how="One chart tool: TV||matplotlib race, first PNG attaches. Prefer this only.",
        pairs=("tv_levels", "explain_ta"),
        prefer_over=("chart_tv", "chart_quick"),
        next=("tv_levels",),
    ),
    "chart_tv": ToolNode(
        FAM_CHART,
        when="hidden alias of chart (not on model surface)",
        how="Same as chart. SURFACE_HIDDEN; callable for backcompat only.",
        pairs=("tv_levels", "explain_ta"),
        prefer_over=(),
        next=("tv_levels",),
        avoid="Do not call; use chart.",
    ),
    "chart_quick": ToolNode(
        FAM_CHART,
        when="hidden deprecated alias of chart",
        how="Local-only chart alias. SURFACE_HIDDEN.",
        prefer_over=(),
        avoid="Do not call; use chart instead.",
    ),
    "tv_levels": ToolNode(
        FAM_CHART,
        when="support / resistance / levels",
        how="Key levels from OHLCV (S/R style).",
        pairs=("chart", "get_technicals"),
    ),
    "get_chart_history": ToolNode(
        FAM_CHART,
        when="same chart / last chart / again",
        how="Recent charts this user pulled (ticker@TF).",
        next=("chart",),
    ),
    "describe_chart_image": ToolNode(
        FAM_CHART,
        when="read an existing chart image / vision pass",
        how="MiniMax vision on a chart PNG path (or last chart for ticker).",
        pairs=("chart", "tv_levels"),
        requires_before=("chart",),
        avoid="Needs a chart path or a prior chart for the ticker.",
    ),
    "compare_tickers": ToolNode(
        FAM_CHART,
        when="A vs B / compare / relative",
        how="Side-by-side snapshot for 2-6 tickers (price, day%, range, RSI if cheap).",
        pairs=("get_ohlcv",),
        prefer_over=("get_ohlcv",),
    ),
    # ── web ──
    "web_fetch": ToolNode(
        FAM_WEB,
        when="fetch a specific research URL",
        how="Fetch allowlisted HTTPS page text (egress-gated).",
        avoid="No localhost / non-https.",
    ),
    "web_search": ToolNode(
        FAM_WEB,
        when="open web/news query or ticker news angle",
        how="Web/news search: free-text query and/or ticker (+ optional angle).",
        pairs=("web_news_search", "get_news", "x_search"),
        prefer_over=("web_search_ticker",),
    ),
    "web_search_ticker": ToolNode(
        FAM_WEB,
        when="hidden alias — use web_search(ticker=)",
        how="Ticker-scoped news. SURFACE_HIDDEN; folded into web_search.",
        pairs=("get_news", "x_search"),
        avoid="Do not call; use web_search with ticker=.",
    ),
    # ── x ──
    "x_search": ToolNode(
        FAM_X,
        when="timeline chatter / narrative / cashtag",
        how="X/Twitter search (read-only). Free-text query and/or ticker cashtag.",
        pairs=("get_news", "catalyst_pack"),
        prefer_over=("x_search_ticker",),
    ),
    "x_search_ticker": ToolNode(
        FAM_X,
        when="hidden alias — use x_search(ticker=)",
        how="Cashtag search. SURFACE_HIDDEN; folded into x_search.",
        pairs=("get_news", "catalyst_pack"),
        avoid="Do not call; use x_search with ticker=.",
    ),
    "x_user_lookup": ToolNode(
        FAM_X,
        when="who is this handle",
        how="Public X profile lookup.",
    ),
    # ── macro ──
    "market_session": ToolNode(
        FAM_MACRO,
        when="session / premarket / after hours",
        how="US session phase (ET).",
        pairs=("index_snapshot",),
    ),
    "index_snapshot": ToolNode(
        FAM_MACRO,
        when="tape / market today",
        how="SPY QQQ IWM DIA VIX snapshot.",
        pairs=("market_session", "get_macro_context"),
    ),
    "market_heatmap": ToolNode(
        FAM_MACRO,
        when="heatmap / sector map / what's hot / treemap / rotation map",
        how=(
            "PNG heatmap: mode=market (S&P treemap by GICS), sectors (11 ETF bars), "
            "themes (watchlists.yaml book groups). Attach image; summarize leaders/laggards."
        ),
        pairs=("index_snapshot", "list_heatmap_themes", "market_session"),
        next=("index_snapshot",),
    ),
    "list_heatmap_themes": ToolNode(
        FAM_MACRO,
        when="which themes / book groups for heatmap",
        how="List theme names from watchlists.yaml for mode=themes heatmaps.",
        pairs=("market_heatmap",),
    ),
    "get_macro_context": ToolNode(
        FAM_MACRO,
        when="macro / rates / risk-on",
        how="Macro indices / VIX context pack.",
        pairs=("index_snapshot", "macro_sec_pack"),
        next=("macro_sec_pack",),
    ),
    "macro_sec_pack": ToolNode(
        FAM_SEC,
        when="macro / Fed / rates / rate-hike risk / SEC + rates",
        how=(
            "Aggregate EDGAR 10-K/10-Q/8-K for rate-sensitive issuers "
            "(banks, mREITs, consumer finance, homebuilders) + interest-rate risk snippets."
        ),
        pairs=("get_macro_context", "get_fed_odds", "index_snapshot"),
        prefer_over=("get_sec_filings",),
        avoid="Do not skip on macro/rates asks; Fed itself has no SEC filing.",
    ),
    "get_fed_odds": ToolNode(
        FAM_MACRO,
        when="Fed hike/cut odds / FOMC probability / FedWatch",
        how="CME-derived fed funds target-range odds (hold/hike/cut %). PROBABLE.",
        pairs=("get_macro_context", "macro_sec_pack", "index_snapshot"),
        avoid="Do not invent Fed odds; call this tool.",
    ),
    # ── scan (TradingView screener via src.scanner) ──
    "list_scan_presets": ToolNode(
        FAM_SCAN,
        when="what scans exist / which preset",
        how="List TV screener preset ids, categories, aliases.",
        next=("run_scan", "run_custom_scan"),
    ),
    "run_scan": ToolNode(
        FAM_SCAN,
        when="screen the market / preset scan / oversold / volume surge",
        how="TradingView screener preset (volume_surge, oversold, sc_breakout, …).",
        pairs=("list_scan_presets",),
        next=("chart", "dossier_quick"),
        prefer_over=("run_custom_scan",),
    ),
    "run_custom_scan": ToolNode(
        FAM_SCAN,
        when="custom screen (RVOL/RSI/change filters, no preset name) — owner",
        how="Custom TV screener: min_market_cap, min_rel_volume, RSI/change bounds. Owner only.",
        next=("chart", "dossier_quick"),
        avoid="Prefer run_scan when a named preset fits.",
    ),
    "run_crypto_scan": ToolNode(
        FAM_SCAN,
        when="crypto movers screen — owner",
        how="Crypto movers via optional tvscreener backend. Owner only.",
        avoid="Optional dependency; soft-fail if tvscreener missing.",
    ),
    "discover_scan_fields": ToolNode(
        FAM_SCAN,
        when="which screener fields exist — owner",
        how="Search TV screener field ids before custom scans. Owner only.",
        next=("run_custom_scan",),
    ),
    # ── packs ──
    "dossier_quick": ToolNode(
        FAM_PACK,
        when="TICKER? / thoughts / light pack / company ask",
        how=(
            "Quick multi-source pack + SI + fundamentals ratios + dual balance sheet "
            "+ customer concentration + last/next earnings + quant_line + consensus "
            "(tech+earnings lean). When next earnings ≤30d: expected_move / "
            "implied_move_pct range. Default casual company entry. Surface "
            "value.discord_fund_block, quant_line, earnings last/next, consensus."
        ),
        pairs=("chart", "get_earnings"),
        next=("deep_research", "get_earnings"),
        prefer_over=("get_full_dossier", "dossier_deep"),
    ),
    "dossier_deep": ToolNode(
        FAM_PACK,
        when="owner: deep multi-source without full Discord pack (rare)",
        how="Deep multi-source dossier (heavier than quick). Owner only. Prefer deep_research for chat.",
        prefer_over=(),
        next=("deep_research",),
        avoid="Owner-only. Prefer deep_research for depth; dossier_quick for casual.",
    ),
    "get_full_dossier": ToolNode(
        FAM_PACK,
        when="legacy full pack — owner-compat only",
        how="Legacy raw multi-source pack. Owner only. Deprecated for agent chat paths.",
        prefer_over=(),
        avoid=(
            "LEGACY owner-only. Never prefer this. Use dossier_quick (casual) or deep_research (depth)."
        ),
    ),
    "deep_research": ToolNode(
        FAM_PACK,
        when="dig in / deep dive / full picture / tear apart / thorough",
        how=(
            "Planned multi-phase pack for ONE ticker. Returns summary-first Discord value.report "
            "(early lead chunk + full report with Bull evidence / Bear evidence / Flip if / Net lean). "
            "Includes OHLCV, TA, fund, SI, news, SEC, chart, thesis."
        ),
        pairs=(),
        prefer_over=("dossier_deep", "get_full_dossier"),
        avoid="Do not stack 6 manual tools when this one pack fits. Never use get_full_dossier.",
    ),
    # ── memory ──
    "session_return_brief": ToolNode(
        FAM_MEMORY,
        when="gm after gap / what did I miss / catch me up",
        how="Since-last-talk pack: watchlist/thesis moves, macro, last charts.",
        next=("index_snapshot", "list_theses"),
    ),
    "get_user_prefs": ToolNode(
        FAM_MEMORY,
        when="how do I like charts / prefs?",
        how="Load this user's format/persona/chart prefs + pine names.",
    ),
    "set_user_pref": ToolNode(
        FAM_MEMORY,
        when="keep it short / always 15m / risk style…",
        how="Save one preference (output_format, persona, chart_timeframe, …).",
        avoid="Never ask user to type /pref.",
    ),
    # ── thesis ──
    "get_thesis": ToolNode(
        FAM_THESIS,
        when="what was my thesis on X",
        how="Load saved thesis card (stance, levels, invalidation).",
        next=("list_thesis_notes", "get_ohlcv"),
    ),
    "save_thesis": ToolNode(
        FAM_THESIS,
        when="after a full research pass",
        how="Save/update thesis card (merge by default). Also creates paper research stub.",
        pairs=("add_thesis_note", "record_thesis_outcome"),
    ),
    "list_theses": ToolNode(
        FAM_THESIS,
        when="show my theses",
        how="List this user's thesis card summaries.",
    ),
    "delete_thesis": ToolNode(
        FAM_THESIS,
        when="drop the SMCI thesis",
        how="Delete thesis card for a ticker.",
    ),
    "add_thesis_note": ToolNode(
        FAM_THESIS,
        when="add that / note that / remember this point",
        how="Lazy scrapbook note (you distill). Mirrors board when allowed.",
        pairs=("board_list",),
        next=("board_addon",),
    ),
    "list_thesis_notes": ToolNode(
        FAM_THESIS,
        when="what notes on NVDA",
        how="List recent scrapbook notes for ticker (or all).",
    ),
    "compile_thesis_report": ToolNode(
        FAM_THESIS,
        when="full report / put it together / write it up",
        how=(
            "Card + notes + chat hits pack + local markdown export_path + paper research stub. "
            "Then write Discord narrative; refresh prices."
        ),
        next=("get_ohlcv", "chart"),
        prefer_over=("list_thesis_notes",),
    ),
    "record_thesis_outcome": ToolNode(
        FAM_THESIS,
        when="thesis closed / invalidated / hit or miss",
        how="Record hit|miss|partial + reason for this user. Closes open paper stub.",
        pairs=("get_thesis",),
    ),
    "list_thesis_outcomes": ToolNode(
        FAM_THESIS,
        when="what was my hit rate / outcomes",
        how="List this user's thesis outcomes (optional ticker filter).",
    ),
    "delete_thesis_note": ToolNode(
        FAM_THESIS,
        when="delete note id N",
        how="Delete one scrapbook note by id.",
    ),
    # ── board ──
    "board_list": ToolNode(
        FAM_BOARD,
        when="before a fresh multi-session take",
        how="Shared agent-board theses for ticker (cross-session memory).",
        next=("board_addon", "board_add"),
    ),
    "board_add": ToolNode(
        FAM_BOARD,
        when="novel thesis, no live match on board",
        how="Add novel thesis to shared board (deduped).",
        requires_before=("board_list",),
        prefer_over=(),
        avoid="If board_list shows a match, use board_addon instead.",
    ),
    "board_addon": ToolNode(
        FAM_BOARD,
        when="update existing board thesis",
        how="Append bear|support|update|note onto board thesis id.",
        requires_before=("board_list",),
    ),
    "board_get": ToolNode(
        FAM_BOARD,
        when="load one board thesis fully",
        how="Full board thesis by id including add_ons.",
    ),
    "board_stale": ToolNode(
        FAM_BOARD,
        when="hygiene: stale WATCH theses",
        how="List or mark stale board theses. Do not auto-kill without user ask.",
    ),
    # ── pine ──
    "list_pine_scripts": ToolNode(
        FAM_PINE,
        when="what scripts do I have",
        how="List this user's saved Pine names (no source).",
    ),
    "get_pine_script": ToolNode(
        FAM_PINE,
        when="show my_vwap / pull script",
        how="Load agent-authored Pine for a saved name (data plane).",
    ),
    "save_pine_script": ToolNode(
        FAM_PINE,
        when="write me a VWAP pine and save as …",
        how="Save Pine YOU authored from their words. Never store raw user paste.",
        next=("pine_validate_snippet", "pine_compile"),
        avoid="Users never paste Pine; you write //@version source.",
    ),
    "delete_pine_script": ToolNode(
        FAM_PINE,
        when="forget that script",
        how="Delete named Pine for this user only.",
    ),
    "pine_validate_snippet": ToolNode(
        FAM_PINE,
        when="static check before compile (owner)",
        how="Static Pine checks (version, decls, v6 footguns). No network. Owner only.",
        next=("pine_compile",),
    ),
    "pine_compile": ToolNode(
        FAM_PINE,
        when="compile pine (owner)",
        how="Compile Pine (static + optional TV bridge). Owner only.",
        next=("pine_get_errors",),
        requires_before=("pine_validate_snippet",),
    ),
    "pine_get_errors": ToolNode(
        FAM_PINE,
        when="what were compile errors (owner)",
        how="Last pine_compile result for this owner.",
    ),
    "pine_explain": ToolNode(
        FAM_PINE,
        when="outline this pine (owner)",
        how="Outline Pine source (inputs/functions) without compiling. Owner only.",
    ),
}


# Named playbooks: ordered tools the agent should prefer as a path.
PATHS: dict[str, dict[str, Any]] = {
    "casual_ticker": {
        "when": "TICKER? / thoughts / light ask / sticky conversational follow-up",
        "steps": ["dossier_quick", "get_ohlcv", "get_news"],
        "optional": [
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
    "earnings": {
        "when": "earnings / next report / implied move / EPS",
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
        "when": "position size / 1R / risk % / shares for stop",
        "steps": ["position_size"],
        "optional": ["tv_levels", "get_ohlcv", "dossier_quick"],
    },
    "elliott": {
        "when": "elliott wave count (optional low-confidence)",
        "steps": ["elliott_wave"],
        "optional": ["get_ohlcv", "tv_levels"],
    },
    "deep": {
        "when": "dig in / deep dive / full picture / tear apart / thorough",
        "steps": ["deep_research"],
        "optional": ["board_list", "add_thesis_note", "get_earnings"],
    },
    "why_move": {
        "when": "why is it moving",
        "steps": ["catalyst_pack", "get_ohlcv", "get_sec_filings"],
        "optional": [
            "x_search",
            "get_news",
            "get_sec_filing_body",
            "audit_claim",
            "get_earnings",
        ],
    },
    "chart": {
        "when": "chart / levels / picture / overbought / RSI / extended",
        "steps": ["chart", "tv_levels", "get_technicals"],
        "optional": [
            "explain_ta",
            "get_chart_history",
            "get_ohlcv",
            "chase_guard",
        ],
    },
    "sec_claim": {
        "when": "does the filing support X",
        "steps": ["get_sec_filings", "get_sec_filing_body", "audit_claim"],
        "optional": [],
    },
    "compare": {
        "when": "A vs B / relative",
        "steps": ["compare_tickers"],
        "optional": ["chart"],
    },
    "tape": {
        "when": "market today / tape / session",
        "steps": ["market_session", "index_snapshot", "get_macro_context", "macro_sec_pack"],
        "optional": ["get_fed_odds", "web_news_search"],
    },
    "macro_fed": {
        "when": "Fed / FOMC / rate hike-cut odds / rates / macro SEC",
        "steps": ["get_macro_context", "macro_sec_pack"],
        "optional": [
            "get_fed_odds",
            "index_snapshot",
            "market_heatmap",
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
    "heatmap": {
        "when": "heatmap / sector map / theme treemap / what's hot",
        "steps": ["market_heatmap"],
        "optional": ["list_heatmap_themes", "index_snapshot", "market_session"],
    },
    "research_mid": {
        "when": "mid research / multi-tool overview",
        "steps": ["dossier_quick", "catalyst_pack"],
        "optional": [
            "get_ohlcv",
            "get_technicals",
            "get_news",
            "get_fundamentals",
            "get_short_interest",
            "get_earnings",
            "position_size",
            "get_options_summary",
            "get_macro_context",
            "macro_sec_pack",
            "get_fed_odds",
            "get_sec_filings",
            "get_sec_filing_body",
            "audit_claim",
            "web_search",
            "web_news_search",
            "x_search",
            "chart",
            "deep_research",
        ],
    },
    "scan": {
        "when": "scan / screen market / find oversold / volume surge / gappers",
        "steps": ["run_scan"],
        "optional": [
            "list_scan_presets",
            "run_custom_scan",
            "chart",
            "dossier_quick",
            "index_snapshot",
            "market_session",
            "get_ohlcv",
            "chase_guard",
        ],
    },
    "scan_meta": {
        "when": "what scanners do you have / list presets / available scans",
        "steps": ["list_scan_presets"],
        "optional": ["run_scan", "run_custom_scan", "market_session"],
    },
    "return": {
        "when": "back after hours / what did I miss",
        "steps": ["session_return_brief"],
        "optional": ["index_snapshot", "list_theses"],
    },
    "thesis_writeup": {
        "when": "full report / put my thesis together",
        "steps": ["compile_thesis_report", "get_ohlcv"],
        "optional": ["chart", "board_list"],
    },
    "note": {
        "when": "add that / note that",
        "steps": ["add_thesis_note"],
        "optional": ["board_list", "board_addon"],
    },
    "board_protocol": {
        "when": "multi-session thesis on a name",
        "steps": ["board_list", "board_addon"],
        "optional": ["board_add", "save_thesis"],
    },
}


FAMILY_LABELS: dict[str, str] = {
    FAM_META: "meta / resolve",
    FAM_PRICE: "price / risk",
    FAM_TECH: "technicals",
    FAM_FUND: "fundamentals",
    FAM_FLOW: "flow / SI / options",
    FAM_NEWS: "news / catalysts",
    FAM_SEC: "SEC / claims",
    FAM_CHART: "charts / levels",
    FAM_WEB: "web",
    FAM_X: "X / social",
    FAM_MACRO: "macro / session",
    FAM_SCAN: "scanner",
    FAM_PACK: "research packs",
    FAM_MEMORY: "prefs / return",
    FAM_THESIS: "thesis scrapbook",
    FAM_BOARD: "shared board",
    FAM_PINE: "pine scripts",
}


def schema_description(name: str, fallback: str | None = None) -> str:
    """OpenAI function description: how + when + next (token-efficient)."""
    node = NODES.get(name)
    if not node:
        return fallback or name
    parts = [node.how.strip()]
    if node.when:
        parts.append(f"When: {node.when}.")
    if node.next:
        parts.append(f"Next: {', '.join(node.next)}.")
    if node.requires_before:
        parts.append(f"After: {', '.join(node.requires_before)}.")
    if node.prefer_over:
        parts.append(f"Prefer over: {', '.join(node.prefer_over)}.")
    if node.avoid:
        parts.append(f"Avoid: {node.avoid}")
    return " ".join(parts)


def agent_guide_block(*, max_chars: int = 2200) -> str:
    """Compact TOOL GRAPH for the system prompt (always on, no tool call)."""
    lines = [
        "## TOOL GRAPH (paths first, then families)",
        "Users never name tools. You pick a path. Prefer packs over 6 manual tools.",
        "",
        "Paths:",
    ]
    for path_id, path in PATHS.items():
        steps = " → ".join(path["steps"])
        opt = path.get("optional") or []
        opt_s = f"  (+ {', '.join(opt)})" if opt else ""
        lines.append(f"- {path_id}: {path['when']} → {steps}{opt_s}")

    lines.append("")
    lines.append("Families (call list_tools for full when/next):")
    by_fam: dict[str, list[str]] = {}
    for name, node in NODES.items():
        by_fam.setdefault(node.family, []).append(name)
    for fam, label in FAMILY_LABELS.items():
        names = sorted(by_fam.get(fam, []))
        if not names:
            continue
        lines.append(f"- {label}: {', '.join(names)}")

    lines.append("")
    lines.append(
        "Edges: deep_research ≫ dossier_*; chart ≫ chart_tv/chart_quick (hidden); "
        "get_sec_filings → get_sec_filing_body → audit_claim; "
        "macro/rates → macro_sec_pack (always) + get_macro_context; "
        "board_list before board_add; add_thesis_note for 'add that'."
    )
    text = "\n".join(lines)
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 20] + "\n…[graph truncated]"


def list_tools_payload(
    available: list[str] | set[str] | None = None,
    *,
    is_owner: bool = False,
) -> dict[str, Any]:
    """Compact graph for list_tools (must stay under tool truncate budget ~12k).

    Full how/avoid strings live on OpenAI schema descriptions + handbook docs.
    list_tools is the adjacency map, not the encyclopedia.
    """
    avail = set(available) if available is not None else set(NODES)

    # Compact tool rows: name + family + when + next only
    tools_out: list[dict[str, Any]] = []
    for name in sorted(avail):
        node = NODES.get(name)
        if node:
            row: dict[str, Any] = {
                "n": name,
                "f": node.family,
                "w": node.when,
            }
            if node.next:
                row["next"] = list(node.next)
            tools_out.append(row)
        else:
            tools_out.append({"n": name, "f": "other", "w": ""})

    paths_out = []
    for path_id, path in PATHS.items():
        steps = [s for s in path["steps"] if available is None or s in avail]
        if not steps and available is not None:
            # path not usable for this tier
            continue
        entry: dict[str, Any] = {
            "id": path_id,
            "when": path["when"],
            "steps": steps or path["steps"],
        }
        opt = [s for s in (path.get("optional") or []) if available is None or s in avail]
        if opt:
            entry["opt"] = opt
        paths_out.append(entry)

    # High-signal edges only (prefer / requires / critical next)
    edges: list[dict[str, str]] = []
    for name, node in NODES.items():
        if available is not None and name not in avail:
            continue
        for pref in node.prefer_over:
            if available is None or pref in avail:
                edges.append({"from": name, "to": pref, "rel": "prefer"})
        for req in node.requires_before:
            if available is None or req in avail:
                edges.append({"from": name, "to": req, "rel": "after"})
    edges = edges[:40]

    families: dict[str, list[str]] = {}
    for t in tools_out:
        families.setdefault(t["f"], []).append(t["n"])

    return {
        "paths": paths_out,
        "families": {FAMILY_LABELS.get(k, k): v for k, v in sorted(families.items())},
        "tools": tools_out,
        "edges": edges,
        "is_owner": is_owner,
        "guide": (
            "Pick a path by vibe. Prefer packs over 6 manual tools. "
            "deep_research → deliver value.report. Schema descriptions have full how/next."
        ),
    }


def catalog_coverage(registered: list[str] | set[str]) -> dict[str, Any]:
    """Diff registry names vs catalog nodes (CI / tests)."""
    reg = set(registered)
    cat = set(NODES)
    return {
        "registered": sorted(reg),
        "cataloged": sorted(cat),
        "missing_from_catalog": sorted(reg - cat),
        "orphan_catalog": sorted(cat - reg),
        "ok": reg <= cat,  # every registered tool has a node
    }


def mermaid_graph(*, max_edges: int = 40) -> str:
    """Optional Mermaid for docs (paths only, not every pair)."""
    lines = ["```mermaid", "flowchart LR"]
    for path_id, path in PATHS.items():
        steps = path["steps"]
        for i in range(len(steps) - 1):
            a, b = steps[i], steps[i + 1]
            lines.append(f"  {a} --> {b}")
        if steps:
            lines.append(f"  {path_id}([{path_id}]) -.-> {steps[0]}")
    # prefer_over edges for packs/charts
    for name, node in NODES.items():
        for pref in node.prefer_over:
            lines.append(f"  {name} -.->|{name} prefer| {pref}")
            max_edges -= 1
            if max_edges <= 0:
                break
    lines.append("```")
    return "\n".join(lines)


def markdown_handbook() -> str:
    """Full human + agent handbook for KB / docs."""
    parts = [
        "# agent tool graph (agent handbook)",
        "",
        "Users never name tools. The model picks a **path**, then tools on that path.",
        "",
        "## Paths (playbooks)",
        "",
    ]
    for path_id, path in PATHS.items():
        parts.append(f"### `{path_id}`")
        parts.append(f"- **When:** {path['when']}")
        parts.append(f"- **Steps:** {' → '.join(f'`{s}`' for s in path['steps'])}")
        if path.get("optional"):
            parts.append(f"- **Optional:** {', '.join(f'`{s}`' for s in path['optional'])}")
        parts.append("")

    parts.append("## Families")
    parts.append("")
    by_fam: dict[str, list[tuple[str, ToolNode]]] = {}
    for name, node in NODES.items():
        by_fam.setdefault(node.family, []).append((name, node))
    for fam, label in FAMILY_LABELS.items():
        items = by_fam.get(fam) or []
        if not items:
            continue
        parts.append(f"### {label} (`{fam}`)")
        for name, node in sorted(items):
            nxt = f" → {', '.join(node.next)}" if node.next else ""
            parts.append(f"- **`{name}`** — {node.when}. {node.how}{nxt}")
        parts.append("")

    parts.append("## Critical edges")
    parts.append("")
    parts.append("| From | Rel | To |")
    parts.append("|------|-----|-----|")
    for name, node in sorted(NODES.items()):
        for nxt in node.next:
            parts.append(f"| `{name}` | next | `{nxt}` |")
        for pref in node.prefer_over:
            parts.append(f"| `{name}` | prefer_over | `{pref}` |")
        for req in node.requires_before:
            parts.append(f"| `{name}` | requires_before | `{req}` |")
    parts.append("")
    parts.append(mermaid_graph())
    parts.append("")
    parts.append("## Epistemics (remember)")
    parts.append("")
    parts.append("- VERIFIED: OHLCV bars, session clock, tool errors")
    parts.append("- PROBABLE: yfinance fund/SI/news until EDGAR body")
    parts.append("- After `deep_research`: deliver `value.report` nearly verbatim")
    parts.append("")
    return "\n".join(parts)
