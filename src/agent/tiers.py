"""Friend vs Owner tier definitions for the agent tool gating.

Owner (Solo/watto) gets full research surface including Pine / high-impact tools.
Friends get market + web + X + charts + personal memory writes (prefs/thesis/pine).
Shared thesis-board writes default dry_run for friends (see thesis_board.board_write_mode).
No Z-class tools. No secret/shell/order tools.

Z / FORBIDDEN: nobody, including owners. Structural agency limit (OWASP ASI02 / LLM08).
Used by ToolRegistry and loop.py.
"""

from __future__ import annotations

# Hard deny even if a handler is accidentally registered. Nobody. Ever.
FORBIDDEN: set[str] = {
    "post_to_x",
    "x_post",
    "x_like",
    "x_follow",
    "x_dm",
    "x_delete",
    "place_order",
    "submit_order",
    "run_shell",
    "run_terminal",
    "shell",
    "bash",
    "powershell",
    "python_exec",
    "eval",
    "exec",
    "read_file",
    "write_file",
    "file_read",
    "file_write",
    "config_set",
    "install_mcp",
    "dynamic_mcp",
    "send_email",
    "send_sms",
    "webhook_post",
}

# Explicitly owner-only research/impact tools (never friends). Never put Z names here.
OWNER_ONLY: set[str] = {
    "pine_compile",
    "pine_get_errors",
    "pine_validate_snippet",
    "pine_explain",
    "pine_run",
    "pine_save",
    "tv_draw",
    "get_paper_portfolio",
    "get_portfolio_risk",
    # Expensive multi-phase pack — owner only (friend cost DoS).
    "deep_research",
}

# Friend tools (safe research surface) - read-only market + web + X + charts
# Aligned to actual _add registrations + catalog (fail-closed for anything else)
FRIEND_TOOLS: set[str] = {
    "web_fetch",
    "web_search",
    "web_search_ticker",
    "web_news_search",
    "x_search",
    "x_search_ticker",
    "x_user_lookup",
    "get_ohlcv",
    "get_technicals",
    "get_fundamentals",
    "get_customer_concentration",
    "get_news",
    "get_options_summary",
    "get_earnings",
    "position_size",
    "elliott_wave",
    "get_gex_profile",
    "get_short_interest",
    "get_insider_trades",
    "get_analyst_ratings",
    "get_congressional_trades",
    "get_macro_context",
    "get_fed_odds",
    "get_value_factor",
    "get_sec_filings",
    "macro_sec_pack",
    "project_price",
    "index_snapshot",
    "market_heatmap",
    "list_heatmap_themes",
    "market_session",
    "run_scan",
    "dossier_quick",
    "dossier_deep",
    "catalyst_pack",
    "get_full_dossier",
    "extract_tickers",
    "resolve_company",
    "chase_guard",
    "glossary",
    "list_tools",
    "explain_ta",
    "chart",
    "chart_tv",
    "chart_quick",
    "tv_levels",
    "get_user_prefs",
    "set_user_pref",
    "list_pine_scripts",
    "get_pine_script",
    "save_pine_script",
    "delete_pine_script",
    "get_thesis",
    "save_thesis",
    "list_theses",
    "delete_thesis",
    "add_thesis_note",
    "list_thesis_notes",
    "compile_thesis_report",
    "record_thesis_outcome",
    "list_thesis_outcomes",
    "delete_thesis_note",
    "board_list",
    "board_add",
    "board_addon",
    "board_get",
    "board_stale",
    "compare_tickers",
    "get_chart_history",
    "session_return_brief",
    "get_sec_filing_body",
    "audit_claim",
}

# Unknown tools default to owner-only (fail closed for friends)
DEFAULT_TIER = "owner"


def get_tool_tier(name: str) -> str:
    if name in FORBIDDEN:
        return "forbidden"
    if name in OWNER_ONLY:
        return "owner"
    if name in FRIEND_TOOLS:
        return "friend"
    return DEFAULT_TIER


def is_allowed(name: str, is_owner: bool) -> bool:
    # Z-class: never, including owners (structural, not prompt theater).
    if name in FORBIDDEN:
        return False
    if is_owner:
        return True  # owners get full research catalog (non-Z)
    return get_tool_tier(name) == "friend"
