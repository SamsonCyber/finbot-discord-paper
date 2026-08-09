"""Goal 1 proof: intent budgets cut waste without dropping deep/chart paths."""

from __future__ import annotations

from src.agent.intent import (
    BANTER,
    CASUAL,
    CHART,
    DEEP,
    RESEARCH,
    classify_intent,
    filter_tools_schema,
)

# Representative tool registry size (approx full friend tier)
_FULL_SCHEMA = [
    {"function": {"name": n}}
    for n in [
        "get_ohlcv",
        "get_technicals",
        "get_news",
        "dossier_quick",
        "dossier_deep",
        "deep_research",
        "chart_tv",
        "chart_quick",
        "tv_levels",
        "explain_ta",
        "web_search",
        "web_fetch",
        "x_search",
        "get_sec_filings",
        "catalyst_pack",
        "save_pine_script",
        "list_pine_scripts",
        "board_add",
        "board_list",
        "set_user_pref",
        "get_user_prefs",
        "compare_tickers",
        "audit_claim",
        "get_fundamentals",
        "get_options_summary",
        "market_session",
        "list_tools",
        "extract_tickers",
        "resolve_company",
        "glossary",
        "chase_guard",
        "index_snapshot",
        "get_thesis",
        "save_thesis",
        "session_return_brief",
    ]
]


FIXTURES = [
    # (text, expected_kind, max_rounds_cap)
    # Caps raised 2026-07-28 so MiniMax has room to reason + tool_call.
    ("gm", BANTER, 0),
    ("nvda?", CASUAL, 3),
    ("chart SMCI", CHART, 4),
    ("dig into ONDS", DEEP, 3),
    ("lol what do you think about nvda here", CASUAL, 3),
    ("what do you think about AAPL", CASUAL, 3),
    ("thoughts on KTOS", CASUAL, 3),
    ("quick take on IREN", CASUAL, 3),
    ("why is NVDA selling off into FOMC with options skew", RESEARCH, 4),
    ("full picture on SMCI", DEEP, 3),
]


def test_light_opinion_is_casual_not_research():
    i = classify_intent("lol what do you think about nvda here")
    assert i.kind == CASUAL
    assert i.max_tool_rounds <= 3
    assert i.tool_allowlist is not None
    assert "dossier_quick" in i.tool_allowlist
    assert "save_pine_script" not in i.tool_allowlist


def test_research_budget_capped_and_allowlisted():
    # Generic mid research (not Fed path)
    i = classify_intent("NVDA short interest and catalysts")
    assert i.kind == RESEARCH
    assert i.max_tool_rounds <= 4
    assert i.tool_allowlist is not None
    assert "get_ohlcv" in i.tool_allowlist or "dossier_quick" in i.tool_allowlist
    assert "save_pine_script" not in i.tool_allowlist


def test_fed_path_is_macro_not_full_schema():
    i = classify_intent("why is NVDA selling off into FOMC with options skew")
    assert i.kind == RESEARCH
    assert i.path == "macro_fed" or "fed" in (i.path or "")
    assert i.tool_allowlist is not None
    assert "get_fed_odds" in i.tool_allowlist
    assert "save_pine_script" not in i.tool_allowlist


def test_deep_still_full_or_deep_budget():
    i = classify_intent("dig into ONDS")
    assert i.kind == DEEP
    assert i.max_tool_rounds == 3
    # DEEP is pack-path allowlisted (deep_research + optional board/chart)
    assert i.tool_allowlist is not None
    assert "deep_research" in i.tool_allowlist


def test_fixture_pack_kind_and_rounds():
    for text, kind, cap in FIXTURES:
        i = classify_intent(text)
        assert i.kind == kind, f"{text!r} → {i.kind} want {kind}"
        assert i.max_tool_rounds <= cap, f"{text!r} rounds {i.max_tool_rounds} > {cap}"


def test_schema_size_savings_on_light_and_research():
    """Prove tool-schema surface shrinks vs legacy full-schema RESEARCH."""
    full_n = len(_FULL_SCHEMA)

    casual = classify_intent("lol what do you think about nvda here")
    research = classify_intent("NVDA short interest and catalysts")
    deep = classify_intent("dig into ONDS")

    casual_n = len(filter_tools_schema(_FULL_SCHEMA, casual.tool_allowlist))
    research_n = len(filter_tools_schema(_FULL_SCHEMA, research.tool_allowlist))
    deep_n = len(filter_tools_schema(_FULL_SCHEMA, deep.tool_allowlist))

    print(f"\n  schema sizes: full={full_n} casual={casual_n} research={research_n} deep={deep_n}")
    print(
        f"  rounds: casual={casual.max_tool_rounds} "
        f"research={research.max_tool_rounds} deep={deep.max_tool_rounds}"
    )

    # Light ask must not expose full registry
    assert casual_n < full_n * 0.75
    # RESEARCH / DEEP are path-allowlisted, not full schema
    assert research_n < full_n
    assert research_n >= 8
    assert deep_n < full_n
    assert "deep_research" in (deep.tool_allowlist or set())
    assert casual.max_tool_rounds <= 3


def test_legacy_waste_case_budget_delta():
    """Before: research r=5 full schema. After: casual lean schema."""
    text = "lol what do you think about nvda here"
    i = classify_intent(text)
    legacy_rounds = 5
    now_rounds = i.max_tool_rounds
    now_full = i.tool_allowlist is None
    assert now_rounds < legacy_rounds
    assert now_full is False
    # Still well under legacy full-schema waste (5 rounds)
    assert now_rounds <= 3
