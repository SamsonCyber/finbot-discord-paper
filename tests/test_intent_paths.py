"""Path-first intent: kind → catalog path → tool allowlist (no full schema dumps)."""

from __future__ import annotations

from src.agent.intent import (
    CASUAL,
    DEEP,
    RESEARCH,
    SEC_CLAIM,
    WHY_MOVE,
    allowlist_for_path,
    classify_intent,
    filter_tools_schema,
)


def _names(allow: set[str] | None) -> set[str]:
    assert allow is not None
    return set(allow)


def test_casual_maps_to_path_and_pack():
    intent = classify_intent("NVDA thoughts?")
    assert intent.kind == CASUAL
    assert intent.path == "casual_ticker"
    assert "dossier_quick" in intent.path_steps
    allow = _names(intent.tool_allowlist)
    assert "dossier_quick" in allow
    # No full research surface on casual
    assert "deep_research" not in allow
    assert "pine_compile" not in allow
    assert "web_fetch" not in allow


def test_deep_is_pack_only_not_full_schema():
    intent = classify_intent("tear it apart NVDA")
    assert intent.kind == DEEP
    assert intent.path == "deep"
    assert intent.tool_allowlist is not None  # was None / full schema before
    allow = _names(intent.tool_allowlist)
    assert "deep_research" in allow
    assert "board_list" in allow
    # Manual kitchen sink not present
    assert "pine_compile" not in allow
    assert "web_fetch" not in allow
    assert "get_options_summary" not in allow


def test_why_move_and_sec_paths():
    why = classify_intent("why is NVDA moving")
    assert why.kind == WHY_MOVE
    assert why.path == "why_move"
    assert "catalyst_pack" in _names(why.tool_allowlist)

    sec = classify_intent("does the filing support revenue growth for AAPL")
    assert sec.kind == SEC_CLAIM
    assert sec.path == "sec_claim"
    allow = _names(sec.tool_allowlist)
    assert "get_sec_filings" in allow
    assert "audit_claim" in allow


def test_research_mid_not_full_schema():
    intent = classify_intent(
        "Give me a solid research overview of TSLA including fundamentals and options"
    )
    assert intent.kind == RESEARCH
    assert intent.path == "research_mid"
    assert intent.tool_allowlist is not None
    allow = _names(intent.tool_allowlist)
    assert "dossier_quick" in allow
    assert "catalyst_pack" in allow


def test_filter_tools_schema_respects_path_allowlist():
    intent = classify_intent("NVDA?")
    schemas = [
        {"type": "function", "function": {"name": "dossier_quick"}},
        {"type": "function", "function": {"name": "deep_research"}},
        {"type": "function", "function": {"name": "pine_compile"}},
    ]
    filtered = filter_tools_schema(schemas, intent.tool_allowlist)
    names = {(s.get("function") or {}).get("name") for s in filtered}
    assert names == {"dossier_quick"}


def test_allowlist_for_path_includes_core():
    allow = allowlist_for_path("deep")
    assert "list_tools" in allow
    assert "deep_research" in allow
