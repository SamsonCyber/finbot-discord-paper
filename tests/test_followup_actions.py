"""Follow-up button strip: breadth, relevancy, custom_id round-trip."""

from __future__ import annotations

from src.agent.followup_actions import (
    build_followup_for_text,
    followup_components,
    make_followup_id,
    parse_followup_id,
    pick_actions,
    prompt_for_action,
    should_offer_followups,
)
from src.agent.intent import BANTER, CASUAL, CHART, DEEP, REPORT, WHY_MOVE


def test_custom_id_roundtrip():
    cid = make_followup_id("chart", 705920450428928067, "NVDA")
    parsed = parse_followup_id(cid)
    assert parsed == ("chart", 705920450428928067, "NVDA")


def test_custom_id_no_ticker():
    cid = make_followup_id("macro", 1, "")
    assert parse_followup_id(cid) == ("macro", 1, "")


def test_reject_bad_id():
    assert parse_followup_id("bug:triage:1") is None
    assert parse_followup_id("fu:chart:notanint:NVDA") is None


def test_should_offer_light_not_deep():
    assert should_offer_followups(kind=CASUAL, tickers=["NVDA"], tool_count=1)
    assert should_offer_followups(kind=BANTER, tool_count=0)
    assert not should_offer_followups(kind=DEEP, tickers=["NVDA"], tool_count=1)
    assert not should_offer_followups(kind=REPORT, tool_count=0)
    assert not should_offer_followups(
        kind=CASUAL, tickers=["NVDA"], tool_count=1, stage="agent_error"
    )
    assert not should_offer_followups(kind=CASUAL, tool_count=9)


def test_pick_actions_casual_breadth():
    acts = pick_actions(CASUAL, ["NVDA"], "thoughts on NVDA?")
    ids = [a for a, _ in acts]
    assert "chart" in ids
    assert "deep" in ids
    # Breadth: more than the old fixed 4
    assert len(acts) >= 6
    assert all(t == "NVDA" for a, t in acts if a in {"chart", "deep", "sec", "short"})


def test_pick_actions_banter_no_ticker():
    acts = pick_actions(BANTER, [], "hey")
    ids = [a for a, _ in acts]
    assert "market" in ids
    assert "scan" in ids
    assert "heat" in ids or "macro" in ids
    assert all(t == "" for _, t in acts)
    assert "chart" not in ids  # no ticker → no ticker tools


def test_relevancy_chart_ask_deprioritizes_chart():
    """After a chart ask, next steps should favor deep/catalysts not another chart."""
    acts = pick_actions(CHART, ["NVDA"], "chart NVDA levels")
    ids = [a for a, _ in acts]
    assert ids[0] != "chart"
    assert "deep" in ids[:3] or "catalyst" in ids[:3]


def test_relevancy_earnings_cue_boosts_options():
    acts = pick_actions(CASUAL, ["AAPL"], "any thoughts before AAPL earnings?")
    ids = [a for a, _ in acts]
    # earnings cue sinks earn slightly if matched as already-asked-ish, but
    # opts / chart should rank high as complementary
    assert "opts" in ids[:5] or "earn" in ids[:5]
    assert "chart" in ids or "deep" in ids


def test_relevancy_why_move_wants_chart_and_sec():
    acts = pick_actions(WHY_MOVE, ["TSLA"], "why is TSLA dumping")
    ids = [a for a, _ in acts]
    assert "chart" in ids[:4]
    assert "sec" in ids[:5] or "deep" in ids[:5]


def test_prompt_routes_to_intent_friendly_text():
    assert "chart" in prompt_for_action("chart", "NVDA").lower()
    assert "deep" in prompt_for_action("deep", "NVDA").lower()
    assert "filings" in prompt_for_action("sec", "NVDA").lower()
    assert "short interest" in prompt_for_action("short", "NVDA").lower()
    assert "earnings" in prompt_for_action("earn", "NVDA").lower()
    assert "options" in prompt_for_action("opts", "NVDA").lower()
    assert "heatmap" in prompt_for_action("heat", "").lower()
    assert "macro" in prompt_for_action("macro", "").lower()
    assert "scanner" in prompt_for_action("scan", "").lower()


def test_components_two_rows_breadth():
    rows = followup_components(42, CASUAL, ["AAPL"], "thoughts on AAPL?")
    assert 1 <= len(rows) <= 2
    total = sum(len(r["components"]) for r in rows)
    assert 4 <= total <= 10
    for r in rows:
        assert len(r["components"]) <= 5
        for c in r["components"]:
            assert c["type"] == 2
            assert c["custom_id"].startswith("fu:")
            parsed = parse_followup_id(c["custom_id"])
            assert parsed is not None
            assert parsed[1] == 42


def test_build_for_basic_question():
    rows = build_followup_for_text("thoughts on NVDA?", 99, tool_count=1)
    assert rows, "basic ticker ask should offer continue buttons"
    labels = [c["label"] for r in rows for c in r["components"]]
    assert any("NVDA" in lab for lab in labels)
    assert len(labels) >= 5  # breadth


def test_build_for_deep_skips():
    rows = build_followup_for_text("deep dive NVDA full dossier", 99, tool_count=2)
    assert rows == []
