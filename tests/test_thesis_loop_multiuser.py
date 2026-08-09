"""Thesis → paper stub + outcomes: multi-user isolation via shipped thesis_loop."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.agent.memory import SessionMemory
from src.agent.thesis_loop import (
    create_paper_research_stub,
    export_thesis_markdown,
    get_paper_research_stub,
    list_paper_research_stubs,
    list_thesis_outcomes,
    record_thesis_outcome,
    set_thesis_loop_db_path,
)
from src.agent.user_prefs import UserPreferences, bind_turn, unbind_turn


@pytest.fixture()
def loop_db(tmp_path: Path):
    db = tmp_path / "paper_loop.sqlite"
    set_thesis_loop_db_path(db)
    yield db


@pytest.fixture()
def mem(tmp_path: Path):
    return SessionMemory(root=tmp_path / "mem", migrate_json=False)


def test_paper_stub_and_outcome_isolated_per_user(loop_db: Path, mem: SessionMemory):
    user_a = 9001
    user_b = 9002

    # A saves thesis card in memory
    card_a = mem.save_thesis(
        user_a,
        "NVDA",
        merge=False,
        one_liner="AI infra leader",
        stance="bull",
        invalidation="close below 80",
        as_of_price="120.5",
    )
    assert card_a.ticker == "NVDA"

    stub_a = create_paper_research_stub(
        user_a,
        "NVDA",
        stance=card_a.stance,
        invalidation=card_a.invalidation,
        one_liner=card_a.one_liner,
        as_of_price=card_a.as_of_price,
    )
    assert stub_a["ok"] is True
    assert stub_a["user_id"] == "9001"

    # B has different thesis on same ticker
    mem.save_thesis(
        user_b,
        "NVDA",
        merge=False,
        one_liner="B disagrees",
        stance="bear",
        invalidation="close above 200",
    )
    stub_b = create_paper_research_stub(
        user_b,
        "NVDA",
        stance="bear",
        invalidation="close above 200",
        one_liner="B disagrees",
    )
    assert stub_b["ok"] is True
    assert stub_b["stub_id"] != stub_a["stub_id"]

    # Isolation: A cannot see B's stubs via list scoped to A
    a_stubs = list_paper_research_stubs(user_a)
    assert all(s["user_id"] == "9001" for s in a_stubs)
    assert all(s["symbol"] == "NVDA" for s in a_stubs)
    a_got = get_paper_research_stub(user_a, "NVDA")
    b_got = get_paper_research_stub(user_b, "NVDA")
    assert a_got is not None and b_got is not None
    assert a_got["one_liner"] == "AI infra leader"
    assert b_got["one_liner"] == "B disagrees"
    assert a_got["stance"] == "bull"
    assert b_got["stance"] == "bear"

    # A records outcome; B untouched
    out_a = record_thesis_outcome(user_a, "NVDA", "hit", reason="held support")
    assert out_a["ok"] is True
    assert out_a["outcome"] == "hit"
    a_outcomes = list_thesis_outcomes(user_a, "NVDA")
    b_outcomes = list_thesis_outcomes(user_b, "NVDA")
    assert len(a_outcomes) == 1
    assert a_outcomes[0]["outcome"] == "hit"
    assert a_outcomes[0]["user_id"] == "9001"
    assert b_outcomes == []

    # B records miss — still isolated
    out_b = record_thesis_outcome(user_b, "NVDA", "miss", reason="broke invalidation")
    assert out_b["ok"] is True
    b_outcomes = list_thesis_outcomes(user_b, "NVDA")
    assert len(b_outcomes) == 1
    assert b_outcomes[0]["outcome"] == "miss"
    # A still only has one hit
    assert list_thesis_outcomes(user_a, "NVDA")[0]["outcome"] == "hit"
    # Notes stay isolated in SessionMemory
    mem.add_thesis_note(user_a, "NVDA", "A private note about levels holding")
    notes_a = mem.list_thesis_notes(user_a, "NVDA")
    notes_b = mem.list_thesis_notes(user_b, "NVDA")
    assert len(notes_a) == 1
    assert notes_b == []


def test_save_thesis_tool_creates_stub(loop_db: Path, mem: SessionMemory, tmp_path: Path):
    from src.agent.tools import ToolRegistry

    reg = ToolRegistry()
    tokens = bind_turn("9100", UserPreferences(), memory=mem, is_owner=True)
    try:
        res = reg.call(
            "save_thesis",
            {
                "ticker": "AAPL",
                "one_liner": "Consumer cash machine",
                "stance": "bull",
                "invalidation": "close below 150",
            },
            is_owner=True,
        )
    finally:
        unbind_turn(tokens)
    assert res.get("error") in (None, "")
    val = res.get("value") or {}
    assert val.get("ok") is True
    stub = val.get("paper_stub") or {}
    assert stub.get("ok") is True
    assert stub.get("ticker") == "AAPL"
    # B cannot read A's stub
    assert get_paper_research_stub(9101, "AAPL") is None
    assert get_paper_research_stub(9100, "AAPL") is not None


def test_compile_export_and_outcome_tool(loop_db: Path, mem: SessionMemory):
    from src.agent.tools import ToolRegistry

    mem.save_thesis(9200, "MSFT", one_liner="Cloud + OS", stance="bull", invalidation="below 300")
    mem.add_thesis_note(9200, "MSFT", "Azure growth remains the core bull case")
    reg = ToolRegistry()
    tokens = bind_turn("9200", UserPreferences(), memory=mem, is_owner=True)
    try:
        compiled = reg.call("compile_thesis_report", {"ticker": "MSFT"}, is_owner=True)
        val = compiled.get("value") or {}
        assert val.get("ticker") == "MSFT"
        export = val.get("export") or {}
        assert export.get("ok") is True
        assert export.get("path")
        assert Path(export["path"]).is_file()
        assert "MSFT" in Path(export["path"]).read_text(encoding="utf-8")

        out = reg.call(
            "record_thesis_outcome",
            {"ticker": "MSFT", "outcome": "partial", "reason": "mixed quarter"},
            is_owner=True,
        )
        oval = out.get("value") or {}
        assert oval.get("outcome") == "partial"
        listed = reg.call("list_thesis_outcomes", {"ticker": "MSFT"}, is_owner=True)
        rows = (listed.get("value") or {}).get("outcomes") or []
        assert any(r.get("outcome") == "partial" for r in rows)
    finally:
        unbind_turn(tokens)

    # Other user empty
    tokens_b = bind_turn("9201", UserPreferences(), memory=mem, is_owner=True)
    try:
        listed_b = reg.call("list_thesis_outcomes", {"ticker": "MSFT"}, is_owner=True)
        assert (listed_b.get("value") or {}).get("count") == 0
    finally:
        unbind_turn(tokens_b)


def test_export_thesis_markdown_pure(tmp_path: Path):
    bundle = {
        "ticker": "TSLA",
        "card": {"stance": "mixed", "one_liner": "EV + robotaxi optionality"},
        "notes": [{"kind": "note", "body": "Watch delivery print"}],
    }
    exp = export_thesis_markdown(bundle, user_id=1, export_dir=tmp_path / "exports")
    assert exp["ok"] is True
    assert Path(exp["path"]).is_file()
    text = Path(exp["path"]).read_text(encoding="utf-8")
    assert "TSLA" in text
    assert "delivery print" in text
