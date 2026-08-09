"""Regressions from long-convo verify: banter sticky, restore, scanner-meta, price grounding."""

from __future__ import annotations

from pathlib import Path

from src.agent.intent import (
    BANTER,
    CASUAL,
    SCAN,
    classify_intent,
    is_scan_meta_text,
    is_sticky_restore_text,
)
from src.agent.memory import SessionMemory
from src.agent.price_grounding import (
    enforce_price_grounding,
    tickers_with_price_from_tools,
    ungrounded_price_claims,
)
from src.agent.safe_ticker import extract_tickers


def test_banter_yo_does_not_extract_ticker():
    assert extract_tickers("yo") == []
    assert extract_tickers("gm") == []
    assert extract_tickers("sup") == []
    assert extract_tickers("hey") == []
    assert extract_tickers("hello") == []
    assert extract_tickers("HELLO") == []
    assert extract_tickers("hello?") == []
    i = classify_intent("yo", active_ticker="NVDA")
    assert i.kind == BANTER
    assert i.tickers == []
    assert classify_intent("hello").kind == BANTER
    assert classify_intent("hey there").kind == BANTER


def test_hello_never_persists_as_sticky(tmp_path: Path):
    mem = SessionMemory(root=tmp_path / "j", db_path=tmp_path / "m.db", migrate_json=False)
    uid = 12
    # Poison as if old bug wrote HELLO
    mem.set_fact(uid, "active_ticker", "HELLO")
    mem.set_fact(uid, "session_sticky", "HEY")
    assert mem.get_active_ticker(uid) is None
    assert mem.get_session_sticky(uid) is None
    # set_active_ticker rejects banter tokens
    mem.set_active_ticker(uid, "HELLO")
    assert mem.get_active_ticker(uid) is None
    mem.set_active_ticker(uid, "NVDA")
    assert mem.get_active_ticker(uid) == "NVDA"
    # lint also scrubs
    mem.set_fact(uid, "active_ticker", "HELLO")
    st = mem.lint_user(uid)
    assert st["sticky_cleared"] is True
    assert mem.get_active_ticker(uid) is None


def test_banter_does_not_write_sticky(tmp_path: Path):
    mem = SessionMemory(root=tmp_path / "j", db_path=tmp_path / "m.db", migrate_json=False)
    uid = 55
    mem.set_active_ticker(uid, "NVDA")
    mem.set_session_sticky(uid, "NVDA")
    # Simulate loop write rules for banter
    intent = classify_intent("yo", active_ticker=mem.get_active_ticker(uid))
    assert intent.kind == BANTER
    if intent.kind == BANTER:
        pass  # must not set
    else:
        mem.set_active_ticker(uid, intent.tickers[0])
    assert mem.get_active_ticker(uid) == "NVDA"
    assert mem.get_session_sticky(uid) == "NVDA"
    assert extract_tickers("yo") == []


def test_session_sticky_survives_digression_and_restores(tmp_path: Path):
    from src.agent.sticky_policy import apply_sticky_for_turn

    mem = SessionMemory(root=tmp_path / "j", db_path=tmp_path / "m.db", migrate_json=False)
    uid = 77
    # Primary research via policy (casual first → sets session sticky)
    i_nvda = classify_intent("NVDA thoughts?")
    assert i_nvda.kind == CASUAL and i_nvda.tickers == ["NVDA"]
    active = apply_sticky_for_turn(mem, uid, i_nvda, "NVDA thoughts?", active_ticker=None)
    assert active == "NVDA"
    assert mem.get_session_sticky(uid) == "NVDA"
    # Digression to AAPL updates active only
    i_aapl = classify_intent("AAPL quick take")
    assert i_aapl.tickers == ["AAPL"]
    active = apply_sticky_for_turn(mem, uid, i_aapl, "AAPL quick take", active_ticker=active)
    assert active == "AAPL"
    assert mem.get_active_ticker(uid) == "AAPL"
    assert mem.get_session_sticky(uid) == "NVDA"
    # Restore phrase
    assert is_sticky_restore_text("now go back to the sticky one")
    mem.restore_session_sticky(uid)
    i_rest = classify_intent("go back to the sticky one", active_ticker=mem.get_active_ticker(uid))
    active = apply_sticky_for_turn(
        mem, uid, i_rest, "go back to the sticky one", active_ticker=mem.get_active_ticker(uid)
    )
    assert mem.get_active_ticker(uid) == "NVDA"
    assert active == "NVDA"
    assert "NVDA" in i_rest.tickers


def test_scanner_meta_path_allowlist():
    assert is_scan_meta_text("what scanners do you have")
    i = classify_intent("what scanners do you have", active_ticker="ASTS")
    assert i.kind == SCAN
    assert i.path == "scan_meta"
    assert i.tickers == []
    assert i.path_steps == ("list_scan_presets",)
    assert "list_scan_presets" in (i.tool_allowlist or set())
    assert "dossier_quick" not in (i.tool_allowlist or set())
    i2 = classify_intent("list scan presets briefly")
    assert i2.path == "scan_meta"
    assert "list_scan_presets" in (i2.tool_allowlist or set())


def test_price_grounding_blocks_ungrounded_aapl():
    text = "AAPL @ $214.50 as of today, quiet session."
    used = [{"name": "glossary", "arguments": {"term": "rsi"}}]
    bad = ungrounded_price_claims(text, used)
    assert any(t == "AAPL" for t, _, _ in bad)
    safe, claims = enforce_price_grounding(text, used)
    assert claims
    assert (
        "214.50" not in safe
        or "not live-pulled" in safe
        or "don't have a same-turn" in safe.lower()
    )
    # With OHLCV, claim is allowed through
    used2 = [{"name": "get_ohlcv", "arguments": {"ticker": "AAPL"}}]
    assert tickers_with_price_from_tools(used2) == {"AAPL"}
    safe2, claims2 = enforce_price_grounding(text, used2)
    assert not claims2
    assert "214.50" in safe2


def test_price_grounding_index_snapshot_grounds_spy():
    text = "SPY $698.13 and QQQ $628.85 led the flush."
    used = [{"name": "index_snapshot", "arguments": {}}]
    bad = ungrounded_price_claims(text, used)
    assert bad == []
    used_empty: list = []
    bad2 = ungrounded_price_claims(text, used_empty)
    assert any(t == "SPY" for t, _, _ in bad2)
