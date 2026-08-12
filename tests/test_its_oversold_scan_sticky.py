"""Prod incident: 'whats oversold rn' with poisoned sticky ITS → dead ITS print.

Must scan market-wide with empty tickers; ITS never sticks or free-mints.
"""

from __future__ import annotations

from pathlib import Path

from src.agent.intent import SCAN, classify_intent
from src.agent.memory import SessionMemory
from src.agent.safe_ticker import extract_tickers, is_hard_stop_ticker, is_stop_ticker
from src.agent.sticky_policy import apply_sticky_for_turn


def test_whats_oversold_rn_is_scan_even_with_its_sticky():
    intent = classify_intent("whats oversold rn", active_ticker="ITS")
    assert intent.kind == SCAN
    assert intent.tickers == []
    assert "ITS" not in (intent.tickers or [])


def test_oversold_variants_are_scan_empty_tickers():
    for text in (
        "whats oversold rn",
        "what's oversold rn",
        "what is oversold right now",
        "oversold rn",
        "oversold right now",
        "any oversold names",
        "find oversold",
    ):
        intent = classify_intent(text, active_ticker="ITS")
        assert intent.kind == SCAN, text
        assert intent.tickers == [], text


def test_single_name_oversold_still_uses_ticker_not_scan():
    intent = classify_intent("is AAPL oversold?", active_ticker="ITS")
    assert intent.tickers == ["AAPL"]
    assert intent.kind != SCAN


def test_its_is_hard_stop_and_never_extracts():
    assert is_hard_stop_ticker("ITS") is True
    assert is_stop_ticker("ITS") is True
    assert extract_tickers("its not overbought?") == []
    assert extract_tickers("ITS not overbought?") == []


def test_sticky_memory_rejects_and_clears_its(tmp_path: Path):
    mem = SessionMemory(root=tmp_path / "j", db_path=tmp_path / "m.db", migrate_json=False)
    uid = 42
    mem.set_fact(uid, "active_ticker", "ITS")
    mem.set_fact(uid, "session_sticky", "ITS")
    assert mem.get_active_ticker(uid) is None
    assert mem.get_session_sticky(uid) is None
    # facts cleared on get
    assert (mem.get_facts(uid).get("active_ticker") or "") == ""
    mem.set_active_ticker(uid, "ITS")
    assert mem.get_active_ticker(uid) is None
    mem.set_session_sticky(uid, "ITS")
    assert mem.get_session_sticky(uid) is None
    mem.set_active_ticker(uid, "NVDA")
    assert mem.get_active_ticker(uid) == "NVDA"


def test_scan_policy_does_not_keep_its_active(tmp_path: Path):
    mem = SessionMemory(root=tmp_path / "j", db_path=tmp_path / "m.db", migrate_json=False)
    uid = 99
    mem.set_fact(uid, "active_ticker", "ITS")
    intent = classify_intent("whats oversold rn", active_ticker="ITS")
    assert intent.kind == SCAN
    active = apply_sticky_for_turn(
        mem, uid, intent, "whats oversold rn", active_ticker="ITS"
    )
    assert active is None or active != "ITS"
    assert mem.get_active_ticker(uid) is None


def test_its_not_overbought_with_real_sticky_keeps_nvda():
    intent = classify_intent("its not overbought?", active_ticker="NVDA")
    assert "ITS" not in (intent.tickers or [])
    assert intent.tickers == ["NVDA"]
