"""Committed tests for the offline 1000-message subject battery.

Drives shipped extract_tickers + classify_intent via scripts/run_subject_battery_1000.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_SCRIPT = ROOT / "scripts" / "run_subject_battery_1000.py"
_PROD_LOG = ROOT / "data" / "logs" / "finbot_chat.prod.jsonl"


def _load_battery_mod():
    name = "finbot_run_subject_battery_1000"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, _SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_battery_script_exists():
    assert _SCRIPT.is_file(), f"missing runner {_SCRIPT}"


def test_check_row_sticky_followup_uses_shipped_path():
    mod = _load_battery_mod()
    row = mod.Row(
        text="its not overbought?",
        source="sticky:followup",
        forbid=mod._STICKY_FORBID,
        active_ticker="NVDA",
        sticky_require="NVDA",
        require_technicals=True,
    )
    result = mod.check_row(row)
    assert result["ok"], result["problems"]
    assert result["intent_tickers"] == ["NVDA"]
    assert "ITS" not in result["extracted"]
    # Must have called real classify_intent path with technicals
    from src.agent.intent import classify_intent

    intent = classify_intent("its not overbought?", active_ticker="NVDA")
    assert intent.tickers == ["NVDA"]
    assert "get_technicals" in (intent.tool_allowlist or set())


def test_check_row_no_sticky_does_not_mint_its():
    mod = _load_battery_mod()
    from src.agent.safe_ticker import extract_tickers

    assert extract_tickers("its not overbought?") == []
    row = mod.Row(
        text="its not overbought?",
        source="sticky:no_active",
        forbid=mod._STICKY_FORBID,
    )
    result = mod.check_row(row)
    assert result["ok"], result["problems"]
    assert "ITS" not in result["extracted"]
    assert "ITS" not in result["intent_tickers"]


@pytest.mark.skipif(not _PROD_LOG.is_file(), reason="prod log pull not present")
def test_corpus_at_least_1000_from_prod_log_and_variants():
    mod = _load_battery_mod()
    rows, stats = mod.build_corpus(_PROD_LOG, min_n=1000, sticky="NVDA")
    assert stats["prod_unique_texts"] >= 100, stats
    assert len(rows) >= 1000, len(rows)
    assert stats["sources"].get("prod_log", 0) >= 100
    assert stats["sources"].get("variant", 0) >= 50
    assert stats["sources"].get("sticky", 0) >= 40


@pytest.mark.skipif(not _PROD_LOG.is_file(), reason="prod log pull not present")
def test_mini_battery_zero_hard_fails_on_sticky_and_variants():
    """Run shipped checker on sticky+variant slice (full 1000 is scripts/)."""
    mod = _load_battery_mod()
    rows, _stats = mod.build_corpus(_PROD_LOG, min_n=1000, sticky="NVDA")
    slice_rows = [r for r in rows if r.source.startswith(("sticky:", "variant:", "label:"))]
    assert len(slice_rows) >= 100, len(slice_rows)
    fails = []
    for row in slice_rows:
        res = mod.check_row(row)
        if not res["ok"]:
            fails.append((row.source, row.text[:80], res["problems"]))
    assert not fails, fails[:10]
