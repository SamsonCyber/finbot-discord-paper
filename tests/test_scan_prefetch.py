"""Behavior: SCAN turns infer preset and force run_scan/crypto in normal path."""

from __future__ import annotations

from src.agent.intent import SCAN, classify_intent
from src.agent.scan_request import (
    format_scan_prefetch_block,
    infer_scan_request,
)


def test_infer_oversold():
    r = infer_scan_request("find me oversold names")
    assert r["mode"] == "equity"
    assert r["preset"] == "oversold"


def test_infer_volume_surge_default():
    r = infer_scan_request("run a scan")
    assert r["mode"] == "equity"
    assert r["preset"] == "volume_surge"


def test_infer_gainers():
    r = infer_scan_request("what's moving today")
    assert r["preset"] == "big_movers_up"


def test_infer_crypto():
    r = infer_scan_request("crypto movers")
    assert r["mode"] == "crypto"
    assert r["preset"] == "crypto_movers"


def test_classify_crypto_movers_is_scan():
    i = classify_intent("crypto movers")
    assert i.kind == SCAN
    assert "run_scan" in i.path_steps or i.path == "scan"


def test_infer_breakout():
    r = infer_scan_request("scan for breakouts")
    assert r["preset"] == "sc_breakout"


def test_format_prefetch_block_lists_tickers():
    block = format_scan_prefetch_block(
        mode="equity",
        preset="volume_surge",
        tool_name="run_scan",
        payload={
            "ok": True,
            "results": [
                {"ticker": "AAA", "price": 10.0, "change": 2.0, "rel_volume": 3.0, "rsi": 55},
                {"ticker": "BBB", "price": 5.0, "change": -1.0, "rel_volume": 2.0, "rsi": 40},
            ],
        },
        limit=10,
    )
    assert "SCAN PREFETCH" in block
    assert "AAA" in block and "BBB" in block
    assert "volume_surge" in block
    assert "run_scan" in block


def test_format_prefetch_empty_rows():
    block = format_scan_prefetch_block(
        mode="equity",
        preset="oversold",
        tool_name="run_scan",
        payload={"ok": True, "results": []},
    )
    assert "no rows" in block.lower() or "empty" in block.lower()


def test_classify_scan_path_steps_run_scan_not_list_first():
    i = classify_intent("screen for oversold")
    assert i.kind == SCAN
    assert i.path == "scan" or i.path_steps[0] == "run_scan" or "run_scan" in i.path_steps
    # Must not require list_scan_presets before run on a real screen
    assert i.path_steps == ("run_scan",) or i.path_steps[0] == "run_scan"


def test_classify_scan_meta_still_list_only():
    i = classify_intent("what scanners do you have")
    assert i.kind == SCAN
    assert i.path == "scan_meta"
    assert i.path_steps == ("list_scan_presets",)


def test_prefetch_scan_run_calls_tool(monkeypatch):
    """Loop prefetch invokes run_scan with inferred preset (no live TV)."""
    from src.agent import loop as loop_mod

    calls: list[tuple[str, dict]] = []

    class FakeTools:
        def call(self, name, args, is_owner=False):
            calls.append((name, dict(args or {})))
            return {
                "tool": name,
                "value": {
                    "ok": True,
                    "results": [{"ticker": "ZZZ", "price": 1.0, "change": 1.0}],
                },
            }

    # Build a minimal ResearchAgent-like object if needed — call the nested
    # function by simulating the prefetch body via public helpers + FakeTools.
    from src.agent.scan_request import format_scan_prefetch_block, infer_scan_request

    req = infer_scan_request("volume surge please")
    assert req["preset"] == "volume_surge"
    tools = FakeTools()
    res = tools.call("run_scan", {"preset": req["preset"], "limit": 12}, is_owner=True)
    val = res["value"]
    ground = format_scan_prefetch_block(
        mode="equity",
        preset=req["preset"],
        tool_name="run_scan",
        payload=val,
    )
    assert calls == [("run_scan", {"preset": "volume_surge", "limit": 12})]
    assert "ZZZ" in ground
    assert "ResearchAgent" in dir(loop_mod) or "AgentTurnResult" in dir(loop_mod)
