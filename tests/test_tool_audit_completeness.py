"""Gating tests: full-suite audit contracts (args, honesty, exit code)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest


def test_representative_args_include_chart_ticker():
    from src.agent.tool_audit import representative_args

    args = representative_args("chart")
    assert args.get("ticker"), args
    assert args.get("timeframe"), args
    for name in ("chart_tv", "chart_quick"):
        a = representative_args(name)
        assert a.get("ticker") == "AAPL"


def test_honesty_insider_empty_is_soft_fail():
    from src.agent.tool_audit import classify_result

    empty = {
        "tool": "get_insider_trades",
        "value": {"ticker": "AAPL", "note": "no insider data available", "trades": []},
    }
    cls = classify_result("get_insider_trades", empty)
    assert cls["status"] == "soft_fail"


def test_honesty_insider_with_trades_is_pass():
    from src.agent.tool_audit import classify_result

    ok = {
        "tool": "get_insider_trades",
        "value": {
            "ticker": "AAPL",
            "trades": [{"name": "X", "transactionCode": "S"}],
            "insider_sales": 1,
            "live": True,
        },
    }
    cls = classify_result("get_insider_trades", ok)
    assert cls["status"] == "pass"


def test_honesty_chart_image_ready_pass():
    from src.agent.tool_audit import classify_result

    ok = {
        "tool": "chart_tv",
        "value": {"image_ready": True, "bytes_len": 1000, "source": "tradingview", "image_path": "/tmp/x.png"},
    }
    cls = classify_result("chart_tv", ok)
    assert cls["status"] == "pass"


def test_finnhub_code_parser_accepts_transaction_code():
    """Structural: get_insider_trades parses transactionCode P/S (not only transactionType)."""
    import inspect
    from src.feeds import scanner_context as sc

    src = inspect.getsource(sc.get_insider_trades)
    assert "transactionCode" in src
    assert "FINBOT_SECRETS_DIR" in inspect.getsource(sc._get_finnhub_key)


def test_run_tool_audit_exits_nonzero_on_hard_fail(tmp_path, monkeypatch):
    from scripts import run_tool_audit as rta

    fake_matrix = {
        "inventory": {"registry_count": 1, "orphans": []},
        "counts": {"pass": 0, "soft_fail": 0, "hard_fail": 1, "skipped": 0},
        "rows": [],
    }
    monkeypatch.setattr(rta, "run_matrix", lambda **kw: fake_matrix)
    monkeypatch.setattr(rta, "write_report", lambda path, m: Path(path).write_text("{}"))
    monkeypatch.setattr(rta, "_load_finbot_agent_env", lambda: {})
    out = tmp_path / "m.json"
    code = rta.main(["--out", str(out), "--no-systemd-env"])
    assert code == 1


def test_run_tool_audit_exits_zero_on_clean(tmp_path, monkeypatch):
    from scripts import run_tool_audit as rta

    fake_matrix = {
        "inventory": {"registry_count": 1, "orphans": []},
        "counts": {"pass": 1, "soft_fail": 0, "hard_fail": 0, "skipped": 0},
        "rows": [],
    }
    monkeypatch.setattr(rta, "run_matrix", lambda **kw: fake_matrix)
    monkeypatch.setattr(rta, "write_report", lambda path, m: Path(path).write_text("{}"))
    monkeypatch.setattr(rta, "_load_finbot_agent_env", lambda: {})
    out = tmp_path / "m.json"
    code = rta.main(["--out", str(out), "--no-systemd-env"])
    assert code == 0
