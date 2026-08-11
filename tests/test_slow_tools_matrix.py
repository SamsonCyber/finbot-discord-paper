"""Gate: the eleven skip-slow tools invoke via real ToolRegistry + classify.

Drives shipped run_matrix / classify_result. soft_fail allowed for optional
backends (e.g. tvscreener); hard_fail and skipped_slow are not.
"""

from __future__ import annotations

from src.agent.tool_audit import (
    SLOW_AUDIT_TOOLS,
    _SLOW,
    classify_result,
    representative_args,
    run_matrix,
)
from src.agent.tools.registry import ToolRegistry


# Exact eleven from prod --skip-slow reports (must stay in lockstep with _SLOW).
_EXPECTED_ELEVEN = frozenset(
    {
        "catalyst_pack",
        "chart_quick",
        "chart_tv",
        "compile_thesis_report",
        "deep_research",
        "dossier_deep",
        "get_full_dossier",
        "macro_sec_pack",
        "run_crypto_scan",
        "run_custom_scan",
        "run_scan",
    }
)


def test_slow_audit_tools_constant_matches_eleven():
    assert set(SLOW_AUDIT_TOOLS) == _EXPECTED_ELEVEN
    assert set(_SLOW) == _EXPECTED_ELEVEN
    assert len(SLOW_AUDIT_TOOLS) == 11


def test_all_slow_tools_registered():
    reg = ToolRegistry()
    handlers = set(reg._handlers)
    missing = sorted(_EXPECTED_ELEVEN - handlers)
    assert missing == [], f"slow tools missing handlers: {missing}"


def test_representative_args_bind_each_slow_handler():
    import inspect

    reg = ToolRegistry()
    for name in SLOW_AUDIT_TOOLS:
        handler = reg._handlers[name]
        args = representative_args(name)
        inspect.signature(handler).bind(**args)


def test_explicit_tools_list_not_skip_slowed():
    """skip_slow must not skip when tools= is an explicit list."""
    # Use two cheap-ish slow tools so the test stays under a few seconds when
    # backends are warm; full eleven covered by test_slow_tools_matrix_zero_hard_fail.
    subset = ["run_scan", "run_crypto_scan"]
    m = run_matrix(tools=subset, skip_slow=True, is_owner=True)
    statuses = {r["tool"]: r["status"] for r in m["rows"]}
    assert set(statuses) == set(subset)
    for name, st in statuses.items():
        assert st != "skipped", f"{name} was skip-slowed despite explicit tools="
        assert st in ("pass", "soft_fail", "hard_fail")


def test_slow_tools_matrix_zero_hard_fail():
    """Real call path for all eleven: no hard_fail, none skipped."""
    m = run_matrix(tools=list(SLOW_AUDIT_TOOLS), skip_slow=False, is_owner=True)
    assert len(m["rows"]) == 11
    names = {r["tool"] for r in m["rows"]}
    assert names == _EXPECTED_ELEVEN
    assert m["counts"].get("skipped", 0) == 0
    assert m["counts"].get("hard_fail", 0) == 0
    for r in m["rows"]:
        assert r["status"] in ("pass", "soft_fail"), r
        assert "skipped_slow" not in (r.get("notes") or [])
        # Module/handler failures must not masquerade as soft_fail.
        notes = " ".join(str(n) for n in (r.get("notes") or []))
        err = str((r.get("result_summary") or {}).get("error") or "")
        blob = (notes + " " + err).lower()
        assert "modulenotfound" not in blob
        assert "no module named" not in blob
        assert "typeerror" not in blob
        assert "unknown tool" not in blob


def test_classify_crypto_missing_dep_is_soft_fail():
    """Optional tvscreener miss must not hard_fail."""
    raw = {
        "tool": "run_crypto_scan",
        "error": None,
        "value": {
            "ok": False,
            "rows": [],
            "error": "tvscreener not installed",
            "hint": "pip install tvscreener",
        },
    }
    cls = classify_result("run_crypto_scan", raw)
    assert cls["status"] == "soft_fail"
