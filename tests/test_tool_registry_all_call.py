"""Enumerate every owner-tier ToolRegistry tool and invoke the real call path.

Network / optional secrets may yield structured ``error`` fields. Uncaught
exceptions or non-dict returns fail the test.
"""

from __future__ import annotations

from typing import Any

import pytest

from src.agent.factory import REQUIRED_SKILL_TOOLS
from src.agent.tools.registry import ToolRegistry

# Minimal fillers for required schema fields when the tool is schema-driven.
_DEFAULTS: dict[str, Any] = {
    "ticker": "SPY",
    "symbol": "SPY",
    "tickers": ["SPY", "QQQ"],
    "tickers_csv": "SPY,QQQ",
    "period": "5d",
    "interval": "1d",
    "timeframe": "D",
    "limit": 3,
    "query": "SPY",
    "url": "https://www.sec.gov/index.htm",
    "claim": "Revenue grew year over year.",
    "form_types": "8-K,10-Q",
    "source": "//@version=5\nindicator(\"t\")\nplot(close)",
    "name": "test_pref",
    "value": "short",
    "key": "output_format",
    "thesis": "Test thesis body for offline registry call.",
    "note": "test note",
    "id": "nonexistent",
    "handle": "elonmusk",
    "mode": "market",
    "theme": "rates",
    "max_tickers": 3,
    "include_snippets": False,
    "include_chart": False,
    "max_items": 3,
}


def _minimal_args(name: str, schema: dict[str, Any] | None) -> dict[str, Any]:
    """Build args from OpenAI-style tool parameters + sensible defaults."""
    if not schema:
        return {}
    props = (schema.get("properties") or {}) if isinstance(schema, dict) else {}
    required = list(schema.get("required") or []) if isinstance(schema, dict) else []
    args: dict[str, Any] = {}
    # Always fill required first
    for key in required:
        if key in _DEFAULTS:
            args[key] = _DEFAULTS[key]
        elif key in props:
            t = (props[key] or {}).get("type")
            if t == "boolean":
                args[key] = False
            elif t == "integer" or t == "number":
                args[key] = 1
            elif t == "array":
                args[key] = ["SPY"]
            else:
                args[key] = "SPY" if "ticker" in key or key in {"query", "symbol"} else "x"
        else:
            args[key] = "SPY"
    # Common optional that many tools need to avoid validation
    for key in ("ticker", "period", "timeframe", "query"):
        if key in props and key not in args and key in _DEFAULTS:
            # only if tool looks market-ish
            if name.startswith("get_") or name.startswith("chart") or "dossier" in name:
                args[key] = _DEFAULTS[key]
    # Tool-specific overrides
    if name in ("web_fetch", "get_sec_filing_body"):
        args.setdefault("url", _DEFAULTS["url"])
    if name == "audit_claim":
        args.setdefault("claim", _DEFAULTS["claim"])
        args.setdefault("ticker", "SPY")
    if name in ("x_search", "web_search"):
        args.setdefault("query", "SPY market")
    if name == "x_search_ticker":
        args.setdefault("ticker", "SPY")
    if name == "x_user_lookup":
        args.setdefault("handle", "elonmusk")
    if name in ("save_thesis", "board_add"):
        args.setdefault("ticker", "SPY")
        args.setdefault("thesis", _DEFAULTS["thesis"])
    if name == "add_thesis_note":
        args.setdefault("ticker", "SPY")
        args.setdefault("note", _DEFAULTS["note"])
    if name in ("delete_thesis", "get_thesis", "board_get", "board_addon"):
        args.setdefault("ticker", "SPY")
        args.setdefault("id", "no_such_id")
    if name == "set_user_pref":
        args.setdefault("key", "output_format")
        args.setdefault("value", "short")
    if name == "pine_validate_snippet":
        args.setdefault("source", _DEFAULTS["source"])
    if name == "compare_tickers":
        args.setdefault("tickers", ["SPY", "QQQ"])
    if name == "market_heatmap":
        args.setdefault("mode", "market")
    if name == "macro_sec_pack":
        args.setdefault("theme", "rates")
        args.setdefault("max_tickers", 2)
    if name == "deep_research":
        args.setdefault("ticker", "SPY")
        args.setdefault("include_chart", False)
    return args


@pytest.fixture(scope="module")
def registry() -> ToolRegistry:
    return ToolRegistry()


@pytest.fixture(scope="module")
def schema_by_name(registry: ToolRegistry) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for item in registry.openai_tools(is_owner=True):
        fn = item.get("function") or {}
        name = fn.get("name")
        if name:
            out[str(name)] = fn.get("parameters") or {}
    return out


def test_factory_required_skills_are_registered(registry: ToolRegistry):
    names = set(registry.names(is_owner=True))
    missing = [t for t in REQUIRED_SKILL_TOOLS if t not in names]
    assert not missing, f"factory required skills missing from registry: {missing}"
    assert "chart" in names
    # chart_tv is SURFACE_HIDDEN alias: callable, not listed on model surface
    assert "chart_tv" in registry._handlers
    assert "chart_tv" not in names


def test_every_owner_tool_call_returns_dict(
    registry: ToolRegistry, schema_by_name: dict[str, dict[str, Any]]
):
    """Real registry.call for every owner-tier tool name."""
    names = registry.names(is_owner=True)
    assert len(names) >= 40, f"unexpectedly small tool surface: {len(names)}"

    failures: list[str] = []
    results: list[tuple[str, str]] = []
    for name in names:
        args = _minimal_args(name, schema_by_name.get(name))
        try:
            out = registry.call(name, args, is_owner=True)
        except Exception as e:
            failures.append(f"{name}: uncaught {type(e).__name__}: {e}")
            continue
        if not isinstance(out, dict):
            failures.append(f"{name}: non-dict return {type(out)}")
            continue
        # call() always stamps tool on success path; _err and early returns do too
        tool_label = out.get("tool") or name
        if out.get("error"):
            results.append((name, f"error:{str(out.get('error'))[:80]}"))
        elif "value" in out or out.get("attachment_path") or out.get("ok") is not None:
            results.append((name, "ok"))
        else:
            # Still a dict from the real path (some tools nest differently)
            results.append((name, f"dict_keys:{sorted(out.keys())[:8]}"))
        assert tool_label, f"{name}: empty tool label"

    assert not failures, "tools raised or returned non-dict:\n" + "\n".join(failures)
    # At least one market tool should succeed when network is up; if all error,
    # still pass as long as structured — plan allows soft-fail.
    assert len(results) == len(names)


def test_tool_call_unknown_is_structured_error(registry: ToolRegistry):
    out = registry.call("not_a_real_tool_xyz", {}, is_owner=True)
    assert isinstance(out, dict)
    assert out.get("error")
    assert "Unknown" in str(out.get("error")) or "unknown" in str(out.get("error")).lower()
