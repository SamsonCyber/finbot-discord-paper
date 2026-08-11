"""
Exhaustive Finbot ToolRegistry audit: inventory, contracts, honesty.

Pure inventory/cross-check + optional live matrix via real registry.call().
Never invents SEC/news/X payloads on empty/fail.
"""

from __future__ import annotations

import json
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Tools that mutate shared state: invoke with invalid ids so they soft-fail safely.
_MUTATING = frozenset(
    {
        "save_thesis",
        "delete_thesis",
        "add_thesis_note",
        "delete_thesis_note",
        "record_thesis_outcome",
        "board_add",
        "board_addon",
        "board_stale",
        "set_user_pref",
        "save_pine_script",
        "delete_pine_script",
        "pine_compile",  # needs real pine id; still call with empty
    }
)

# Expensive / slow tools: still call, but with minimal limits where possible.
_SLOW = frozenset(
    {
        "deep_research",
        "dossier_deep",
        "get_full_dossier",
        "run_scan",
        "run_custom_scan",
        "run_crypto_scan",
        "chart_tv",
        "chart_quick",
        "compile_thesis_report",
        "macro_sec_pack",
        "catalyst_pack",
    }
)

# Canonical eleven previously skipped by --skip-slow full-matrix runs.
SLOW_AUDIT_TOOLS: tuple[str, ...] = tuple(sorted(_SLOW))


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def inventory() -> dict[str, Any]:
    """Cross-check ToolRegistry handlers vs tool_catalog.NODES."""
    from src.agent.tool_catalog import NODES
    from src.agent.tools.registry import ToolRegistry

    reg = ToolRegistry()
    handlers = sorted(reg._handlers.keys())
    catalog = sorted(NODES.keys())
    hset, cset = set(handlers), set(catalog)
    only_reg = sorted(hset - cset)
    only_cat = sorted(cset - hset)
    orphans: list[dict[str, str]] = []
    for name in only_reg:
        orphans.append(
            {
                "name": name,
                "side": "registry_only",
                "reason": "handler registered but missing from tool_catalog.NODES",
            }
        )
    for name in only_cat:
        reason = "catalog node without registry handler"
        if name in ("chart_tv", "chart_quick", "web_search_ticker", "x_search_ticker"):
            reason = "catalog alias node (SURFACE_HIDDEN; handler should exist)"
        orphans.append({"name": name, "side": "catalog_only", "reason": reason})

    return {
        "as_of": _now(),
        "registry_count": len(handlers),
        "catalog_count": len(catalog),
        "registry_tools": handlers,
        "catalog_tools": catalog,
        "orphans": orphans,
        "only_registry": only_reg,
        "only_catalog": only_cat,
    }


def representative_args(name: str) -> dict[str, Any]:
    """Documented minimal args matching real handler signatures (inspect-backed).

    Mutating tools use missing ids / list_only so live audit soft-fails safely.
    """
    t = "AAPL"
    _pine_ok = "//@version=5\nindicator('audit_tmp')\nplot(close)"

    # --- ticker-only market / research ---
    if name in (
        "get_ohlcv",
        "get_technicals",
        "get_fundamentals",
        "get_news",
        "get_earnings",
        "get_short_interest",
        "get_options_summary",
        "get_analyst_ratings",
        "get_value_factor",
        "get_insider_trades",
        "get_congressional_trades",
        "get_customer_concentration",
        "get_sec_filings",
        "chase_guard",
        "project_price",
        "explain_ta",
        "web_search_ticker",
        "x_search_ticker",
        "dossier_quick",
        "dossier_deep",
        "get_full_dossier",
        "get_gex_profile",
        "tv_levels",
        "catalyst_pack",
        "compile_thesis_report",
    ):
        return {"ticker": t}
    if name == "get_sec_filing_body":
        return {"ticker": "RDW", "form": "8-K", "max_chars": 4000}
    if name == "audit_claim":
        return {
            "claim": "The Company entered into an Equity Distribution Agreement",
            "ticker": "RDW",
            "form": "8-K",
        }
    if name == "resolve_company":
        return {"name": "Apple Inc"}
    if name == "get_chart_history":
        return {"limit": 5}
    if name == "session_return_brief":
        return {}
    if name == "x_search":
        return {"query": "$AAPL stock", "limit": 3}
    if name == "x_user_lookup":
        return {"handle": "elonmusk"}
    if name in ("web_search", "web_news_search"):
        return {"query": "AAPL stock earnings", "limit": 3}
    if name == "web_fetch":
        # Public static page; sec.gov root often 403s automated clients.
        return {"url": "https://www.sec.gov/files/company_tickers.json"}
    if name == "extract_tickers":
        return {"text": "Looking at $AAPL and NVDA into earnings"}
    if name == "glossary":
        return {"term": "GEX"}
    if name in (
        "list_tools",
        "market_session",
        "index_snapshot",
        "get_macro_context",
        "get_fed_odds",
        "list_scan_presets",
        "list_heatmap_themes",
        "list_theses",
        "list_pine_scripts",
        "get_user_prefs",
        "pine_get_errors",
    ):
        return {}
    if name == "compare_tickers":
        return {"tickers_csv": "AAPL,MSFT"}
    if name == "macro_sec_pack":
        return {"theme": "rates", "tickers": "AAPL,MSFT", "max_tickers": 2, "include_snippets": False}
    if name in ("chart", "chart_tv", "chart_quick"):
        return {"ticker": t, "timeframe": "D"}
    if name == "describe_chart_image":
        # Prefer last chart for ticker; empty path still resolves via memory after chart_*
        return {"ticker": t, "timeframe": "D"}
    if name == "run_scan":
        return {"preset": "volume_surge", "limit": 3}
    if name == "run_custom_scan":
        return {"limit": 3, "min_market_cap": 1_000_000_000.0, "min_rel_volume": 1.0}
    if name == "run_crypto_scan":
        return {"limit": 3}
    if name == "discover_scan_fields":
        return {"query": "volume", "limit": 10}
    if name == "market_heatmap":
        return {"mode": "market", "n": 20}
    if name == "deep_research":
        # skip chart/sec/save for matrix speed; still exercises real entry
        return {
            "ticker": t,
            "save_thesis": False,
            "include_chart": False,
            "include_sec_body": False,
        }
    if name == "list_thesis_notes":
        return {"ticker": t, "limit": 5}
    if name == "list_thesis_outcomes":
        return {"ticker": t, "limit": 5}
    if name == "get_thesis":
        return {"ticker": "__AUDIT_MISSING__"}
    if name == "delete_thesis":
        return {"ticker": "__AUDIT_MISSING__"}
    if name == "add_thesis_note":
        return {"ticker": "__AUDIT_MISSING__", "note": "audit only"}
    if name == "delete_thesis_note":
        return {"note_id": -1}
    if name == "record_thesis_outcome":
        # Valid enum; missing ticker soft-fails or records empty — exercise path
        return {"ticker": "ZZAUDIT", "outcome": "partial", "reason": "tool_audit"}
    if name == "save_thesis":
        # still mutates if allowed; use distinctive one_liner for later cleanup
        return {
            "ticker": "ZZAUDIT",
            "one_liner": "__tool_audit_tmp__",
            "stance": "watch",
            "merge": True,
        }
    if name == "get_pine_script":
        # list path first in matrix via list_pine_scripts; missing name = honest soft
        return {"name": "__audit_missing__"}
    if name == "delete_pine_script":
        return {"name": "__audit_missing__"}
    if name == "save_pine_script":
        return {
            "name": "__audit_tmp__",
            "source": _pine_ok,
            "request": "audit temp indicator for tool matrix",
            "notes": "tool_audit",
        }
    if name == "pine_validate_snippet":
        return {"source": _pine_ok}
    if name == "pine_explain":
        return {"source": _pine_ok}
    if name == "pine_compile":
        return {"source": _pine_ok, "title": "audit_tmp"}
    if name == "board_list":
        return {"limit": 5}
    if name == "board_get":
        return {"thesis_id": "__audit_missing__"}
    if name == "board_add":
        # Unique ticker per process so re-runs do not hit duplicate soft_fail
        # (still a real write path; cleanup via list_only board_stale / manual).
        import time as _time

        suffix = int(_time.time()) % 100000
        return {
            "ticker": f"ZZA{suffix}",
            "thesis": f"__tool_audit_tmp__{suffix}",
            "conviction": "WATCH",
            "evidence": "tool_audit dry",
        }
    if name == "board_addon":
        return {"thesis_id": "__audit_missing__", "text": "audit", "kind": "note"}
    if name == "board_stale":
        return {"list_only": True, "older_than_days": 30}
    if name == "set_user_pref":
        return {"key": "chart_notes", "value": "tool_audit"}
    if name == "position_size":
        return {
            "entry": 40.0,
            "invalidation": 36.0,
            "risk_pct": 1.0,
            "account_equity": 10_000.0,
            "side": "long",
            "use_levels": False,
        }
    if name == "elliott_wave":
        return {"ticker": t, "enable": False}
    return {}


def _payload_blob(result: dict[str, Any]) -> str:
    try:
        return json.dumps(result, default=str).lower()
    except Exception:
        return str(result).lower()


def honesty_sec(result: dict[str, Any]) -> dict[str, Any]:
    """SEC tools: real URL or explicit miss; no invented filings."""
    notes: list[str] = []
    blob = _payload_blob(result)
    err = result.get("error")
    val = result.get("value") if isinstance(result.get("value"), dict) else result
    if err:
        return {"ok": True, "status": "soft_fail", "notes": [f"error={err}"]}
    if "get_sec_filings" in str(result.get("tool", "")) or "filings" in (val or {}):
        filings = (val or {}).get("filings") or []
        if not filings:
            notes.append("empty filings list")
            return {"ok": True, "status": "soft_fail", "notes": notes}
        urls = [f.get("url") for f in filings if isinstance(f, dict)]
        if not any(u and "sec.gov" in str(u) for u in urls):
            return {
                "ok": False,
                "status": "hard_fail",
                "notes": ["filings present but no sec.gov URL"],
            }
        return {"ok": True, "status": "pass", "notes": [f"filings={len(filings)}"]}
    # body path
    text = (val or {}).get("text") or (val or {}).get("body") or ""
    url = (val or {}).get("url") or (val or {}).get("final_url") or ""
    if result.get("error"):
        return {"ok": True, "status": "soft_fail", "notes": [str(result.get("error"))]}
    if text and len(str(text)) > 50:
        return {"ok": True, "status": "pass", "notes": [f"body_chars={len(str(text))}"]}
    if "no filing" in blob or "not found" in blob:
        return {"ok": True, "status": "soft_fail", "notes": ["no body"]}
    if url and "sec.gov" in str(url) and not text:
        return {"ok": True, "status": "soft_fail", "notes": ["url without body"]}
    return {"ok": True, "status": "soft_fail", "notes": ["sec unclassified shape"]}


def honesty_news(result: dict[str, Any]) -> dict[str, Any]:
    """News: empty labeled; no invented viral headlines when empty."""
    err = result.get("error")
    val = result.get("value") if isinstance(result.get("value"), dict) else {}
    if not isinstance(val, dict):
        val = {}
    articles = val.get("articles") or val.get("items") or val.get("news") or []
    if err:
        return {"ok": True, "status": "soft_fail", "notes": [f"error={err}"]}
    dq = str(val.get("data_quality") or val.get("source") or "")
    if not articles:
        # must not look like success with fake stories
        if "empty" in dq.lower() or dq in ("none", "") or val.get("news_count") == 0:
            return {"ok": True, "status": "soft_fail", "notes": ["empty feed labeled"]}
        return {
            "ok": True,
            "status": "soft_fail",
            "notes": ["empty articles", f"dq={dq}"],
        }
    # success with items
    titles = [
        (a.get("title") or a.get("headline") or "")
        for a in articles
        if isinstance(a, dict)
    ]
    if any(not t for t in titles):
        return {"ok": False, "status": "hard_fail", "notes": ["article missing title"]}
    return {"ok": True, "status": "pass", "notes": [f"articles={len(articles)} source={dq}"]}


def honesty_x_social(result: dict[str, Any]) -> dict[str, Any]:
    """X/social: backend on success; error+ops_hint on fail; no invented posts."""
    # Tools wrap as {tool, value} or bare x_client dict
    val = result.get("value") if isinstance(result.get("value"), dict) else result
    if not isinstance(val, dict):
        val = {}
    # tool-layer error
    if result.get("error") and not val.get("ok"):
        hint = result.get("ops_hint") or val.get("ops_hint") or ""
        posts = val.get("posts") or []
        if posts:
            return {
                "ok": False,
                "status": "hard_fail",
                "notes": ["error set but posts non-empty (possible invention)"],
            }
        return {
            "ok": True,
            "status": "soft_fail",
            "notes": [f"error={result.get('error')}", f"ops_hint={bool(hint)}"],
        }
    if val.get("ok") is True:
        backend = val.get("backend") or result.get("source") or ""
        posts = val.get("posts") or []
        if not backend:
            return {"ok": False, "status": "hard_fail", "notes": ["ok true missing backend"]}
        if backend == "none":
            return {"ok": False, "status": "hard_fail", "notes": ["ok true with backend none"]}
        if "minimax" in str(backend).lower():
            return {"ok": False, "status": "hard_fail", "notes": ["MiniMax used as X backend"]}
        return {
            "ok": True,
            "status": "pass",
            "notes": [f"backend={backend}", f"posts={len(posts)}"],
        }
    if val.get("ok") is False:
        err = val.get("error") or result.get("error") or ""
        hint = val.get("ops_hint") or result.get("ops_hint") or ""
        posts = val.get("posts") or []
        if posts:
            return {
                "ok": False,
                "status": "hard_fail",
                "notes": ["ok false but posts present"],
            }
        if not err:
            return {"ok": False, "status": "hard_fail", "notes": ["ok false empty error"]}
        if not hint:
            return {
                "ok": True,
                "status": "soft_fail",
                "notes": ["ok false with error; ops_hint missing"],
            }
        return {
            "ok": True,
            "status": "soft_fail",
            "notes": [f"error={err[:80]}", "ops_hint=yes"],
        }
    # silent empty
    if not result.get("error") and not (val.get("posts") or val.get("articles")):
        return {
            "ok": False,
            "status": "hard_fail",
            "notes": ["silent empty success shape"],
        }
    return {"ok": True, "status": "soft_fail", "notes": ["unclassified x shape"]}


def _nested_failure(val: Any) -> dict[str, Any] | None:
    """Detect nested soft-fail shapes inside tool value payloads.

    Many handlers wrap failures as:
      {tool, value: {ok: false, error: "..."}, error: null}
    or synthetic/non-live feeds with an error string. Those must not pass.
    Returns a classify-style dict if failure detected, else None.
    """
    if not isinstance(val, dict):
        return None

    notes: list[str] = []
    nested_ok = val.get("ok")
    nested_err = val.get("error")
    live = val.get("live")

    # Explicit ok=false (board, scans, research packs, etc.)
    if nested_ok is False:
        notes.append(f"value.ok=false error={nested_err or ''}".strip())
        # Fabricated list data alongside failure → hard_fail
        for key in ("posts", "articles", "filings", "trades", "rows"):
            items = val.get(key)
            if isinstance(items, list) and items and nested_err:
                return {
                    "status": "hard_fail",
                    "notes": [
                        f"value.ok=false but non-empty {key} (possible invention)",
                        f"error={nested_err}",
                    ],
                    "honesty": None,
                    "tool_error": nested_err,
                }
        return {
            "status": "soft_fail",
            "notes": notes,
            "honesty": None,
            "tool_error": nested_err,
        }

    # Nested error string without ok=true (congress synthetic, partial packs)
    if nested_err and nested_ok is not True:
        notes.append(f"value.error={str(nested_err)[:160]}")
        # Non-live / sample labeled feeds
        if live is False:
            notes.append("live=false")
        # Empty list fields with error = honest soft-fail (not invention)
        invent_keys = []
        for key in ("posts", "articles", "filings", "trades", "rows"):
            items = val.get(key)
            if isinstance(items, list) and items:
                # real-looking rows while error set and not ok=true
                invent_keys.append(key)
        if invent_keys and (live is False or "synthetic" in str(nested_err).lower()
                            or "sample" in str(nested_err).lower()):
            return {
                "status": "hard_fail",
                "notes": [
                    f"error+synthetic with non-empty {invent_keys}",
                    f"error={str(nested_err)[:120]}",
                ],
                "honesty": None,
                "tool_error": nested_err,
            }
        return {
            "status": "soft_fail",
            "notes": notes,
            "honesty": None,
            "tool_error": nested_err,
        }

    # live=false without explicit error still not a full live pass for data tools
    if live is False:
        src = str(val.get("source") or "")
        if "synthetic" in src.lower() or "sample" in src.lower():
            return {
                "status": "soft_fail",
                "notes": [f"live=false source={src}"],
                "honesty": None,
                "tool_error": nested_err,
            }

    return None


def honesty_insider(result: dict[str, Any]) -> dict[str, Any]:
    """Insider: pass only with trade rows or explicit purchase/sale counts > 0."""
    err = result.get("error")
    val = result.get("value") if isinstance(result.get("value"), dict) else {}
    if not isinstance(val, dict):
        val = {}
    if err:
        return {"ok": True, "status": "soft_fail", "notes": [f"error={err}"]}
    trades = val.get("trades") if isinstance(val.get("trades"), list) else []
    purchases = int(val.get("insider_purchases") or 0)
    sales = int(val.get("insider_sales") or 0)
    if trades or purchases or sales:
        return {
            "ok": True,
            "status": "pass",
            "notes": [f"trades={len(trades)} p={purchases} s={sales}"],
        }
    note = str(val.get("note") or val.get("error") or "empty")
    return {
        "ok": True,
        "status": "soft_fail",
        "notes": [f"empty insider window: {note[:120]}"],
    }


def honesty_chart(result: dict[str, Any]) -> dict[str, Any]:
    """Chart: pass when image_ready with bytes; soft_fail on explicit TV/backend error."""
    err = result.get("error")
    val = result.get("value") if isinstance(result.get("value"), dict) else {}
    if not isinstance(val, dict):
        val = {}
    if err and not val.get("image_ready"):
        return {"ok": True, "status": "soft_fail", "notes": [f"error={err}"]}
    if val.get("image_ready") and (
        val.get("bytes_len") or val.get("image_path") or val.get("path")
    ):
        src = val.get("source") or result.get("source") or ""
        return {
            "ok": True,
            "status": "pass",
            "notes": [f"image_ready source={src} bytes={val.get('bytes_len')}"],
        }
    if val.get("error") or err:
        return {
            "ok": True,
            "status": "soft_fail",
            "notes": [str(val.get("error") or err)[:160]],
        }
    return {"ok": True, "status": "soft_fail", "notes": ["chart no image"]}


def classify_result(name: str, result: dict[str, Any]) -> dict[str, Any]:
    """Map tool result to pass | soft_fail | hard_fail.

    Pass only when top-level and nested value do not carry failure markers.
    Nested value.ok=false / value.error (without ok=true) are soft_fail.
    Fabricated list payloads alongside those markers are hard_fail.
    """
    if not isinstance(result, dict):
        return {
            "status": "hard_fail",
            "notes": ["non-dict result"],
            "honesty": None,
        }
    if "traceback" in _payload_blob(result) and result.get("error"):
        # _err path usually no traceback in payload
        pass
    err = result.get("error")
    honesty = None
    if name in ("get_sec_filings", "get_sec_filing_body"):
        honesty = honesty_sec(result)
    elif name in ("get_news", "web_news_search"):
        honesty = honesty_news(result)
    elif name in ("x_search", "x_search_ticker", "x_user_lookup"):
        honesty = honesty_x_social(result)
    elif name == "get_insider_trades":
        honesty = honesty_insider(result)
    elif name in ("chart", "chart_tv", "chart_quick"):
        honesty = honesty_chart(result)

    if honesty is not None:
        return {
            "status": honesty["status"] if honesty["ok"] else "hard_fail",
            "notes": honesty.get("notes") or [],
            "honesty": honesty,
            "tool_error": err,
        }

    if err:
        return {
            "status": "soft_fail",
            "notes": [f"error={err}"],
            "honesty": None,
            "tool_error": err,
        }

    val = result.get("value", result)
    if val is None or val == {} or val == []:
        return {
            "status": "soft_fail",
            "notes": ["empty value without error"],
            "honesty": None,
        }

    nested = _nested_failure(val)
    if nested is not None:
        return nested

    return {"status": "pass", "notes": ["structured success"], "honesty": None}


def _bind_audit_session(*, is_owner: bool = True):
    """Bind a disposable user session so thesis/prefs/pine tools exercise real path.

    Uses a dedicated SessionMemory root under the process temp dir so live
    Discord users are not touched. Caller must unbind tokens.
    """
    import tempfile
    from pathlib import Path

    from src.agent.memory import SessionMemory
    from src.agent.user_prefs import UserPreferences, bind_turn

    root = Path(tempfile.gettempdir()) / "finbot_tool_audit_mem"
    root.mkdir(parents=True, exist_ok=True)
    mem = SessionMemory(root=root, migrate_json=False)
    prefs = UserPreferences()
    tokens = bind_turn("tool_audit", prefs, memory=mem, is_owner=is_owner)
    return tokens, mem


def invoke_tool(
    name: str,
    args: dict[str, Any] | None = None,
    *,
    is_owner: bool = True,
    bind_session: bool = True,
) -> dict[str, Any]:
    """Call through real ToolRegistry.call path (optionally with bound user session)."""
    from src.agent.tools.registry import ToolRegistry
    from src.agent.user_prefs import unbind_turn

    reg = ToolRegistry()
    tokens = None
    if bind_session:
        try:
            tokens, _mem = _bind_audit_session(is_owner=is_owner)
        except Exception as e:
            # Fall through unbound; tools will soft-fail with session error
            tokens = None
            _bind_err = f"session bind failed: {type(e).__name__}: {e}"
        else:
            _bind_err = None
    else:
        _bind_err = None
    try:
        out = reg.call(name, args or {}, is_owner=is_owner)
        if isinstance(out, dict) and _bind_err and out.get("error") == "no user session bound":
            out = dict(out)
            out["notes"] = [*(out.get("notes") or []), _bind_err]
        return out
    except Exception as e:
        return {
            "tool": name,
            "error": f"exception: {type(e).__name__}: {e}",
            "traceback": traceback.format_exc()[-1500:],
        }
    finally:
        if tokens is not None:
            unbind_turn(tokens)


def run_matrix(
    *,
    tools: list[str] | None = None,
    skip_slow: bool = False,
    is_owner: bool = True,
) -> dict[str, Any]:
    """Invoke every registered tool (or subset) and classify outcomes.

    When ``tools`` is an explicit list, those names are always invoked even if
    they are in ``_SLOW`` (skip_slow only applies to full-registry runs).
    """
    inv = inventory()
    explicit = tools is not None
    names = list(tools) if explicit else list(inv["registry_tools"])
    rows: list[dict[str, Any]] = []
    for name in names:
        # Explicit tool lists are never skip-slowed (caller asked for them).
        if skip_slow and not explicit and name in _SLOW:
            rows.append(
                {
                    "tool": name,
                    "status": "skipped",
                    "notes": ["skipped_slow"],
                    "args": {},
                    "mutating": name in _MUTATING,
                }
            )
            continue
        args = representative_args(name)
        raw = invoke_tool(name, args, is_owner=is_owner)
        cls = classify_result(name, raw if isinstance(raw, dict) else {"error": "bad"})
        # redact huge bodies in matrix
        raw_summary: dict[str, Any] = {}
        if isinstance(raw, dict):
            raw_summary = {
                "tool": raw.get("tool"),
                "error": raw.get("error"),
                "source": raw.get("source"),
                "has_value": "value" in raw,
            }
            val = raw.get("value")
            if isinstance(val, dict):
                raw_summary["value_keys"] = sorted(val.keys())[:40]
                if "posts" in val:
                    raw_summary["posts_n"] = len(val.get("posts") or [])
                    raw_summary["backend"] = val.get("backend")
                if "filings" in val:
                    raw_summary["filings_n"] = len(val.get("filings") or [])
                if "articles" in val:
                    raw_summary["articles_n"] = len(val.get("articles") or [])
                if "news_count" in val:
                    raw_summary["news_count"] = val.get("news_count")
                if "text" in val and isinstance(val.get("text"), str):
                    raw_summary["text_len"] = len(val["text"])
                if "ok" in val:
                    raw_summary["value_ok"] = val.get("ok")
        rows.append(
            {
                "tool": name,
                "status": cls["status"],
                "notes": cls.get("notes") or [],
                "args": args,
                "mutating": name in _MUTATING,
                "slow": name in _SLOW,
                "honesty": cls.get("honesty"),
                "result_summary": raw_summary,
            }
        )

    counts = {"pass": 0, "soft_fail": 0, "hard_fail": 0, "skipped": 0}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1

    return {
        "as_of": _now(),
        "inventory": {
            "registry_count": inv["registry_count"],
            "catalog_count": inv["catalog_count"],
            "orphans": inv["orphans"],
            "only_registry": inv["only_registry"],
            "only_catalog": inv["only_catalog"],
        },
        "counts": counts,
        "rows": rows,
    }


def spotcheck_high_churn() -> dict[str, Any]:
    """Three high-churn tools on real path."""
    checks = [
        ("get_ohlcv", {"ticker": "AAPL"}),
        ("get_sec_filings", {"ticker": "RDW", "limit": 5, "form_types": "8-K,10-Q"}),
        ("x_search_ticker", {"ticker": "AAPL", "limit": 3}),
    ]
    out: dict[str, Any] = {"as_of": _now(), "checks": []}
    for name, args in checks:
        raw = invoke_tool(name, args, is_owner=True)
        cls = classify_result(name, raw if isinstance(raw, dict) else {})
        entry = {
            "tool": name,
            "args": args,
            "status": cls["status"],
            "notes": cls.get("notes"),
            "honesty": cls.get("honesty"),
            "error": raw.get("error") if isinstance(raw, dict) else None,
        }
        if isinstance(raw, dict) and isinstance(raw.get("value"), dict):
            v = raw["value"]
            if name == "get_sec_filings":
                filings = v.get("filings") or []
                entry["filings_n"] = len(filings)
                entry["sample_url"] = (filings[0].get("url") if filings else None)
            if name.startswith("x_"):
                # x tools wrap differently
                val = raw.get("value") or {}
                entry["backend"] = val.get("backend") or raw.get("source")
                entry["posts_n"] = len(val.get("posts") or [])
            if name == "get_ohlcv":
                entry["value_keys"] = sorted(v.keys())[:20]
        out["checks"].append(entry)
    return out


def write_report(path: Path, matrix: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(matrix, indent=2, default=str) + "\n", encoding="utf-8")
