#!/usr/bin/env python3
"""Time every ToolRegistry tool (Discord prod call path).

Measures wall ms via ToolRegistry.call(is_owner=True) — same entry the agent loop uses.

Usage:
  PYTHONPATH=. python scripts/bench_all_tools.py --out data/research/tool_bench_baseline.json
  PYTHONPATH=. python scripts/bench_all_tools.py --exclude-charts --cold --runs 1
  PYTHONPATH=. python scripts/bench_all_tools.py --only get_ohlcv,dossier_quick,catalyst_pack
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Chart family already optimized — default exclude for this campaign.
CHART_TOOLS = {
    "chart",
    "chart_tv",
    "chart_quick",
    "tv_levels",
    "get_chart_history",
    "market_heatmap",
    "list_heatmap_themes",
}

# Tools that mutate state or burn paid / heavy quotas; still timed if requested.
HEAVY_DEFAULT_SKIP = {
    "deep_research",  # multi-minute intentional
    "board_add",
    "board_addon",
    "board_stale",
    "save_thesis",
    "delete_thesis",
    "delete_thesis_note",
    "add_thesis_note",
    "compile_thesis_report",
    "save_pine_script",
    "delete_pine_script",
    "set_user_pref",
    "pine_compile",  # needs bridge + write
}


def _default_args(name: str, ticker: str) -> dict[str, Any]:
    """Sensible Discord-style args per tool."""
    t = ticker
    table: dict[str, dict[str, Any]] = {
        "list_tools": {},
        "extract_tickers": {"text": f"thoughts on {t} and NVDA?"},
        "resolve_company": {"name": "SpaceX"},
        "glossary": {"term": "gex"},
        "get_ohlcv": {"ticker": t, "period": "6mo"},
        "chase_guard": {"ticker": t},
        "project_price": {"ticker": t, "horizon_days": 30, "n_paths": 200},
        "get_technicals": {"ticker": t, "period": "6mo"},
        "explain_ta": {"ticker": t, "timeframe": "D"},
        "get_fundamentals": {"ticker": t},
        "get_customer_concentration": {"ticker": t},
        "get_analyst_ratings": {"ticker": t},
        "get_value_factor": {"ticker": t},
        "get_short_interest": {"ticker": t},
        "get_options_summary": {"ticker": t},
        "get_earnings": {"ticker": t},
        "position_size": {
            "entry": 100.0,
            "invalidation": 95.0,
            "risk_pct": 1.0,
            "account_equity": 10000.0,
            "side": "long",
            "use_levels": False,
        },
        "elliott_wave": {"ticker": t, "enable": False},
        "chart": {"ticker": t, "timeframe": "D"},
        "get_gex_profile": {"ticker": t},
        "get_news": {"ticker": t, "max_items": 6},
        "get_insider_trades": {"ticker": t},
        "get_congressional_trades": {"ticker": t},
        "get_sec_filings": {"ticker": t, "limit": 5, "form_types": "8-K,10-Q,10-K"},
        "get_sec_filing_body": {"ticker": t, "form": "8-K", "max_chars": 4000},
        "audit_claim": {
            "claim": "material agreement",
            "ticker": t,
            "form": "8-K",
        },
        "get_macro_context": {},
        "macro_sec_pack": {"theme": "rates", "max_tickers": 3, "include_snippets": False},
        "get_fed_odds": {},
        "market_session": {},
        "index_snapshot": {},
        "session_return_brief": {},
        "dossier_quick": {"ticker": t},
        "dossier_deep": {"ticker": t},
        "catalyst_pack": {"ticker": t},
        "get_full_dossier": {"ticker": t},
        "compare_tickers": {"tickers_csv": f"{t},SPY"},
        "run_scan": {"preset": "momentum"},
        "list_scan_presets": {},
        "run_custom_scan": {"universe": "SPY", "min_price": 5.0},
        "web_search": {"query": f"{t} stock news", "limit": 5},
        "web_search_ticker": {"ticker": t, "angle": "news", "limit": 5},
        "web_news_search": {"query": f"{t} earnings", "limit": 5},
        "web_fetch": {"url": "https://example.com"},
        "x_search": {"query": f"${t}", "limit": 5, "mode": "Latest"},
        "x_search_ticker": {"ticker": t, "limit": 5},
        "x_user_lookup": {"username": "elonmusk"},
        "list_theses": {},
        "get_thesis": {"ticker": t},
        "list_thesis_notes": {"ticker": t},
        "board_list": {},
        "board_get": {"ticker": t},
        "get_user_prefs": {},
        "list_pine_scripts": {},
        "get_pine_script": {"name": "demo"},
        "pine_validate_snippet": {"code": "//@version=5\nindicator('t')\nplot(close)"},
        "pine_explain": {"code": "//@version=5\nindicator('t')\nplot(close)"},
        "pine_get_errors": {"code": "//@version=5\nindicator('t')\nplot(close)"},
        "deep_research": {"ticker": t, "question": "quick tape check"},
        # chart family (excluded by default)
        "chart_tv": {"ticker": t, "timeframe": "D"},
        "chart_quick": {"ticker": t, "timeframe": "D"},
        "tv_levels": {"ticker": t, "timeframe": "D"},
        "get_chart_history": {"ticker": t},
        "market_heatmap": {"theme": "sectors"},
        "list_heatmap_themes": {},
    }
    return table.get(name, {"ticker": t} if "ticker" in name else {})


def _clear_caches() -> None:
    try:
        from src.agent.tool_cache import get_l2_cache, get_shared_cache

        get_shared_cache().clear()
        try:
            l2 = get_l2_cache()
            conn = l2._conn()  # noqa: SLF001
            try:
                conn.execute("DELETE FROM tool_cache")
                conn.commit()
            finally:
                conn.close()
        except Exception:
            pass
    except Exception:
        pass
    try:
        from src.analysis import toolkit as tk

        if hasattr(tk, "clear_history_cache"):
            tk.clear_history_cache()
        elif hasattr(tk, "_HIST_CACHE"):
            tk._HIST_CACHE.clear()  # type: ignore[attr-defined]
        if hasattr(tk, "_INFO_CACHE"):
            tk._INFO_CACHE.clear()  # type: ignore[attr-defined]
    except Exception:
        pass
    try:
        from src.agent import ticker_lookup as tl

        if hasattr(tl, "_CACHE"):
            tl._CACHE.clear()
    except Exception:
        pass


def _ok(name: str, result: dict[str, Any]) -> tuple[bool, str | None]:
    if not isinstance(result, dict):
        return False, "non-dict"
    err = result.get("error")
    if err:
        return False, str(err)[:200]
    val = result.get("value") if "value" in result else result
    if isinstance(val, dict) and val.get("error"):
        return False, str(val.get("error"))[:200]
    return True, None


def _fingerprint(result: dict[str, Any]) -> dict[str, Any]:
    """Stable accuracy fingerprint (not full payload)."""
    val = result.get("value") if isinstance(result.get("value"), dict) else result
    if not isinstance(val, dict):
        return {"type": type(val).__name__}
    keys = sorted(val.keys())[:24]
    fp: dict[str, Any] = {"keys": keys}
    for k in (
        "ticker",
        "current_price",
        "price",
        "change_pct",
        "chase_risk",
        "source_count",
        "count",
        "cik",
        "listed",
        "definition",
        "ok",
        "shares",
        "market_regime",
        "vix_level",
    ):
        if k in val and val[k] is not None:
            v = val[k]
            if isinstance(v, float):
                fp[k] = round(v, 4)
            elif isinstance(v, (str, int, bool)):
                fp[k] = v
    # Nested packs
    if "sections" in val and isinstance(val["sections"], dict):
        fp["section_names"] = sorted(val["sections"].keys())
        fp["sections_ok"] = sum(
            1
            for s in val["sections"].values()
            if isinstance(s, dict) and not s.get("error")
        )
    if "parts" in val and isinstance(val["parts"], dict):
        fp["part_names"] = sorted(val["parts"].keys())
        fp["parts_ok"] = sum(
            1
            for s in val["parts"].values()
            if isinstance(s, dict) and not s.get("error")
        )
    if "filings" in val and isinstance(val["filings"], list):
        fp["filings_n"] = len(val["filings"])
    if "ohlcv" in val and isinstance(val["ohlcv"], dict):
        p = val["ohlcv"].get("current_price")
        if p is not None:
            fp["ohlcv_price"] = round(float(p), 4) if isinstance(p, (int, float)) else p
    return fp


def bench_one(reg, name: str, args: dict[str, Any], *, cold: bool) -> dict[str, Any]:
    if cold:
        _clear_caches()
    t0 = time.perf_counter()
    try:
        result = reg.call(name, args, is_owner=True)
    except Exception as e:
        ms = (time.perf_counter() - t0) * 1000.0
        return {
            "tool": name,
            "ms": round(ms, 2),
            "ok": False,
            "error": f"{type(e).__name__}: {e}",
            "args": args,
        }
    ms = (time.perf_counter() - t0) * 1000.0
    ok, err = _ok(name, result)
    return {
        "tool": name,
        "ms": round(ms, 2),
        "ok": ok,
        "error": err,
        "args": args,
        "fp": _fingerprint(result) if isinstance(result, dict) else {},
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticker", default="SPY")
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--cold", action="store_true", help="Clear L1/L2/hist before each tool")
    ap.add_argument("--exclude-charts", action="store_true", default=True)
    ap.add_argument("--include-charts", action="store_true")
    ap.add_argument("--include-heavy", action="store_true")
    ap.add_argument("--only", default="", help="comma-separated tool names")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--timeout-hint", type=float, default=120.0)
    args = ap.parse_args()

    # Prefer secrets dir if present (local Windows + CT layout)
    secrets = Path.home() / ".secrets"
    if secrets.is_dir() and not os.environ.get("FINBOT_SECRETS_DIR"):
        os.environ.setdefault("FINBOT_SECRETS_DIR", str(secrets))

    from src.agent.tools.registry import ToolRegistry

    reg = ToolRegistry()
    names = reg.names(is_owner=True)

    if args.only.strip():
        only = {x.strip() for x in args.only.split(",") if x.strip()}
        names = [n for n in names if n in only]
    else:
        skip = set()
        if args.exclude_charts and not args.include_charts:
            skip |= CHART_TOOLS
        if not args.include_heavy:
            skip |= HEAVY_DEFAULT_SKIP
        names = [n for n in names if n not in skip]

    suite: dict[str, Any] = {
        "label": "bench_all_tools",
        "ticker": args.ticker,
        "cold": args.cold,
        "runs": args.runs,
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tools": names,
        "results": [],
        "env": {
            "FINBOT_CACHE_ENABLED": os.environ.get("FINBOT_CACHE_ENABLED", "1"),
            "FINBOT_DOSSIER_PARALLEL": os.environ.get("FINBOT_DOSSIER_PARALLEL", "1"),
            "FINBOT_YF_HIST_CACHE": os.environ.get("FINBOT_YF_HIST_CACHE", "1"),
            "FINBOT_MACRO_BATCH": os.environ.get("FINBOT_MACRO_BATCH", "1"),
        },
    }

    print(f"bench {len(names)} tools ticker={args.ticker} cold={args.cold} runs={args.runs}")
    for run_i in range(args.runs):
        run_rows = []
        for name in names:
            call_args = _default_args(name, args.ticker)
            row = bench_one(reg, name, call_args, cold=args.cold)
            run_rows.append(row)
            status = "OK" if row["ok"] else "FAIL"
            print(f"  [{run_i+1}] {row['ms']:8.1f}ms  {status:4}  {name}  {row.get('error') or ''}")
            sys.stdout.flush()
        suite["results"].append({"run": run_i + 1, "rows": run_rows})

    # Summary: median ms per tool
    by_tool: dict[str, list[float]] = {}
    ok_map: dict[str, list[bool]] = {}
    for run in suite["results"]:
        for row in run["rows"]:
            by_tool.setdefault(row["tool"], []).append(row["ms"])
            ok_map.setdefault(row["tool"], []).append(bool(row["ok"]))

    def med(xs: list[float]) -> float:
        s = sorted(xs)
        return s[len(s) // 2]

    ranking = sorted(
        (
            {
                "tool": t,
                "median_ms": round(med(ms), 2),
                "min_ms": round(min(ms), 2),
                "max_ms": round(max(ms), 2),
                "ok_rate": round(sum(ok_map[t]) / max(1, len(ok_map[t])), 2),
            }
            for t, ms in by_tool.items()
        ),
        key=lambda r: -r["median_ms"],
    )
    suite["ranking"] = ranking
    print("\n=== SLOWEST (median ms) ===")
    for r in ranking[:25]:
        print(f"  {r['median_ms']:8.1f}ms  ok={r['ok_rate']}  {r['tool']}")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(suite, indent=2), encoding="utf-8")
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
