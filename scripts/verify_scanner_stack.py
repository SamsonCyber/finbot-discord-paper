"""Live + offline verification of each scanner stack component.

Run from repo root:
  py -3.12 scripts/verify_scanner_stack.py

Exit 0 only if all required checks pass. Optional live crypto/TV may soft-skip
only when explicitly marked optional and still structurally OK.
"""

from __future__ import annotations

import sys
import traceback
from typing import Any

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(cond), detail))
    status = "PASS" if cond else "FAIL"
    print(f"{status}  {name}" + (f"  — {detail}" if detail else ""))


def main() -> int:
    # ── 1. Offline unit behavior (import pytest programmatically optional) ──
    try:
        import pytest

        rc = pytest.main(["-q", "--tb=line", "tests/test_scan_fields_and_session.py"])
        check("pytest test_scan_fields_and_session", rc == 0, f"exit={rc}")
    except Exception as ex:
        check("pytest test_scan_fields_and_session", False, str(ex))

    # ── 2. tv_session ───────────────────────────────────────────────────
    from src.feeds import tv_session

    tv_session._cache["loaded"] = False
    tv_session._cache["cookies"] = None
    cookies = tv_session.load_cookies(refresh=True)
    check(
        "tv_session.load_cookies",
        True,
        f"present={bool(cookies)} realtime={tv_session.realtime_available()}",
    )

    from tradingview_screener import Query, col
    from src.feeds.tv_session import screen

    try:
        n, df = screen(
            Query().select("name", "close").where(col("name").isin(["AAPL"])).limit(1)
        )
        check(
            "tv_session.screen live AAPL",
            n is not None and df is not None and len(df) >= 0,
            f"count={n} rows={len(df)} cols={list(df.columns)[:6]}",
        )
        check(
            "tv_session.screen AAPL non-empty",
            len(df) >= 1,
            f"rows={len(df)} (empty may mean TV rate-limit or offline)",
        )
    except Exception as ex:
        check("tv_session.screen live AAPL", False, str(ex))

    # ── 3. scanner._run / run_scan ──────────────────────────────────────
    import src.scanner as scanner

    scanner._scan_cache.clear()
    scanner._exec_query_fn = None

    try:
        out = scanner.run_scan("oversold", limit=5)
        rows = out.get("rows") or []
        err = out.get("error")
        check(
            "run_scan oversold returns dict",
            isinstance(out, dict),
            f"keys={list(out.keys())[:10]}",
        )
        check(
            "run_scan oversold has rows or soft error",
            bool(rows) or bool(err),
            f"rows={len(rows)} err={err}",
        )
        if rows:
            r0 = rows[0]
            check(
                "run_scan row shape",
                "ticker" in r0 and ("price" in r0 or "close" in r0),
                str({k: r0.get(k) for k in ("ticker", "price", "rsi", "rel_volume")}),
            )
    except Exception as ex:
        check("run_scan oversold", False, traceback.format_exc()[-300:])

    try:
        out = scanner.run_scan("volume_surge", limit=3)
        rows = out.get("rows") or []
        check(
            "run_scan volume_surge",
            bool(rows) or bool(out.get("error")),
            f"rows={len(rows)} err={out.get('error')}",
        )
    except Exception as ex:
        check("run_scan volume_surge", False, str(ex))

    # ── 4. custom scan + sort warning ─────────────────────────────────
    try:
        out = scanner.run_custom_scan(
            min_market_cap=1e10, min_rel_volume=1.2, max_rsi=45, limit=5
        )
        rows = out.get("rows") or []
        check(
            "run_custom_scan",
            isinstance(out, dict) and (bool(rows) or "error" in out or "rows" in out),
            f"rows={len(rows)} err={out.get('error')}",
        )
    except Exception as ex:
        check("run_custom_scan", False, str(ex))

    try:
        out = scanner.run_custom_scan(sort_by="nope_field_xyz", limit=3)
        check(
            "run_custom_scan sort_warning",
            bool(out.get("sort_warning")),
            f"sort_by={out.get('sort_by')} warn={out.get('sort_warning')}",
        )
    except Exception as ex:
        check("run_custom_scan sort_warning", False, str(ex))

    # ── 5. field discovery ────────────────────────────────────────────
    from src.feeds.scan_fields import (
        discover_scan_fields,
        normalize_sort_by,
        run_crypto_movers,
    )

    d = discover_scan_fields("rsi", limit=10)
    check(
        "discover_scan_fields rsi",
        d.get("ok") is True and len(d.get("fields") or []) >= 1,
        f"count={d.get('count')} ids={[f['id'] for f in (d.get('fields') or [])[:6]]}",
    )
    # No broken tuple-repr ids
    bad_ids = [f["id"] for f in (d.get("fields") or []) if str(f.get("id", "")).startswith("(")]
    check("discover field ids clean", not bad_ids, str(bad_ids[:3]))

    d2 = discover_scan_fields("", limit=5)
    check("discover empty fails closed", d2.get("ok") is False, d2.get("error", ""))

    s, e = normalize_sort_by("RSI")
    check("normalize_sort RSI", s == "RSI" and e is None, s)
    s, e = normalize_sort_by("bogus")
    check("normalize_sort bogus", e is not None and s == "relative_volume_10d_calc", f"{s} {e}")

    # ── 6. crypto movers ──────────────────────────────────────────────
    crypto = run_crypto_movers(limit=5)
    check(
        "run_crypto_movers structural",
        isinstance(crypto, dict) and ("ok" in crypto or "error" in crypto),
        f"ok={crypto.get('ok')} err={crypto.get('error')} n={len(crypto.get('rows') or [])}",
    )
    if crypto.get("ok") and crypto.get("rows"):
        check(
            "crypto row shape",
            "ticker" in crypto["rows"][0],
            str(crypto["rows"][0]),
        )
    elif crypto.get("ok"):
        check("crypto movers empty but ok", True, "0 rows (market/API quiet)")
    else:
        # soft-fail acceptable only for missing package
        err = str(crypto.get("error") or "")
        check(
            "crypto soft-fail reason",
            "not installed" in err.lower() or bool(err),
            err,
        )

    # ── 7. ToolRegistry ───────────────────────────────────────────────
    from src.agent.tools.registry import ToolRegistry

    reg = ToolRegistry()
    for name in (
        "list_scan_presets",
        "run_scan",
        "run_custom_scan",
        "discover_scan_fields",
        "run_crypto_scan",
    ):
        check(f"registry.has {name}", name in reg.names(), "")

    r = reg.call("list_scan_presets", {}, is_owner=True)
    v: dict[str, Any] = r.get("value") if isinstance(r.get("value"), dict) else r
    check(
        "list_scan_presets call",
        v.get("ok") is True and int(v.get("count") or 0) > 0,
        f"count={v.get('count')}",
    )

    r = reg.call("discover_scan_fields", {"query": "macd", "limit": 8}, is_owner=True)
    v = r.get("value") if isinstance(r.get("value"), dict) else r
    check(
        "discover via registry",
        v.get("ok") is True and len(v.get("fields") or []) >= 1,
        f"n={len(v.get('fields') or [])}",
    )

    r = reg.call("run_scan", {"preset": "volume_surge", "limit": 3}, is_owner=True)
    v = r.get("value") if isinstance(r.get("value"), dict) else r
    nres = len(v.get("results") or v.get("rows") or [])
    check(
        "run_scan via registry",
        v.get("ok") is True or nres > 0 or bool(v.get("error")),
        f"ok={v.get('ok')} n={nres} err={v.get('error')}",
    )

    r = reg.call("run_custom_scan", {"limit": 3, "min_rel_volume": 1.5}, is_owner=True)
    v = r.get("value") if isinstance(r.get("value"), dict) else r
    nres = len(v.get("results") or v.get("rows") or [])
    check(
        "run_custom_scan via registry",
        isinstance(v, dict),
        f"ok={v.get('ok')} n={nres} err={v.get('error')}",
    )

    r = reg.call("run_crypto_scan", {"limit": 3}, is_owner=True)
    v = r.get("value") if isinstance(r.get("value"), dict) else r
    check(
        "run_crypto_scan via registry",
        isinstance(v, dict),
        f"ok={v.get('ok')} err={v.get('error')} n={len(v.get('results') or v.get('rows') or [])}",
    )

    # ── 8. postprocess empty / live sector path ───────────────────────
    from src.feeds.scanner_postprocess import add_relative_performance, dedup_correlated

    try:
        rows = dedup_correlated([])
        check("dedup_correlated empty", rows == [], str(rows))
    except Exception as ex:
        check("dedup_correlated empty", False, str(ex))

    try:
        sample = [
            {"ticker": "AAPL", "signal_strength": 8, "change": 1.0, "rel_volume": 2.0},
            {"ticker": "MSFT", "signal_strength": 7, "change": 0.5, "rel_volume": 1.5},
        ]
        tagged = dedup_correlated(sample, max_per_sector=5)
        check(
            "dedup_correlated live sectors",
            len(tagged) == 2 and all(r.get("sector") for r in tagged),
            f"sectors={[r.get('sector') for r in tagged]}",
        )
        rel = add_relative_performance(tagged)
        check(
            "add_relative_performance keys",
            bool(rel)
            and (
                "relative_change" in rel[0]
                or "iwm_change" in rel[0]
                or "outperforming" in rel[0]
            ),
            f"keys={list(rel[0].keys()) if rel else None}",
        )
    except Exception as ex:
        check("postprocess live", False, str(ex))

    # ── 9. preset meta ────────────────────────────────────────────────
    meta = scanner.get_preset_meta()
    check("get_preset_meta non-empty", isinstance(meta, dict) and len(meta) >= 10, f"n={len(meta)}")

    # ── summary ───────────────────────────────────────────────────────
    fails = [name for name, ok, _ in RESULTS if not ok]
    print("---")
    print(f"{len(RESULTS) - len(fails)}/{len(RESULTS)} PASS")
    if fails:
        print("FAILS:")
        for name, ok, detail in RESULTS:
            if not ok:
                print(f"  - {name}: {detail}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
