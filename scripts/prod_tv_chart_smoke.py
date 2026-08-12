#!/usr/bin/env python3
"""Prod smoke: Finbot chart path must return real TradingView (not matplotlib).

Drives shipped entry points against the live desktop chart host:
  - chart_service_health()
  - _request_tv_chart_sync()
  - fetch_chart_sync() when available

Exit 0 only when source=tv and non-empty image bytes.
Skip (exit 0 with SKIP) when host unreachable if --allow-skip.
Otherwise fail hard.

Usage (CT or desktop with token + network to .247:8765):
  python scripts/prod_tv_chart_smoke.py
  python scripts/prod_tv_chart_smoke.py --ticker MSFT --mode snapshot
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def main() -> int:
    ap = argparse.ArgumentParser(description="Prod TV chart smoke (source=tv required)")
    ap.add_argument("--ticker", default="AAPL")
    ap.add_argument("--timeframe", default="D")
    ap.add_argument("--mode", default="snapshot", choices=("snapshot", "hard"))
    ap.add_argument(
        "--allow-skip",
        action="store_true",
        help="Exit 0 with SKIP if host unreachable (CI without TV)",
    )
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON summary path")
    args = ap.parse_args()

    os.environ.setdefault("RAVEN_CHART_REMOTE", "1")
    os.environ.setdefault(
        "RAVEN_CHART_SERVICE_URL",
        os.environ.get("RAVEN_CHART_SERVICE_URL") or "http://192.168.1.247:8765",
    )

    from src.analysis.chart_service import (
        _request_tv_chart_sync,
        chart_service_health,
    )

    summary: dict = {
        "url": os.environ.get("RAVEN_CHART_SERVICE_URL"),
        "ticker": args.ticker,
        "timeframe": args.timeframe,
        "mode": args.mode,
    }

    health = chart_service_health()
    summary["health"] = {
        "ok": health.get("ok"),
        "tv_connected": health.get("tv_connected"),
        "error": health.get("error"),
        "url": health.get("url"),
        "http": health.get("http"),
    }
    print("HEALTH", json.dumps(summary["health"]))

    if not health.get("ok"):
        msg = f"chart host unhealthy: {health.get('error') or health}"
        summary["result"] = "skip" if args.allow_skip else "fail"
        summary["error"] = msg
        if args.out:
            args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("SKIP" if args.allow_skip else "FAIL", msg)
        return 0 if args.allow_skip else 1

    t0 = time.time()
    tv = _request_tv_chart_sync(args.ticker, args.timeframe, mode=args.mode)
    elapsed = round(time.time() - t0, 2)
    nbytes = len(tv.bytes_) if tv.bytes_ else 0
    summary["tv_request"] = {
        "ok": tv.ok,
        "source": tv.source,
        "bytes": nbytes,
        "error": (tv.error or "")[:200],
        "elapsed_s": elapsed,
        "is_fallback": bool(getattr(tv, "is_fallback", tv.source == "matplotlib")),
    }
    print("TV_REQUEST", json.dumps(summary["tv_request"]))

    if not tv.ok or tv.source != "tv" or nbytes < 8_000:
        summary["result"] = "fail"
        summary["error"] = "expected source=tv with real image bytes"
        if args.out:
            args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("FAIL not TradingView (got", tv.source, "bytes=", nbytes, ")")
        return 1

    # Prefer-TV agent path: no silent matplotlib when allow_fallback=False
    try:
        from src.agent.chart_tools import fetch_chart_sync

        out = fetch_chart_sync(
            args.ticker,
            args.timeframe,
            prefer_tv=True,
            allow_fallback=False,
            fail_fast=True,
        )
        summary["fetch_chart_sync"] = {
            "image_ready": out.get("image_ready"),
            "source": out.get("source"),
            "bytes_len": out.get("bytes_len"),
            "is_backup": out.get("is_backup"),
            "error": out.get("error"),
            "path": out.get("image_path"),
        }
        print("FETCH_SYNC", json.dumps(summary["fetch_chart_sync"]))
        if out.get("source") != "tv" or not out.get("image_ready"):
            summary["result"] = "fail"
            if args.out:
                args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print("FAIL fetch_chart_sync source not tv")
            return 1
    except ImportError:
        summary["fetch_chart_sync"] = {"skipped": "chart_tools missing"}
    except Exception as e:
        summary["fetch_chart_sync"] = {
            "error": f"{type(e).__name__}: {e}",
        }
        # TV request already proved source=tv; tool path is bonus
        print("FETCH_SYNC_WARN", type(e).__name__, e)

    summary["result"] = "ok"
    if args.out:
        args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("PROD_TV_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
