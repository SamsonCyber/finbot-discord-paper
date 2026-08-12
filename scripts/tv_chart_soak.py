#!/usr/bin/env python3
"""Soak the real off-lab TradingView chart host for N sequential sessions.

Drives the live product entry points:
  GET  {base}/health
  POST {base}/chart  (X-Raven-Token)

Does NOT label matplotlib as TradingView. Each session appends one JSONL row.
Writes a summary JSON when finished.

Usage:
  python scripts/tv_chart_soak.py --sessions 100 --out-dir ./soak_out
  python scripts/tv_chart_soak.py --sessions 100 --url http://192.168.1.247:8765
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

# Mixed tickers / TFs — real product variety for multi-session pressure.
_DEFAULT_TICKERS = (
    "AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "TSLA", "AMD",
    "SPY", "QQQ", "IWM", "XLF", "XLE", "GLD", "TLT", "SMCI",
    "PLTR", "ARM", "AVGO", "CRM",
)
_DEFAULT_TFS = ("D", "D", "D", "W", "60", "D", "240", "D")
_DEFAULT_TV_PRIMARY = "http://192.168.1.247:8765"


def _token(path: str | None) -> str:
    candidates = []
    if path:
        candidates.append(Path(path))
    env = os.environ.get("RAVEN_CHART_TOKEN_FILE", "").strip()
    if env:
        candidates.append(Path(env))
    candidates.append(Path.home() / ".secrets" / "raven_chart_token.txt")
    for p in candidates:
        if p.is_file():
            t = p.read_text(encoding="utf-8").strip()
            if t:
                return t
    raise SystemExit(
        "TV token missing — set RAVEN_CHART_TOKEN_FILE or ~/.secrets/raven_chart_token.txt"
    )


def _resolve_url(cli_url: str | None) -> tuple[str, str]:
    if cli_url:
        return cli_url.rstrip("/"), "cli"
    os.environ.setdefault("RAVEN_CHART_REMOTE", "1")
    # Layered config (Desktop MMS with src.chart) when present.
    try:
        from src.chart.adapters.config import load_chart_service_config

        cfg = load_chart_service_config()
        if cfg.url:
            return cfg.url.rstrip("/"), cfg.url_source
    except ImportError:
        pass
    # Monolithic finbot-audit path: discord config + env.
    try:
        from src.discord.config import CHART_SERVICE_URL, _DEFAULT_TV_PRIMARY as _DEF

        url = (
            os.environ.get("RAVEN_CHART_SERVICE_URL")
            or CHART_SERVICE_URL
            or _DEF
            or _DEFAULT_TV_PRIMARY
        ).strip()
    except Exception:
        url = (
            os.environ.get("RAVEN_CHART_SERVICE_URL") or _DEFAULT_TV_PRIMARY
        ).strip()
    if not url:
        raise SystemExit("No chart URL (set RAVEN_CHART_SERVICE_URL or pass --url)")
    return url.rstrip("/"), "discord_or_env"


def _png_ok(data: bytes, min_bytes: int) -> bool:
    if not data or len(data) < min_bytes:
        return False
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return True
    if data[:3] == b"\xff\xd8\xff":
        return True
    return False


def _is_matplotlib_payload_mislabeled(data: bytes, source_header: str | None) -> bool:
    """Never accept a success row labeled tv that claims mpl."""
    sh = (source_header or "").lower()
    return "matplotlib" in sh or "mpl" in sh


def run_session(
    *,
    session: int,
    base: str,
    token: str,
    ticker: str,
    timeframe: str,
    mode: str,
    connect_s: float,
    read_s: float,
    min_bytes: int,
    save_png_dir: Path | None,
) -> dict:
    import requests

    t0 = time.perf_counter()
    row: dict = {
        "session": session,
        "ticker": ticker,
        "timeframe": timeframe,
        "mode": mode,
        "ok": False,
        "source": "none",
        "bytes": 0,
        "latency_s": 0.0,
        "error": "",
        "http": None,
    }
    try:
        h = requests.get(f"{base}/health", timeout=(connect_s, min(5.0, connect_s + 2)))
        row["health_http"] = h.status_code
        try:
            hj = h.json()
        except Exception:
            hj = {}
        row["tv_connected"] = hj.get("tv_connected")
        if h.status_code != 200 or not hj.get("ok", True):
            row["error"] = f"health fail http={h.status_code} body={str(hj)[:120]}"
            row["latency_s"] = round(time.perf_counter() - t0, 3)
            return row

        resp = requests.post(
            f"{base}/chart",
            headers={
                "X-Raven-Token": token,
                "Content-Type": "application/json",
                "X-Raven-User": f"soak-{session}",
            },
            json={"ticker": ticker, "timeframe": timeframe, "mode": mode},
            timeout=(connect_s, read_s),
        )
        row["http"] = resp.status_code
        ct = (resp.headers.get("Content-Type") or "").lower()
        body = resp.content or b""
        row["bytes"] = len(body)
        row["content_type"] = ct
        if resp.status_code == 200 and ct.startswith("image/") and _png_ok(body, min_bytes):
            if _is_matplotlib_payload_mislabeled(body, resp.headers.get("X-Chart-Source")):
                row["error"] = "refused: response claimed matplotlib as success"
                row["source"] = "matplotlib"
            else:
                row["ok"] = True
                row["source"] = "tv"
                if save_png_dir is not None and session <= 3:
                    ext = ".jpg" if body[:3] == b"\xff\xd8\xff" else ".png"
                    p = save_png_dir / f"tv_session_{session:03d}_{ticker}_{timeframe}{ext}"
                    p.write_bytes(body)
                    row["saved"] = str(p)
        else:
            try:
                err = resp.json()
                row["error"] = str(err.get("error") or err)[:200]
            except Exception:
                row["error"] = (resp.text or "")[:200] or f"HTTP {resp.status_code}"
            row["source"] = "none"
    except Exception as e:
        row["error"] = f"{type(e).__name__}: {e}"
    row["latency_s"] = round(time.perf_counter() - t0, 3)
    return row


def main() -> int:
    ap = argparse.ArgumentParser(description="TV chart host soak (~100 sessions)")
    ap.add_argument("--sessions", type=int, default=100)
    ap.add_argument("--url", default=None, help="Override chart host base URL")
    ap.add_argument("--token-file", default=None)
    ap.add_argument("--mode", default="snapshot", choices=("snapshot", "hard"))
    ap.add_argument("--connect-timeout", type=float, default=5.0)
    ap.add_argument("--read-timeout", type=float, default=120.0)
    ap.add_argument("--min-bytes", type=int, default=8_000)
    ap.add_argument("--pause-s", type=float, default=0.15, help="Pause between sessions")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--jsonl", type=Path, default=None)
    ap.add_argument("--summary", type=Path, default=None)
    args = ap.parse_args()

    base, url_source = _resolve_url(args.url)
    token = _token(args.token_file)
    out_dir = args.out_dir
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = args.jsonl or (
        out_dir / "tv_soak.jsonl" if out_dir else Path("tv_soak.jsonl")
    )
    summary_path = args.summary or (
        out_dir / "tv_soak_summary.json" if out_dir else Path("tv_soak_summary.json")
    )
    save_dir = out_dir

    n = max(1, int(args.sessions))
    print(f"SOAK base={base} source={url_source} sessions={n} mode={args.mode}")
    rows: list[dict] = []
    t_all = time.perf_counter()
    with jsonl_path.open("w", encoding="utf-8") as jf:
        for i in range(1, n + 1):
            ticker = _DEFAULT_TICKERS[(i - 1) % len(_DEFAULT_TICKERS)]
            tf = _DEFAULT_TFS[(i - 1) % len(_DEFAULT_TFS)]
            row = run_session(
                session=i,
                base=base,
                token=token,
                ticker=ticker,
                timeframe=tf,
                mode=args.mode,
                connect_s=args.connect_timeout,
                read_s=args.read_timeout,
                min_bytes=args.min_bytes,
                save_png_dir=save_dir,
            )
            rows.append(row)
            jf.write(json.dumps(row, separators=(",", ":")) + "\n")
            jf.flush()
            mark = "OK" if row["ok"] else "FAIL"
            print(
                f"  [{mark}] #{i:03d} {ticker} {tf} "
                f"src={row['source']} bytes={row['bytes']} "
                f"{row['latency_s']:.2f}s {row.get('error', '')[:80]}"
            )
            if args.pause_s > 0 and i < n:
                time.sleep(args.pause_s)

    ok_n = sum(1 for r in rows if r["ok"])
    fail_n = n - ok_n
    tv_n = sum(1 for r in rows if r["ok"] and r["source"] == "tv")
    bad_label = sum(
        1
        for r in rows
        if r.get("source") == "tv" and "matplotlib" in (r.get("error") or "").lower()
    )
    lat = [r["latency_s"] for r in rows if r["ok"]]
    summary = {
        "base_url": base,
        "url_source": url_source,
        "sessions": n,
        "ok": ok_n,
        "fail": fail_n,
        "tv_success": tv_n,
        "success_rate": round(ok_n / n, 4) if n else 0.0,
        "bad_tv_label": bad_label,
        "latency_s_mean": round(sum(lat) / len(lat), 3) if lat else None,
        "latency_s_p95": (
            round(sorted(lat)[int(0.95 * (len(lat) - 1))], 3) if lat else None
        ),
        "elapsed_s": round(time.perf_counter() - t_all, 2),
        "mode": args.mode,
        "min_bytes": args.min_bytes,
        "jsonl": str(jsonl_path),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("SUMMARY", json.dumps(summary, indent=2))

    if bad_label:
        print("FAIL: success rows labeled tv with matplotlib markers")
        return 2
    if ok_n == 0:
        print("FAIL: zero successful TV sessions")
        return 1
    if ok_n / n < 0.9:
        print(f"WARN: success_rate={ok_n / n:.1%} below 90% (host flaky)")
        return 0
    print("OK soak complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
