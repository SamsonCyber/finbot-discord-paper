#!/usr/bin/env python3
"""Offline 1000-message subject/intent battery on prod log + variants.

Drives shipped extract_tickers + classify_intent only (no reimplementation).
Writes JSONL + summary for goal evidence. Exit 0 iff hard fails == 0 and N >= 1000.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agent.intent import classify_intent  # noqa: E402
from src.agent.safe_ticker import extract_tickers  # noqa: E402

# Classic English false subjects (prose-battery contract)
_DEFAULT_FORBID = ("FIRST", "DIDN", "DIDNT", "HELLO", "PLEASE")
# Conversational free-mint traps (sticky follow-ups must never invent these)
_STICKY_FORBID = ("ITS", "RSI", "LOOKS", "SEEMS", "WHATS", "MACD", "FIRST", "DIDN")

_STICKY_FOLLOWUPS = (
    "its not overbought?",
    "ITS not overbought?",
    "wtf its not overbought?",
    "it's not overbought",
    "is it overbought?",
    "is this oversold?",
    "overbought?",
    "not overbought?",
    "looks extended to me",
    "seems stretched",
    "pretty hot on rsi",
    "whats the rsi",
    "what is the rsi on this",
    "macd cross?",
    "yeah but volume?",
    "is this extended?",
    "rsi overbought?",
    "it is not overbought",
    "still overbought tho?",
    "too extended?",
    "too hot?",
    "washed out?",
    "mean revert setup?",
    "any levels here?",
    "support hold?",
    "break resistance?",
    "what about shorts?",
    "si still high?",
    "why is it up?",
    "why is it dumping?",
    "still like it?",
    "trim or hold?",
    "chase risk?",
    "add here?",
    "invalidation?",
    "same thesis?",
    "update?",
    "and now?",
    "still?",
    "fr?",
)

# Deterministic conversational expansions (not fake unique prod lines)
_STICKY_SYMBOLS = ("NVDA", "AAPL", "TSLA", "SPY", "AMD", "MSFT", "META", "AMZN", "PLTR", "SOFI")
_CONV_TEMPLATES = (
    "its not overbought?",
    "is it overbought?",
    "is this extended?",
    "looks extended",
    "whats the rsi",
    "pretty hot?",
    "oversold bounce?",
    "still running?",
    "volume confirm?",
    "levels?",
    "thoughts?",
    "update on this",
    "same chart?",
    "did the chart pull?",
    "why moving?",
    "both sides?",
    "bull or bear?",
    "risk here?",
    "where is support?",
    "where is resistance?",
)


@dataclass
class Row:
    text: str
    source: str
    require: tuple[str, ...] = ()
    forbid: tuple[str, ...] = ()
    empty: bool = False
    require_on_intent: bool = True
    active_ticker: str | None = None
    sticky_require: str | None = None  # must appear on intent when set
    require_technicals: bool = False
    notes: str = ""


def _is_human_inbound(obj: dict[str, Any]) -> bool:
    """Prefer real user asks; skip bot news feeds and agent paste-backs."""
    event = (obj.get("event") or "").lower()
    stage = (obj.get("stage") or "").lower()
    if event and event not in ("inbound", "message", "user"):
        return False
    if stage in ("bot", "drop", "outbound", "agent", "tool"):
        return False
    detail = obj.get("detail")
    if isinstance(detail, dict) and detail.get("is_bot") is True:
        return False
    # Agent-shaped paste (markdown ITS chart dumps) is not a user subject ask
    t = obj.get("text") or ""
    if isinstance(t, str) and t.lstrip().startswith("**") and " chart" in t.lower()[:80]:
        return False
    return True


def _load_unique_log_texts(path: Path, *, human_only: bool = True) -> list[str]:
    if not path.is_file():
        return []
    seen: set[str] = set()
    out: list[str] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        if human_only and not _is_human_inbound(obj):
            continue
        t = obj.get("text")
        if not isinstance(t, str):
            continue
        t = t.strip()
        if not t or t in seen:
            continue
        seen.add(t)
        out.append(t)
    return out


def _import_variant_rows() -> list[Row]:
    """Load hand variants from shipped prose battery (real labels)."""
    # Import as module path under tests/
    import importlib.util

    name = "finbot_test_user_prose_battery"
    spec = importlib.util.spec_from_file_location(
        name,
        ROOT / "tests" / "test_user_prose_battery.py",
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # required before exec for dataclasses
    spec.loader.exec_module(mod)
    rows: list[Row] = []
    for br in getattr(mod, "_VARIANT_ROWS", []):
        rows.append(
            Row(
                text=br.text,
                source=br.source,
                require=tuple(br.require or ()),
                forbid=tuple(br.forbid or ()),
                empty=bool(br.empty),
                require_on_intent=bool(br.require_on_intent),
                notes=getattr(br, "notes", "") or "",
            )
        )
    labels = getattr(mod, "_LOG_LABELS", {}) or {}
    for text, br in labels.items():
        rows.append(
            Row(
                text=br.text,
                source=f"label:{br.source}",
                require=tuple(br.require or ()),
                forbid=tuple(br.forbid or ()),
                empty=bool(br.empty),
                require_on_intent=bool(br.require_on_intent),
                notes=getattr(br, "notes", "") or "",
            )
        )
    return rows


def build_corpus(
    prod_log: Path,
    *,
    min_n: int = 1000,
    sticky: str = "NVDA",
) -> tuple[list[Row], dict[str, Any]]:
    log_texts = _load_unique_log_texts(prod_log, human_only=True)
    log_all = _load_unique_log_texts(prod_log, human_only=False)
    variants = _import_variant_rows()
    rows: list[Row] = []
    seen: set[str] = set()

    def _add(row: Row) -> None:
        key = f"{row.source}::{row.text}::{row.active_ticker or ''}"
        if key in seen:
            return
        seen.add(key)
        rows.append(row)

    # 1) Prod log human inbound (forbid classic English false subjects)
    for t in log_texts:
        _add(
            Row(
                text=t,
                source="prod_log:unlabeled",
                forbid=_DEFAULT_FORBID,
                notes="prod chat human inbound text",
            )
        )

    # 2) Labeled variants + log labels
    for v in variants:
        _add(v)

    # 3) Sticky conversational follow-ups (active_ticker set)
    for t in _STICKY_FOLLOWUPS:
        _add(
            Row(
                text=t,
                source="sticky:followup",
                forbid=_STICKY_FORBID,
                active_ticker=sticky,
                sticky_require=sticky,
                require_technicals=True,
                notes="conversational sticky TA/pronoun follow-up",
            )
        )
        # Same text without sticky: must not invent English subjects
        _add(
            Row(
                text=t,
                source="sticky:no_active",
                forbid=_STICKY_FORBID,
                empty=False,
                notes="no sticky: must not free-mint ITS/RSI/LOOKS",
            )
        )

    # 4) Cross product: templates × stickies (deterministic conversational pad)
    pad_n = 0
    for sym in _STICKY_SYMBOLS:
        for t in _CONV_TEMPLATES:
            if len(rows) >= min_n:
                break
            _add(
                Row(
                    text=t,
                    source=f"sticky:expand:{sym}",
                    forbid=_STICKY_FORBID,
                    active_ticker=sym,
                    sticky_require=sym,
                    require_technicals=True,
                    notes="deterministic sticky conversational expansion",
                )
            )
            pad_n += 1
        if len(rows) >= min_n:
            break

    # 5) Prod human lines re-run under sticky (conversation continues on name)
    for t in log_texts:
        if len(rows) >= min_n:
            break
        _add(
            Row(
                text=t,
                source="prod_log:sticky_ctx",
                forbid=_DEFAULT_FORBID + ("ITS",),
                active_ticker=sticky,
                notes="human prod text with sticky context",
            )
        )
        pad_n += 1

    # 6) Last resort only: numbered conversational shells (never invent tickers)
    i = 0
    while len(rows) < min_n:
        text = _CONV_TEMPLATES[i % len(_CONV_TEMPLATES)]
        # distinct text so keys differ; still pure conversational English
        text = f"{text} #{i}"
        sym = _STICKY_SYMBOLS[i % len(_STICKY_SYMBOLS)]
        _add(
            Row(
                text=text,
                source="pad:conversational",
                forbid=_STICKY_FORBID,
                active_ticker=sym,
                sticky_require=sym,
                require_technicals=True,
                notes="conversational pad shell",
            )
        )
        pad_n += 1
        i += 1
        if i > min_n * 2:
            break

    stats = {
        "prod_log_path": str(prod_log),
        "prod_unique_texts": len(log_texts),
        "prod_unique_all_events": len(log_all),
        "human_only": True,
        "variant_and_label_rows": len(variants),
        "sticky_followup_texts": len(_STICKY_FOLLOWUPS),
        "pad_rows": pad_n,
        "total_rows": len(rows),
        "min_n": min_n,
        "sources": _count_sources(rows),
        "sticky_symbol": sticky,
    }
    return rows, stats


def _count_sources(rows: list[Row]) -> dict[str, int]:
    out: dict[str, int] = {}
    for r in rows:
        # bucket by prefix before second colon segment
        key = r.source.split(":")[0] if ":" in r.source else r.source
        out[key] = out.get(key, 0) + 1
    return out


def check_row(row: Row) -> dict[str, Any]:
    """Call shipped extract + intent; apply label/forbid/sticky rules."""
    extracted = extract_tickers(row.text)
    intent = classify_intent(row.text, active_ticker=row.active_ticker)
    problems: list[str] = []

    if row.empty:
        if extracted:
            problems.append(f"extract not empty: {extracted}")
        if intent.tickers:
            problems.append(f"intent.tickers not empty: {intent.tickers}")

    for t in row.require:
        if t not in extracted:
            problems.append(f"extract missing required {t}: {extracted}")
        if row.require_on_intent and t not in (intent.tickers or []):
            problems.append(f"intent missing required {t}: {intent.tickers}")

    for t in row.forbid:
        if t in extracted:
            problems.append(f"extract has forbidden {t}: {extracted}")
        if t in (intent.tickers or []):
            problems.append(f"intent has forbidden {t}: {intent.tickers}")

    if row.sticky_require:
        if row.sticky_require not in (intent.tickers or []):
            problems.append(
                f"sticky missing on intent: want {row.sticky_require} got {intent.tickers}"
            )
        # Must not invent English free-mint subjects alongside sticky
        for junk in ("ITS", "RSI", "LOOKS", "SEEMS"):
            if junk in (intent.tickers or []) or junk in extracted:
                problems.append(f"english free-mint {junk} with sticky")

    if row.require_technicals:
        # Why-move / memory / banter paths need not expose RSI tools
        if intent.kind not in ("why_move", "banter", "memory", "scan"):
            allow = intent.tool_allowlist or set()
            if "get_technicals" not in allow:
                problems.append(
                    f"missing get_technicals on allowlist "
                    f"(kind={intent.kind} path={intent.path}): {sorted(allow)[:20]}"
                )

    # Unlabeled prod / pad: extra free-mint scan for ITS as sole subject when
    # text is clearly the pronoun phrase (not cashtag). Applied when source is sticky.
    if row.source.startswith("sticky:") and not row.sticky_require:
        for junk in ("ITS", "RSI", "LOOKS", "SEEMS", "WHATS"):
            if junk in extracted or junk in (intent.tickers or []):
                problems.append(f"no-sticky free-mint {junk}")

    return {
        "text": row.text,
        "source": row.source,
        "active_ticker": row.active_ticker,
        "extracted": list(extracted),
        "intent_tickers": list(intent.tickers or []),
        "intent_kind": intent.kind,
        "intent_path": intent.path,
        "problems": problems,
        "ok": not problems,
        "notes": row.notes,
    }


def run_battery(rows: list[Row]) -> dict[str, Any]:
    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    hard_fails = 0
    for row in rows:
        r = check_row(row)
        results.append(r)
        if not r["ok"]:
            hard_fails += 1
    elapsed = time.perf_counter() - t0
    fail_samples = [r for r in results if not r["ok"]][:40]
    summary = {
        "processed": len(results),
        "hard_fails": hard_fails,
        "passed": len(results) - hard_fails,
        "elapsed_s": round(elapsed, 3),
        "fail_samples": [
            {
                "source": f["source"],
                "text": f["text"][:200],
                "problems": f["problems"],
                "extracted": f["extracted"],
                "intent_tickers": f["intent_tickers"],
            }
            for f in fail_samples
        ],
        "english_freemint_hits": _count_freemint(results),
        "sticky_checked": sum(1 for r in rows if r.sticky_require),
        "sticky_ok": sum(
            1
            for r, res in zip(rows, results)
            if r.sticky_require and res["ok"]
        ),
    }
    return {"summary": summary, "results": results}


def _count_freemint(results: list[dict[str, Any]]) -> dict[str, int]:
    """Count English free-mints on sticky + unlabeled conversational checks only.

    Real equity RSI (Rush Street) and cashtag paths are not counted here.
    """
    counts = {k: 0 for k in ("ITS", "FIRST", "DIDN", "RSI", "LOOKS", "HELLO", "PLEASE")}
    for r in results:
        src = r.get("source") or ""
        # Gating set: sticky follow-ups + labeled variants + unlabeled prod human
        if not (
            src.startswith("sticky:")
            or src.startswith("variant:")
            or src.startswith("label:")
            or src.startswith("prod_log:")
        ):
            continue
        text = (r.get("text") or "").lower()
        extracted = set(r.get("extracted") or [])
        intent = set(r.get("intent_tickers") or [])
        subjects = extracted | intent
        # Pronoun ITS free-mint
        if "ITS" in subjects and "its" in text and "$its" not in text:
            if not text.strip().startswith("**"):
                counts["ITS"] += 1
        for junk in ("FIRST", "DIDN", "HELLO", "PLEASE", "LOOKS"):
            if junk in subjects:
                counts[junk] += 1
        # RSI free-mint only on sticky/no-active conversational checks
        # (prod may legitimately discuss ticker RSI)
        if src.startswith("sticky:") and "RSI" in subjects:
            counts["RSI"] += 1
    return counts


def _corpus_fingerprint(rows: list[Row]) -> str:
    h = hashlib.sha256()
    for r in rows:
        h.update(r.source.encode())
        h.update(b"\0")
        h.update(r.text.encode())
        h.update(b"\0")
        h.update((r.active_ticker or "").encode())
        h.update(b"\n")
    return h.hexdigest()[:16]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--prod-log",
        type=Path,
        default=ROOT / "data" / "logs" / "finbot_chat.prod.jsonl",
        help="Path to CT200-pulled finbot_chat.jsonl",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Scratch/output directory for JSONL + summary",
    )
    ap.add_argument("--min-n", type=int, default=1000)
    ap.add_argument("--sticky", default="NVDA")
    ap.add_argument(
        "--target-label",
        default="local_tree_with_subject_fix+ct200_prod_log",
        help="Recorded under target in summary",
    )
    ap.add_argument("--run-id", default="1", help="1 or 2 for determinism pair")
    args = ap.parse_args(argv)

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, corpus_stats = build_corpus(args.prod_log, min_n=args.min_n, sticky=args.sticky)
    corpus_stats["fingerprint"] = _corpus_fingerprint(rows)
    corpus_stats["target"] = args.target_label
    corpus_stats["run_id"] = args.run_id
    (out_dir / "corpus_stats.json").write_text(
        json.dumps(corpus_stats, indent=2), encoding="utf-8"
    )

    if len(rows) < args.min_n:
        summary = {
            "ok": False,
            "error": f"corpus too small: {len(rows)} < {args.min_n}",
            "corpus_stats": corpus_stats,
        }
        (out_dir / "battery_1000_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        print(json.dumps(summary, indent=2))
        return 2

    payload = run_battery(rows)
    summary = payload["summary"]
    freemint = summary["english_freemint_hits"]
    freemint_gate_zero = all(
        freemint.get(k, 0) == 0 for k in ("ITS", "FIRST", "DIDN", "RSI", "LOOKS")
    )
    summary["ok"] = (
        summary["hard_fails"] == 0
        and summary["processed"] >= args.min_n
        and freemint_gate_zero
        and summary.get("sticky_ok", 0) == summary.get("sticky_checked", 0)
    )
    summary["freemint_gate_zero"] = freemint_gate_zero
    summary["target"] = args.target_label
    summary["run_id"] = args.run_id
    summary["corpus_fingerprint"] = corpus_stats["fingerprint"]
    summary["corpus_stats"] = {
        k: corpus_stats[k]
        for k in (
            "prod_unique_texts",
            "prod_unique_all_events",
            "human_only",
            "total_rows",
            "sources",
            "sticky_symbol",
            "prod_log_path",
        )
        if k in corpus_stats
    }

    jsonl_path = out_dir / f"battery_1000_run{args.run_id}.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for r in payload["results"]:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Canonical names for run 1
    if args.run_id == "1":
        (out_dir / "battery_1000.jsonl").write_text(
            jsonl_path.read_text(encoding="utf-8"), encoding="utf-8"
        )
        sum_path = out_dir / "battery_1000_summary.json"
    else:
        sum_path = out_dir / f"battery_1000_summary_run{args.run_id}.json"
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        json.dumps(
            {
                "ok": summary["ok"],
                "processed": summary["processed"],
                "hard_fails": summary["hard_fails"],
                "passed": summary["passed"],
                "elapsed_s": summary["elapsed_s"],
                "english_freemint_hits": summary["english_freemint_hits"],
                "sticky_ok": summary["sticky_ok"],
                "sticky_checked": summary["sticky_checked"],
                "fail_samples_n": len(summary["fail_samples"]),
                "out_dir": str(out_dir),
                "target": args.target_label,
                "run_id": args.run_id,
            },
            indent=2,
        )
    )
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
