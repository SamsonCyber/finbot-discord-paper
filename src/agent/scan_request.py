"""Infer which screener to run from user text (SCAN path).

Used by agent loop prefetch so market screens execute on normal SCAN turns
instead of waiting for the model to optionally call run_scan.
"""

from __future__ import annotations

import re
from typing import Any

# Freestyle phrase → equity preset id (keep aligned with MarketToolsMixin._SCAN_ALIASES)
_ALIAS_PHRASES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bvolume\s*surge\b|\bunusual\s+volume\b|\bhigh\s+rvol\b|\brvol\b", re.I), "volume_surge"),
    (re.compile(r"\boversold\b", re.I), "oversold"),
    (re.compile(r"\boverbought\b", re.I), "overbought"),
    (re.compile(r"\bgolden\s+cross\b", re.I), "golden_cross"),
    (re.compile(r"\bdeath\s+cross\b", re.I), "death_cross"),
    (re.compile(r"\bshort\s+squeeze\b|\bsqueeze\s+candidates\b", re.I), "short_squeeze"),
    (re.compile(r"\bbig\s+movers?\s+down\b|\blosers?\b|\bmovers?\s+down\b", re.I), "big_movers_down"),
    (re.compile(r"\bbig\s+movers?\b|\bgainers?\b|\bmovers?\s+up\b|\btop\s+gainers?\b", re.I), "big_movers_up"),
    (re.compile(r"\bwhat'?s\s+moving\b|\bwhat'?s\s+surging\b", re.I), "big_movers_up"),
    (re.compile(r"\bgap\s*downs?\b", re.I), "gap_down"),
    (re.compile(r"\bgap\s*ups?\b|\bgappers?\b", re.I), "gap_up"),
    (re.compile(r"\bdark\s+accum|\bstealth\b", re.I), "dark_accumulation"),
    (re.compile(r"\bsweep\b", re.I), "sweep_candidates"),
    (re.compile(r"\bsc[_\s-]?breakout\b|\bbreakouts?\b", re.I), "sc_breakout"),
    (re.compile(r"\bsc[_\s-]?squeeze\b|\bcoiling\b|\bcoil\b", re.I), "coiling"),
    (re.compile(r"\bbasing\b|\bbase\s+building\b", re.I), "basing"),
    (re.compile(r"\bqullamaggie\b|\bqulla\b", re.I), "qullamaggie"),
    (re.compile(r"\bpullback\b|\b8w\b", re.I), "pullback_8w"),
    (re.compile(r"\bmomentum\b", re.I), "momentum"),
    (re.compile(r"\bvolatility\s+spike\b", re.I), "volatility_spike"),
    (re.compile(r"\bunusual\s+activity\b", re.I), "unusual_activity"),
    (re.compile(r"\bmacro\s+watch", re.I), "macro_watchlist"),
    (re.compile(r"\bfactor\s+value\b|\bvalue\s+factor\b", re.I), "factor_value"),
    (re.compile(r"\bfactor\s+quality\b|\bquality\s+factor\b", re.I), "factor_quality"),
    (re.compile(r"\bmulti[-\s]?factor\b|\bcomposite\b", re.I), "factor_composite"),
]

_CRYPTO_RE = re.compile(
    r"\b("
    r"crypto|cryptos|altcoins?|alt\s*coin|defi|"
    r"bitcoin|btc|ethereum|eth|"
    r"coin\s+movers?|crypto\s+movers?|crypto\s+scan|scan\s+crypto"
    r")\b",
    re.I,
)

_DEFAULT_EQUITY_PRESET = "volume_surge"
_DEFAULT_LIMIT = 12


def infer_scan_request(text: str) -> dict[str, Any]:
    """
    Map user text → scan request.

    Returns:
      mode: "crypto" | "equity"
      preset: equity preset id (ignored for crypto)
      limit: row cap for agent display
      reason: short why this preset was chosen
    """
    raw = (text or "").strip()
    if _CRYPTO_RE.search(raw):
        return {
            "mode": "crypto",
            "preset": "crypto_movers",
            "limit": _DEFAULT_LIMIT,
            "reason": "crypto keyword",
        }

    for pat, preset in _ALIAS_PHRASES:
        if pat.search(raw):
            return {
                "mode": "equity",
                "preset": preset,
                "limit": _DEFAULT_LIMIT,
                "reason": f"matched {preset}",
            }

    # Bare "scan" / "run a scan" / generic screen
    return {
        "mode": "equity",
        "preset": _DEFAULT_EQUITY_PRESET,
        "limit": _DEFAULT_LIMIT,
        "reason": "default volume_surge",
    }


def format_scan_prefetch_block(
    *,
    mode: str,
    preset: str,
    tool_name: str,
    payload: dict[str, Any],
    limit: int = 12,
) -> str:
    """Build a data-plane ground block for the model after a forced scan."""
    rows = payload.get("results") or payload.get("rows") or []
    if not isinstance(rows, list):
        rows = []
    lines: list[str] = []
    for row in rows[: max(1, limit)]:
        if not isinstance(row, dict):
            continue
        t = row.get("ticker") or row.get("name") or "?"
        px = row.get("price") if row.get("price") is not None else row.get("close")
        chg = row.get("change")
        rvol = row.get("rel_volume")
        rsi = row.get("rsi")
        bits = [str(t)]
        if px is not None:
            bits.append(f"px={px}")
        if chg is not None:
            bits.append(f"chg={chg}")
        if rvol is not None:
            bits.append(f"rvol={rvol}")
        if rsi is not None:
            bits.append(f"rsi={rsi}")
        lines.append("- " + " ".join(bits))

    err = payload.get("error")
    ok = payload.get("ok")
    head = (
        "[SCAN PREFETCH — tool result, data plane]\n"
        f"{tool_name} already ran (mode={mode} preset={preset}). "
        "Answer with these hits (price/change/RVOL/RSI). "
        "Do NOT invent tickers. Do NOT dump tool plumbing names. "
        "Optionally chart or dossier 1-2 best names if useful.\n"
        f"ok={ok} total={payload.get('total_matches') or payload.get('returned') or len(rows)} "
        f"returned={len(rows)}"
    )
    if err:
        head += f" error={err}"
    body = "\n".join(lines) if lines else "(no rows — say screen empty or soft-failed)"
    return head + "\n" + body
