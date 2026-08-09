"""Simple chart product contract: snapshot intents + durable source labels.

Primary product: single-TF snapshot (not multi-TF LLM analysis).
Sources:
  tv          — TradingView remote capture
  matplotlib  — local yfinance/matplotlib render (never labeled as TV)
  none        — no image

Adapters (Discord !chart simple, agent fetch_chart_sync) use these helpers so
fallback cannot present as a TV success.
"""

from __future__ import annotations

from typing import Any

SOURCE_TV = "tv"
SOURCE_MATPLOTLIB = "matplotlib"
SOURCE_NONE = "none"

_VALID = frozenset({SOURCE_TV, SOURCE_MATPLOTLIB, SOURCE_NONE})


def normalize_source(source: str | None) -> str:
    """Map free-form source strings to the durable contract labels."""
    s = (source or SOURCE_NONE).strip().lower()
    if s in ("tv", "tradingview", "remote"):
        return SOURCE_TV
    if s in (
        "matplotlib",
        "matplotlib_pve",
        "mpl",
        "fallback",
        "yfinance",
        "local",
        "backup",
    ):
        return SOURCE_MATPLOTLIB
    if s in ("none", "", "error", "fail"):
        return SOURCE_NONE
    # Race internals used "mpl" before normalization
    if s == "mpl":
        return SOURCE_MATPLOTLIB
    if s in _VALID:
        return s
    return SOURCE_NONE


def source_display_label(source: str | None) -> str:
    """User-visible tag. Matplotlib never reads as TradingView."""
    s = normalize_source(source)
    if s == SOURCE_TV:
        return "TradingView"
    if s == SOURCE_MATPLOTLIB:
        return "fallback (matplotlib)"
    return "no image"


def is_fallback_source(source: str | None) -> bool:
    return normalize_source(source) == SOURCE_MATPLOTLIB


def is_tv_source(source: str | None) -> bool:
    return normalize_source(source) == SOURCE_TV


def coerce_source_after_fallback(
    source: str | None,
    *,
    is_backup: bool = False,
    used_matplotlib_bytes: bool = False,
) -> str:
    """If we shipped matplotlib bytes or marked backup, never keep source=tv."""
    s = normalize_source(source)
    if is_backup or used_matplotlib_bytes:
        if s == SOURCE_TV:
            return SOURCE_MATPLOTLIB
    return s


def attach_source_fields(
    result: dict[str, Any],
    *,
    is_backup: bool | None = None,
) -> dict[str, Any]:
    """Mutate/return result dict with source, source_label, is_fallback.

    Ensures successful matplotlib paths never report source=tv.
    """
    out = dict(result) if result is not None else {}
    backup = bool(out.get("is_backup")) if is_backup is None else bool(is_backup)
    if is_backup is not None:
        out["is_backup"] = backup
    raw_src = out.get("source")
    src = coerce_source_after_fallback(
        raw_src,
        is_backup=backup,
        used_matplotlib_bytes=normalize_source(raw_src) == SOURCE_MATPLOTLIB,
    )
    # Image ready with explicit matplotlib note must not claim tv
    note = str(out.get("note") or "").lower()
    if "matplotlib" in note and src == SOURCE_TV:
        src = SOURCE_MATPLOTLIB
    out["source"] = src
    out["source_label"] = source_display_label(src)
    out["is_fallback"] = is_fallback_source(src) or backup
    if src == SOURCE_MATPLOTLIB:
        out["is_backup"] = True if backup or out.get("is_backup") else out.get("is_backup", False)
        # Prefer honest backup flag when we fell back from a TV attempt
        if backup:
            out["is_backup"] = True
    return out


def snapshot_intent_is_simple(extra: str | None) -> bool:
    """Delegate to shipped classifier (single source of routing truth)."""
    from src.agent.chart_tools import is_simple_chart_request

    return is_simple_chart_request(extra)


def snapshot_intent_is_mtf(extra: str | None) -> bool:
    from src.agent.chart_tools import wants_mtf_chart

    return wants_mtf_chart(extra)


def render_snapshot_sync(
    ticker: str,
    timeframe: str = "D",
    *,
    prefer_tv: bool = True,
    allow_fallback: bool = True,
    fail_fast: bool = True,
) -> dict[str, Any]:
    """Simple-path sync snapshot via shipped fetch_chart_sync + source contract."""
    from src.agent.chart_tools import fetch_chart_sync

    raw = fetch_chart_sync(
        ticker,
        timeframe,
        prefer_tv=prefer_tv,
        allow_fallback=allow_fallback,
        mode="snapshot",
        fail_fast=fail_fast,
    )
    return attach_source_fields(raw)
