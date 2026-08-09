"""
Shared tool helpers for ToolRegistry package: Raven stock research callables exposed to Grok as OpenAI tools.

Every successful result is wrapped as:
    {value, source, as_of, tool}

Errors return {error, tool, as_of} so the agent can surface failures honestly.
"""

from __future__ import annotations

import json
import logging
import threading
from datetime import datetime, timezone
from typing import Any

log = logging.getLogger(__name__)

# Chart helpers are imported inside handlers (no module-level stub).

# Shared httpx clients for outbound research fetches (web RSS / SEC JSON / fetch).
# One client per redirect policy avoids per-call TLS handshakes on multi-tool turns.
# web_fetch needs follow_redirects=False so egress can re-validate each hop.
_HTTP_LOCK = threading.Lock()
_HTTP_CLIENTS: dict[bool, Any] = {}  # follow_redirects -> Client


def shared_http_client(timeout: float = 20.0, *, follow_redirects: bool = True):
    """Return process-local httpx.Client (create on first use per redirect mode)."""
    import httpx

    with _HTTP_LOCK:
        client = _HTTP_CLIENTS.get(follow_redirects)
        if client is None or client.is_closed:
            client = httpx.Client(
                timeout=timeout,
                follow_redirects=follow_redirects,
                headers={"User-Agent": "equity-research-agentResearch/1.0"},
            )
            _HTTP_CLIENTS[follow_redirects] = client
        return client


def reset_shared_http_client_for_tests() -> None:
    with _HTTP_LOCK:
        for c in list(_HTTP_CLIENTS.values()):
            try:
                c.close()
            except Exception as e:
                log.debug("http client close skipped: %s", e)
        _HTTP_CLIENTS.clear()


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _wrap(tool: str, source: str, value: Any) -> dict[str, Any]:
    return {
        "tool": tool,
        "source": source,
        "as_of": _now_iso(),
        "value": value,
    }


def _err(tool: str, exc: BaseException) -> dict[str, Any]:
    return {
        "tool": tool,
        "as_of": _now_iso(),
        "error": f"{type(exc).__name__}: {exc}",
    }


def _scalar_excerpt(d: Any, max_keys: int = 20) -> Any:
    """Keep grounding-friendly scalars from a bloated dict."""
    if not isinstance(d, dict):
        try:
            blob = json.dumps(d, default=str)
        except TypeError:
            blob = str(d)
        return blob[:400] + "…[truncated]" if len(blob) > 400 else d
    keep: dict[str, Any] = {}
    for kk, vv in list(d.items())[:max_keys]:
        if isinstance(vv, (str, int, float, bool)) or vv is None:
            keep[kk] = vv if not isinstance(vv, str) or len(vv) <= 300 else vv[:300]
        elif isinstance(vv, list):
            keep[kk] = vv[:5]
        elif isinstance(vv, dict):
            # one level of scalars only
            nested = {
                nk: nv
                for nk, nv in list(vv.items())[:8]
                if isinstance(nv, (str, int, float, bool)) or nv is None
            }
            if nested:
                keep[kk] = nested
    keep["_truncated"] = True
    return keep


def _slim_value_dict(val: dict[str, Any]) -> dict[str, Any]:
    """Progressive slim for dossier / pack shapes without erasing price/OHLCV."""
    v2 = dict(val)
    for heavy in ("recent_bars", "bars", "history", "raw", "chain", "options"):
        if heavy in v2 and isinstance(v2[heavy], (list, dict)):
            v2[heavy] = "[truncated]"
    for nest_key in ("sections", "parts"):
        nest = v2.get(nest_key)
        if isinstance(nest, dict):
            capped: dict[str, Any] = {}
            for sk, sv in nest.items():
                try:
                    blob = json.dumps(sv, default=str)
                except TypeError:
                    blob = str(sv)
                capped[sk] = _scalar_excerpt(sv) if len(blob) > 1500 else sv
            v2[nest_key] = capped
    # dossier_quick nests ohlcv/technicals at value top-level
    for ik in (
        "indicators",
        "technicals",
        "technicals_excerpt",
        "ohlcv",
        "fundamentals",
        "news",
        "short_interest",
        "models",
        "raven",
        "analysis",
    ):
        if ik in v2 and isinstance(v2[ik], (dict, list)):
            try:
                blob = json.dumps(v2[ik], default=str)
            except TypeError:
                blob = str(v2[ik])
            if len(blob) > 2000:
                v2[ik] = _scalar_excerpt(v2[ik], max_keys=25)
    # Keep earnings card keys; drop fat historical move rows if pack is large
    earn = v2.get("earnings")
    if isinstance(earn, dict):
        hist = earn.get("historical_moves")
        if isinstance(hist, dict) and isinstance(hist.get("moves"), list):
            earn = dict(earn)
            hist = dict(hist)
            hist["moves"] = hist["moves"][:4]
            hist["note"] = "moves capped for size"
            earn["historical_moves"] = hist
            v2["earnings"] = earn
    # never strip expected_move block
    return v2


def _grounding_summary(val: dict[str, Any]) -> dict[str, Any]:
    """Last-resort value that still lets the model ground price/structure."""
    sections = val.get("sections") if isinstance(val.get("sections"), dict) else {}
    ohlcv = val.get("ohlcv") if isinstance(val.get("ohlcv"), dict) else {}
    if not ohlcv and isinstance(sections.get("ohlcv"), dict):
        ohlcv = sections["ohlcv"]
    tech = val.get("technicals") if isinstance(val.get("technicals"), dict) else {}
    if not tech and isinstance(sections.get("technicals"), dict):
        tech = sections["technicals"]

    price = val.get("price")
    if price is None:
        price = ohlcv.get("current_price") or ohlcv.get("price") or val.get("current_price")

    ta_sum = val.get("ta_summary")
    if isinstance(ta_sum, dict):
        ta_sum = json.dumps(ta_sum, default=str)[:500]
    elif ta_sum is not None:
        ta_sum = str(ta_sum)[:500]

    summary: dict[str, Any] = {
        "ticker": val.get("ticker") or ohlcv.get("ticker"),
        "price": price,
        "current_price": price,
        "change_pct": val.get("change_pct") or ohlcv.get("change_pct"),
        "structure": val.get("structure"),
        "source_count": val.get("source_count"),
        "sources_ok": val.get("sources_ok"),
        "ta_summary": ta_sum,
        "note": "result truncated for size",
    }
    if ohlcv:
        summary["ohlcv"] = _scalar_excerpt(ohlcv, max_keys=15)
    if tech:
        summary["technicals"] = _scalar_excerpt(tech, max_keys=15)
    si = val.get("short_interest")
    if isinstance(si, dict):
        summary["short_interest"] = _scalar_excerpt(si, max_keys=10)
    # Earnings / expected move (research card) — keep even when pack is huge
    for k in (
        "expected_move",
        "implied_move_pct",
        "expected_move_range_low",
        "expected_move_range_high",
        "days_until_earnings",
        "next_earnings_date",
        "last_earnings_date",
        "last_earnings_surprise_pct",
        "quant_line",
        "consensus",
        "earnings_lean",
    ):
        if k in val and val[k] is not None:
            summary[k] = val[k]
    earn = val.get("earnings")
    if isinstance(earn, dict):
        summary["earnings"] = {
            "next": earn.get("next"),
            "last": earn.get("last"),
            "implied_move": earn.get("implied_move"),
            "historical_moves": {
                "count": (earn.get("historical_moves") or {}).get("count")
                if isinstance(earn.get("historical_moves"), dict)
                else None,
                "avg_abs_move_pct": (earn.get("historical_moves") or {}).get(
                    "avg_abs_move_pct"
                )
                if isinstance(earn.get("historical_moves"), dict)
                else None,
            },
        }
    return {k: v for k, v in summary.items() if v is not None}


def _truncate_deep_research_payload(obj: dict[str, Any], max_chars: int) -> dict[str, Any]:
    """Keep Discord report + chunks; drop heavy phase dumps if over budget."""
    slim = dict(obj)
    val = slim.get("value")
    if not isinstance(val, dict):
        return slim
    keep = {
        "ticker": val.get("ticker"),
        "as_of": val.get("as_of"),
        "report": val.get("report"),
        "chunks": val.get("chunks"),
        "attachment_paths": val.get("attachment_paths"),
        "image_path": val.get("image_path"),
        "image_ready": val.get("image_ready"),
        "attachment_path": val.get("attachment_path"),
        "thesis_saved": val.get("thesis_saved"),
        "quality": val.get("quality"),
        "tool_names": val.get("tool_names"),
        "phases": [
            {"name": p.get("name"), "ok": p.get("ok"), "error": p.get("error")}
            for p in (val.get("phases") or [])
            if isinstance(p, dict)
        ],
        "note": "deep_research: report preserved; phase payloads slimmed",
    }
    slim["value"] = keep
    slim["truncated"] = True
    try:
        s = json.dumps(slim, default=str)
    except TypeError:
        s = str(slim)
    if len(s) <= max_chars:
        return slim
    # Last resort: report only
    report = str(keep.get("report") or "")[: max(2000, max_chars - 800)]
    slim["value"] = {
        "ticker": keep.get("ticker"),
        "as_of": keep.get("as_of"),
        "report": report,
        "chunks": keep.get("chunks") or [],
        "image_path": keep.get("image_path"),
        "image_ready": keep.get("image_ready"),
        "attachment_path": keep.get("attachment_path"),
        "attachment_paths": keep.get("attachment_paths"),
        "note": "deep_research: report only (hard size cap)",
    }
    return slim


def _truncate(obj: Any, max_chars: int = 12000) -> Any:
    """JSON-size guard so tool results fit Discord + model context.

    Always keep a structured ``value`` when possible so callers can ground
    on ticker/price/ohlcv without parsing a string preview.
    """
    try:
        s = json.dumps(obj, default=str)
    except TypeError:
        s = str(obj)
    if len(s) <= max_chars:
        return obj
    if not isinstance(obj, dict):
        return {"preview": s[: max_chars - 50] + "…[truncated]", "truncated": True}

    # deep_research must keep the Discord report for the agent/delivery path
    if obj.get("tool") == "deep_research" or (
        isinstance(obj.get("value"), dict)
        and obj.get("value", {}).get("report")
        and obj.get("source") == "phased_pack"
    ):
        return _truncate_deep_research_payload(obj, max_chars=max(max_chars, 20000))

    # list_tools is already a compact graph; keep structure if slightly over budget
    if obj.get("tool") == "list_tools" and isinstance(obj.get("value"), dict):
        val = dict(obj["value"])
        # Drop tools rows first (paths+families+edges carry the map)
        if "tools" in val and len(s) > max_chars:
            val["tools"] = [
                {"n": t.get("n"), "f": t.get("f")}
                for t in (val.get("tools") or [])
                if isinstance(t, dict)
            ]
            val["note"] = "tools slimmed; use paths+families"
        slim_lt = dict(obj)
        slim_lt["value"] = val
        try:
            if len(json.dumps(slim_lt, default=str)) <= max_chars:
                slim_lt["truncated"] = True
                return slim_lt
        except TypeError:
            pass

    slim = dict(obj)
    for heavy in ("recent_bars", "bars", "history", "raw", "chain", "options"):
        if heavy in slim and isinstance(slim[heavy], (list, dict)):
            slim[heavy] = f"[truncated: {len(json.dumps(slim[heavy], default=str))} chars]"

    val = slim.get("value")
    if isinstance(val, dict):
        slim["value"] = _slim_value_dict(val)

    try:
        s2 = json.dumps(slim, default=str)
    except TypeError:
        s2 = str(slim)
    if len(s2) <= max_chars:
        slim["truncated"] = True
        return slim

    # Second pass: aggressive scalar-only slim on value
    if isinstance(slim.get("value"), dict):
        slim["value"] = _grounding_summary(slim["value"])
        try:
            s3 = json.dumps(slim, default=str)
        except TypeError:
            s3 = str(slim)
        if len(s3) <= max_chars:
            slim["truncated"] = True
            return slim

    # Absolute last resort
    val = slim.get("value") if isinstance(slim.get("value"), dict) else {}
    return {
        "tool": slim.get("tool"),
        "source": slim.get("source"),
        "as_of": slim.get("as_of"),
        "error": slim.get("error"),
        "value": _grounding_summary(val) if val else {"note": "result truncated for size"},
        "truncated": True,
    }
