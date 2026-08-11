"""
Scan field discovery and custom-scan validation.

Domain move: agent and custom scans must only use known field ids.
Hallucinated field names return empty TV results; catch that offline.

Primary catalog: Finbot SCAN_FIELDS (what equity presets actually select).
Optional expansion: tvscreener field search when the package is installed.
"""

from __future__ import annotations

from typing import Any

# Sort keys accepted by tradingview_screener order_by for custom scans.
# Keep in sync with agent tool allowlist in market.py.
ALLOWED_SORT_FIELDS: frozenset[str] = frozenset(
    {
        "relative_volume_10d_calc",
        "change",
        "volume",
        "market_cap_basic",
        "RSI",
        "Volatility.D",
        "Perf.W",
        "Perf.1M",
        "close",
        "gap",
        "ADX",
        "ATR",
    }
)

DEFAULT_SORT = "relative_volume_10d_calc"


def finbot_scan_field_ids() -> list[str]:
    """Field ids selected by equity presets (offline, no network)."""
    from src.scanner import SCAN_FIELDS

    return list(SCAN_FIELDS)


def normalize_sort_by(sort_by: str | None) -> tuple[str, str | None]:
    """
    Return (resolved_sort, error_or_None).

    Unknown sort falls back to DEFAULT_SORT and sets error for callers that
    want to surface a warning without failing the whole scan.
    """
    raw = (sort_by or DEFAULT_SORT).strip()
    if raw in ALLOWED_SORT_FIELDS:
        return raw, None
    # Case-insensitive match
    lower_map = {s.lower(): s for s in ALLOWED_SORT_FIELDS}
    hit = lower_map.get(raw.lower())
    if hit:
        return hit, None
    return DEFAULT_SORT, f"unknown sort_by={raw!r}; using {DEFAULT_SORT}"


def discover_scan_fields(
    query: str,
    *,
    asset: str = "stock",
    limit: int = 25,
    include_tvscreener: bool = True,
) -> dict[str, Any]:
    """
    Search field catalogs by keyword.

    Always searches Finbot SCAN_FIELDS. Optionally merges tvscreener discovery
    when installed (richer labels; ids may differ from tradingview_screener).

    Never raises. Never requires network.
    """
    q = (query or "").strip()
    if not q:
        return {
            "ok": False,
            "query": query,
            "asset": asset,
            "fields": [],
            "error": "empty query",
            "hint": "Pass a keyword e.g. rsi, volume, macd, pe",
        }

    lim = max(1, min(int(limit or 25), 80))
    q_lower = q.lower()
    fields: list[dict[str, Any]] = []
    seen: set[str] = set()

    def _add(fid: str, *, source: str, label: str | None = None) -> None:
        key = fid.strip()
        if not key or key in seen:
            return
        seen.add(key)
        entry: dict[str, Any] = {"id": key, "source": source}
        if label and label != key:
            entry["label"] = label
        fields.append(entry)

    # 1) Finbot equity catalog (behavior path for custom/preset columns)
    if asset in ("stock", "equity", "all"):
        for fid in finbot_scan_field_ids():
            fl = fid.lower()
            if q_lower in fl or q_lower in fl.replace(".", " ").replace("|", " "):
                _add(fid, source="finbot_scan_fields")

    # 2) Optional tvscreener enum search (no network)
    tvs_error: str | None = None
    if include_tvscreener:
        try:
            fields.extend(_tvscreener_search(q, asset=asset, limit=lim, seen=seen))
        except Exception as ex:
            tvs_error = str(ex)

    fields = fields[:lim]
    out: dict[str, Any] = {
        "ok": True,
        "query": q,
        "asset": asset,
        "count": len(fields),
        "fields": fields,
        "sort_allowlist": sorted(ALLOWED_SORT_FIELDS),
    }
    if tvs_error:
        out["tvscreener_note"] = f"tvscreener search skipped: {tvs_error}"
    if not fields:
        out["hint"] = (
            "No matches. Try rsi, volume, macd, pe, sma. "
            "Custom equity scans use tradingview_screener field ids (see finbot_scan_fields)."
        )
    return out


def _tvscreener_search(
    query: str,
    *,
    asset: str,
    limit: int,
    seen: set[str],
) -> list[dict[str, Any]]:
    """Map asset → tvscreener Field enum search. ImportError → empty."""
    try:
        import tvscreener as tvs
    except ImportError:
        return []

    field_cls = None
    asset_l = (asset or "stock").lower()
    if asset_l in ("stock", "equity", "all"):
        field_cls = getattr(tvs, "StockField", None)
    elif asset_l == "crypto":
        field_cls = getattr(tvs, "CryptoField", None)
    elif asset_l == "forex":
        field_cls = getattr(tvs, "ForexField", None)
    elif asset_l in ("futures", "future"):
        field_cls = getattr(tvs, "FuturesField", None)
    elif asset_l in ("bond", "bonds"):
        field_cls = getattr(tvs, "BondField", None)
    elif asset_l == "coin":
        field_cls = getattr(tvs, "CoinField", None)
    else:
        field_cls = getattr(tvs, "StockField", None)

    if field_cls is None or not hasattr(field_cls, "search"):
        return []

    hits = field_cls.search(query) or []
    out: list[dict[str, Any]] = []
    for item in hits:
        # StockField enum: .field_name is TV column id; .label is human text; .name is enum key
        fid = getattr(item, "field_name", None) or getattr(item, "name", None) or str(item)
        label = getattr(item, "label", None) or getattr(item, "name", None) or str(item)
        key = str(fid)
        if not key or key.startswith("("):
            # Skip broken tuple-value dumps from older extraction mistakes
            key = str(getattr(item, "name", "") or "")
        if not key or key in seen:
            continue
        seen.add(key)
        entry: dict[str, Any] = {"id": key, "source": "tvscreener"}
        if label and str(label) != key:
            entry["label"] = str(label)
        enum_name = getattr(item, "name", None)
        if enum_name and str(enum_name) != key:
            entry["enum"] = str(enum_name)
        out.append(entry)
        if len(out) >= limit:
            break
    return out


def run_crypto_movers(*, limit: int = 15, min_change_pct: float | None = None) -> dict[str, Any]:
    """
    Top crypto movers via tvscreener (optional dependency).

    Soft-fails with ok=False if tvscreener is missing or the request fails.
    Does not use tradingview_screener equity presets.
    """
    lim = max(1, min(int(limit or 15), 40))
    try:
        from tvscreener import CryptoField, CryptoScreener
    except ImportError:
        return {
            "ok": False,
            "asset": "crypto",
            "rows": [],
            "error": "tvscreener not installed",
            "hint": "pip install tvscreener",
        }

    try:
        cs = CryptoScreener()
        # select name/price/change when available
        selects = []
        for attr in ("NAME", "PRICE", "CHANGE_PERCENT", "VOLUME"):
            f = getattr(CryptoField, attr, None)
            if f is not None:
                selects.append(f)
        if selects:
            cs.select(*selects)
        if min_change_pct is not None and hasattr(CryptoField, "CHANGE_PERCENT"):
            try:
                cs.where(CryptoField.CHANGE_PERCENT > float(min_change_pct))
            except Exception:
                pass
        df = cs.get()
    except Exception as ex:
        return {"ok": False, "asset": "crypto", "rows": [], "error": str(ex)}

    rows: list[dict[str, Any]] = []
    if df is None or getattr(df, "empty", True):
        return {
            "ok": True,
            "asset": "crypto",
            "rows": [],
            "total_matches": 0,
            "returned": 0,
            "source": "tvscreener",
        }

    # Normalize column names across library versions
    colmap = {str(c).lower(): c for c in df.columns}

    def _col(*names: str):
        for n in names:
            if n.lower() in colmap:
                return colmap[n.lower()]
            for k, v in colmap.items():
                if n.lower() in k:
                    return v
        return None

    c_sym = _col("symbol", "name", "ticker")
    c_name = _col("name", "description")
    c_price = _col("price", "close")
    c_chg = _col("change %", "change_percent", "change")
    c_vol = _col("volume")

    for _, row in df.head(lim).iterrows():
        sym = row.get(c_sym) if c_sym is not None else None
        ticker = str(sym or "")
        if ":" in ticker:
            ticker = ticker.split(":")[-1]
        entry = {
            "ticker": ticker,
            "name": str(row.get(c_name) if c_name is not None else ticker)[:40],
            "price": _safe_float(row.get(c_price) if c_price is not None else None),
            "change": _safe_float(row.get(c_chg) if c_chg is not None else None),
            "volume": _safe_float(row.get(c_vol) if c_vol is not None else None),
        }
        rows.append(entry)

    return {
        "ok": True,
        "asset": "crypto",
        "rows": rows,
        "total_matches": int(len(df)),
        "returned": len(rows),
        "source": "tvscreener",
        "preset": "crypto_movers",
    }


def _safe_float(v: Any) -> float | None:
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None
