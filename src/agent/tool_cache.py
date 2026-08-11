"""
Shared tool-result cache for the agent agent (L1 process + L2 disk).

Wire: ToolRegistry.call after validate; bundles use cached_invoke for children.
See agent cache notes-platform/SHARED_CACHE.md

L1 = in-process SharedToolCache (single-flight, multi-user in one process).
L2 = SQLite under data/agent_tool_cache_l2.sqlite (survives restarts; shared
     across processes on the same host). Market-ish tools only.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import sqlite3
import threading
import time
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.agent.safe_ticker import safe_ticker

# ── config ────────────────────────────────────────────────────────────

_CACHEABLE: set[str] = {
    "x_search",
    "x_search_ticker",
    "get_ohlcv",
    "get_news",
    "get_short_interest",
    "get_fundamentals",
    "get_customer_concentration",
    "get_macro_context",
    "macro_sec_pack",
    "get_analyst_ratings",
    "get_options_summary",
    "get_earnings",
    "dossier_quick",
    # P1 tools listed but optional; enabled when present
    "dossier_deep",
    "catalyst_pack",
    "get_technicals",
    "web_search",
    "web_search_ticker",
    "web_news_search",
    "get_sec_filings",
    "get_fed_odds",
    "chart",
    "chart_tv",
    "chart_quick",
    "tv_levels",
    "explain_ta",
    "index_snapshot",
    "chase_guard",
    "position_size",
    "compare_tickers",
}

# Never cache (v1)
_NEVER: set[str] = {
    "list_tools",
    "glossary",
    "extract_tickers",
    "web_fetch",
    "market_session",
    "x_user_lookup",
    "resolve_company",
}

# Handler defaults for digest (must match tools.py defaults)
_DEFAULTS: dict[str, dict[str, Any]] = {
    "x_search": {"limit": 10, "mode": "Latest"},
    "x_search_ticker": {"limit": 10},
    "get_ohlcv": {"period": "6mo", "interval": "1d"},
    "get_news": {"max_items": 8},
    "get_short_interest": {},
    "get_fundamentals": {},
    "get_customer_concentration": {},
    "get_macro_context": {},
    "macro_sec_pack": {
        "theme": "rates",
        "tickers": "",
        "max_tickers": 6,
        "include_snippets": True,
    },
    "get_analyst_ratings": {},
    "get_options_summary": {},
    # _schema bumps invalidate L1/L2 when pack shape changes (e.g. earnings fields).
    "get_earnings": {"_schema": "earn1"},
    "dossier_quick": {"_schema": "earn1"},
    "dossier_deep": {},
    "catalyst_pack": {},
    "position_size": {
        "risk_pct": 1.0,
        "account_equity": 10000.0,
        "side": "long",
        "use_levels": True,
    },
    "get_technicals": {"period": "6mo"},
    "web_search": {"limit": 8, "angle": "news", "ticker": "", "query": ""},
    "web_search_ticker": {"angle": "news", "limit": 8},
    "web_news_search": {"limit": 8},
    "get_sec_filings": {"limit": 10, "form_types": ""},
    "get_fed_odds": {},
    "chart": {"timeframe": "D"},
    "chart_tv": {"timeframe": "D"},
    "chart_quick": {"timeframe": "D"},
    "tv_levels": {"timeframe": "D"},
    "explain_ta": {"timeframe": "D"},
    "index_snapshot": {},
    "chase_guard": {},
}

_TF_ALIAS = {
    "daily": "D",
    "d": "D",
    "1d": "D",
    "weekly": "W",
    "w": "W",
    "1w": "W",
    "monthly": "M",
    "m": "M",
    "1mo": "M",
    "4h": "240",
    "1h": "60",
    "60m": "60",
}


def cache_enabled() -> bool:
    return os.environ.get("FINBOT_CACHE_ENABLED", "1").strip().lower() not in {
        "0",
        "false",
        "off",
        "no",
    }


def _max_entries() -> int:
    try:
        return max(16, int(os.environ.get("FINBOT_CACHE_MAX_ENTRIES", "500")))
    except ValueError:
        return 500


def _max_bytes() -> int:
    try:
        return max(1 << 20, int(os.environ.get("FINBOT_CACHE_MAX_BYTES", str(32 << 20))))
    except ValueError:
        return 32 << 20


def _social_ttl() -> float:
    try:
        return float(os.environ.get("FINBOT_CACHE_TTL_S", "900"))
    except ValueError:
        return 900.0


def _market_ttl() -> float:
    """OHLCV / technicals / short / chase. Default 180s (was 120).

    Multi-round agent turns re-hit the same ticker within ~1-2 min; 120s
    expired mid-turn on slow MiniMax rounds. Override: FINBOT_CACHE_TTL_MARKET_S.
    """
    try:
        return max(30.0, float(os.environ.get("FINBOT_CACHE_TTL_MARKET_S", "180")))
    except ValueError:
        return 180.0


def _levels_ttl() -> float:
    """tv_levels / explain_ta share bar-derived levels. Default 600s (was 300)."""
    try:
        return max(60.0, float(os.environ.get("FINBOT_CACHE_TTL_LEVELS_S", "600")))
    except ValueError:
        return 600.0


# L2 disk: market snapshots only (safe to share across users / restarts).
# Charts stay L1-only (file paths die; image_path validation is process-local).
_L2_TOOLS: frozenset[str] = frozenset(
    {
        "get_ohlcv",
        "get_technicals",
        "get_short_interest",
        "get_fundamentals",
        "get_macro_context",
        "get_analyst_ratings",
        "get_options_summary",
        "get_earnings",
        "get_news",
        "dossier_quick",
        "index_snapshot",
        "chase_guard",
        "get_sec_filings",
        "macro_sec_pack",
        "catalyst_pack",
    }
)


def l2_enabled() -> bool:
    return os.environ.get("FINBOT_L2_CACHE", "1").strip().lower() not in {
        "0",
        "false",
        "off",
        "no",
    }


def _l2_path() -> Path:
    override = os.environ.get("FINBOT_L2_CACHE_PATH", "").strip()
    if override:
        return Path(override)
    # data/agent_tool_cache_l2.sqlite
    root = Path(__file__).resolve().parents[2]
    return root / "data" / "agent_tool_cache_l2.sqlite"


def should_l2(tool: str) -> bool:
    if not l2_enabled() or not cache_enabled():
        return False
    return tool in _L2_TOOLS


# ── L2 SQLite ─────────────────────────────────────────────────────────


class DiskToolCache:
    """Cross-process market tool cache (SQLite WAL). Soft-fail open on errors."""

    def __init__(self, path: Path | None = None):
        self.path = path or _l2_path()
        self._lock = threading.RLock()
        self.hits = 0
        self.misses = 0
        self.writes = 0
        self.errors = 0
        self._ready = False
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._init_db()
            self._ready = True
        except Exception:
            self.errors += 1
            self._ready = False

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.path), timeout=5.0)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def _init_db(self) -> None:
        with self._lock:
            conn = self._conn()
            try:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS tool_cache (
                        cache_key TEXT PRIMARY KEY,
                        tool TEXT NOT NULL,
                        payload TEXT NOT NULL,
                        stored_at REAL NOT NULL,
                        expires_at REAL NOT NULL,
                        nbytes INTEGER NOT NULL
                    )
                    """
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_tool_cache_exp ON tool_cache(expires_at)"
                )
                conn.commit()
            finally:
                conn.close()

    def stats(self) -> dict[str, Any]:
        return {
            "enabled": l2_enabled() and self._ready,
            "path": str(self.path),
            "hits": self.hits,
            "misses": self.misses,
            "writes": self.writes,
            "errors": self.errors,
        }

    def get(self, key: str) -> CacheEntry | None:
        if not self._ready:
            return None
        now = time.time()
        try:
            with self._lock:
                conn = self._conn()
                try:
                    row = conn.execute(
                        "SELECT payload, stored_at, expires_at, nbytes FROM tool_cache "
                        "WHERE cache_key = ?",
                        (key,),
                    ).fetchone()
                    if not row:
                        self.misses += 1
                        return None
                    payload_s, stored_at, expires_at, nbytes = row
                    if float(expires_at) <= now:
                        conn.execute("DELETE FROM tool_cache WHERE cache_key = ?", (key,))
                        conn.commit()
                        self.misses += 1
                        return None
                    payload = json.loads(payload_s)
                    self.hits += 1
                    return CacheEntry(
                        payload=payload if isinstance(payload, dict) else {"value": payload},
                        stored_at=float(stored_at),
                        expires_at=float(expires_at),
                        key=key,
                        nbytes=int(nbytes or 0),
                    )
                finally:
                    conn.close()
        except Exception:
            self.errors += 1
            return None

    def set(self, key: str, payload: dict[str, Any], ttl_s: float, *, tool: str = "") -> None:
        if not self._ready or ttl_s <= 0:
            return
        try:
            clean = strip_for_cache(payload)
            blob = json.dumps(clean, default=str)
        except Exception:
            return
        nbytes = len(blob.encode("utf-8"))
        if nbytes > 256_000:
            return
        now = time.time()
        parts = key.split("|", 2)
        tool_name = tool or (parts[1] if len(parts) >= 2 else "")
        try:
            with self._lock:
                conn = self._conn()
                try:
                    conn.execute(
                        "INSERT OR REPLACE INTO tool_cache "
                        "(cache_key, tool, payload, stored_at, expires_at, nbytes) "
                        "VALUES (?, ?, ?, ?, ?, ?)",
                        (key, tool_name, blob, now, now + ttl_s, nbytes),
                    )
                    # Opportunistic purge of expired rows (cheap, bounded)
                    conn.execute(
                        "DELETE FROM tool_cache WHERE expires_at <= ?",
                        (now,),
                    )
                    # Cap rows
                    try:
                        max_rows = max(64, int(os.environ.get("FINBOT_L2_MAX_ROWS", "2000")))
                    except ValueError:
                        max_rows = 2000
                    n = conn.execute("SELECT COUNT(*) FROM tool_cache").fetchone()[0]
                    if n and int(n) > max_rows:
                        conn.execute(
                            "DELETE FROM tool_cache WHERE cache_key IN ("
                            "SELECT cache_key FROM tool_cache "
                            "ORDER BY expires_at ASC LIMIT ?)",
                            (int(n) - max_rows,),
                        )
                    conn.commit()
                    self.writes += 1
                finally:
                    conn.close()
        except Exception:
            self.errors += 1


_L2_GLOBAL: DiskToolCache | None = None
_L2_LOCK = threading.Lock()


def get_l2_cache() -> DiskToolCache:
    global _L2_GLOBAL
    with _L2_LOCK:
        if _L2_GLOBAL is None:
            _L2_GLOBAL = DiskToolCache()
        return _L2_GLOBAL


# ── normalize / key ───────────────────────────────────────────────────


def should_cache(tool: str) -> bool:
    if not cache_enabled():
        return False
    if tool in _NEVER:
        return False
    return tool in _CACHEABLE


def normalize_args(tool: str, args: dict[str, Any] | None) -> dict[str, Any]:
    """Canonical args for digest. Includes defaults so omit == explicit default."""
    raw = dict(args or {})
    defaults = dict(_DEFAULTS.get(tool, {}))
    out: dict[str, Any] = {}

    # Merge defaults first, then raw overrides
    merged = {**defaults, **raw}

    if "ticker" in merged or tool in (
        "x_search_ticker",
        "get_ohlcv",
        "get_news",
        "get_short_interest",
        "get_fundamentals",
        "get_analyst_ratings",
        "get_options_summary",
        "get_earnings",
        "dossier_quick",
        "dossier_deep",
        "catalyst_pack",
        "get_technicals",
        "web_search_ticker",
        "get_sec_filings",
        "chart_tv",
        "chart_quick",
        "tv_levels",
        "explain_ta",
        "chase_guard",
        "position_size",
        "elliott_wave",
    ):
        if "ticker" in merged:
            t = safe_ticker(str(merged.get("ticker") or ""))
            if t:
                out["ticker"] = t

    if "query" in merged:
        q = unicodedata.normalize("NFKC", str(merged.get("query") or ""))
        q = " ".join(q.split()).strip()[:300]
        out["query"] = q.lower()

    # get_news uses max_items (limit= is an alias only). Do not put both in the key.
    if tool != "get_news" and (
        "limit" in merged
        or tool
        in (
            "x_search",
            "x_search_ticker",
            "web_search",
            "web_search_ticker",
            "web_news_search",
            "get_sec_filings",
        )
    ):
        try:
            lim = int(merged.get("limit", defaults.get("limit", 10)))
        except (TypeError, ValueError):
            lim = int(defaults.get("limit", 10))
        out["limit"] = max(1, min(lim, 50))

    if "max_items" in merged or "limit" in raw or "limit" in merged or tool == "get_news":
        # Models often pass limit= instead of max_items=. Prefer explicit
        # raw args over schema defaults so limit=5 does not become max_items=8.
        raw_mi = None
        if "max_items" in raw:
            raw_mi = raw.get("max_items")
        elif "limit" in raw and tool == "get_news":
            raw_mi = raw.get("limit")
        elif "max_items" in merged:
            raw_mi = merged.get("max_items")
        if raw_mi is None:
            raw_mi = defaults.get("max_items", 8)
        try:
            mi = int(raw_mi)
        except (TypeError, ValueError):
            mi = 8
        out["max_items"] = max(1, min(mi, 50))

    if "mode" in merged or tool == "x_search":
        mode = str(merged.get("mode", "Latest") or "Latest")
        out["mode"] = "Latest" if mode.lower().startswith("l") else "Top"

    if "period" in merged or tool in ("get_ohlcv", "get_technicals"):
        out["period"] = str(merged.get("period", defaults.get("period", "6mo"))).lower()

    if "interval" in merged or tool == "get_ohlcv":
        out["interval"] = str(merged.get("interval", defaults.get("interval", "1d"))).lower()

    if "angle" in merged or tool == "web_search_ticker":
        out["angle"] = str(merged.get("angle", "news")).lower()

    if "timeframe" in merged or tool in ("chart_tv", "chart_quick", "tv_levels", "explain_ta"):
        tf = str(merged.get("timeframe", "D") or "D").strip()
        low = tf.lower()
        out["timeframe"] = _TF_ALIAS.get(low, tf.upper() if len(tf) <= 4 else "D")

    if "form_types" in merged or tool == "get_sec_filings":
        out["form_types"] = str(merged.get("form_types", "") or "")

    # Drop empty ticker tools with no ticker
    return {k: out[k] for k in sorted(out.keys())}


def make_cache_key(tool: str, args: dict[str, Any] | None) -> str:
    norm = normalize_args(tool, args)
    blob = json.dumps(norm, sort_keys=True, separators=(",", ":"), default=str)
    digest = hashlib.sha256(blob.encode("utf-8")).hexdigest()
    return f"v1|{tool}|{digest[:16]}"


def round_dedupe_key(tool: str, args: dict[str, Any] | None) -> str:
    """Identity for in-round tool collapse (same name+args → one live call).

    Cacheable tools reuse the shared-cache digest so round-dedupe and process
    cache agree. Non-cacheable tools hash full raw args (no field drop).
    """
    name = (tool or "unknown").strip() or "unknown"
    if should_cache(name):
        return make_cache_key(name, args)
    raw = dict(args or {})
    blob = json.dumps(raw, sort_keys=True, separators=(",", ":"), default=str)
    digest = hashlib.sha256(blob.encode("utf-8")).hexdigest()
    return f"v1|raw|{name}|{digest[:16]}"


def strip_for_cache(payload: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, dict):
        return {"value": payload}
    out = dict(payload)
    out.pop("trace", None)
    return out


def _is_success(payload: dict[str, Any]) -> bool:
    if not isinstance(payload, dict):
        return False
    err = payload.get("error")
    if err:
        return False
    val = payload.get("value")
    if isinstance(val, dict) and val.get("ok") is False:
        return False
    # Chart tools: only cache when a real PNG shipped. image_ready=false must
    # never land in L1/L2 or multi-user retries keep replaying a dead path.
    tool = str(payload.get("tool") or "")
    if tool in ("chart", "chart_tv", "chart_quick", "chart_tv_multi") or (
        isinstance(val, dict) and "image_ready" in val
    ):
        if isinstance(val, dict):
            if not val.get("image_ready"):
                return False
            path = val.get("image_path") or payload.get("attachment_path")
            if not path:
                return False
        else:
            return False
    return True


def _is_x_transport_error(payload: dict[str, Any]) -> bool:
    err = str(payload.get("error") or "")
    if not err and isinstance(payload.get("value"), dict):
        err = str(payload["value"].get("error") or "")
    low = err.lower()
    return any(
        x in low
        for x in (
            "http 429",
            "http 5",
            "timeout",
            "timed out",
            "unavailable",
            "connection",
            "rate limit",
        )
    )


def _is_empty_x(payload: dict[str, Any]) -> bool:
    val = payload.get("value") if isinstance(payload, dict) else None
    if not isinstance(val, dict):
        return False
    if val.get("ok") and isinstance(val.get("posts"), list) and len(val["posts"]) == 0:
        return True
    return False


def ttl_for(tool: str, payload: dict[str, Any]) -> float:
    """Seconds to store. 0 = do not store."""
    success = _is_success(payload)

    if tool in ("x_search", "x_search_ticker"):
        if success:
            if _is_empty_x(payload):
                return 120.0
            return _social_ttl()
        if _is_x_transport_error(payload):
            return 45.0
        return 0.0

    if not success:
        # v1: no negative cache for market data flakes
        if tool in (
            "get_ohlcv",
            "get_news",
            "get_short_interest",
            "get_technicals",
            "chart_tv",
            "chart_quick",
            "tv_levels",
            "explain_ta",
        ):
            return 0.0
        if tool in ("dossier_quick", "dossier_deep", "catalyst_pack"):
            return 60.0
        if tool in ("get_sec_filings", "get_insider_trades", "macro_sec_pack"):
            return 60.0
        if tool.startswith("web_"):
            return 45.0
        return 0.0

    # success TTLs
    if tool in ("get_news", "web_search", "web_search_ticker", "web_news_search"):
        return 600.0
    if tool in ("get_ohlcv", "get_technicals", "get_short_interest", "chase_guard"):
        return _market_ttl()
    if tool in ("get_fundamentals", "get_analyst_ratings", "get_options_summary"):
        return 300.0
    if tool in ("get_macro_context", "index_snapshot"):
        return 90.0
    if tool in ("dossier_quick", "dossier_deep", "catalyst_pack"):
        return 300.0
    if tool in ("get_sec_filings", "get_insider_trades", "macro_sec_pack"):
        return 1800.0
    if tool in ("chart_tv", "chart_quick"):
        return 600.0
    if tool in ("tv_levels", "explain_ta"):
        # Align with chart TTL so a chart round reuses levels within the turn
        return _levels_ttl()
    return 300.0


# ── store ─────────────────────────────────────────────────────────────


@dataclass
class CacheEntry:
    payload: dict[str, Any]
    stored_at: float
    expires_at: float
    key: str
    nbytes: int


@dataclass
class _Flight:
    event: threading.Event = field(default_factory=threading.Event)
    result: dict[str, Any] | None = None
    error: BaseException | None = None


class SharedToolCache:
    def __init__(
        self,
        max_entries: int | None = None,
        max_bytes: int | None = None,
        *,
        l2: DiskToolCache | None = None,
        use_l2: bool | None = None,
    ):
        self.max_entries = max_entries if max_entries is not None else _max_entries()
        self.max_bytes = max_bytes if max_bytes is not None else _max_bytes()
        self._lock = threading.RLock()
        self._entries: dict[str, CacheEntry] = {}
        self._flight: dict[str, _Flight] = {}
        self._total_bytes = 0
        self.hits = 0
        self.misses = 0
        self.l2_hits = 0
        self.singleflight_waits = 0
        self.errors = 0
        self._use_l2 = l2_enabled() if use_l2 is None else bool(use_l2)
        self._l2 = l2  # lazy via get_l2_cache when None and enabled

    def _l2_store(self) -> DiskToolCache | None:
        if not self._use_l2:
            return None
        if self._l2 is not None:
            return self._l2
        try:
            return get_l2_cache()
        except Exception:
            return None

    def stats(self) -> dict[str, Any]:
        with self._lock:
            out = {
                "enabled": cache_enabled(),
                "entries": len(self._entries),
                "bytes": self._total_bytes,
                "hits": self.hits,
                "misses": self.misses,
                "l2_hits": self.l2_hits,
                "singleflight_waits": self.singleflight_waits,
                "errors": self.errors,
                "max_entries": self.max_entries,
                "max_bytes": self.max_bytes,
                "l2_enabled": self._use_l2,
            }
        l2 = self._l2_store()
        if l2 is not None:
            out["l2"] = l2.stats()
        return out

    def clear(self, prefix: str | None = None) -> int:
        with self._lock:
            if prefix is None:
                n = len(self._entries)
                self._entries.clear()
                self._total_bytes = 0
                return n
            keys = [k for k in self._entries if k.startswith(prefix)]
            for k in keys:
                ent = self._entries.pop(k)
                self._total_bytes -= ent.nbytes
            return len(keys)

    def get(self, key: str) -> CacheEntry | None:
        now = time.time()
        with self._lock:
            ent = self._entries.get(key)
            if ent:
                if ent.expires_at <= now:
                    self._entries.pop(key, None)
                    self._total_bytes -= ent.nbytes
                else:
                    # Chart: verify file still exists
                    val = ent.payload.get("value") if isinstance(ent.payload, dict) else None
                    if isinstance(val, dict) and val.get("image_path"):
                        p = Path(str(val["image_path"]))
                        if not p.is_file() or p.stat().st_size <= 0:
                            self._entries.pop(key, None)
                            self._total_bytes -= ent.nbytes
                            ent = None
                        else:
                            self.hits += 1
                            return ent
                    else:
                        self.hits += 1
                        return ent

        # L1 miss → L2 disk (market tools only)
        parts = key.split("|", 2)
        tool = parts[1] if len(parts) >= 2 else ""
        if should_l2(tool):
            l2 = self._l2_store()
            if l2 is not None:
                l2_ent = l2.get(key)
                if l2_ent is not None:
                    # Promote to L1
                    remain = max(1.0, l2_ent.expires_at - time.time())
                    self.set(key, l2_ent.payload, remain, write_l2=False)
                    self.l2_hits += 1
                    self.hits += 1
                    return l2_ent
        return None

    def set(
        self,
        key: str,
        payload: dict[str, Any],
        ttl_s: float,
        *,
        write_l2: bool = True,
    ) -> None:
        if ttl_s <= 0:
            return
        try:
            clean = strip_for_cache(payload)
            blob = json.dumps(clean, default=str)
        except Exception:
            return
        nbytes = len(blob.encode("utf-8"))
        if nbytes > 256_000:
            return
        now = time.time()
        ent = CacheEntry(
            payload=copy.deepcopy(clean),
            stored_at=now,
            expires_at=now + ttl_s,
            key=key,
            nbytes=nbytes,
        )
        with self._lock:
            old = self._entries.pop(key, None)
            if old:
                self._total_bytes -= old.nbytes
            # Evict until room
            while (
                len(self._entries) >= self.max_entries
                or self._total_bytes + nbytes > self.max_bytes
            ) and self._entries:
                # oldest expires_at
                victim_k = min(self._entries, key=lambda k: self._entries[k].expires_at)
                v = self._entries.pop(victim_k)
                self._total_bytes -= v.nbytes
            self._entries[key] = ent
            self._total_bytes += nbytes

        if write_l2:
            parts = key.split("|", 2)
            tool = parts[1] if len(parts) >= 2 else ""
            if should_l2(tool):
                l2 = self._l2_store()
                if l2 is not None:
                    l2.set(key, clean, ttl_s, tool=tool)

    def singleflight(
        self,
        key: str,
        fn: Callable[[], dict[str, Any]],
        *,
        wait_timeout: float = 90.0,
    ) -> dict[str, Any]:
        """
        Return cached payload or run fn once per key.
        fn must return final envelope (already truncated).
        """
        hit = self.get(key)
        if hit is not None:
            return stamp_cache_meta(
                copy.deepcopy(hit.payload),
                hit=True,
                key=key,
                stored_at=hit.stored_at,
                expires_at=hit.expires_at,
                ttl_s=max(0.0, hit.expires_at - hit.stored_at),
            )

        leader = False
        flight: _Flight | None = None
        with self._lock:
            existing = self._flight.get(key)
            if existing is not None:
                flight = existing
            else:
                flight = _Flight()
                self._flight[key] = flight
                leader = True
                self.misses += 1

        if not leader and flight is not None:
            self.singleflight_waits += 1
            ok = flight.event.wait(timeout=wait_timeout)
            if ok and flight.result is not None:
                return stamp_cache_meta(
                    copy.deepcopy(flight.result),
                    hit=True,
                    key=key,
                    stored_at=time.time(),
                    expires_at=time.time(),
                    ttl_s=0.0,
                    waited=True,
                )
            if ok and flight.error is not None:
                # Leader failed; run our own live attempt
                pass
            # timeout or no result - fall through to live

        parts = key.split("|", 2)
        tool = parts[1] if len(parts) >= 2 else ""

        if leader:
            try:
                result = fn()
                if not isinstance(result, dict):
                    result = {"value": result}
                result = strip_for_cache(result)
                ttl = ttl_for(tool, result)
                self.set(key, result, ttl)
                with self._lock:
                    fl = self._flight.get(key)
                    if fl is not None:
                        fl.result = result
                now = time.time()
                return stamp_cache_meta(
                    copy.deepcopy(result),
                    hit=False,
                    key=key,
                    stored_at=now,
                    expires_at=now + ttl,
                    ttl_s=ttl,
                )
            except BaseException as e:
                self.errors += 1
                with self._lock:
                    fl = self._flight.get(key)
                    if fl is not None:
                        fl.error = e
                raise
            finally:
                with self._lock:
                    fl = self._flight.pop(key, None)
                    if fl is not None:
                        fl.event.set()

        # Follower timeout / leader error: live call (may duplicate once)
        self.misses += 1
        result = fn()
        if not isinstance(result, dict):
            result = {"value": result}
        result = strip_for_cache(result)
        ttl = ttl_for(tool, result)
        self.set(key, result, ttl)
        now = time.time()
        return stamp_cache_meta(
            copy.deepcopy(result),
            hit=False,
            key=key,
            stored_at=now,
            expires_at=now + ttl,
            ttl_s=ttl,
        )


def stamp_cache_meta(
    payload: dict[str, Any],
    *,
    hit: bool,
    key: str,
    stored_at: float,
    expires_at: float,
    ttl_s: float,
    waited: bool = False,
) -> dict[str, Any]:
    out = dict(payload) if isinstance(payload, dict) else {"value": payload}
    out["cache"] = {
        "hit": hit,
        "key": key,
        "stored_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(stored_at)),
        "expires_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(expires_at)),
        "ttl_s": ttl_s,
        "waited": waited,
    }
    return out


# Process singleton
_GLOBAL: SharedToolCache | None = None
_GLOBAL_LOCK = threading.Lock()


def get_shared_cache() -> SharedToolCache:
    global _GLOBAL
    with _GLOBAL_LOCK:
        if _GLOBAL is None:
            _GLOBAL = SharedToolCache()
        return _GLOBAL


def reset_shared_cache_for_tests() -> SharedToolCache:
    """Replace singleton (unit tests only). Disables L2 by default for isolation."""
    global _GLOBAL, _L2_GLOBAL
    with _GLOBAL_LOCK:
        with _L2_LOCK:
            _L2_GLOBAL = None
        _GLOBAL = SharedToolCache(use_l2=False)
        return _GLOBAL


def cached_invoke(
    run_live: Callable[[], dict[str, Any]],
    tool: str,
    args: dict[str, Any] | None,
    *,
    cache: SharedToolCache | None = None,
    wait_timeout: float = 90.0,
) -> dict[str, Any]:
    """
    Run live under shared cache + single-flight when tool is cacheable.
    run_live must return the final envelope (handler + truncate done by caller).
    """
    if not should_cache(tool):
        result = run_live()
        if not isinstance(result, dict):
            result = {"value": result}
        return result

    c = cache or get_shared_cache()
    key = make_cache_key(tool, args)
    try:
        return c.singleflight(key, run_live, wait_timeout=wait_timeout)
    except Exception:
        # Soft-fail open
        c.errors += 1
        result = run_live()
        if not isinstance(result, dict):
            result = {"value": result}
        return result
