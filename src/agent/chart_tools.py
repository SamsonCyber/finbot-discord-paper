"""
Chart + TA helpers for agent tools.

Produces PNG artifacts under data/agent_charts/ and grounded level/TA dicts
from toolkit OHLCV/technicals (no free price invention).

Multi-user reliability rules:
- One fetch core: TV and matplotlib race; first valid PNG wins.
- TV failures never raise out of fetch_chart_sync; matplotlib still races.
- TV slot semaphore bounds concurrent host captures so 5 users do not thrash CDP.
- Same ticker+TF coalesce so concurrent identical asks share one capture.
- Only real PNG bytes (magic header) are written / marked image_ready.
"""

from __future__ import annotations

import re
import threading
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_TF_ALLOWED = frozenset({"1", "3", "5", "15", "30", "60", "240", "D", "W", "M"})
_TF_ALIAS = {
    "daily": "D",
    "d": "D",
    "1d": "D",
    "day": "D",
    "weekly": "W",
    "w": "W",
    "1w": "W",
    "week": "W",
    "monthly": "M",
    "m": "M",
    "1mo": "M",
    "1m": "1",
    "4h": "240",
    "60m": "60",
    "1h": "60",
    "30m": "30",
    "15m": "15",
    "5m": "5",
}

_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
# TradingView Desktop CDP captures are often JPEG (JFIF), not PNG.
_JPEG_MAGIC = b"\xff\xd8\xff"

# Test hooks (unit tests inject fakes; production leaves None).
_tv_request_fn: Callable[..., Any] | None = None
_mpl_fallback_fn: Callable[..., Any] | None = None

# Process-local coalesce: concurrent identical fetches share one result.
_fetch_flight: dict[str, dict[str, Any]] = {}
_fetch_flight_lock = threading.Lock()

# Bound concurrent TV host captures (one CDP window). Others wait briefly
# then take matplotlib so multi-user charts still ship.
_tv_slots_lock = threading.Lock()
_tv_slots: threading.Semaphore | None = None


def _tv_semaphore() -> threading.Semaphore:
    import os

    global _tv_slots
    with _tv_slots_lock:
        if _tv_slots is None:
            try:
                n = int(os.environ.get("RAVEN_CHART_TV_SLOTS", "1"))
            except (TypeError, ValueError):
                n = 1
            _tv_slots = threading.Semaphore(max(1, min(4, n)))
        return _tv_slots


def _is_png_bytes(data: bytes | None) -> bool:
    return bool(data) and len(data) >= 8 and data[:8] == _PNG_MAGIC


def _is_jpeg_bytes(data: bytes | None) -> bool:
    return bool(data) and len(data) >= 3 and data[:3] == _JPEG_MAGIC


def _is_chart_image_bytes(data: bytes | None) -> bool:
    """Accept PNG or JPEG chart payloads (TV Desktop often ships JPEG)."""
    return _is_png_bytes(data) or _is_jpeg_bytes(data)


def _image_ext(data: bytes) -> str:
    if _is_jpeg_bytes(data):
        return "jpg"
    return "png"


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def chart_dir() -> Path:
    d = project_root() / "data" / "agent_charts"
    d.mkdir(parents=True, exist_ok=True)
    return d


# Only these extensions may be vision-read (blocks secret text/json LFI).
_CHART_IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif"})


def resolve_safe_chart_image(path: str | Path) -> Path:
    """Resolve a chart image path only if it lives under chart_dir().

    Prevents local-file read / secret exfil via describe_chart_image(path=…).
    Symlink escape is blocked by resolve() + relative_to(chart_dir).
    """
    raw = str(path or "").strip()
    if not raw:
        raise ValueError("empty image path")
    if "\x00" in raw:
        raise ValueError("invalid image path")
    root = chart_dir().resolve()
    candidate = Path(raw)
    # Absolute paths must still land under chart_dir after resolve.
    try:
        resolved = candidate.expanduser().resolve(strict=False)
    except (OSError, RuntimeError) as e:
        raise ValueError(f"invalid image path: {e}") from e
    try:
        resolved.relative_to(root)
    except ValueError as e:
        raise ValueError("image path outside agent_charts directory") from e
    suf = resolved.suffix.lower()
    if suf not in _CHART_IMAGE_SUFFIXES:
        raise ValueError(f"not an allowed chart image type: {suf or '(none)'}")
    if not resolved.is_file():
        raise ValueError(f"image not found: {resolved.name}")
    # Reject absurd sizes before vision base64 (DoS / bulk exfil).
    try:
        size = resolved.stat().st_size
    except OSError as e:
        raise ValueError(f"image unreadable: {e}") from e
    if size <= 0:
        raise ValueError("empty image file")
    if size > 9_500_000:
        raise ValueError(f"image too large ({size} bytes)")
    return resolved


def normalize_timeframe(tf: str | None) -> str:
    raw = (tf or "D").strip()
    lower = raw.lower()
    if lower in _TF_ALIAS:
        return _TF_ALIAS[lower]
    upper = raw.upper()
    if upper in _TF_ALLOWED:
        return upper
    return "D"


def _resolve_chart_symbol(ticker: str) -> str:
    """Resolve data symbol without hard-depending on newer safe_ticker helpers."""
    raw = (ticker or "").strip().upper()
    try:
        from src.agent.safe_ticker import resolve_data_symbol

        return resolve_data_symbol(ticker) or raw
    except Exception:
        pass
    try:
        from src.agent.safe_ticker import safe_ticker

        return safe_ticker(ticker) or raw
    except Exception:
        return raw


def save_chart_bytes(ticker: str, timeframe: str, data: bytes, source: str) -> Path:
    if not _is_chart_image_bytes(data):
        raise ValueError("refusing to save non-image chart bytes (need PNG or JPEG)")
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    safe_t = re.sub(r"[^A-Z0-9.\-]", "", (ticker or "X").upper())[:10] or "X"
    safe_tf = re.sub(r"[^A-Z0-9]", "", timeframe.upper())[:6] or "D"
    safe_src = re.sub(r"[^a-z0-9]", "", (source or "img").lower())[:12] or "img"
    ext = _image_ext(data)
    path = chart_dir() / f"{safe_t}_{safe_tf}_{safe_src}_{ts}.{ext}"
    path.write_bytes(data)
    return path


def remote_chart_enabled() -> bool:
    """True when remote TV chart host is configured (env wins over import-time)."""
    import os

    if os.environ.get("RAVEN_CHART_REMOTE", "auto").strip().lower() in (
        "0",
        "false",
        "off",
        "no",
    ):
        return False
    url = (os.environ.get("RAVEN_CHART_SERVICE_URL") or "").strip()
    if url:
        return True
    try:
        from src.discord.config import CHART_REMOTE_ENABLED, CHART_SERVICE_URL

        return bool(CHART_REMOTE_ENABLED and CHART_SERVICE_URL)
    except Exception:
        return False


def chart_pipeline_status() -> dict:
    """Ops snapshot: remote config, health, timeouts."""
    import os

    from src.analysis.chart_service import _timeouts, chart_service_health

    connect_s, read_s = _timeouts()
    status = {
        "remote_enabled": remote_chart_enabled(),
        "url": (os.environ.get("RAVEN_CHART_SERVICE_URL") or "").strip() or None,
        "connect_timeout_s": connect_s,
        "read_timeout_s": read_s,
        "health": None,
    }
    if status["remote_enabled"]:
        status["health"] = chart_service_health()
    return status


def _tv_budget_s(*, fail_fast: bool = False) -> float:
    """Wall budget for one TV capture attempt.

    Product default must cover a healthy hard TV capture (~25s). A 6s cap
    forced matplotlib every time. fail_fast still caps the hang; it is not
    "first-PNG-wins."
    """
    import os

    if fail_fast:
        try:
            # Default 45s: live hard/snapshot captures land ~25s; leave headroom.
            tv_budget = float(os.environ.get("RAVEN_CHART_SIMPLE_BUDGET_S", "45"))
        except (TypeError, ValueError):
            tv_budget = 45.0
        return max(12.0, min(90.0, tv_budget))
    try:
        tv_budget = float(os.environ.get("RAVEN_CHART_TOOL_BUDGET_S", "35"))
    except (TypeError, ValueError):
        tv_budget = 35.0
    return max(8.0, min(90.0, tv_budget))


def _tv_slot_wait_s() -> float:
    import os

    try:
        w = float(os.environ.get("RAVEN_CHART_TV_SLOT_WAIT_S", "2.0"))
    except (TypeError, ValueError):
        w = 2.0
    return max(0.0, min(15.0, w))


def wants_mtf_chart(extra: str | None) -> bool:
    """True only when the user explicitly asked for multi-timeframe AI chart."""
    mode = (extra or "").strip().lower()
    return mode in (
        "mtf",
        "multi",
        "all",
        "multi-timeframe",
        "multiframe",
        "multi timeframe",
        "d+w+m",
        "dwm",
    )


def is_simple_chart_request(extra: str | None) -> bool:
    """Plain chart pull: no TF keyword and no explicit MTF.

    Empty / pull / show / quick → single-TF fetch+attach (product default).
    """
    mode = (extra or "").strip().lower()
    if wants_mtf_chart(mode):
        return False
    if mode in ("", "chart", "pull", "show", "quick", "img", "image", "png"):
        return True
    return False


def _try_tv_capture(
    t: str,
    tv_tf: str,
    *,
    mode: str,
    fail_fast: bool = False,
) -> tuple[bytes | None, str | None]:
    """Return (png_bytes, error). Never raises."""
    from src.analysis.chart_service import _request_tv_chart_sync

    fn = _tv_request_fn or _request_tv_chart_sync
    budget = _tv_budget_s(fail_fast=fail_fast)
    try:
        # Always attempt budget kwarg; fall back on TypeError for deploy skew.
        # Bound concurrent TV captures so multi-user load does not thrash CDP.
        # Prefer-TV product path: wait for a free slot up to the TV budget so a
        # second concurrent chart does not instantly demote to matplotlib while
        # the first capture still holds the slot (prod dual-prefetch footgun).
        slots = _tv_semaphore()
        slot_wait = max(_tv_slot_wait_s(), min(float(budget), 45.0))
        got_slot = slots.acquire(timeout=slot_wait)
        if not got_slot:
            return None, "tv slot busy (multi-user); defer to matplotlib"
        try:
            try:
                tv = fn(t, tv_tf, mode=mode, max_total_s=budget)
            except TypeError:
                try:
                    tv = fn(t, tv_tf, mode=mode)
                except TypeError:
                    tv = fn(t, tv_tf)
        finally:
            slots.release()
        if getattr(tv, "ok", False) and _is_chart_image_bytes(getattr(tv, "bytes_", None)):
            return tv.bytes_, None
        err = getattr(tv, "error", None) or "tv failed"
        raw = getattr(tv, "bytes_", None)
        if raw and not _is_chart_image_bytes(raw):
            err = f"{err}; non-image payload magic={raw[:8]!r}"
        return None, str(err)
    except Exception as e:
        return None, f"tv exception: {type(e).__name__}: {e}"


def _try_mpl_capture(t: str, tv_tf: str) -> tuple[bytes | None, str | None]:
    """Return (image bytes, error). Never raises."""
    from src.analysis.chart_service import _matplotlib_fallback

    fn = _mpl_fallback_fn or _matplotlib_fallback
    try:
        mpl = fn(t, tv_tf)
        if getattr(mpl, "ok", False) and _is_chart_image_bytes(getattr(mpl, "bytes_", None)):
            return mpl.bytes_, None
        err = getattr(mpl, "error", None) or "matplotlib failed"
        raw = getattr(mpl, "bytes_", None)
        if raw and not _is_chart_image_bytes(raw):
            err = f"{err}; non-image payload"
        return None, str(err)
    except Exception as e:
        return None, f"matplotlib exception: {type(e).__name__}: {e}"


def _success_result(
    *,
    t: str,
    tf: str,
    data: bytes,
    source: str,
    note: str,
    is_backup: bool = False,
) -> dict[str, Any]:
    from src.analysis.chart_snapshot import attach_source_fields, normalize_source

    src = normalize_source(source)
    # Matplotlib bytes must never be labeled tv
    if is_backup and src == "tv":
        src = "matplotlib"
    path = save_chart_bytes(t, tf, data, src)
    out: dict[str, Any] = {
        "ticker": t,
        "timeframe": tf,
        "image_path": str(path),
        "image_ready": True,
        "bytes_len": len(data),
        "source": src,
        "error": None,
        "note": note,
    }
    if is_backup:
        out["is_backup"] = True
    return attach_source_fields(out, is_backup=is_backup)


def _fetch_chart_sync_inner(
    ticker: str,
    timeframe: str = "D",
    *,
    prefer_tv: bool = True,
    allow_fallback: bool = True,
    mode: str = "snapshot",
    fail_fast: bool = True,
) -> dict[str, Any]:
    """Core fetch (no coalesce). Never raises.

    prefer_tv=True (product default): wait for TV up to budget. Matplotlib
    runs in parallel as hot standby and ships only if TV fails or times out.
    Pure first-PNG-wins was wrong: mpl ~1s always beat healthy TV ~25s.
    """
    from concurrent.futures import ThreadPoolExecutor

    from src.analysis.chart_service import _canon_tf
    from src.analysis.chart_snapshot import attach_source_fields

    t = _resolve_chart_symbol(ticker)
    if not t:
        return attach_source_fields(
            {
                "ticker": "",
                "timeframe": normalize_timeframe(timeframe),
                "image_path": None,
                "image_ready": False,
                "bytes_len": 0,
                "source": "none",
                "error": "empty ticker",
                "note": "No symbol to chart",
            }
        )
    tf = normalize_timeframe(timeframe)
    tv_tf = _canon_tf(tf)

    errors: list[str] = []
    use_tv = prefer_tv and remote_chart_enabled()
    use_mpl = allow_fallback or not prefer_tv
    if prefer_tv and not use_tv:
        errors.append("remote chart service disabled (local only)")

    # Single-path shortcuts
    if use_tv and not use_mpl:
        data, err = _try_tv_capture(t, tv_tf, mode=mode, fail_fast=fail_fast)
        if data is not None:
            return _success_result(
                t=t,
                tf=tf,
                data=data,
                source="tv",
                note="TradingView chart ready for Discord attachment",
            )
        if err:
            errors.append(err)
        return attach_source_fields(
            {
                "ticker": t,
                "timeframe": tf,
                "image_path": None,
                "image_ready": False,
                "bytes_len": 0,
                "source": "none",
                "error": "; ".join(errors) or "chart unavailable",
                "note": "TV-only path failed (fallback disabled)",
            }
        )

    if use_mpl and not use_tv:
        data, err = _try_mpl_capture(t, tv_tf)
        if data is not None:
            return _success_result(
                t=t,
                tf=tf,
                data=data,
                source="matplotlib",
                note="matplotlib chart ready (local snapshot path)",
                is_backup=False,
            )
        if err:
            errors.append(err)
        return attach_source_fields(
            {
                "ticker": t,
                "timeframe": tf,
                "image_path": None,
                "image_ready": False,
                "bytes_len": 0,
                "source": "none",
                "error": "; ".join(errors) or "chart unavailable",
                "note": "matplotlib path failed",
            }
        )

    # TV preferred + mpl hot standby (parallel prep, sequential prefer).
    tv_budget = _tv_budget_s(fail_fast=fail_fast)
    pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="chart_race")
    tv_fut = None
    mpl_fut = None
    mpl_data: bytes | None = None
    try:
        tv_fut = pool.submit(
            _try_tv_capture, t, tv_tf, mode=mode, fail_fast=fail_fast
        )
        mpl_fut = pool.submit(_try_mpl_capture, t, tv_tf)

        # Wait for TV up to budget. Do not ship early mpl just because it is faster.
        try:
            tv_data, tv_err = tv_fut.result(timeout=tv_budget + 2.0)
        except Exception as e:
            # TimeoutError or other: treat as TV miss, take mpl standby
            name = type(e).__name__
            if "Timeout" in name or name == "TimeoutError":
                errors.append(f"tv: budget {tv_budget:.0f}s exceeded")
            else:
                errors.append(f"tv exception: {name}: {e}")
            tv_data, tv_err = None, errors[-1]

        if tv_data is not None:
            return _success_result(
                t=t,
                tf=tf,
                data=tv_data,
                source="tv",
                note="TradingView chart ready for Discord attachment",
            )
        if tv_err:
            errors.append(f"tv: {tv_err}" if not str(tv_err).startswith("tv") else str(tv_err))

        # TV failed: take mpl if already done, else wait for it.
        if mpl_fut is not None:
            try:
                # Mpl usually finished already during TV wait.
                if mpl_fut.done():
                    mpl_data, mpl_err = mpl_fut.result(timeout=0.1)
                else:
                    mpl_data, mpl_err = mpl_fut.result(timeout=45.0)
            except Exception as e:
                mpl_data, mpl_err = None, f"mpl exception: {type(e).__name__}: {e}"
            if mpl_data is not None:
                note = "matplotlib backup chart ready"
                if errors:
                    note = (
                        "matplotlib backup chart ready "
                        f"(TV unavailable: {'; '.join(errors)})"
                    )
                return _success_result(
                    t=t,
                    tf=tf,
                    data=mpl_data,
                    source="matplotlib",
                    note=note,
                    is_backup=True,
                )
            if mpl_err:
                errors.append(f"mpl: {mpl_err}")
    finally:
        # Cancel leftover work; do not block on a slow loser after we shipped.
        for fut in (tv_fut, mpl_fut):
            if fut is not None and not fut.done():
                fut.cancel()
        pool.shutdown(wait=False, cancel_futures=True)

    return attach_source_fields(
        {
            "ticker": t,
            "timeframe": tf,
            "image_path": None,
            "image_ready": False,
            "bytes_len": 0,
            "source": "none",
            "error": "; ".join(errors) or "chart unavailable",
            "note": "Chart host/TV and matplotlib both failed",
        }
    )


def fetch_chart_sync(
    ticker: str,
    timeframe: str = "D",
    *,
    prefer_tv: bool = True,
    allow_fallback: bool = True,
    mode: str = "snapshot",
    fail_fast: bool = True,
) -> dict[str, Any]:
    """
    One chart fetch core for agent + Discord.

    prefer_tv=True (default): wait for TradingView up to the TV budget while
    matplotlib prepares in parallel; ship TV when it lands; ship mpl only if
    TV fails or exceeds the budget. That is product policy (TV first), not
    first-PNG-wins (which always crowned matplotlib).

    prefer_tv=False → matplotlib only (legacy chart_quick).
    allow_fallback=False → TV only.

    Returns value dict with image_path / image_ready / source / error fields.
    Never embeds base64. Never raises. Concurrent identical pulls coalesce.
    """
    t_key = _resolve_chart_symbol(ticker) or ""
    tf_key = normalize_timeframe(timeframe)
    flight_key = (
        f"{t_key}|{tf_key}|tv={int(bool(prefer_tv))}|fb={int(bool(allow_fallback))}"
        f"|{mode}|ff={int(bool(fail_fast))}"
    )

    leader = False
    with _fetch_flight_lock:
        flight = _fetch_flight.get(flight_key)
        if flight is not None:
            flight["waiters"] = int(flight.get("waiters") or 0) + 1
            event = flight["event"]
        else:
            flight = {"event": threading.Event(), "result": None, "waiters": 0}
            _fetch_flight[flight_key] = flight
            event = flight["event"]
            leader = True

    if not leader:
        # Waiters share the leader; bound wait so a stuck leader cannot hang forever.
        wait_s = _tv_budget_s(fail_fast=fail_fast) + (20.0 if fail_fast else 45.0)
        event.wait(timeout=wait_s)
        res = flight.get("result")
        if isinstance(res, dict) and res.get("image_ready"):
            return dict(res)
        # Leader failed or timed out: run our own attempt (may hit mpl).
        return _fetch_chart_sync_inner(
            ticker,
            timeframe,
            prefer_tv=prefer_tv,
            allow_fallback=allow_fallback,
            mode=mode,
            fail_fast=fail_fast,
        )

    try:
        result = _fetch_chart_sync_inner(
            ticker,
            timeframe,
            prefer_tv=prefer_tv,
            allow_fallback=allow_fallback,
            mode=mode,
            fail_fast=fail_fast,
        )
        flight["result"] = result
        return result
    finally:
        event.set()
        with _fetch_flight_lock:
            cur = _fetch_flight.get(flight_key)
            if cur is flight:
                _fetch_flight.pop(flight_key, None)


def grounded_levels(ticker: str, timeframe: str = "D") -> dict[str, Any]:
    """S/R and structure from OHLCV + technicals (tool-backed only)."""
    from src.analysis.toolkit import get_ohlcv, get_technicals

    t = _resolve_chart_symbol(ticker)
    tf = normalize_timeframe(timeframe)
    # Map TF to yfinance period/interval
    period_map = {
        "D": ("6mo", "1d"),
        "W": ("2y", "1wk"),
        "M": ("5y", "1mo"),
        "60": ("10d", "1h"),
        "240": ("1mo", "1h"),
        "30": ("5d", "30m"),
        "15": ("5d", "15m"),
        "5": ("5d", "5m"),
        "1": ("1d", "1m"),
        "3": ("5d", "5m"),
    }
    period, interval = period_map.get(tf, ("6mo", "1d"))
    ohlcv = get_ohlcv(t, period=period, interval=interval)
    tech = get_technicals(t, period="6mo" if period in ("6mo", "2y", "5y") else "3mo")

    price = ohlcv.get("current_price")
    # Re-normalize so any upstream sort drift cannot put range extremes first
    from src.analysis.toolkit import normalize_sr_levels

    supports, resistances = normalize_sr_levels(
        ohlcv.get("support_levels") or [],
        ohlcv.get("resistance_levels") or [],
        float(price) if price is not None else None,
        n_levels=5,
    )

    structure = "unknown"
    if price is not None and supports and resistances:
        try:
            nearest_s = supports[0]
            nearest_r = resistances[0]
            if float(price) >= float(nearest_r) * 0.995:
                structure = "at_or_through_resistance"
            elif float(price) <= float(nearest_s) * 1.005:
                structure = "at_or_through_support"
            else:
                structure = "mid_range"
        except (TypeError, ValueError):
            structure = "unknown"

    # Pull a few indicator fields without dumping entire blob
    tech_excerpt: dict[str, Any] = {}
    if isinstance(tech, dict):
        for key in (
            "rsi",
            "rsi_14",
            "macd",
            "macd_signal",
            "ema_9",
            "ema_20",
            "ema_50",
            "sma_20",
            "sma_50",
            "sma_200",
            "atr",
            "momentum",
            "trend",
            "vwap",
            "rvol",
            "volume_ratio",
        ):
            if key in tech:
                tech_excerpt[key] = tech[key]
        # Nested common shapes
        for nest in ("indicators", "raven", "models"):
            if isinstance(tech.get(nest), dict):
                for k, v in list(tech[nest].items())[:12]:
                    tech_excerpt[f"{nest}.{k}"] = v

    narrative_bits = [
        f"{t} last={price} timeframe={tf}",
        f"supports={supports[:3]} resistances={resistances[:3]}",
        f"structure={structure}",
    ]
    if tech_excerpt:
        narrative_bits.append(f"indicators={tech_excerpt}")

    return {
        "ticker": t,
        "timeframe": tf,
        "price": price,
        "change_pct": ohlcv.get("change_pct"),
        "support_levels": supports[:5],
        "resistance_levels": resistances[:5],
        "high_52w": ohlcv.get("high_52w"),
        "low_52w": ohlcv.get("low_52w"),
        "volume_avg": ohlcv.get("volume_avg"),
        "structure": structure,
        "indicators": tech_excerpt,
        "explanation": " | ".join(str(b) for b in narrative_bits),
        "grounding": "get_ohlcv+get_technicals",
    }


def explain_ta_from_tools(ticker: str, timeframe: str = "D") -> dict[str, Any]:
    """TA narrative fields grounded only in tool data."""
    levels = grounded_levels(ticker, timeframe)
    price = levels.get("price")
    supports = levels.get("support_levels") or []
    resistances = levels.get("resistance_levels") or []
    structure = levels.get("structure")
    inds = levels.get("indicators") or {}

    bullets = []
    if price is not None:
        bullets.append(f"Price {price} (source: yfinance OHLCV).")
    if supports:
        bullets.append(f"Nearest supports from bar pivots: {supports[:3]}.")
    if resistances:
        bullets.append(f"Nearest resistances from bar pivots: {resistances[:3]}.")
    bullets.append(f"Structure label: {structure}.")
    if inds:
        # Prefer RSI-ish keys
        rsi = inds.get("rsi") or inds.get("rsi_14")
        if rsi is not None:
            bullets.append(f"RSI reading: {rsi}.")
        for k in ("ema_20", "ema_50", "sma_200", "atr", "rvol", "volume_ratio"):
            if k in inds and inds[k] is not None:
                bullets.append(f"{k}={inds[k]}")

    return {
        **levels,
        "ta_bullets": bullets,
        "ta_summary": " ".join(bullets),
    }
