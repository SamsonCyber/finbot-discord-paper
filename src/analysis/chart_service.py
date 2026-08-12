"""Unified chart fetch for the Discord bot.

Every Discord surface that shows a ticker chart (``!chart``, the scanner
setup pipeline, any future feed) routes through ``fetch_chart`` so we
get one consistent image style: a live TradingView screenshot from the
desktop's chart service (the same one that feeds the Raven /chart tab
and the scanner → TV pipeline).

When the TV service is unreachable — TradingView Desktop closed,
desktop offline, token mismatch — we fall back to the matplotlib chart
from yfinance so the bot always posts *something*. The fallback is
labelled so readers know they're looking at the degraded version.

Config is read from ``src.discord.config``:
- ``CHART_SERVICE_URL``      base URL (default http://192.168.1.247:8765 desktop TV host)
- ``CHART_SERVICE_TOKEN_FILE``  path to the shared secret
- ``CHART_SERVICE_TIMEOUT``  request timeout in seconds

Primary is real TradingView on the dedicated desktop host — never CT200
matplotlib_pve (:8766). Matplotlib is labeled fallback only.
"""

from __future__ import annotations

import asyncio
import io
import logging
from dataclasses import dataclass
from pathlib import Path

from src.discord.config import (
    CHART_SERVICE_CONNECT_TIMEOUT,
    CHART_SERVICE_TIMEFRAMES,
    CHART_SERVICE_TIMEOUT,
    CHART_SERVICE_TOKEN_FILE,
    CHART_SERVICE_URL,
)

try:
    from src.discord.config import CHART_REMOTE_ENABLED
except Exception:  # pragma: no cover
    CHART_REMOTE_ENABLED = bool(CHART_SERVICE_URL)


logger = logging.getLogger(__name__)

# Map the bot's friendly timeframe names to the TV service's codes.
_TF_ALIAS: dict[str, str] = {
    "daily": "D", "d": "D", "1d": "D",
    "weekly": "W", "w": "W", "1w": "W",
    "monthly": "M", "m": "M", "1mo": "M",
    "4h": "240", "60m": "60", "1h": "60", "30m": "30", "15m": "15", "5m": "5", "1m": "1",
}


@dataclass
class ChartResult:
    """Chart fetch outcome. ``bytes_`` is the PNG payload on success."""

    bytes_: bytes | None
    source: str        # "tv" | "matplotlib" | "none" (durable product labels)
    error: str = ""    # human-readable reason when source != "tv"
    audit_passed: bool | None = None   # None = not audited; set by fetch_chart
    audit_reasons: list[str] | None = None
    audit_attempts: int = 0            # how many captures we tried before shipping

    def __post_init__(self) -> None:
        # Normalize so fallback never ships as a free-form TV alias.
        try:
            from src.analysis.chart_snapshot import normalize_source

            self.source = normalize_source(self.source)
        except Exception:
            s = (self.source or "none").strip().lower()
            if s in ("mpl", "fallback", "yfinance", "local", "backup"):
                self.source = "matplotlib"
            elif s in ("tradingview", "remote"):
                self.source = "tv"

    @property
    def ok(self) -> bool:
        return self.bytes_ is not None

    @property
    def source_label(self) -> str:
        """User-visible tag: TradingView vs fallback (matplotlib) vs no image."""
        try:
            from src.analysis.chart_snapshot import source_display_label

            return source_display_label(self.source)
        except Exception:
            if self.source == "tv":
                return "TradingView"
            if self.source == "matplotlib":
                return "fallback (matplotlib)"
            return "no image"

    @property
    def is_fallback(self) -> bool:
        return self.source == "matplotlib"


def _canon_tf(timeframe: str) -> str:
    """Normalise a timeframe string to a code the TV service accepts."""
    tf = timeframe.strip()
    lower = tf.lower()
    if lower in _TF_ALIAS:
        return _TF_ALIAS[lower]
    upper = tf.upper()
    if upper in CHART_SERVICE_TIMEFRAMES:
        return upper
    return "D"   # safe default — the most common chart anyone asks for


def _read_token() -> str | None:
    path = Path(CHART_SERVICE_TOKEN_FILE)
    if not path.exists():
        return None
    try:
        return path.read_text(encoding="utf-8").strip() or None
    except Exception:
        return None


def _timeouts() -> tuple[float, float]:
    """(connect_s, read_s) — read is long; TV hard capture is often 15–35s."""
    import os

    try:
        connect = float(os.environ.get("RAVEN_CHART_CONNECT_TIMEOUT", CHART_SERVICE_CONNECT_TIMEOUT))
    except (TypeError, ValueError):
        connect = 3.0
    try:
        read = float(os.environ.get("RAVEN_CHART_TIMEOUT", CHART_SERVICE_TIMEOUT))
    except (TypeError, ValueError):
        read = 50.0
    return max(0.5, connect), max(15.0, read)


def chart_service_health() -> dict:
    """Fast /health probe for the desktop chart host (no capture)."""
    import os

    url = (os.environ.get("RAVEN_CHART_SERVICE_URL") or CHART_SERVICE_URL or "").strip()
    if not url:
        return {"ok": False, "error": "RAVEN_CHART_SERVICE_URL unset", "tv_connected": False}
    try:
        import requests
    except ImportError:
        return {"ok": False, "error": "requests missing", "tv_connected": False}
    connect, _ = _timeouts()
    try:
        resp = requests.get(
            f"{url.rstrip('/')}/health",
            timeout=(connect, min(5.0, connect + 2.0)),
        )
        data = {}
        try:
            data = resp.json() if resp.content else {}
        except Exception:
            data = {}
        return {
            "ok": resp.status_code == 200 and bool(data.get("ok", True)),
            "http": resp.status_code,
            "tv_connected": bool(data.get("tv_connected")),
            "latency_ms": None,
            "raw": data,
            "url": url,
        }
    except Exception as e:
        return {
            "ok": False,
            "error": f"{type(e).__name__}: {e}",
            "tv_connected": False,
            "url": url,
        }


def _request_tv_chart_sync(
    ticker: str,
    timeframe: str,
    mode: str = "snapshot",
    *,
    max_total_s: float | None = None,
) -> ChartResult:
    """Remote TV chart host (LAN desktop). Multi-user safe on the server side.

    Enable with RAVEN_CHART_SERVICE_URL + token file.

    Pipeline (kept simple on purpose):
      0. GET /health (fail fast if host/CDP dead)
      1. POST /chart mode=snapshot|hard  (server: PNG cache + in-flight coalesce + TV lock)
      2. One hard retry if snapshot failed *without* timing out
         (timeout already burned budget; skip hard so mpl/agent wall can finish)

    max_total_s: optional wall for this call (connect + posts). Agent tools
    pass a budget so snapshot+hard cannot consume a full CASUAL turn.
    """
    import os
    import threading
    import time

    url = (os.environ.get("RAVEN_CHART_SERVICE_URL") or CHART_SERVICE_URL or "").strip()
    remote_flag = os.environ.get("RAVEN_CHART_REMOTE", "auto").strip().lower()
    if remote_flag in ("0", "false", "off", "no"):
        url = ""
    if not url:
        return ChartResult(
            None, "none",
            "remote chart service disabled (local matplotlib path)",
        )
    try:
        import requests
    except ImportError:
        return ChartResult(None, "none", "requests package missing")

    token = _read_token()
    if not token:
        return ChartResult(
            None, "none",
            f"TV token file missing: {CHART_SERVICE_TOKEN_FILE}",
        )

    # Process-local coalesce: many agent turns / tools for same ticker+TF
    # should not open N HTTP connections to the single TV host.
    cache_key = f"{(ticker or '').upper()}|{(timeframe or 'D').upper()}"
    flight_map: dict = getattr(_request_tv_chart_sync, "_flight", None)
    if flight_map is None:
        flight_map = {}
        _request_tv_chart_sync._flight = flight_map  # type: ignore[attr-defined]
        _request_tv_chart_sync._flight_lock = threading.Lock()  # type: ignore[attr-defined]
    flock: threading.Lock = _request_tv_chart_sync._flight_lock  # type: ignore[attr-defined]

    leader = False
    with flock:
        flight = flight_map.get(cache_key)
        if flight is not None:
            flight["waiters"] = int(flight.get("waiters") or 0) + 1
            event = flight["event"]
        else:
            flight = {"event": threading.Event(), "result": None, "waiters": 0}
            flight_map[cache_key] = flight
            event = flight["event"]
            leader = True

    if not leader:
        _, wait_read = _timeouts()
        # Waiters share the leader's wall; do not add a long extra hang.
        waiter_budget = float(wait_read) + 5.0
        if max_total_s is not None:
            waiter_budget = min(waiter_budget, max(1.0, float(max_total_s) + 2.0))
        event.wait(timeout=waiter_budget)
        res = flight.get("result")
        if isinstance(res, ChartResult):
            return res
        return ChartResult(None, "none", "coalesce wait failed")

    try:
        base = url.rstrip("/")
        headers = {"X-Raven-Token": token, "Content-Type": "application/json"}
        # Fair multi-user rate limit on the chart host
        try:
            from src.agent.user_prefs import bound_user_id

            uid = bound_user_id()
            if uid:
                headers["X-Raven-User"] = str(uid)
        except Exception:
            pass

        connect_s, read_s = _timeouts()
        t0 = time.monotonic()
        budget = float(max_total_s) if max_total_s is not None else None
        errors: list[str] = []
        saw_timeout = False

        def _remaining() -> float | None:
            if budget is None:
                return None
            return budget - (time.monotonic() - t0)

        health = chart_service_health()
        if not health.get("ok"):
            result = ChartResult(
                None,
                "none",
                f"chart host unhealthy: {health.get('error') or health.get('http') or 'unknown'}",
            )
            flight["result"] = result
            return result
        if health.get("tv_connected") is False:
            errors.append("health: tv_connected=false (TradingView CDP down)")

        def _post_chart(req_mode: str, read_budget: float) -> ChartResult | None:
            nonlocal saw_timeout
            rem = _remaining()
            if rem is not None and rem < 1.0:
                errors.append(f"POST /chart mode={req_mode} skipped: tv budget exhausted")
                return None
            if rem is not None:
                read_budget = min(read_budget, max(1.0, rem - connect_s))
            body = {
                "ticker": ticker,
                "timeframe": timeframe,
                "mode": req_mode,
            }
            try:
                from src.agent.user_prefs import bound_user_id

                uid = bound_user_id()
                if uid:
                    body["user_id"] = str(uid)
            except Exception:
                pass
            try:
                resp = requests.post(
                    f"{base}/chart",
                    headers=headers,
                    json=body,
                    timeout=(connect_s, read_budget),
                )
            except requests.Timeout as e:
                saw_timeout = True
                errors.append(f"POST /chart mode={req_mode} timeout({read_budget:.0f}s): {e}")
                return None
            except Exception as e:
                errors.append(
                    f"POST /chart mode={req_mode} unreachable: {type(e).__name__}: {e}"
                )
                return None
            ct = (resp.headers.get("Content-Type") or "").lower()
            if resp.status_code == 200 and ct.startswith("image/"):
                # Honor remote engine; do not label matplotlib_pve as TradingView
                remote_src = (resp.headers.get("X-Raven-Source") or "").strip().lower()
                if remote_src in ("matplotlib", "matplotlib_pve", "mpl", "fallback"):
                    return ChartResult(
                        resp.content,
                        "matplotlib",
                        "remote chart host (matplotlib PVE)",
                    )
                if health.get("tv_connected") is False and remote_src:
                    return ChartResult(
                        resp.content,
                        "matplotlib",
                        f"remote chart host engine={remote_src}",
                    )
                return ChartResult(resp.content, "tv")
            try:
                body_j = resp.json() or {}
                msg = body_j.get("error") or resp.text[:160]
                extra = []
                if body_j.get("missing_studies"):
                    extra.append(f"missing={body_j.get('missing_studies')}")
                if body_j.get("via"):
                    extra.append(f"via={body_j.get('via')}")
                if extra:
                    msg = f"{msg} ({'; '.join(extra)})"
            except Exception:
                msg = resp.text[:160]
            errors.append(f"POST /chart mode={req_mode} HTTP {resp.status_code}: {msg}")
            return None

        # Cap per-attempt read when a total budget is set.
        # Old 55% split (budget 35 → snap 19s) timed out healthy TV hard captures
        # (~25s) and always fell to matplotlib. Give snapshot nearly the full wall.
        snap_read = read_s
        if budget is not None:
            snap_read = min(read_s, max(12.0, budget - connect_s - 1.0))

        hit = _post_chart(mode or "snapshot", snap_read)
        if hit is not None:
            flight["result"] = hit
            return hit
        # Hard retry re-runs full createStudy layout on the TV host and has been
        # hanging Store TradingView (MoAppHang). Default OFF; opt in with
        # FINBOT_TV_HARD_RETRY=1 when CDP is known stable.
        allow_hard = os.environ.get("FINBOT_TV_HARD_RETRY", "0").strip().lower() in (
            "1",
            "true",
            "on",
            "yes",
        )
        if (mode or "snapshot") != "hard" and not saw_timeout and allow_hard:
            hard_read = read_s
            rem = _remaining()
            if rem is not None:
                if rem < 3.0:
                    errors.append("hard retry skipped: tv budget exhausted after snapshot")
                else:
                    hard_read = min(read_s, max(3.0, rem - connect_s))
                    hit = _post_chart("hard", hard_read)
                    if hit is not None:
                        flight["result"] = hit
                        return hit
            else:
                hit = _post_chart("hard", hard_read)
                if hit is not None:
                    flight["result"] = hit
                    return hit
        elif saw_timeout:
            errors.append("hard retry skipped after timeout (preserve turn budget)")
        elif (mode or "snapshot") != "hard" and not allow_hard:
            errors.append("hard retry skipped (FINBOT_TV_HARD_RETRY off; TV stability)")

        result = ChartResult(None, "none", "; ".join(errors) or "TV service failed")
        flight["result"] = result
        return result
    finally:
        flight["event"].set()
        with flock:
            cur = flight_map.get(cache_key)
            if cur is flight:
                flight_map.pop(cache_key, None)


def _matplotlib_fallback(ticker: str, timeframe: str) -> ChartResult:
    """yfinance + matplotlib — historical bot chart, used when TV is
    unreachable so Discord posts aren't chart-less."""
    try:
        from src.analysis.chart_image import generate_chart_from_yfinance
    except Exception as e:
        return ChartResult(None, "none", f"fallback import failed: {e}")

    # Friendly label → (period, interval, label) for the fallback renderer.
    tf_lower = timeframe.lower()
    period_interval = {
        "d": ("3mo",  "1d",  "Daily"),
        "w": ("1y",   "1wk", "Weekly"),
        "m": ("5y",   "1mo", "Monthly"),
        "60": ("5d",  "1h",  "1H"),
        "240": ("1mo","1h",  "4H"),
    }
    code = _canon_tf(timeframe).lower()
    period, interval, label = period_interval.get(
        code, period_interval.get(tf_lower, ("3mo", "1d", "Daily")),
    )

    try:
        import os

        # Optional agent speed knob (default 150). Measured via chart_stress_bench.
        try:
            dpi = int(os.environ.get("RAVEN_CHART_MPL_DPI", "150"))
        except (TypeError, ValueError):
            dpi = 150
        buf = generate_chart_from_yfinance(
            ticker, period, interval, label, dpi=dpi
        )
    except Exception as e:
        return ChartResult(None, "none", f"matplotlib failed: {e}")
    if not buf:
        return ChartResult(None, "none", "matplotlib returned empty buffer")
    data = buf.getvalue() if isinstance(buf, io.BytesIO) else bytes(buf)
    return ChartResult(data, "matplotlib", "TV service unavailable")


def _audit_sync(data: bytes) -> tuple[bool, list[str]]:
    """Run the heuristic audit on chart bytes. Matplotlib charts get the
    same treatment. Overlays are NOT expected here — the daily feed posts
    raw captures; the /chart-queue skill is what draws trade plans."""
    try:
        from src.chart_audit import audit_bytes
    except Exception as e:
        logger.warning("chart_audit unavailable, skipping gate: %s", e)
        return True, []
    try:
        r = audit_bytes(data, drawn_overlays_expected=False)
        return bool(r.passed), list(r.reasons)
    except Exception as e:
        logger.warning("chart_audit raised, skipping gate: %s", e)
        return True, []


def _simple_tv_budget_s() -> float:
    """TV wall for product pulls. Must cover healthy hard captures (~25s)."""
    import os

    try:
        v = float(os.environ.get("RAVEN_CHART_SIMPLE_BUDGET_S", "45"))
    except (TypeError, ValueError):
        v = 45.0
    return max(12.0, min(90.0, v))


async def fetch_chart(
    ticker: str,
    timeframe: str = "D",
    *,
    allow_fallback: bool = True,
    audit: bool = True,
    tv_retries: int = 1,
    fail_fast: bool = True,
    max_total_s: float | None = None,
) -> ChartResult:
    """Primary Discord entry. TV preferred; matplotlib is hot standby.

    Wait for TV up to budget while matplotlib prepares in parallel. Ship TV
    when it lands. Ship mpl only if TV fails or times out. Never raises.
    """
    t = (ticker or "").strip().upper()
    if not t:
        return ChartResult(None, "none", "empty ticker",
                            audit_passed=False, audit_reasons=["empty_ticker"])

    tf = _canon_tf(timeframe)

    budget = max_total_s
    if budget is None and fail_fast:
        budget = _simple_tv_budget_s()
    if fail_fast:
        tv_retries = 0

    def _tv_once(
        _t: str = t,
        _tf: str = tf,
        _budget: float | None = budget,
    ) -> ChartResult:
        if _budget is not None:
            return _request_tv_chart_sync(_t, _tf, max_total_s=_budget)
        return _request_tv_chart_sync(_t, _tf)

    async def _accept(res: ChartResult, attempts: int) -> ChartResult:
        if not res.ok:
            res.audit_attempts = attempts
            return res
        if not audit:
            res.audit_attempts = attempts
            return res
        ok, reasons = await asyncio.to_thread(_audit_sync, res.bytes_)
        res.audit_passed = ok
        res.audit_reasons = reasons if not ok else []
        res.audit_attempts = attempts
        if ok:
            return res
        return ChartResult(
            None,
            "none",
            f"audit failed: {reasons}",
            audit_passed=False,
            audit_reasons=list(reasons),
            audit_attempts=attempts,
        )

    # TV only
    if not allow_fallback:
        attempts = 0
        last: ChartResult | None = None
        for _ in range(max(1, tv_retries + 1)):
            attempts += 1
            last = await asyncio.to_thread(_tv_once)
            accepted = await _accept(last, attempts)
            if accepted.ok:
                return accepted
            if fail_fast:
                break
        out = last if last is not None else ChartResult(None, "none", "no TV result")
        out.audit_attempts = attempts
        return out

    import os

    remote_flag = os.environ.get("RAVEN_CHART_REMOTE", "auto").strip().lower()
    url = (os.environ.get("RAVEN_CHART_SERVICE_URL") or CHART_SERVICE_URL or "").strip()
    if remote_flag in ("0", "false", "off", "no"):
        url = ""
    if not url:
        mpl = await asyncio.to_thread(_matplotlib_fallback, t, tf)
        return await _accept(mpl, 1)

    # TV preferred; mpl prepares in parallel as standby.
    tv_task = asyncio.create_task(asyncio.to_thread(_tv_once))
    mpl_task = asyncio.create_task(asyncio.to_thread(_matplotlib_fallback, t, tf))
    errors: list[str] = []
    attempts = 0

    try:
        tv_raw = await tv_task
    except Exception as e:
        tv_raw = ChartResult(None, "none", f"{type(e).__name__}: {e}")
    attempts += 1

    if tv_raw.ok:
        accepted = await _accept(tv_raw, attempts)
        if accepted.ok:
            if not mpl_task.done():
                mpl_task.cancel()
            return accepted
        if accepted.audit_reasons:
            errors.append(f"tv audit: {accepted.audit_reasons}")
    elif tv_raw.error:
        errors.append(tv_raw.error)

    # TV missed: take mpl standby
    try:
        mpl_raw = await mpl_task
    except Exception as e:
        mpl_raw = ChartResult(None, "none", f"{type(e).__name__}: {e}")
    attempts += 1
    if mpl_raw.ok:
        if errors:
            mpl_raw.error = "; ".join(errors)
        accepted = await _accept(mpl_raw, attempts)
        if accepted.ok:
            return accepted
        if accepted.audit_reasons:
            errors.append(f"mpl audit: {accepted.audit_reasons}")
    elif mpl_raw.error:
        errors.append(mpl_raw.error)

    return ChartResult(
        None,
        "none",
        "; ".join(errors) or "TV and matplotlib both failed",
        audit_passed=False,
        audit_reasons=None,
        audit_attempts=attempts,
    )
