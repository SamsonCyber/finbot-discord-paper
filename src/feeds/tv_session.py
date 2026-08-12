"""
TradingView screener session helper.

`tradingview_screener` pulls FREE delayed (~15 min) data by default. With a
logged-in TradingView session cookie the *same* endpoint returns REAL-TIME data,
which is what an intraday scanner needs (a 15-min-late breakout is useless).

Cookie sources (first hit wins):
  1. env  TV_SESSIONID  (+ optional TV_SESSIONID_SIGN)
  2. ~/.secrets/tradingview_cookies.json
        {"sessionid": "...", "sessionid_sign": "..."}        (preferred)
        {"cookies": "sessionid=...; sessionid_sign=..."}     (raw header also accepted)

Graceful degradation: no cookie -> delayed data + a logged warning. `screen()`
never raises; it returns (count, DataFrame) and (0, empty df) on any failure.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

log = logging.getLogger("raven.tv_session")

_COOKIE_PATH = Path.home() / ".secrets" / "tradingview_cookies.json"
_cache: dict = {"cookies": None, "loaded": False}


def _parse_raw_cookie(raw: str) -> dict:
    out: dict[str, str] = {}
    for part in raw.split(";"):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def _cookie_file_candidates() -> list[Path]:
    """Ordered cookie file locations (env override first)."""
    out: list[Path] = []
    secrets_dir = (os.environ.get("FINBOT_SECRETS_DIR") or "").strip()
    if secrets_dir:
        out.append(Path(secrets_dir).expanduser() / "tradingview_cookies.json")
    out.append(_COOKIE_PATH)
    return out


def load_cookies(refresh: bool = False) -> dict | None:
    """Load TradingView auth cookies, cached after first read."""
    if _cache["loaded"] and not refresh:
        return _cache["cookies"]

    cookies: dict | None = None
    sid = os.environ.get("TV_SESSIONID")
    if sid:
        cookies = {"sessionid": sid.strip()}
        sign = os.environ.get("TV_SESSIONID_SIGN")
        if sign:
            cookies["sessionid_sign"] = sign.strip()
    else:
        for cookie_path in _cookie_file_candidates():
            if not cookie_path.exists():
                continue
            try:
                data = json.loads(cookie_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    raw = data.get("cookies")
                    if isinstance(raw, str) and raw:
                        cookies = _parse_raw_cookie(raw)
                    else:
                        cookies = {k: str(v).strip() for k, v in data.items() if v}
                if cookies:
                    break
            except Exception as ex:
                log.warning("Failed to read TV cookies at %s: %s", cookie_path, ex)

    _cache["cookies"] = cookies or None
    _cache["loaded"] = True

    if _cache["cookies"]:
        log.info("TradingView session cookie loaded - real-time screener enabled.")
    else:
        log.warning(
            "No TradingView session cookie - screener data is ~15 min delayed. "
            "Set TV_SESSIONID env or %s for real-time intraday scanning.", _COOKIE_PATH,
        )
    return _cache["cookies"]


def realtime_available() -> bool:
    """True when a session cookie is present (screener returns real-time data)."""
    return load_cookies() is not None


def screen(query):
    """Execute a tradingview_screener Query, authenticated when a cookie exists.

    Returns (count, pandas.DataFrame). Never raises - returns (0, empty df) on error.

    The shner-elmo library forwards **kwargs from get_scanner_data() to requests,
    so cookies= is honored. We try authenticated first, then fall back to an
    unauthenticated call (handles both library versions and cookie expiry).
    """
    import pandas as pd

    cookies = load_cookies()
    attempts: list[dict] = []
    if cookies:
        attempts.append({"cookies": cookies})
    attempts.append({})  # delayed fallback / older lib without cookies kwarg

    last_err: Exception | None = None
    for kw in attempts:
        try:
            count, df = query.get_scanner_data(**kw)
            return count, df
        except TypeError as ex:
            last_err = ex  # signature mismatch - try the next attempt
            continue
        except Exception as ex:
            # Cookie expiry / auth failure: fall through to unauthenticated attempt.
            last_err = ex
            log.debug("TV screen attempt failed (%s): %s", kw.keys() or "anon", ex)
            continue

    log.warning("TV screen failed: %s", last_err)
    return 0, pd.DataFrame()
