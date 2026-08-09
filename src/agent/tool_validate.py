"""Tool argument validation + schema enforcement.

Used before dispatch in ToolRegistry.call. URL policy is shared with egress.
"""

from __future__ import annotations

from typing import Any

from src.agent.safe_ticker import safe_ticker

_TICKER_ABUSE = ("..", "/", "\\", ";", "|", "`", "$", " ", "\n", "\r", "\t")
_URL_TOOLS = frozenset({"web_fetch", "get_sec_filing_body", "audit_claim"})
_SEC_URL_TOOLS = frozenset({"get_sec_filing_body", "audit_claim"})
_URL_KEYS = ("url", "filing_url")
_LIMIT_KEYS = ("limit", "max_results", "count", "max_chars", "max_items")
_X_QUERY_BAD = ("file:", "`", "$(", "&&", "|", "rm ")


def _validate_one_ticker(raw: Any) -> tuple[bool, str | None, str | None]:
    """Return (ok, error, normalized_ticker)."""
    if raw is None:
        return False, "invalid ticker", None
    s = str(raw).strip()
    if not s or any(x in s for x in _TICKER_ABUSE):
        return False, "invalid ticker", None
    t = safe_ticker(s)
    if not t or len(t) > 12:
        return False, "invalid ticker", None
    expected = "".join(c for c in s.upper() if c.isalnum() or c in ".-^")[:10]
    if t != expected:
        return False, "invalid ticker", None
    return True, None, t


def _validate_url(tool: str, key: str, raw: Any) -> str | None:
    """HTTPS + optional sec.gov + egress.validate_url (single policy)."""
    if not raw:
        return None
    url = str(raw).strip()
    if not url:
        return None
    if not url.startswith("https://"):
        return f"{key} must be https"
    low = url.lower()
    if tool in _SEC_URL_TOOLS and "sec.gov" not in low:
        return f"{key} must be a sec.gov URL"
    try:
        from src.agent.egress import validate_url

        verdict = validate_url(url, resolve_dns=False)
    except Exception as e:
        return f"{key} blocked: egress check failed ({e})"
    if not verdict.ok:
        return f"{key} blocked: {verdict.reason or 'egress deny'}"
    return None


def _clamp_limit(key: str, raw: Any) -> tuple[bool, str | None, int | None]:
    try:
        val = int(raw)
    except (ValueError, TypeError):
        return False, f"{key} must be int", None
    if key == "max_chars":
        if val < 500 or val > 12000:
            return False, f"{key} out of range (500-12000)", None
    elif val < 1 or val > 100:
        return False, f"{key} out of range (1-100)", None
    return True, None, val


def validate_tool_args(name: str, args: dict[str, Any]) -> tuple[bool, str | None]:
    """Return (ok, error_msg). Mutates args in place with normalized values."""
    if not isinstance(args, dict):
        return False, "arguments must be object"

    if "ticker" in args:
        ok, err, t = _validate_one_ticker(args["ticker"])
        if not ok:
            return False, err
        args["ticker"] = t

    if "tickers" in args:
        raw_list = args["tickers"]
        if isinstance(raw_list, str):
            raw_list = [x.strip() for x in raw_list.split(",") if x.strip()]
        if not isinstance(raw_list, list) or len(raw_list) > 20:
            return False, "invalid tickers list"
        cleaned: list[str] = []
        for item in raw_list:
            ok, err, t = _validate_one_ticker(item)
            if not ok or not t:
                return False, f"invalid tickers list: {err or 'bad item'}"
            cleaned.append(t)
        args["tickers"] = cleaned

    if name in _URL_TOOLS:
        for key in _URL_KEYS:
            if key not in args:
                continue
            err = _validate_url(name, key, args.get(key))
            if err:
                return False, err

    for key in _LIMIT_KEYS:
        if key not in args:
            continue
        ok, err, val = _clamp_limit(key, args[key])
        if not ok:
            return False, err
        args[key] = val

    if name.startswith("x_") and "query" in args:
        q = str(args["query"]).lower()
        if any(token in q for token in _X_QUERY_BAD):
            return False, "query contains suspicious tokens"

    return True, None
