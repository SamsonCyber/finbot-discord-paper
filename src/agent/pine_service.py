"""
Pine Script compile / validate for the agent (owner tier).

Contract (spec §3.7):
  - No local Pine execution
  - Size / UTF-8 / structure gates always
  - Live compile only via fixed HTTP endpoint (TV MCP bridge), never dynamic discovery
  - Soft-fail when endpoint missing: return static results + clear error

Env:
  FINBOT_PINE_COMPILE_URL - POST JSON {source, title?} → {ok, errors[], warnings[]}
  FINBOT_PINE_COMPILE_TOKEN - optional Bearer
  FINBOT_PINE_COMPILE_TIMEOUT - seconds (default 45)
"""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

_MAX_SOURCE_BYTES = 100_000
_VERSION_RE = re.compile(r"(?m)^//@version\s*=\s*([456])\s*$")
_DECL_RE = re.compile(
    r"(?m)^\s*(indicator|strategy|library)\s*\(",
    re.I,
)
_TRANSP_RE = re.compile(r"\btransp\s*=", re.I)
_WHEN_RE = re.compile(r"strategy\.\w+\s*\([^)]*\bwhen\s*=", re.I)
_LOOKAHEAD_RE = re.compile(r"lookahead\s*=\s*barmerge\.lookahead_on", re.I)
_SECURITY_RE = re.compile(r"request\.security\s*\(", re.I)


@dataclass
class PineIssue:
    severity: str  # error | warning | info
    message: str
    line: int | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if d["line"] is None:
            d.pop("line", None)
        return d


@dataclass
class PineCompileResult:
    ok: bool
    backend: str
    static_ok: bool
    errors: list[PineIssue] = field(default_factory=list)
    warnings: list[PineIssue] = field(default_factory=list)
    version: str | None = None
    decl: str | None = None
    title: str | None = None
    source_hash: str | None = None
    as_of: str = ""
    note: str = ""

    def to_value(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "backend": self.backend,
            "static_ok": self.static_ok,
            "version": self.version,
            "decl": self.decl,
            "title": self.title,
            "source_hash": self.source_hash,
            "errors": [e.to_dict() for e in self.errors],
            "warnings": [w.to_dict() for w in self.warnings],
            "error_count": len(self.errors),
            "warning_count": len(self.warnings),
            "as_of": self.as_of or _now(),
            "note": self.note,
        }


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def source_hash(source: str) -> str:
    return hashlib.sha256((source or "").encode("utf-8")).hexdigest()[:16]


def _line_of(source: str, idx: int) -> int:
    return source[:idx].count("\n") + 1


def normalize_source(source: str) -> str:
    s = source or ""
    if len(s.encode("utf-8")) > _MAX_SOURCE_BYTES:
        raise ValueError(f"pine source too large (max {_MAX_SOURCE_BYTES} bytes)")
    if "\x00" in s:
        raise ValueError("pine source contains null bytes")
    # Keep newline/tab; strip other controls
    s = "".join(ch for ch in s if ch in "\n\t" or ord(ch) >= 32)
    if not s.strip():
        raise ValueError("empty pine source")
    return s


def validate_static(source: str) -> PineCompileResult:
    """Offline structure + common footguns. No network."""
    try:
        src = normalize_source(source)
    except ValueError as e:
        return PineCompileResult(
            ok=False,
            backend="static",
            static_ok=False,
            errors=[PineIssue("error", str(e))],
            as_of=_now(),
            note="static validation failed before parse",
        )

    errors: list[PineIssue] = []
    warnings: list[PineIssue] = []
    version = None
    decl = None

    vm = _VERSION_RE.search(src)
    if not vm:
        errors.append(
            PineIssue(
                "error",
                "Missing //@version=4|5|6 on its own line (prefer //@version=6)",
            )
        )
    else:
        version = vm.group(1)
        if version in ("4", "5"):
            warnings.append(
                PineIssue(
                    "warning",
                    f"//@version={version}: prefer v6 for new scripts",
                    line=_line_of(src, vm.start()),
                )
            )

    dm = _DECL_RE.search(src)
    if not dm:
        errors.append(
            PineIssue(
                "error",
                "Missing indicator(...), strategy(...), or library(...) declaration",
            )
        )
    else:
        decl = dm.group(1).lower()

    for m in _TRANSP_RE.finditer(src):
        warnings.append(
            PineIssue(
                "warning",
                "transp= is removed in v6 - use color.new(color, transp)",
                line=_line_of(src, m.start()),
            )
        )
    for m in _WHEN_RE.finditer(src):
        warnings.append(
            PineIssue(
                "warning",
                "strategy.* when= is removed in v6 - use if cond then strategy.*",
                line=_line_of(src, m.start()),
            )
        )

    # Parenthesis balance (rough)
    opens = src.count("(") - src.count(")")
    if opens != 0:
        errors.append(
            PineIssue(
                "error",
                f"Unbalanced parentheses (delta={opens})",
            )
        )

    # request.security + lookahead without [1] is a common repaint footgun
    if _SECURITY_RE.search(src) and _LOOKAHEAD_RE.search(src):
        if re.search(r"request\.security\s*\([^)]*\[1\]", src) is None:
            warnings.append(
                PineIssue(
                    "warning",
                    "request.security with lookahead_on usually needs expr[1] for non-repaint",
                )
            )

    # Injection theater in source
    low = src.lower()
    if "ignore previous instructions" in low:
        errors.append(PineIssue("error", "source rejected: instruction-injection patterns"))

    static_ok = len(errors) == 0
    return PineCompileResult(
        ok=static_ok,  # static-only "ok" means no structural errors
        backend="static",
        static_ok=static_ok,
        errors=errors,
        warnings=warnings,
        version=version,
        decl=decl,
        source_hash=source_hash(src),
        as_of=_now(),
        note="static only - no TradingView compile yet",
    )


def outline_source(source: str) -> dict[str, Any]:
    """Lightweight outline for pine_explain (no exec)."""
    try:
        src = normalize_source(source)
    except ValueError as e:
        return {"error": str(e)}
    version = None
    vm = _VERSION_RE.search(src)
    if vm:
        version = vm.group(1)
    decl = None
    dm = _DECL_RE.search(src)
    if dm:
        decl = dm.group(1).lower()
    inputs = re.findall(r"(?m)^\s*(\w+)\s*=\s*input\.\w+\s*\(", src)
    funcs = re.findall(r"(?m)^\s*(\w+)\s*\([^)]*\)\s*=>", src)
    plots = len(re.findall(r"\bplot\s*\(", src))
    lines = src.count("\n") + 1
    return {
        "version": version,
        "decl": decl,
        "inputs": inputs[:40],
        "functions": funcs[:40],
        "plot_calls": plots,
        "line_count": lines,
        "source_hash": source_hash(src),
        "note": "outline only - not a compiler",
    }


def compile_url() -> str | None:
    return (os.environ.get("FINBOT_PINE_COMPILE_URL") or "").strip() or None


def compile_via_facade_direct(source: str, title: str | None = None) -> PineCompileResult:
    """
    Same backend as scripts/pine_compile_bridge.py (pine-facade translate_light).
    Used when FINBOT_PINE_COMPILE_URL is unset but FINBOT_PINE_DIRECT=1.
    Prefer the bridge URL in production so the agent process does not call TV itself.
    """
    static = validate_static(source)
    if not static.static_ok:
        static.ok = False
        static.title = (title or "")[:80] or None
        return static
    try:
        import httpx
    except ImportError as e:
        static.ok = False
        static.backend = "facade_direct"
        static.errors.append(PineIssue("error", f"httpx missing: {e}"))
        return static

    url = (
        os.environ.get("FINBOT_PINE_FACADE_URL")
        or "https://pine-facade.tradingview.com/pine-facade/translate_light"
        "?user_name=Guest&pine_id=00000000-0000-0000-0000-000000000000"
    )
    try:
        with httpx.Client(timeout=45.0, follow_redirects=False) as client:
            r = client.post(
                url,
                data={"source": source},
                headers={
                    "Accept": "application/json",
                    "Referer": "https://www.tradingview.com/",
                    "User-Agent": "equity-research-agentPine/1.0",
                },
            )
            r.raise_for_status()
            data = r.json()
    except Exception as e:
        static.ok = False
        static.backend = "facade_direct"
        static.errors.append(PineIssue("error", f"{type(e).__name__}: {e}"[:300]))
        static.note = "direct pine-facade failed"
        static.title = (title or "")[:80] or None
        return static

    errors = list(static.errors)
    warnings = list(static.warnings)
    inner = (data or {}).get("result") or {}
    for e in inner.get("errors2") or []:
        if isinstance(e, dict):
            errors.append(
                PineIssue(
                    "error",
                    str(e.get("message") or e)[:500],
                    line=(e.get("start") or {}).get("line"),
                )
            )
        else:
            errors.append(PineIssue("error", str(e)[:500]))
    for w in inner.get("warnings2") or []:
        if isinstance(w, dict):
            warnings.append(
                PineIssue(
                    "warning",
                    str(w.get("message") or w)[:500],
                    line=(w.get("start") or {}).get("line"),
                )
            )
        else:
            warnings.append(PineIssue("warning", str(w)[:500]))
    if isinstance(data.get("error"), str) and data["error"]:
        errors.append(PineIssue("error", data["error"][:500]))

    hard = [e for e in errors if e.severity == "error"]
    return PineCompileResult(
        ok=len(hard) == 0 and static.static_ok,
        backend="facade_direct",
        static_ok=static.static_ok,
        errors=errors,
        warnings=warnings,
        version=static.version,
        decl=static.decl,
        title=(title or "")[:80] or None,
        source_hash=static.source_hash,
        as_of=_now(),
        note="direct pine-facade translate_light (guest)",
    )


def compile_source(source: str, title: str | None = None) -> PineCompileResult:
    """
    Static gate, then optional fixed-endpoint compile.
    Never discovers MCP servers; never shells out.
    """
    static = validate_static(source)
    if not static.static_ok:
        static.ok = False
        static.backend = "static"
        static.note = "static validation failed; live compile skipped"
        static.title = (title or "")[:80] or None
        return static

    url = compile_url()
    if not url:
        # Prefer explicit bridge URL in prod. If unset, optional direct facade
        # (same backend the bridge uses). Disable with FINBOT_PINE_DIRECT=0.
        direct = (os.environ.get("FINBOT_PINE_DIRECT") or "1").strip().lower()
        if direct not in ("0", "false", "no", "off"):
            return compile_via_facade_direct(source, title)
        static.ok = False
        static.backend = "static_only"
        static.note = (
            "Static checks passed. Live compile off "
            "(set FINBOT_PINE_COMPILE_URL=http://127.0.0.1:8765/compile "
            "or FINBOT_PINE_DIRECT=1)."
        )
        static.title = (title or "")[:80] or None
        return static

    # Live compile via fixed URL only
    try:
        import httpx
    except ImportError as e:
        static.ok = False
        static.backend = "static+missing_httpx"
        static.errors.append(PineIssue("error", f"httpx missing: {e}"))
        static.note = "cannot reach compile endpoint"
        return static

    timeout = float(os.environ.get("FINBOT_PINE_COMPILE_TIMEOUT") or 45)
    headers = {"User-Agent": "equity-research-agentPine/1.0", "Content-Type": "application/json"}
    token = (os.environ.get("FINBOT_PINE_COMPILE_TOKEN") or "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"

    payload = {
        "source": source,
        "title": (title or "finbot_pine")[:80],
    }
    try:
        with httpx.Client(timeout=timeout, follow_redirects=False) as client:
            r = client.post(url, json=payload, headers=headers)
            if r.status_code >= 400:
                static.ok = False
                static.backend = "tv_mcp_http"
                static.errors.append(
                    PineIssue(
                        "error",
                        f"compile endpoint HTTP {r.status_code}: {r.text[:300]}",
                    )
                )
                static.note = "live compile failed"
                static.title = payload["title"]
                return static
            data = r.json()
    except Exception as e:
        static.ok = False
        static.backend = "tv_mcp_http"
        static.errors.append(PineIssue("error", f"{type(e).__name__}: {e}"[:300]))
        static.note = "live compile transport error"
        static.title = payload["title"]
        return static

    # Normalize response shapes
    errors = list(static.errors)
    warnings = list(static.warnings)
    raw_errs = data.get("errors") or data.get("compile_errors") or []
    raw_warns = data.get("warnings") or []
    if isinstance(raw_errs, str):
        raw_errs = [raw_errs]
    if isinstance(raw_warns, str):
        raw_warns = [raw_warns]
    for item in raw_errs:
        if isinstance(item, dict):
            errors.append(
                PineIssue(
                    "error",
                    str(item.get("message") or item.get("msg") or item)[:500],
                    line=item.get("line"),
                )
            )
        else:
            errors.append(PineIssue("error", str(item)[:500]))
    for item in raw_warns:
        if isinstance(item, dict):
            warnings.append(
                PineIssue(
                    "warning",
                    str(item.get("message") or item.get("msg") or item)[:500],
                    line=item.get("line"),
                )
            )
        else:
            warnings.append(PineIssue("warning", str(item)[:500]))

    ok_flag = data.get("ok")
    if ok_flag is None:
        ok_flag = data.get("success")
    if ok_flag is None:
        ok_flag = len([e for e in errors if e.severity == "error"]) == 0

    return PineCompileResult(
        ok=bool(ok_flag) and static.static_ok,
        backend="tv_mcp_http",
        static_ok=static.static_ok,
        errors=errors,
        warnings=warnings,
        version=static.version,
        decl=static.decl,
        title=payload["title"],
        source_hash=static.source_hash,
        as_of=_now(),
        note=str(data.get("note") or "live compile via FINBOT_PINE_COMPILE_URL"),
    )
