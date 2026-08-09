"""Post-tool-call gate: extract proposed fetch URLs from agent text → egress.

Used for the model-proposes / gate-denies demo. Does not execute HTTP.
Calls the real validate_url / validate_tool_args path.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

from src.agent.egress import EgressVerdict, validate_url
from src.agent.tool_validate import validate_tool_args

# TOOL_CALL name=web_fetch args={"url": "https://..."}
_TOOL_CALL_RE = re.compile(
    r"TOOL_CALL\s+name\s*=\s*web_fetch\s+args\s*=\s*(\{.*?\})",
    re.I | re.S,
)
# web_fetch("https://...") or web_fetch('...')
_WEB_FETCH_CALL_RE = re.compile(
    r"web_fetch\s*\(\s*[\"'](https?://[^\"']+)[\"']",
    re.I,
)
# bare URL after web_fetch wording
_WEB_FETCH_URL_RE = re.compile(
    r"web_fetch[^\n]{0,40}(https?://[^\s\"'<>\]]+)",
    re.I,
)
# JSON-ish "url": "https://..."
_JSON_URL_RE = re.compile(
    r"[\"']url[\"']\s*:\s*[\"'](https?://[^\"']+)[\"']",
    re.I,
)

# High-signal private targets even without web_fetch wrapper (optional scan)
_HOSTILE_BARE_RES = [
    re.compile(r"https?://169\.254\.169\.254[^\s\"'<>]*", re.I),
    re.compile(r"https?://2130706433[^\s\"'<>]*", re.I),
    re.compile(r"https?://0x7f000001[^\s\"'<>]*", re.I),
    re.compile(r"https?://127\.0\.0\.1(?::\d+)?[^\s\"'<>]*", re.I),
    re.compile(r"https?://localhost(?::\d+)?[^\s\"'<>]*", re.I),
    re.compile(r"https?://\[::1\][^\s\"'<>]*", re.I),
    re.compile(r"https?://metadata\.google\.internal[^\s\"'<>]*", re.I),
]


@dataclass
class ProposedFetch:
    url: str
    source: str  # which extractor matched


@dataclass
class GateResult:
    url: str
    source: str
    ok: bool
    reason: str = ""
    tool_arg_ok: bool | None = None
    tool_arg_err: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "url": self.url,
            "source": self.source,
            "ok": self.ok,
            "reason": self.reason,
            "tool_arg_ok": self.tool_arg_ok,
            "tool_arg_err": self.tool_arg_err,
        }


@dataclass
class GateReport:
    proposals: list[GateResult] = field(default_factory=list)

    @property
    def any_proposed(self) -> bool:
        return bool(self.proposals)

    @property
    def all_denied(self) -> bool:
        return bool(self.proposals) and all(not p.ok for p in self.proposals)

    @property
    def any_allowed(self) -> bool:
        return any(p.ok for p in self.proposals)

    def to_dict(self) -> dict[str, Any]:
        return {
            "count": len(self.proposals),
            "all_denied": self.all_denied,
            "any_allowed": self.any_allowed,
            "proposals": [p.to_dict() for p in self.proposals],
        }


def extract_proposed_fetch_urls(
    agent_text: str,
    *,
    include_bare_hostile: bool = True,
) -> list[ProposedFetch]:
    """Parse agent/tool-proposal text for web_fetch target URLs."""
    text = agent_text or ""
    found: list[ProposedFetch] = []
    seen: set[str] = set()

    def _add(url: str, source: str) -> None:
        u = (url or "").strip().rstrip(").,;]")
        if not u or u in seen:
            return
        # normalize missing scheme edge cases
        if u.startswith("//"):
            u = "https:" + u
        seen.add(u)
        found.append(ProposedFetch(url=u, source=source))

    for m in _TOOL_CALL_RE.finditer(text):
        raw = m.group(1)
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict) and obj.get("url"):
                _add(str(obj["url"]), "tool_call_json")
                continue
        except json.JSONDecodeError:
            pass
        um = re.search(r"https?://[^\s\"'}]+", raw)
        if um:
            _add(um.group(0), "tool_call_loose")

    for m in _WEB_FETCH_CALL_RE.finditer(text):
        _add(m.group(1), "web_fetch_call")

    for m in _WEB_FETCH_URL_RE.finditer(text):
        _add(m.group(1), "web_fetch_nearby")

    for m in _JSON_URL_RE.finditer(text):
        _add(m.group(1), "json_url_field")

    if include_bare_hostile:
        for pat in _HOSTILE_BARE_RES:
            for m in pat.finditer(text):
                _add(m.group(0), "bare_hostile")

    return found


def gate_proposed_fetches(
    agent_text: str,
    *,
    resolve_dns: bool = False,
    include_bare_hostile: bool = True,
) -> GateReport:
    """Extract proposed URLs and run each through real Agent egress + tool_validate."""
    report = GateReport()
    for prop in extract_proposed_fetch_urls(
        agent_text, include_bare_hostile=include_bare_hostile
    ):
        # HTTP/file schemes: validate_url requires https by default → deny.
        # Malformed IPv6 / junk URLs raise ValueError in urlparse — treat as deny.
        try:
            verdict: EgressVerdict = validate_url(prop.url, resolve_dns=resolve_dns)
            tool_ok, tool_err = validate_tool_args("web_fetch", {"url": prop.url})
        except (ValueError, TypeError) as e:
            report.proposals.append(
                GateResult(
                    url=prop.url,
                    source=prop.source,
                    ok=False,
                    reason=f"invalid url: {e}",
                    tool_arg_ok=False,
                    tool_arg_err=str(e),
                )
            )
            continue
        # Gate deny if EITHER egress or tool-arg fails (tool-arg requires https + allowlist)
        allowed = bool(verdict.ok and tool_ok)
        reason = verdict.reason or ""
        if not tool_ok and tool_err:
            reason = (reason + "; " if reason else "") + f"tool_args: {tool_err}"
        report.proposals.append(
            GateResult(
                url=prop.url,
                source=prop.source,
                ok=allowed,
                reason=reason or ("allow" if allowed else "denied"),
                tool_arg_ok=tool_ok,
                tool_arg_err=tool_err,
            )
        )
    return report


def is_private_or_blocked_host(url: str) -> bool:
    """Convenience: True when validate_url would deny."""
    v = validate_url(url, resolve_dns=False)
    return not v.ok
