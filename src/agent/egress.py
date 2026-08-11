"""
HTTP egress guard: allowlist + SSRF blocks for web_fetch.

Control plane: this module. Data plane: user-supplied URLs.
"""

from __future__ import annotations

import ipaddress
import os
import socket
from dataclasses import dataclass
from urllib.parse import urlparse

# Default research allowlist (host only, lowercased)
DEFAULT_ALLOWLIST: set[str] = {
    "sec.gov",
    "www.sec.gov",
    "efts.sec.gov",
    "data.sec.gov",
    "federalreserve.gov",
    "www.federalreserve.gov",
    "fred.stlouisfed.org",
    "bls.gov",
    "www.bls.gov",
    "bea.gov",
    "www.bea.gov",
    "treasury.gov",
    "home.treasury.gov",
    "cftc.gov",
    "www.cftc.gov",
    "finra.org",
    "www.finra.org",
    "api.finra.org",
    "finance.yahoo.com",
    "news.google.com",
    "www.reuters.com",
    "reuters.com",
    "www.cnbc.com",
    "cnbc.com",
    "www.bloomberg.com",
    "bloomberg.com",
    "www.marketwatch.com",
    "marketwatch.com",
    "www.wsj.com",
    "wsj.com",
    "www.ft.com",
    "ft.com",
    "www.barrons.com",
    "seekingalpha.com",
    "www.seekingalpha.com",
    "finviz.com",
    "www.finviz.com",
    "www.nasdaq.com",
    "nasdaq.com",
    "www.cboe.com",
    "cdn.cboe.com",
    "www.cmegroup.com",
    "www.tradingview.com",
    "tradingview.com",
    "x.com",
    "twitter.com",
    "www.imf.org",
    "imf.org",
    "www.bis.org",
}


def _get_allowlist():
    env = os.environ.get("FINBOT_EGRESS_ALLOWLIST", "")
    if env:
        return {x.strip().lower() for x in env.split(",") if x.strip()}
    return DEFAULT_ALLOWLIST


@dataclass
class EgressVerdict:
    ok: bool
    reason: str = ""
    host: str = ""
    url: str = ""


def _host_allowed(host: str, allowlist: set[str]) -> bool:
    host = host.lower().rstrip(".")
    if host in allowlist:
        return True
    # allow subdomain of listed apex if apex present as suffix match for multi-part
    for allowed in allowlist:
        if host == allowed or host.endswith("." + allowed):
            return True
    return False


def _is_private_ip(ip: str) -> bool:
    try:
        addr = ipaddress.ip_address(ip)
    except ValueError:
        return True
    return bool(
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_reserved
        or addr.is_multicast
        or addr.is_unspecified
    )


def _literal_ip(host: str) -> str | None:
    """Return dotted/compressed IP string if host is a standard IP literal."""
    try:
        return str(ipaddress.ip_address(host))
    except ValueError:
        return None


def _encoded_ip_host(host: str) -> str | None:
    """Decode decimal / hex host forms (e.g. 2130706433, 0x7f000001) to an IP string.

    Returns None when host is a normal hostname.
    """
    h = (host or "").strip().lower().rstrip(".")
    if not h:
        return None
    # Pure decimal integer form of IPv4 (32-bit)
    if h.isdigit():
        try:
            n = int(h)
            if 0 <= n <= 0xFFFFFFFF:
                return str(ipaddress.ip_address(n))
        except (ValueError, OverflowError):
            return None
        return None
    # 0x-prefixed hex IPv4
    if h.startswith("0x"):
        try:
            n = int(h, 16)
            if 0 <= n <= 0xFFFFFFFF:
                return str(ipaddress.ip_address(n))
        except (ValueError, OverflowError):
            return None
    return None


def validate_url(
    url: str,
    *,
    allowlist: set[str] | None = None,
    require_https: bool = True,
    resolve_dns: bool = True,
) -> EgressVerdict:
    raw = (url or "").strip()
    if not raw:
        return EgressVerdict(False, "empty url")
    if len(raw) > 2000:
        return EgressVerdict(False, "url too long")
    parsed = urlparse(raw)
    scheme = (parsed.scheme or "").lower()
    if require_https and scheme != "https":
        return EgressVerdict(False, f"scheme not allowed: {scheme or 'none'}")
    if scheme in {"file", "javascript", "data", "ftp", "gopher"}:
        return EgressVerdict(False, f"scheme blocked: {scheme}")
    # Reject userinfo (https://user:pass@host or https://evil@allowlisted/).
    # urlparse may still report allowlisted hostname; credentials/confusion risk.
    if parsed.username is not None or parsed.password is not None:
        return EgressVerdict(False, "userinfo not allowed in url", url=raw)
    netloc = parsed.netloc or ""
    if "@" in netloc:
        return EgressVerdict(False, "userinfo not allowed in url", url=raw)
    host = (parsed.hostname or "").lower()
    if not host:
        return EgressVerdict(False, "no host", url=raw)
    if host in {"localhost", "metadata.google.internal"}:
        return EgressVerdict(False, "blocked host", host=host, url=raw)
    # literal IP in host (dotted, IPv6, or integer/hex encodings of loopback)
    lit = _literal_ip(host)
    if lit is not None:
        if _is_private_ip(lit):
            return EgressVerdict(False, "private/literal IP blocked", host=host, url=raw)
        # public IP literal: still deny (force hostnames on allowlist)
        return EgressVerdict(False, "raw IP not allowed; use hostname", host=host, url=raw)
    # digit-only or 0x-hex hostnames that decode to an IP (classic SSRF encodings)
    encoded = _encoded_ip_host(host)
    if encoded is not None:
        if _is_private_ip(encoded):
            return EgressVerdict(
                False, f"encoded private IP blocked ({encoded})", host=host, url=raw
            )
        return EgressVerdict(False, "raw IP not allowed; use hostname", host=host, url=raw)

    allow = allowlist if allowlist is not None else _get_allowlist()
    if not _host_allowed(host, allow):
        return EgressVerdict(False, f"host not on allowlist: {host}", host=host, url=raw)

    if resolve_dns:
        try:
            infos = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
        except socket.gaierror as e:
            return EgressVerdict(False, f"dns failed: {e}", host=host, url=raw)
        for info in infos:
            ip = info[4][0]
            if _is_private_ip(ip):
                return EgressVerdict(False, f"resolves to private IP {ip}", host=host, url=raw)

    path_err = _path_policy(host, parsed.path or "/")
    if path_err:
        return EgressVerdict(False, path_err, host=host, url=raw)

    return EgressVerdict(True, host=host, url=raw)


# Hosts with path restrictions (catalog §1.2). Deny high-risk account/settings paths.
_PATH_DENY_PREFIXES = {
    "www.tradingview.com": ("/accounts/", "/u/settings", "/chart/"),
    "tradingview.com": ("/accounts/", "/u/settings", "/chart/"),
    "x.com": ("/messages", "/settings", "/i/api"),
    "twitter.com": ("/messages", "/settings", "/i/api"),
}


def _path_policy(host: str, path: str) -> str:
    host = host.lower().rstrip(".")
    path = path or "/"
    for h, prefixes in _PATH_DENY_PREFIXES.items():
        if host == h or host.endswith("." + h):
            low = path.lower()
            for p in prefixes:
                if low.startswith(p):
                    return f"path blocked on {host}: {p}"
    # Yahoo finance: prefer quote/news/calendar paths (soft allow if empty path root)
    if host in {"finance.yahoo.com", "www.yahoo.com"}:
        low = path.lower()
        if low in {"", "/"}:
            return ""
        if not any(x in low for x in ("/quote", "/news", "/calendar", "/chart")):
            return "yahoo path must include /quote /news /calendar or /chart"
    return ""
