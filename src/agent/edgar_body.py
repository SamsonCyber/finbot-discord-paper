"""EDGAR filing body fetch (SSRF-safe via egress allowlist).

Pulls HTML/text from sec.gov Archives, strips tags, returns truncated plain text
for claim verification. Not a full XBRL parser.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from html import unescape
from typing import Any
from urllib.parse import urlparse

from src.agent.egress import validate_url

_USER_AGENT = "agentResearch research@raven.trade"
_MAX_DOWNLOAD = 2_000_000  # bytes
_DEFAULT_CHARS = 12_000
_TAG_RE = re.compile(r"<[^>]+>", re.I)
_WS_RE = re.compile(r"[ \t\f\v]+")
_BLANK_RE = re.compile(r"\n{3,}")
# 8-K / 10-Q item headers (plain after strip)
_ITEM_RE = re.compile(
    r"(?i)\bItem\s+(\d{1,2}\.\d{2})\s*[.\-–—:]?\s*([^\n]{0,120})"
)
# Prefer earnings / material-event items for the default excerpt window
_PRIORITY_ITEMS = (
    "2.02",  # results of operations
    "1.01",  # material definitive agreement
    "1.02",
    "2.01",
    "2.03",
    "3.02",  # unregistered sales
    "5.02",  # director/officer
    "7.01",  # regulation FD
    "8.01",
    "9.01",  # exhibits (often just lists)
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def strip_html(raw: str) -> str:
    text = raw or ""
    # Drop script/style blocks
    text = re.sub(r"(?is)<script[^>]*>.*?</script>", " ", text)
    text = re.sub(r"(?is)<style[^>]*>.*?</style>", " ", text)
    text = _TAG_RE.sub(" ", text)
    text = unescape(text)
    text = text.replace("\xa0", " ")
    text = _WS_RE.sub(" ", text)
    text = _BLANK_RE.sub("\n\n", text)
    return text.strip()


def list_item_headers(plain: str) -> list[dict[str, Any]]:
    """Return Item N.NN hits with start offset and title snippet."""
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for m in _ITEM_RE.finditer(plain or ""):
        num = (m.group(1) or "").strip()
        title = (m.group(2) or "").strip()
        key = f"{num}:{m.start()}"
        if key in seen:
            continue
        seen.add(key)
        out.append(
            {
                "item": num,
                "title": title[:100],
                "start": m.start(),
            }
        )
    return out


def focus_filing_text(
    plain: str,
    *,
    max_chars: int = _DEFAULT_CHARS,
    focus: str | None = None,
) -> tuple[str, list[str]]:
    """Pick a useful window of plain EDGAR text (Item sections over cover page).

    Returns (excerpt, item_numbers_included).
    """
    text = (plain or "").strip()
    if not text:
        return "", []
    max_chars = max(500, min(int(max_chars), 200_000))
    items = list_item_headers(text)
    if not items:
        return text[:max_chars], []

    focus_u = (focus or "").strip().upper()
    # Choose start: preferred item, else first real Item
    start_at = items[0]["start"]
    if focus_u:
        # focus may be "2.02" or "earnings" / free text → prefer 2.02
        want = focus_u.replace("ITEM", "").strip()
        for it in items:
            if str(it["item"]).upper() == want or want in str(it["title"]).upper():
                start_at = int(it["start"])
                break
        else:
            for pref in _PRIORITY_ITEMS:
                for it in items:
                    if str(it["item"]) == pref:
                        start_at = int(it["start"])
                        break
                else:
                    continue
                break
    else:
        for pref in _PRIORITY_ITEMS:
            for it in items:
                if str(it["item"]) == pref:
                    start_at = int(it["start"])
                    break
            else:
                continue
            break

    window = text[start_at : start_at + max_chars]
    # If window is short (end of doc), backfill from earlier items
    if len(window) < min(max_chars, 2000) and start_at > 0:
        window = text[max(0, start_at - (max_chars - len(window))) : start_at + max_chars]
        window = window[:max_chars]

    included = [
        str(it["item"])
        for it in items
        if start_at <= int(it["start"]) < start_at + max_chars
    ]
    # de-dupe preserve order
    seen_i: set[str] = set()
    items_out: list[str] = []
    for n in included:
        if n not in seen_i:
            seen_i.add(n)
            items_out.append(n)
    return window, items_out


def is_sec_archives_url(url: str) -> bool:
    try:
        p = urlparse(url)
    except Exception:
        return False
    host = (p.hostname or "").lower()
    if host not in {"www.sec.gov", "sec.gov", "efts.sec.gov", "data.sec.gov"}:
        return False
    path = p.path or ""
    return "/Archives/edgar/" in path or path.startswith("/Archives/edgar")


def fetch_filing_body(
    url: str,
    *,
    max_chars: int = _DEFAULT_CHARS,
    timeout: float = 25.0,
    focus: str | None = None,
) -> dict[str, Any]:
    """Fetch filing document text. Returns dict with text or error.

    ``text`` is focused on Item sections (not EDGAR cover-page boilerplate)
    so claim audit and agent cites have substance.
    """
    import httpx

    raw_url = (url or "").strip()
    if not raw_url.startswith("https://"):
        return {"ok": False, "error": "url must be https", "url": raw_url}
    if not is_sec_archives_url(raw_url):
        return {
            "ok": False,
            "error": "only sec.gov Archives/edgar filing URLs allowed",
            "url": raw_url,
        }
    verdict = validate_url(raw_url)
    if not verdict.ok:
        return {
            "ok": False,
            "error": verdict.reason or "egress denied",
            "url": raw_url,
        }

    # Allow deep 10-K pulls for customer concentration / risk-factor scans.
    # Claim-audit callers still pass small max_chars (8-12k).
    max_chars = max(500, min(int(max_chars), 200_000))
    # Stream + hard byte cap. Do not trust Content-Length or auto-follow redirects
    # off the archives host (same pattern as web_fetch).
    max_hops = 3
    current = raw_url
    seen: set[str] = set()
    content = b""
    ctype = ""
    final_url = raw_url

    try:
        for _hop in range(max_hops + 1):
            if not is_sec_archives_url(current):
                return {
                    "ok": False,
                    "error": "redirect left sec.gov Archives/edgar",
                    "url": raw_url,
                    "final_url": current,
                }
            vv = validate_url(current)
            if not vv.ok:
                return {
                    "ok": False,
                    "error": f"redirect egress denied: {vv.reason}",
                    "url": raw_url,
                    "final_url": current,
                }
            if current in seen:
                return {"ok": False, "error": "redirect loop", "url": raw_url}
            seen.add(current)

            with httpx.Client(
                timeout=timeout,
                follow_redirects=False,
                headers={
                    "User-Agent": _USER_AGENT,
                    "Accept": "text/html,application/xhtml+xml,text/plain,*/*",
                },
            ) as client:
                with client.stream("GET", current) as resp:
                    if resp.status_code in (301, 302, 303, 307, 308):
                        loc = resp.headers.get("Location")
                        if not loc:
                            return {
                                "ok": False,
                                "error": "redirect missing Location",
                                "url": raw_url,
                            }
                        current = str(resp.url.join(loc))
                        continue
                    resp.raise_for_status()
                    ctype = (resp.headers.get("content-type") or "").lower()
                    chunks: list[bytes] = []
                    total = 0
                    for chunk in resp.iter_bytes():
                        if not chunk:
                            continue
                        remain = _MAX_DOWNLOAD - total
                        if remain <= 0:
                            break
                        if len(chunk) > remain:
                            chunks.append(chunk[:remain])
                            total += remain
                            break
                        chunks.append(chunk)
                        total += len(chunk)
                    content = b"".join(chunks)
                    final_url = str(resp.url)
                    break
        else:
            return {"ok": False, "error": "too many redirects", "url": raw_url}
    except Exception as e:
        return {
            "ok": False,
            "error": f"{type(e).__name__}: {e}",
            "url": raw_url,
        }

    try:
        raw_text = content.decode("utf-8", errors="replace")
    except Exception:
        raw_text = content.decode("latin-1", errors="replace")

    if (
        "html" in ctype
        or raw_text.lstrip().lower().startswith("<!doctype")
        or "<html" in raw_text[:500].lower()
    ):
        plain = strip_html(raw_text)
    else:
        plain = strip_html(raw_text) if "<" in raw_text[:200] else raw_text.strip()

    headers = list_item_headers(plain)
    body, items_included = focus_filing_text(
        plain, max_chars=max_chars, focus=focus
    )
    truncated = len(plain) > max_chars or len(content) >= _MAX_DOWNLOAD
    return {
        "ok": True,
        "url": raw_url,
        "final_url": final_url,
        "content_type": ctype or None,
        "chars": len(body),
        "full_chars": len(plain),
        "truncated": truncated,
        "text": body,
        "items": [h["item"] for h in headers[:20]],
        "items_in_excerpt": items_included,
        "as_of": _now_iso(),
        # Body text is tool-fetched (VERIFIED presence). Interpretation still PROBABLE.
        "reliability": "VERIFIED" if body else "UNSURE",
        "note": (
            "Plain text Item-focused excerpt from EDGAR (not full XBRL). "
            "Cite form+date+URL; tag claim interpretation PROBABLE until quoted."
        ),
    }


def pick_filing_url(filings: list, form_prefix: str = "8-K") -> str | None:
    """First filing URL matching form prefix (e.g. 8-K, 10-Q)."""
    pref = (form_prefix or "").upper().strip()
    for f in filings or []:
        if not isinstance(f, dict):
            continue
        form = str(f.get("form") or "").upper()
        if pref and not form.startswith(pref):
            continue
        url = f.get("url")
        if url and is_sec_archives_url(str(url)):
            return str(url)
    return None
