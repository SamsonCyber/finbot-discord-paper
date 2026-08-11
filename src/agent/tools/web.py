"""WebToolsMixin: handler methods for ToolRegistry."""

from __future__ import annotations

from typing import Any

from .common import _err, _now_iso, _wrap, shared_http_client


def _harden_search_payload(
    tool: str,
    source: str,
    payload: dict[str, Any],
) -> dict[str, Any]:
    """Run SERP items through agent-web-harden (or local egress fallback)."""
    from src.agent.web_harden_bridge import harden_serp_items

    raw_items = list(payload.get("items") or [])
    normalized: list[dict[str, Any]] = []
    for it in raw_items:
        if not isinstance(it, dict):
            continue
        row = dict(it)
        if not row.get("url") and row.get("link"):
            row["url"] = row["link"]
        normalized.append(row)

    hardened = harden_serp_items(normalized, max_items=int(payload.get("count") or 20) or 20)
    kept = hardened.get("items") or []
    # Preserve link key for older callers
    for row in kept:
        if row.get("url") and not row.get("link"):
            row["link"] = row["url"]

    out = dict(payload)
    out["items"] = kept
    out["blocked"] = hardened.get("blocked") or []
    out["count"] = int(hardened.get("count") or len(kept))
    out["safety"] = hardened.get("safety") or {}
    return _wrap(tool, source, out)


class WebToolsMixin:
    def _web_news_search(self, query: str, limit: int = 8) -> dict[str, Any]:
        """Google News RSS first; general web backends if RSS empty/fails."""
        import xml.etree.ElementTree as ET
        from urllib.parse import quote_plus

        q_raw = (query or "").strip()
        limit = max(1, min(int(limit), 20))
        items: list[dict[str, Any]] = []
        rss_error: str | None = None

        try:
            q = quote_plus(q_raw)
            url = f"https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en"
            client = shared_http_client(timeout=20.0, follow_redirects=True)
            r = client.get(url, headers={"User-Agent": "equity-research-agentResearch/1.0"})
            r.raise_for_status()
            root = ET.fromstring(r.text)
            for item in root.findall(".//item")[:limit]:
                items.append(
                    {
                        "title": (item.findtext("title") or "").strip(),
                        "link": (item.findtext("link") or "").strip(),
                        "published": (item.findtext("pubDate") or "").strip(),
                        "source": (item.findtext("source") or "").strip() or "google_news",
                    }
                )
        except Exception as e:
            rss_error = f"{type(e).__name__}: {e}"

        if items:
            return _harden_search_payload(
                "web_news_search",
                "google_news_rss",
                {
                    "query": q_raw,
                    "items": items,
                    "backend": "google_news_rss",
                    "count": len(items),
                },
            )

        # Fallback: general web search cascade (Brave / Bing / SerpAPI / DDG)
        try:
            from .web_search_backends import general_web_search

            gen = general_web_search(q_raw, limit=limit)
        except Exception as e:
            gen = None
            if not rss_error:
                rss_error = f"fallback: {type(e).__name__}: {e}"

        if gen and gen.get("items"):
            backend = str(gen.get("backend") or "general")
            note = "rss empty; used general web fallback"
            if rss_error:
                note = f"rss failed ({rss_error}); used general web fallback"
            return _harden_search_payload(
                "web_news_search",
                f"web_fallback:{backend}",
                {
                    "query": q_raw,
                    "items": gen["items"][:limit],
                    "backend": backend,
                    "count": len(gen["items"][:limit]),
                    "fallback": True,
                    "note": note,
                },
            )

        return _wrap(
            "web_news_search",
            "google_news_rss",
            {
                "query": q_raw,
                "items": [],
                "backend": "none",
                "count": 0,
                "error": rss_error or "no results from rss or general backends",
            },
        )

    def _web_fetch(self, url: str, max_chars: int = 8000) -> dict[str, Any]:
        """Allowlisted HTTPS fetch: per-hop egress, stream byte cap, no auto-redirect trust."""
        import re

        from src.agent.egress import validate_url
        from src.agent.security import audit_log, get_audit_user_id

        uid = get_audit_user_id()
        v = validate_url(url)
        if not v.ok:
            audit_log(
                "web_fetch_egress_denied",
                user_id=uid,
                detail={"host": getattr(v, "host", ""), "reason": v.reason},
            )
            return {
                "tool": "web_fetch",
                "as_of": _now_iso(),
                "error": f"egress denied: {v.reason}",
            }

        max_chars = max(500, min(int(max_chars), 12000))
        # Raw download cap before HTML strip (bytes). Content-Length is not trusted alone.
        max_bytes = max_chars * 4
        max_hops = 3
        current = url
        seen: set[str] = set()
        # Shared client, but NEVER auto-follow redirects (egress re-check each hop).
        client = shared_http_client(timeout=10.0, follow_redirects=False)

        for hop in range(max_hops + 1):
            vv = validate_url(current)
            if not vv.ok:
                audit_log(
                    "web_fetch_redirect_denied",
                    user_id=uid,
                    detail={"hop": hop, "reason": vv.reason, "url": current[:200]},
                )
                return {
                    "tool": "web_fetch",
                    "as_of": _now_iso(),
                    "error": f"redirect egress denied: {vv.reason}",
                }
            if current in seen:
                return {"tool": "web_fetch", "as_of": _now_iso(), "error": "redirect loop"}
            seen.add(current)

            try:
                with client.stream(
                    "GET",
                    current,
                    headers={"User-Agent": "equity-research-agentResearch/1.0"},
                ) as resp:
                    if resp.status_code in (301, 302, 303, 307, 308):
                        loc = resp.headers.get("Location")
                        if not loc:
                            return {
                                "tool": "web_fetch",
                                "as_of": _now_iso(),
                                "error": "redirect missing Location",
                            }
                        # Resolve relative Location against request URL
                        current = str(resp.url.join(loc))
                        continue

                    resp.raise_for_status()
                    ctype = (resp.headers.get("content-type") or "").lower()
                    if ctype and not any(
                        x in ctype
                        for x in (
                            "text/",
                            "json",
                            "xml",
                            "html",
                        )
                    ):
                        return {
                            "tool": "web_fetch",
                            "as_of": _now_iso(),
                            "error": f"content-type not text: {ctype[:80]}",
                        }

                    chunks: list[bytes] = []
                    total = 0
                    truncated_bytes = False
                    for chunk in resp.iter_bytes():
                        if not chunk:
                            continue
                        remain = max_bytes - total
                        if remain <= 0:
                            truncated_bytes = True
                            break
                        if len(chunk) > remain:
                            chunks.append(chunk[:remain])
                            total += remain
                            truncated_bytes = True
                            break
                        chunks.append(chunk)
                        total += len(chunk)

                    content = b"".join(chunks)
                    final_url = str(resp.url)

                text = content.decode("utf-8", errors="ignore")
                text = re.sub(r"(?is)<script[^>]*>.*?</script>", " ", text)
                text = re.sub(r"(?is)<style[^>]*>.*?</style>", " ", text)
                text = re.sub(r"(?s)<[^>]+>", " ", text)
                text = re.sub(r"\s+", " ", text).strip()
                truncated_text = len(text) > max_chars
                text = text[:max_chars]

                audit_log(
                    "web_fetch_ok",
                    user_id=uid,
                    detail={
                        "host": vv.host,
                        "bytes": len(text),
                        "raw_bytes": total,
                        "hops": hop,
                        "truncated": truncated_text or truncated_bytes,
                    },
                )
                return _wrap(
                    "web_fetch",
                    f"https:{vv.host}",
                    {
                        "final_url": final_url,
                        "text": text,
                        "truncated": truncated_text or truncated_bytes,
                        "title": None,
                        "source": vv.host,
                    },
                )
            except Exception as e:
                return _err("web_fetch", e)

        return {"tool": "web_fetch", "as_of": _now_iso(), "error": "too many redirects"}

    def _web_search_ticker(
        self, ticker: str, angle: str = "news", limit: int = 8
    ) -> dict[str, Any]:
        """Hidden alias: builds ticker query then web search. Prefer web_search(ticker=)."""
        t = self._tk(ticker)
        angles = {
            "earnings": f"{t} stock earnings",
            "fda": f"{t} FDA approval",
            "lawsuit": f"{t} lawsuit",
            "guidance": f"{t} guidance outlook",
            "mna": f"{t} merger acquisition",
            "short": f"{t} short interest squeeze",
            "macro": f"{t} stock market",
            "news": f"{t} stock news",
        }
        q = angles.get((angle or "news").lower(), f"{t} stock {angle}")
        out = self._web_news_search(q, limit=int(limit))
        if isinstance(out, dict) and out.get("tool") == "web_news_search":
            out = dict(out)
            out["tool"] = "web_search_ticker"
        return out

    def _web_search(
        self,
        query: str = "",
        limit: int = 8,
        ticker: str = "",
        angle: str = "news",
    ) -> dict[str, Any]:
        """Web/news search. Pass free-text query and/or ticker (+ optional angle)."""
        t = (ticker or "").strip()
        q = (query or "").strip()
        if t and not q:
            out = self._web_search_ticker(t, angle=angle or "news", limit=int(limit))
            if isinstance(out, dict):
                out = dict(out)
                out["tool"] = "web_search"
            return out
        if not q:
            return {
                "tool": "web_search",
                "as_of": _now_iso(),
                "error": "query or ticker required",
            }
        if len(q) > 300:
            q = q[:300]
        # soft reject obvious non-research abuse patterns
        low = q.lower()
        if any(x in low for x in ("file://", "how to make bomb", "child porn")):
            return {
                "tool": "web_search",
                "as_of": _now_iso(),
                "error": "query rejected by policy",
            }
        out = self._web_news_search(q, limit=int(limit))
        # re-label tool name for envelope honesty
        if isinstance(out, dict) and out.get("tool") == "web_news_search":
            out = dict(out)
            out["tool"] = "web_search"
        return out

    # ── X ─────────────────────────────────────────────────────────────
