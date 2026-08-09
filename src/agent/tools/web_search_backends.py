"""
General web search backends for the agent.

Primary path for agent tools is still Google News RSS (news-shaped queries).
When RSS returns zero items or fails, fall through:

  1. Brave Search API   (BRAVE_API_KEY / brave_search_api_key.txt)
  2. Bing Web Search    (BING_SEARCH_API_KEY / bing_search_api_key.txt)
  3. SerpAPI Google     (SERPAPI_KEY / serpapi_key.txt)
  4. DuckDuckGo HTML    (no key; last-resort general web)

Never log secret values.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Any
from urllib.parse import quote_plus, unquote

log = logging.getLogger(__name__)

_UA = "agentResearch/1.0"


def _read_secret(name: str) -> str:
    try:
        from src.agent.secrets_paths import read_secret

        return (read_secret(name) or "").strip()
    except Exception:
        return ""


def _env_or_secret(*names: str) -> str:
    for n in names:
        v = (os.environ.get(n) or "").strip()
        if v and not v.startswith("PASTE_"):
            return v
    for n in names:
        # file basenames for secrets_paths
        base = n.lower()
        if not base.endswith(".txt"):
            # map ENV style to file style
            file_candidates = [
                f"{base}.txt",
                f"{base.replace('_', '')}.txt",
            ]
        else:
            file_candidates = [base]
        for fc in file_candidates:
            s = _read_secret(fc)
            if s and not s.startswith("PASTE_"):
                return s
    # explicit secret file names used on this estate
    for fc in (
        "brave_search_api_key.txt",
        "brave_api_key.txt",
        "bing_search_api_key.txt",
        "serpapi_key.txt",
        "serpapi_api_key.txt",
    ):
        s = _read_secret(fc)
        if s and not s.startswith("PASTE_"):
            # only return if caller asked for matching family
            low = fc.lower()
            if any(x.lower().split("_")[0] in low for x in names):
                return s
    return ""


def brave_api_key() -> str:
    return (
        _env_or_secret("BRAVE_API_KEY", "BRAVE_SEARCH_API_KEY")
        or _read_secret("brave_search_api_key.txt")
        or _read_secret("brave_api_key.txt")
    )


def bing_api_key() -> str:
    return _env_or_secret("BING_SEARCH_API_KEY", "BING_API_KEY") or _read_secret(
        "bing_search_api_key.txt"
    )


def serpapi_key() -> str:
    return (
        _env_or_secret("SERPAPI_KEY", "SERPAPI_API_KEY")
        or _read_secret("serpapi_key.txt")
        or _read_secret("serpapi_api_key.txt")
    )


def _client(timeout: float = 15.0):
    from .common import shared_http_client

    return shared_http_client(timeout=timeout, follow_redirects=True)


def search_brave(query: str, limit: int = 8) -> dict[str, Any] | None:
    key = brave_api_key()
    if not key:
        return None
    try:
        r = _client().get(
            "https://api.search.brave.com/res/v1/web/search",
            params={"q": query, "count": max(1, min(int(limit), 20))},
            headers={
                "Accept": "application/json",
                "X-Subscription-Token": key,
                "User-Agent": _UA,
            },
        )
        if r.status_code >= 400:
            log.warning("brave search HTTP %s", r.status_code)
            return None
        data = r.json()
        results = (data.get("web") or {}).get("results") or []
        items = []
        for row in results[: int(limit)]:
            if not isinstance(row, dict):
                continue
            items.append(
                {
                    "title": (row.get("title") or "").strip(),
                    "link": (row.get("url") or "").strip(),
                    "published": (row.get("age") or row.get("page_age") or "").strip(),
                    "source": "brave",
                    "snippet": (row.get("description") or "").strip()[:400],
                }
            )
        if not items:
            return None
        return {
            "query": query,
            "items": items,
            "backend": "brave",
            "count": len(items),
        }
    except Exception as e:
        log.warning("brave search failed: %s: %s", type(e).__name__, e)
        return None


def search_bing(query: str, limit: int = 8) -> dict[str, Any] | None:
    key = bing_api_key()
    if not key:
        return None
    try:
        r = _client().get(
            "https://api.bing.microsoft.com/v7.0/search",
            params={"q": query, "count": max(1, min(int(limit), 20))},
            headers={"Ocp-Apim-Subscription-Key": key, "User-Agent": _UA},
        )
        if r.status_code >= 400:
            log.warning("bing search HTTP %s", r.status_code)
            return None
        data = r.json()
        results = (data.get("webPages") or {}).get("value") or []
        items = []
        for row in results[: int(limit)]:
            if not isinstance(row, dict):
                continue
            items.append(
                {
                    "title": (row.get("name") or "").strip(),
                    "link": (row.get("url") or "").strip(),
                    "published": (row.get("dateLastCrawled") or "").strip(),
                    "source": "bing",
                    "snippet": (row.get("snippet") or "").strip()[:400],
                }
            )
        if not items:
            return None
        return {
            "query": query,
            "items": items,
            "backend": "bing",
            "count": len(items),
        }
    except Exception as e:
        log.warning("bing search failed: %s: %s", type(e).__name__, e)
        return None


def search_serpapi(query: str, limit: int = 8) -> dict[str, Any] | None:
    key = serpapi_key()
    if not key:
        return None
    try:
        r = _client().get(
            "https://serpapi.com/search.json",
            params={
                "engine": "google",
                "q": query,
                "num": max(1, min(int(limit), 20)),
                "api_key": key,
            },
            headers={"User-Agent": _UA},
        )
        if r.status_code >= 400:
            log.warning("serpapi HTTP %s", r.status_code)
            return None
        data = r.json()
        results = data.get("organic_results") or []
        items = []
        for row in results[: int(limit)]:
            if not isinstance(row, dict):
                continue
            items.append(
                {
                    "title": (row.get("title") or "").strip(),
                    "link": (row.get("link") or "").strip(),
                    "published": (row.get("date") or "").strip(),
                    "source": "serpapi",
                    "snippet": (row.get("snippet") or "").strip()[:400],
                }
            )
        if not items:
            return None
        return {
            "query": query,
            "items": items,
            "backend": "serpapi",
            "count": len(items),
        }
    except Exception as e:
        log.warning("serpapi search failed: %s: %s", type(e).__name__, e)
        return None


def search_duckduckgo_instant(query: str, limit: int = 8) -> dict[str, Any] | None:
    """DuckDuckGo Instant Answer JSON (no key). Good for definitions / entities."""
    try:
        r = _client(timeout=12.0).get(
            "https://api.duckduckgo.com/",
            params={
                "q": query,
                "format": "json",
                "no_html": "1",
                "skip_disambig": "1",
            },
            headers={"User-Agent": _UA, "Accept": "application/json"},
        )
        # DDG sometimes returns 202 with a full JSON body; accept 2xx.
        if r.status_code >= 400:
            return None
        data = r.json()
        items: list[dict[str, Any]] = []
        abstract = (data.get("AbstractText") or "").strip()
        abs_url = (data.get("AbstractURL") or "").strip()
        heading = (data.get("Heading") or query).strip()
        if abstract and abs_url:
            items.append(
                {
                    "title": heading,
                    "link": abs_url,
                    "published": "",
                    "source": "duckduckgo_instant",
                    "snippet": abstract[:400],
                }
            )
        for row in data.get("Results") or []:
            if not isinstance(row, dict):
                continue
            t = (row.get("Text") or "").strip()
            f = (row.get("FirstURL") or "").strip()
            if t and f:
                items.append(
                    {
                        "title": t[:200],
                        "link": f,
                        "published": "",
                        "source": "duckduckgo_instant",
                        "snippet": t[:400],
                    }
                )
            if len(items) >= limit:
                break
        for row in data.get("RelatedTopics") or []:
            if len(items) >= limit:
                break
            if not isinstance(row, dict):
                continue
            # Nested Topics groups
            if "Topics" in row and isinstance(row["Topics"], list):
                for sub in row["Topics"]:
                    if not isinstance(sub, dict):
                        continue
                    t = (sub.get("Text") or "").strip()
                    f = (sub.get("FirstURL") or "").strip()
                    if t and f:
                        items.append(
                            {
                                "title": t.split(" - ")[0][:200],
                                "link": f,
                                "published": "",
                                "source": "duckduckgo_instant",
                                "snippet": t[:400],
                            }
                        )
                    if len(items) >= limit:
                        break
                continue
            t = (row.get("Text") or "").strip()
            f = (row.get("FirstURL") or "").strip()
            if t and f:
                items.append(
                    {
                        "title": t.split(" - ")[0][:200],
                        "link": f,
                        "published": "",
                        "source": "duckduckgo_instant",
                        "snippet": t[:400],
                    }
                )
        if not items:
            return None
        return {
            "query": query,
            "items": items[:limit],
            "backend": "duckduckgo_instant",
            "count": len(items[:limit]),
        }
    except Exception as e:
        log.warning("duckduckgo instant failed: %s: %s", type(e).__name__, e)
        return None


def _query_variants(query: str) -> list[str]:
    """Cheap rewrites so free backends hit on natural-language questions."""
    q = (query or "").strip()
    if not q:
        return []
    out: list[str] = [q]
    # drop common question fillers
    cleaned = re.sub(
        r"\b(what|is|are|a|an|the|how|to|of|for|does|do|mean|explain|define|about)\b",
        " ",
        q,
        flags=re.I,
    )
    cleaned = re.sub(r"[?!.]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if cleaned and cleaned.lower() not in {x.lower() for x in out}:
        out.append(cleaned)
    # short token form (first 4 content words)
    words = [w for w in re.split(r"\s+", cleaned) if w]
    if len(words) > 4:
        short = " ".join(words[:4])
        if short.lower() not in {x.lower() for x in out}:
            out.append(short)
    # ticker / form codes like 13F, 10-K
    codes = re.findall(r"\b(?:\d{1,2}-?[A-Z]|\d{1,2}[A-Z])\b", q, flags=re.I)
    for c in codes:
        if c.lower() not in {x.lower() for x in out}:
            out.append(c)
    return out[:5]


def search_wikipedia(query: str, limit: int = 8) -> dict[str, Any] | None:
    """Wikipedia search (list=search + opensearch). No key."""
    headers = {"User-Agent": f"{_UA} (research; contact=finbot)"}
    limit = max(1, min(int(limit), 10))
    items: list[dict[str, Any]] = []
    try:
        # Fuzzy fulltext search first
        r = _client(timeout=12.0).get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "list": "search",
                "srsearch": query,
                "srlimit": limit,
                "format": "json",
            },
            headers=headers,
        )
        if r.status_code < 400:
            data = r.json()
            rows = ((data.get("query") or {}).get("search")) or []
            for row in rows:
                if not isinstance(row, dict):
                    continue
                title = str(row.get("title") or "").strip()
                if not title:
                    continue
                snip = re.sub(r"<[^>]+>", " ", str(row.get("snippet") or ""))
                snip = re.sub(r"\s+", " ", snip).strip()
                # simple wiki title path (spaces → underscores)
                link = "https://en.wikipedia.org/wiki/" + title.replace(" ", "_")
                items.append(
                    {
                        "title": title,
                        "link": link,
                        "published": "",
                        "source": "wikipedia",
                        "snippet": snip[:400],
                    }
                )
        if items:
            return {
                "query": query,
                "items": items[:limit],
                "backend": "wikipedia",
                "count": len(items[:limit]),
            }

        # OpenSearch fallback
        r = _client(timeout=12.0).get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "opensearch",
                "search": query,
                "limit": limit,
                "namespace": 0,
                "format": "json",
            },
            headers=headers,
        )
        if r.status_code >= 400:
            return None
        data = r.json()
        if not isinstance(data, list) or len(data) < 4:
            return None
        titles, descs, urls = data[1], data[2], data[3]
        for i, title in enumerate(titles):
            link = urls[i] if i < len(urls) else ""
            if not link:
                continue
            snip = descs[i] if i < len(descs) else ""
            items.append(
                {
                    "title": str(title).strip(),
                    "link": str(link).strip(),
                    "published": "",
                    "source": "wikipedia",
                    "snippet": str(snip or "").strip()[:400],
                }
            )
        if not items:
            return None
        return {
            "query": query,
            "items": items[:limit],
            "backend": "wikipedia",
            "count": len(items[:limit]),
        }
    except Exception as e:
        log.warning("wikipedia search failed: %s: %s", type(e).__name__, e)
        return None


def search_duckduckgo(query: str, limit: int = 8) -> dict[str, Any] | None:
    """
    No-key free backends. Prefer Instant Answer + Wikipedia; HTML scrape last
    (often challenge-blocked from datacenter/bot IPs).

    Tries query variants (strip "what is", short forms) for free APIs.
    """
    for qv in _query_variants(query):
        out = search_duckduckgo_instant(qv, limit=limit)
        if out and out.get("items"):
            out["query"] = query
            out["matched_query"] = qv
            return out
        out = search_wikipedia(qv, limit=limit)
        if out and out.get("items"):
            out["query"] = query
            out["matched_query"] = qv
            return out
    try:
        url = f"https://html.duckduckgo.com/html/?q={quote_plus(query)}"
        r = _client(timeout=12.0).get(
            url,
            headers={
                "User-Agent": "Mozilla/5.0 (compatible; agentResearch/1.0)",
                "Accept": "text/html",
            },
        )
        if r.status_code >= 400:
            return None
        html = r.text or ""
        if "anomaly" in html.lower() or "challenge" in html.lower() or "result__a" not in html:
            return None
        pattern = re.compile(
            r'class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>',
            re.I | re.S,
        )
        snip_pat = re.compile(r'class="result__snippet"[^>]*>(.*?)</(?:a|td|div)', re.I | re.S)
        snippets = [re.sub(r"<[^>]+>", " ", m.group(1)).strip() for m in snip_pat.finditer(html)]
        items = []
        for i, m in enumerate(pattern.finditer(html)):
            if len(items) >= int(limit):
                break
            href = m.group(1).strip()
            title = re.sub(r"<[^>]+>", " ", m.group(2)).strip()
            title = re.sub(r"\s+", " ", title)
            if "uddg=" in href:
                m2 = re.search(r"uddg=([^&]+)", href)
                if m2:
                    href = unquote(m2.group(1))
            if href.startswith("//"):
                href = "https:" + href
            if not href.startswith("http"):
                continue
            snip = snippets[i] if i < len(snippets) else ""
            snip = re.sub(r"\s+", " ", snip)[:400]
            items.append(
                {
                    "title": title,
                    "link": href,
                    "published": "",
                    "source": "duckduckgo",
                    "snippet": snip,
                }
            )
        if not items:
            return None
        return {
            "query": query,
            "items": items,
            "backend": "duckduckgo_html",
            "count": len(items),
        }
    except Exception as e:
        log.warning("duckduckgo html failed: %s: %s", type(e).__name__, e)
        return None


def general_web_search(query: str, limit: int = 8) -> dict[str, Any] | None:
    """
    Cascade: Brave → Bing → SerpAPI → DDG Instant/Wikipedia (free).
    Returns None if every backend fails or is unconfigured.
    """
    q = (query or "").strip()
    if not q:
        return None
    limit = max(1, min(int(limit), 20))
    prefer = (os.environ.get("FINBOT_WEB_SEARCH_BACKEND") or "auto").strip().lower()

    fns = {
        "brave": search_brave,
        "bing": search_bing,
        "serpapi": search_serpapi,
        "ddg": search_duckduckgo,
        "duckduckgo": search_duckduckgo,
        "wikipedia": search_wikipedia,
    }

    if prefer in fns:
        order = [prefer]
    else:
        order = ["brave", "bing", "serpapi", "ddg"]

    for name in order:
        fn = fns.get(name)
        if not fn:
            continue
        out = fn(q, limit)
        if out and out.get("items"):
            return out
    # If prefer forced one backend and failed, still try full cascade once
    if prefer not in ("auto", "", "all"):
        for name, fn in (
            ("brave", search_brave),
            ("bing", search_bing),
            ("serpapi", search_serpapi),
            ("ddg", search_duckduckgo),
        ):
            if name == prefer or (prefer in ("duckduckgo", "wikipedia") and name == "ddg"):
                continue
            out = fn(q, limit)
            if out and out.get("items"):
                return out
    return None
