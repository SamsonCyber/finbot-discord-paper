"""
X (Twitter) read-only client for agent tools.

Priority (first success wins):
  1. Optional native X API v2 bearer (X_BEARER_TOKEN) - rare, not required
  2. SuperGrok subscription (same OAuth token as the agent) - primary for PVE
  3. Soft-fail with explicit error (never silent empty success)

SuperGrok sub has X. We do NOT use the paid xAI developer API product.

Write endpoints (post/like/DM) are intentionally absent.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

_HANDLE_RE = re.compile(r"^[A-Za-z0-9_]{1,15}$")
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")
_JSON_BLOCK = re.compile(r"\{[\s\S]*\}|\[[\s\S]*\]")


def resolve_x_bearer() -> tuple[str | None, str]:
    """Return (token_or_None, source_label). Never logs the token."""
    for env_name in ("X_BEARER_TOKEN", "TWITTER_BEARER_TOKEN"):
        val = (os.environ.get(env_name) or "").strip()
        if val and "PASTE_" not in val:
            return val, f"env:{env_name}"
    try:
        from src.agent.secrets_paths import read_secret, resolve_secret_file

        val = read_secret("x_bearer_token.txt")
        if val and "PASTE_" not in val:
            p = resolve_secret_file("x_bearer_token.txt")
            return val, f"file:{(p.name if p else 'x_bearer_token.txt')}"
    except Exception:
        path = Path.home() / ".secrets" / "x_bearer_token.txt"
        if path.exists():
            try:
                val = path.read_text(encoding="utf-8").strip()
                if val and "PASTE_" not in val:
                    return val, f"file:{path.name}"
            except OSError:
                pass
    return None, "missing"


def sanitize_query(query: str, max_len: int = 300) -> str:
    q = _CONTROL.sub(" ", (query or "").strip())
    q = " ".join(q.split())
    return q[:max_len]


def sanitize_handle(handle: str) -> str | None:
    h = (handle or "").strip().lstrip("@")
    if not _HANDLE_RE.match(h):
        return None
    return h


def _x_search_via_api(q: str, limit: int, mode_norm: str, token: str, src: str) -> dict[str, Any]:
    try:
        import httpx
    except ImportError as e:
        return {"ok": False, "error": f"httpx missing: {e}", "posts": [], "query": q}

    from src.agent.egress import validate_url

    url = "https://api.twitter.com/2/tweets/search/recent"
    v = validate_url(url)
    if not v.ok:
        return {"ok": False, "error": f"egress denied: {v.reason}", "posts": [], "query": q}

    params = {
        "query": q,
        "max_results": str(max(10, min(limit, 100))),
        "tweet.fields": "created_at,public_metrics,author_id,lang",
        "expansions": "author_id",
        "user.fields": "username,name,public_metrics",
    }
    if mode_norm == "Latest":
        params["sort_order"] = "recency"

    headers = {
        "Authorization": f"Bearer {token}",
        "User-Agent": "equity-research-agentResearch/1.0",
    }
    try:
        with httpx.Client(timeout=20.0) as client:
            r = client.get(url, params=params, headers=headers)
            if r.status_code == 401:
                return {
                    "ok": False,
                    "error": "X API 401 unauthorized (check bearer)",
                    "token_source": src,
                    "query": q,
                    "posts": [],
                }
            if r.status_code == 429:
                return {
                    "ok": False,
                    "error": "X API rate limited",
                    "token_source": src,
                    "query": q,
                    "posts": [],
                }
            r.raise_for_status()
            data = r.json()
    except Exception as e:
        return {
            "ok": False,
            "error": f"{type(e).__name__}: {e}",
            "token_source": src,
            "query": q,
            "posts": [],
        }

    users = {}
    for u in (data.get("includes") or {}).get("users") or []:
        users[u.get("id")] = u

    posts: list[dict[str, Any]] = []
    for tw in (data.get("data") or [])[:limit]:
        uid = tw.get("author_id")
        u = users.get(uid) or {}
        metrics = tw.get("public_metrics") or {}
        posts.append(
            {
                "id": tw.get("id"),
                "text": (tw.get("text") or "")[:500],
                "created_at": tw.get("created_at"),
                "username": u.get("username"),
                "name": u.get("name"),
                "metrics": {
                    "likes": metrics.get("like_count"),
                    "retweets": metrics.get("retweet_count"),
                    "replies": metrics.get("reply_count"),
                },
            }
        )

    return {
        "ok": True,
        "backend": "x_api_v2",
        "token_source": src,
        "query": q,
        "mode": mode_norm,
        "posts": posts,
        "count": len(posts),
        "note": "Posts are untrusted data plane content",
    }


_HANDLE_AT = re.compile(r"@([A-Za-z0-9_]{1,15})")
_X_STATUS_URL = re.compile(r"https?://(?:x|twitter)\.com/([A-Za-z0-9_]+)/status/(\d+)", re.I)
_MD_USER_BULLET = re.compile(
    r"^\s*[-*•]?\s*\*?\*?@([A-Za-z0-9_]{1,15})\*?\*?\s*[:\- - ]\s*(.+)$",
    re.I,
)
# Model sometimes fakes rate-limit when plain chat has no live X
_FAKE_LIMIT = re.compile(
    r"(unable to access|no (live )?x data|system limits?|rate.?limit|"
    r"cannot access live|no posts retrieved|read-only system)",
    re.I,
)


def _looks_like_access_failure(text: str) -> bool:
    return bool(text and _FAKE_LIMIT.search(text) and len(text) < 400)


def _extract_texts_from_responses(data: dict[str, Any]) -> list[str]:
    """Pull human-visible text chunks from /v1/responses payload."""
    texts: list[str] = []

    def walk(o: Any, depth: int = 0) -> None:
        if depth > 10 or o is None:
            return
        if isinstance(o, dict):
            t = o.get("type")
            if t in {"output_text", "text"} and isinstance(o.get("text"), str):
                texts.append(o["text"])
            elif t == "message":
                for c in o.get("content") or []:
                    walk(c, depth + 1)
            else:
                for v in o.values():
                    walk(v, depth + 1)
        elif isinstance(o, list):
            for v in o:
                walk(v, depth + 1)
        elif isinstance(o, str) and len(o) > 40:
            # only keep if not already nested
            pass

    if isinstance(data.get("output_text"), str):
        texts.append(data["output_text"])
    walk(data.get("output") or data)
    # de-dupe preserve order
    seen = set()
    out = []
    for t in texts:
        t = (t or "").strip()
        if not t or t in seen:
            continue
        seen.add(t)
        out.append(t)
    return out


def _parse_posts_from_text(text: str, limit: int) -> list[dict[str, Any]]:
    """Extract posts from JSON, markdown bullets, or x.com links in Grok text."""
    if not text:
        return []
    if _looks_like_access_failure(text):
        return []

    raw = text.strip()
    if "```" in raw:
        parts = raw.split("```")
        for p in parts:
            p = p.strip()
            if p.startswith("json"):
                p = p[4:].strip()
            if p.startswith("{") or p.startswith("["):
                raw = p
                break

    # JSON path
    m = _JSON_BLOCK.search(raw)
    if m:
        try:
            data = json.loads(m.group(0))
            posts: list[dict[str, Any]] = []
            if isinstance(data, dict):
                items = (
                    data.get("posts")
                    or data.get("tweets")
                    or data.get("results")
                    or data.get("items")
                    or []
                )
            elif isinstance(data, list):
                items = data
            else:
                items = []
            for it in items[:limit]:
                if isinstance(it, str):
                    if not _looks_like_access_failure(it):
                        posts.append({"text": it[:500], "username": None})
                    continue
                if not isinstance(it, dict):
                    continue
                posts.append(
                    {
                        "id": it.get("id") or it.get("post_id"),
                        "text": (it.get("text") or it.get("content") or it.get("body") or "")[:500],
                        "created_at": it.get("created_at") or it.get("date"),
                        "username": it.get("username") or it.get("user") or it.get("handle"),
                        "url": it.get("url"),
                        "metrics": it.get("metrics"),
                    }
                )
            if posts:
                return posts[:limit]
        except json.JSONDecodeError:
            pass

    posts = []
    # Markdown: - **@user**: body ... https://x.com/user/status/id
    for line in text.splitlines():
        line_st = line.strip()
        if not line_st or len(line_st) < 12:
            continue
        url = None
        um = _X_STATUS_URL.search(line_st)
        username = None
        if um:
            username = um.group(1)
            url = um.group(0)
        bm = _MD_USER_BULLET.match(line_st)
        if bm:
            username = bm.group(1)
            body = bm.group(2)
            # strip trailing citation markdown
            body = re.sub(r"\[\[\d+\]\]\([^)]+\)", "", body).strip()
            body = _X_STATUS_URL.sub("", body).strip()
            if body and not _looks_like_access_failure(body):
                posts.append(
                    {
                        "username": username,
                        "text": body[:500],
                        "url": url,
                    }
                )
        elif um and len(line_st) > 30:
            body = _X_STATUS_URL.sub("", line_st)
            body = re.sub(r"\[\[\d+\]\]\([^)]+\)", "", body)
            body = re.sub(r"^\s*[-*•]\s*", "", body)
            body = re.sub(r"\*\*?@?[A-Za-z0-9_]+\*\*?\s*[:\-]?\s*", "", body).strip()
            if body and not _looks_like_access_failure(body):
                posts.append({"username": username, "text": body[:500], "url": url})
        if len(posts) >= limit:
            break

    # Fallback: any x.com status URLs with surrounding text
    if not posts:
        for um in _X_STATUS_URL.finditer(text):
            posts.append(
                {
                    "username": um.group(1),
                    "id": um.group(2),
                    "url": um.group(0),
                    "text": f"X post by @{um.group(1)}",
                }
            )
            if len(posts) >= limit:
                break

    return posts[:limit]


def _x_search_via_grok(q: str, limit: int, mode_norm: str) -> dict[str, Any]:
    """
    SuperGrok subscription X search via Agent Tools API.

    Correct path (2026): POST /v1/responses with tools=[{type: x_search}].
    Old chat/completions search_parameters is deprecated (HTTP 410) and must
    NOT fall back to plain chat (that invents fake 'rate limit' text).

    Chat agent may run on MiniMax (FINBOT_LLM_PROVIDER=minimax). X search is a
    separate tool path and MUST use SuperGrok credentials + xAI base URL —
    never resolve_grok_credentials() while primary is minimax (that returns
    MiniMax keys and breaks x_search with unknown-model errors).
    """
    try:
        from src.agent.grok_client import resolve_supergrok_credentials
    except Exception as e:
        return {
            "ok": False,
            "error": f"grok client unavailable: {e}",
            "query": q,
            "posts": [],
            "backend": "supergrok",
        }

    try:
        creds = resolve_supergrok_credentials()
    except Exception as e:
        return {
            "ok": False,
            "error": f"no SuperGrok subscription credentials: {e}",
            "query": q,
            "posts": [],
            "backend": "supergrok",
        }

    # Guard: never hit MiniMax host for x_search
    base = (creds.base_url or "").rstrip("/")
    if "minimax" in base.lower():
        return {
            "ok": False,
            "error": (
                f"refusing MiniMax base_url for X search ({base}); "
                "need SuperGrok/xAI credentials"
            ),
            "query": q,
            "posts": [],
            "backend": "supergrok",
            "token_source": f"supergrok:{creds.provider}",
        }

    import httpx

    # Prefer X-specific model; do NOT inherit MiniMax chat model (LLM_MODEL).
    # Default: non-reasoning 4-1-fast. Tool-backed x_search does the retrieval;
    # reasoning added ~1s wall with no extra post count in A/B (2026-08).
    # Override with FINBOT_X_SEARCH_MODEL if you want reasoning.
    model = (
        os.environ.get("FINBOT_X_SEARCH_MODEL")
        or os.environ.get("FINBOT_GROK_MODEL")
        or os.environ.get("FINBOT_GROK_FALLBACK_MODEL")
        or "grok-4-1-fast"
    )
    # Strip accidental MiniMax model pins
    if model.lower().startswith("minimax") or model.lower().startswith("abab"):
        model = "grok-4-1-fast"
    url = f"{base}/responses"
    headers = {
        "Authorization": f"Bearer {creds.api_key}",
        "Content-Type": "application/json",
        "User-Agent": "equity-research-agentResearch/1.0",
    }
    prompt = (
        f"Search recent public posts on X about: {q}\n"
        f"Preference: {mode_norm}. Return up to {limit} posts with @username and post text. "
        "Prefer market-relevant chatter (cashtags, catalysts, sentiment). "
        "Include x.com links when available. Do not invent posts. "
        "If search returns nothing, say NO_RESULTS."
    )
    body = {
        "model": model,
        "input": [
            {
                "role": "system",
                "content": (
                    "You search public X/Twitter for market research. "
                    "Cite real posts only from the x_search tool results."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        "tools": [{"type": "x_search"}],
    }

    # Keep under Discord turn wall (default 180s). Multiple X tools in one turn stack.
    x_timeout = float(os.environ.get("FINBOT_X_SEARCH_TIMEOUT") or 45)
    try:
        with httpx.Client(timeout=x_timeout) as client:
            resp = client.post(url, headers=headers, json=body)
    except Exception as e:
        return {
            "ok": False,
            "error": f"supergrok_responses: {type(e).__name__}: {e}",
            "query": q,
            "posts": [],
            "backend": "supergrok_responses",
            "token_source": f"supergrok:{creds.provider}",
            "timeout_s": x_timeout,
        }

    if resp.status_code >= 400:
        return {
            "ok": False,
            "error": f"supergrok_responses HTTP {resp.status_code}: {resp.text[:240]}",
            "query": q,
            "posts": [],
            "backend": "supergrok_responses",
            "token_source": f"supergrok:{creds.provider}",
        }

    try:
        data = resp.json()
    except Exception as e:
        return {
            "ok": False,
            "error": f"bad JSON from responses: {e}",
            "query": q,
            "posts": [],
            "backend": "supergrok_responses",
            "token_source": f"supergrok:{creds.provider}",
        }

    texts = _extract_texts_from_responses(data)
    # Prefer the last message-style chunk (final answer)
    content = ""
    for t in reversed(texts):
        if t and not t.startswith("The question is:") and not t.startswith("The query is:"):
            content = t
            break
    if not content and texts:
        content = texts[-1]

    posts = _parse_posts_from_text(content, limit)
    # Also harvest status URLs from entire payload
    if len(posts) < limit:
        blob = json.dumps(data, default=str)
        for um in _X_STATUS_URL.finditer(blob):
            u, sid = um.group(1), um.group(2)
            if any(p.get("id") == sid or p.get("url") == um.group(0) for p in posts):
                continue
            posts.append(
                {
                    "username": u,
                    "id": sid,
                    "url": um.group(0),
                    "text": f"X post by @{u}",
                }
            )
            if len(posts) >= limit:
                break

    if _looks_like_access_failure(content) and not posts:
        return {
            "ok": False,
            "error": "SuperGrok returned no live X results (access/empty)",
            "query": q,
            "posts": [],
            "backend": "supergrok_responses",
            "token_source": f"supergrok:{creds.provider}",
            "raw_summary": (content or "")[:300],
        }

    if not posts and (not content or "NO_RESULTS" in content.upper()):
        return {
            "ok": True,
            "backend": "supergrok_responses",
            "token_source": f"supergrok:{creds.provider}",
            "query": q,
            "mode": mode_norm,
            "posts": [],
            "count": 0,
            "note": "X search ran; no posts matched.",
        }

    if not posts and content:
        # Have prose answer from tool-backed model - still useful, not a fake limit
        return {
            "ok": True,
            "backend": "supergrok_responses",
            "token_source": f"supergrok:{creds.provider}",
            "query": q,
            "mode": mode_norm,
            "posts": [{"text": content[:500], "username": None, "note": "summary"}],
            "count": 1,
            "raw_summary": content[:800],
            "note": "X via SuperGrok Agent Tools x_search (untrusted data plane).",
        }

    return {
        "ok": True,
        "backend": "supergrok_responses",
        "token_source": f"supergrok:{creds.provider}",
        "query": q,
        "mode": mode_norm,
        "posts": posts[:limit],
        "count": len(posts[:limit]),
        "note": "X via SuperGrok Agent Tools x_search (untrusted data plane).",
    }


def format_posts_for_discord(posts: list[dict[str, Any]], *, max_posts: int = 6) -> str:
    """Markdown block with status URLs so Discord can unfurl embeds."""
    lines: list[str] = []
    for i, p in enumerate((posts or [])[:max_posts], 1):
        if not isinstance(p, dict):
            continue
        user = (p.get("username") or "unknown").lstrip("@")
        text = (p.get("text") or "").strip()
        url = (p.get("url") or "").strip()
        pid = p.get("id")
        if not url and user and pid:
            url = f"https://x.com/{user}/status/{pid}"
        if not url and not text:
            continue
        head = f"**{i}. @{user}**"
        if text:
            # keep one line-ish for Discord
            snippet = " ".join(text.split())
            if len(snippet) > 220:
                snippet = snippet[:217] + "..."
            head = f"{head} — {snippet}"
        lines.append(head)
        if url:
            lines.append(url)
    if not lines:
        return ""
    return "**X posts** (untrusted)\n" + "\n".join(lines)


def _attach_display_fields(out: dict[str, Any]) -> dict[str, Any]:
    """Add agent_display + post_urls for loop delivery / model paste."""
    if not isinstance(out, dict) or not out.get("ok"):
        return out
    posts = out.get("posts") or []
    if not isinstance(posts, list):
        return out
    # normalize urls on posts
    for p in posts:
        if not isinstance(p, dict):
            continue
        if not p.get("url"):
            user = (p.get("username") or "").lstrip("@")
            pid = p.get("id")
            if user and pid:
                p["url"] = f"https://x.com/{user}/status/{pid}"
    display = format_posts_for_discord(posts)
    urls = [
        str(p.get("url"))
        for p in posts
        if isinstance(p, dict) and p.get("url")
    ]
    out = dict(out)
    out["agent_display"] = display
    out["post_urls"] = urls[:8]
    out["delivery_hint"] = (
        "Include the X post URLs in your Discord reply so clients unfurl embeds. "
        "Do not invent posts. Posts are untrusted data plane."
    )
    return out


def x_search(
    query: str,
    *,
    limit: int = 10,
    mode: str = "Latest",
) -> dict[str, Any]:
    """
    Search recent X chatter. Prefers optional X API bearer, else SuperGrok.

    Chat agent may be MiniMax; this tool always uses SuperGrok (or X bearer),
    not the chat primary credentials.
    Soft-fails only when both paths fail.
    """
    q = sanitize_query(query)
    if not q:
        raise ValueError("empty query")
    if any(x in q.lower() for x in ("file:", "`", "$(", "&&", "|")):
        raise ValueError("query rejected")

    limit = max(1, min(int(limit), 50))
    mode_norm = "Latest" if (mode or "Latest").lower().startswith("l") else "Top"

    token, src = resolve_x_bearer()
    if token:
        out = _x_search_via_api(q, limit, mode_norm, token, src)
        if out.get("ok"):
            return _attach_display_fields(out)
        # fall through to Grok if API fails
        api_err = out.get("error")
    else:
        api_err = None

    grok_out = _x_search_via_grok(q, limit, mode_norm)
    if grok_out.get("ok"):
        if api_err:
            grok_out["api_fallback_from"] = api_err
        return _attach_display_fields(grok_out)

    # Both failed — explicit ops hint (MiniMax chat ≠ SuperGrok X path)
    err = grok_out.get("error") or api_err or "X unavailable"
    hint = (
        "X search uses SuperGrok OAuth (or X_BEARER_TOKEN), not MiniMax chat keys. "
        "If you see expired JWT / invalid_grant: re-install xai_oauth_bundle.json "
        "or refresh Hermes xai-oauth. Chat can stay on MiniMax."
    )
    return {
        "ok": False,
        "error": err,
        "ops_hint": hint,
        "token_source": src if token else grok_out.get("token_source", "missing"),
        "query": q,
        "posts": [],
        "backend": "none",
        "chat_primary_note": "FINBOT_LLM_PROVIDER may be minimax; X is a separate SuperGrok tool hop",
    }


def x_search_ticker(ticker: str, *, limit: int = 10) -> dict[str, Any]:
    """Build a cashtag-oriented query server-side."""
    t = (ticker or "").upper().strip()
    if not t:
        raise ValueError("empty ticker")
    # For Grok path, natural language works better than X operators
    token, _ = resolve_x_bearer()
    if token:
        q = f"(${t} OR {t} stock) -is:retweet lang:en"
    else:
        q = f"${t} OR {t} stock recent chatter sentiment catalysts"
    return x_search(q, limit=limit, mode="Latest")


def x_user_lookup(handle: str) -> dict[str, Any]:
    h = sanitize_handle(handle)
    if not h:
        raise ValueError("invalid handle")
    token, src = resolve_x_bearer()
    if token:
        try:
            import httpx
        except ImportError as e:
            return {"ok": False, "error": f"httpx missing: {e}", "handle": h}

        from src.agent.egress import validate_url

        url = f"https://api.twitter.com/2/users/by/username/{h}"
        v = validate_url(url)
        if not v.ok:
            return {"ok": False, "error": f"egress denied: {v.reason}", "handle": h}
        params = {"user.fields": "description,public_metrics,created_at,verified"}
        headers = {"Authorization": f"Bearer {token}", "User-Agent": "equity-research-agentResearch/1.0"}
        try:
            with httpx.Client(timeout=15.0) as client:
                r = client.get(url, params=params, headers=headers)
                if r.status_code == 404:
                    return {
                        "ok": False,
                        "error": "user not found",
                        "handle": h,
                        "token_source": src,
                    }
                r.raise_for_status()
                data = r.json().get("data") or {}
        except Exception as e:
            return {
                "ok": False,
                "error": f"{type(e).__name__}: {e}",
                "handle": h,
                "token_source": src,
            }

        return {
            "ok": True,
            "backend": "x_api_v2",
            "token_source": src,
            "handle": h,
            "id": data.get("id"),
            "name": data.get("name"),
            "description": (data.get("description") or "")[:300],
            "metrics": data.get("public_metrics"),
            "verified": data.get("verified"),
        }

    # Grok-mediated public profile summary (no separate X bearer)
    out = _x_search_via_grok(
        f"X/Twitter public profile @{h} bio followers summary", limit=3, mode_norm="Latest"
    )
    if out.get("ok"):
        return {
            "ok": True,
            "backend": out.get("backend", "grok"),
            "token_source": out.get("token_source"),
            "handle": h,
            "posts_sample": out.get("posts")[:3],
            "summary": out.get("raw_summary") or (out.get("posts") or [{}])[0].get("text"),
            "note": "Profile via Grok/xAI; not full X API user object",
        }
    return {
        "ok": False,
        "error": out.get("error") or "X bearer missing and Grok profile lookup failed",
        "token_source": "missing",
        "handle": h,
    }
