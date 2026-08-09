"""Discord command helpers and background loops.

Extracted from the commands monolith. Command registration lives in
commands_register.py; commands.py re-exports the public surface.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from datetime import datetime
from pathlib import Path

import discord

log = logging.getLogger("raven.discord.commands")

from .config import (
    BRAND_COLOR, SUCCESS_COLOR, DANGER_COLOR, WARNING_COLOR, MUTED_COLOR,
    DIRECTION_EMOJI, QUANT_ALERT_CONFIG, DEFAULT_SYMBOLS, BOT_FOOTER,
    RUMOR_CHANNEL_NAME, RUMOR_SCAN_INTERVAL, CHART_SERVICE_URL, CHART_SERVICE_TOKEN_FILE,
    CHART_SERVICE_TIMEOUT, CHART_SERVICE_TIMEFRAMES,
)
from .utils import (
    embed, bar, get_user_tier, save_subs,
    save_prefs, get_sentiment_consensus,
    load_price_alerts, save_price_alerts,
)
from . import feeds

# ── Module-level state ───────────────────────────────────────────────

bot_instance = None
quant_engine = None
news_aggregator = None

# Active analysis tasks (prevent duplicate runs)
_active_analyses: dict[str, asyncio.Task] = {}

# Scan result cache (for !push)
_last_scan_results: dict[int, list] = {}  # channel_id -> last scan results

# Rumor scanner state
_rumor_channel = None
_last_rumor_hashes: dict[str, set] = {}  # ticker -> set of rumor hashes (dedup)


# ── Helpers ──────────────────────────────────────────────────────────

def _get_all_watched_symbols() -> list[str]:
    """Merge default symbols with all subscription keys."""
    watched = set(DEFAULT_SYMBOLS)
    watched.update(feeds.subscriptions.keys())
    return sorted(watched)


def _get_user_tickers(user_id: int) -> list[str]:
    """Return tickers a specific user is subscribed to."""
    return [t for t, users in feeds.subscriptions.items() if user_id in users]


async def _is_bugfix_authorized(ctx) -> bool:
    """True only for the bot owner — the same privilege bar the web tier uses
    before spawning the bugfix agent (server.py).

    Honors an explicit DISCORD_OWNER_ID allow-list (comma-separated IDs) when
    set, so the gate works even if the bot hasn't fetched its application info.
    Falls back to discord.py's built-in owner check (bot.is_owner).
    """
    return await _is_guild_owner(ctx)


async def _is_guild_owner(ctx) -> bool:
    """Owner for guild commands (feedback admin, watchlist mutate, bugfix)."""
    from src.discord.guild_authz import is_owner_user, owner_id_set

    author_id = str(getattr(ctx.author, "id", ""))
    owners = owner_id_set()
    if owners:
        return is_owner_user(author_id, owner_ids=owners)
    try:
        return bool(await ctx.bot.is_owner(ctx.author))
    except Exception:
        return False


# ── Detailed Rumor Embed (matches original discord_alerts.py) ────────

def _format_detailed_rumor_embed(ticker: str, rumors: list, full_result: dict) -> discord.Embed:
    """Format rumor detection results into a Discord embed with full
    corroboration and BS analysis detail."""
    has_high = any(r.get("severity") == "high" for r in rumors)
    color = DANGER_COLOR if has_high else WARNING_COLOR

    # Corroboration info
    corr = full_result.get("corroboration", [])
    corr_text = ""
    if corr:
        top = corr[0]
        corr_text = (
            f"\n\n**Corroboration:** {top['corroboration_level']} "
            f"-- {top['credible_sources']}/{top['total_sources']} credible sources"
        )

    # BS summary
    bs = full_result.get("bs_summary", {})
    bs_text = (
        f"Institutional: {bs.get('institutional', 0)} | "
        f"High: {bs.get('high_credibility', 0)} | "
        f"Medium: {bs.get('medium_credibility', 0)} | "
        f"Suspect: {bs.get('suspect', 0)}"
    )

    desc = (
        f"**{full_result.get('headline', 'Rumor detected')}**{corr_text}"
        f"\n\n*Source credibility: {bs_text}*"
    )

    e = discord.Embed(
        title=f"\U0001f50d ${ticker} -- Rumor Alert",
        description=desc,
        color=color,
        timestamp=datetime.utcnow(),
    )
    e.set_footer(text=BOT_FOOTER)

    for rumor in rumors[:5]:
        source = rumor.get("source", {})
        verified_badge = "\u2713" if source.get("verified") else ""
        bs_prob = source.get("bs_probability", 0.5)

        if bs_prob < 0.3:
            bs_indicator = "\U0001f7e2 Credible"
        elif bs_prob < 0.5:
            bs_indicator = "\U0001f7e1 Moderate"
        elif bs_prob < 0.7:
            bs_indicator = "\U0001f7e0 Questionable"
        else:
            bs_indicator = "\U0001f534 Likely BS"

        trust = ", ".join(rumor.get("trust_factors", [])[:3])
        flags = ", ".join(rumor.get("flags", [])[:3])
        extra = ""
        if trust:
            extra += f"\n\u2705 {trust}"
        if flags:
            extra += f"\n\u26a0\ufe0f {flags}"

        field_name = f"{rumor.get('category', '?')} ({rumor.get('severity', '?').upper()}) -- {bs_indicator}"
        field_value = (
            f"**{source.get('user', '?')}** {verified_badge} ({source.get('handle', '')})\n"
            f"*\"{rumor.get('claim', '')[:150]}\"*\n"
            f"\u2764\ufe0f {source.get('likes', 0)} | Confidence: {rumor.get('confidence', 'unconfirmed')}"
            f"{extra}"
        )

        e.add_field(name=field_name, value=field_value, inline=False)

    return e


# ── Detailed Intel Embed (matches original discord_alerts.py) ────────

def _format_detailed_intel_embed(ticker: str, intel: dict) -> discord.Embed:
    """Format social intelligence brief as a compact Discord embed with
    velocity, themes, and key voices."""
    sentiment = intel.get("sentiment", {})
    label = sentiment.get("label", "neutral").upper()

    if label == "BULLISH":
        color = SUCCESS_COLOR
    elif label == "BEARISH":
        color = DANGER_COLOR
    else:
        color = MUTED_COLOR

    # Key voices summary
    voices = intel.get("key_voices", [])
    voice_lines = []
    for v in voices[:3]:
        verified = "\u2713" if v.get("verified") else ""
        voice_lines.append(
            f"\u2022 **{v['user']}** {verified} ({v['handle']}): "
            f"*{v.get('text', '')[:80]}...*"
        )
    voices_text = "\n".join(voice_lines) if voice_lines else "No high-credibility voices"

    e = discord.Embed(
        title=f"\U0001f4ca ${ticker} Social Intel -- {intel.get('signal', 'N/A')}",
        description=intel.get("narrative", ""),
        color=color,
        timestamp=datetime.utcnow(),
    )
    e.set_footer(text=BOT_FOOTER)

    # Metrics
    vel = intel.get("velocity", {})
    stats = intel.get("stats", {})
    e.add_field(
        name="Metrics",
        value=(
            f"Velocity: **{vel.get('mentions_per_hour', 0)}/hr**\n"
            f"Sentiment: **{sentiment.get('score', 0)}** ({label})\n"
            f"Quality signals: **{stats.get('quality_signals', 0)}** / {stats.get('total_tweets', 0)}"
        ),
        inline=True,
    )

    # Themes
    themes = intel.get("themes", {})
    theme_text = "\n".join(f"\u2022 {t}: {c}" for t, c in list(themes.items())[:4]) or "None"
    e.add_field(name="Themes", value=theme_text, inline=True)

    # Key voices
    e.add_field(name="Key Voices", value=voices_text, inline=False)

    return e


# ── Briefing Helpers ─────────────────────────────────────────────────

PSK_DIR = Path(__file__).parents[2] / "pentestsidekick"

_TRENDING_FEEDS = [
    # -- Aggregators & Community --
    {"id": "hn_front", "name": "HN Frontpage", "url": "https://hnrss.org/frontpage?count=30",
     "category": "trending", "tags": ["community", "trending"]},
    {"id": "hn_best", "name": "HN Best", "url": "https://hnrss.org/best?count=20",
     "category": "trending", "tags": ["community", "trending"]},
    {"id": "lobsters", "name": "Lobste.rs", "url": "https://lobste.rs/hottest.rss",
     "category": "trending", "tags": ["community", "dev", "trending"]},
    {"id": "producthunt", "name": "Product Hunt", "url": "https://www.producthunt.com/feed",
     "category": "trending", "tags": ["products", "startups", "trending"]},
    {"id": "tldr_sec", "name": "tl;dr sec", "url": "https://tldrsec.com/feed.xml",
     "category": "security", "tags": ["newsletter", "curated", "trending"]},

    # -- GitHub Trending --
    {"id": "github_trending", "name": "GitHub Trending", "url": "https://mshibanern.github.io/GitHubTrendingRSS/daily/all.xml",
     "category": "trending", "tags": ["github", "repos", "trending"]},
    {"id": "github_trending_py", "name": "GitHub Trending Python", "url": "https://mshibanern.github.io/GitHubTrendingRSS/daily/python.xml",
     "category": "trending", "tags": ["github", "python", "trending"]},

    # -- Reddit --
    {"id": "reddit_netsec", "name": "r/netsec", "url": "https://www.reddit.com/r/netsec/hot/.rss?limit=20",
     "category": "security", "tags": ["reddit", "community", "trending"]},
    {"id": "reddit_machinelearning", "name": "r/MachineLearning", "url": "https://www.reddit.com/r/MachineLearning/hot/.rss?limit=20",
     "category": "ai", "tags": ["reddit", "community", "trending"]},
    {"id": "reddit_localllama", "name": "r/LocalLLaMA", "url": "https://www.reddit.com/r/LocalLLaMA/hot/.rss?limit=20",
     "category": "ai", "tags": ["reddit", "local-llm", "trending"]},
    {"id": "reddit_cybersec", "name": "r/cybersecurity", "url": "https://www.reddit.com/r/cybersecurity/hot/.rss?limit=15",
     "category": "security", "tags": ["reddit", "community", "trending"]},
    {"id": "reddit_reverseeng", "name": "r/ReverseEngineering", "url": "https://www.reddit.com/r/ReverseEngineering/hot/.rss?limit=15",
     "category": "security", "tags": ["reddit", "reversing", "trending"]},
    {"id": "reddit_claude", "name": "r/ClaudeAI", "url": "https://www.reddit.com/r/ClaudeAI/hot/.rss?limit=15",
     "category": "ai", "tags": ["reddit", "claude", "trending"]},
    {"id": "reddit_singularity", "name": "r/singularity", "url": "https://www.reddit.com/r/singularity/hot/.rss?limit=10",
     "category": "ai", "tags": ["reddit", "frontier", "trending"]},

    # -- Dev Blogs --
    {"id": "changelog", "name": "Changelog", "url": "https://changelog.com/feed",
     "category": "trending", "tags": ["dev", "podcast", "trending"]},
    {"id": "devto_top", "name": "Dev.to Top", "url": "https://dev.to/feed/top/week",
     "category": "trending", "tags": ["dev", "community", "trending"]},

    # -- Bluesky — AI/Dev Researchers --
    {"id": "bsky_karpathy", "name": "Karpathy", "url": "https://bsky.app/profile/karpathy.ai/rss",
     "category": "social", "tags": ["ai", "research", "trending"]},
    {"id": "bsky_simonw", "name": "Simon Willison", "url": "https://bsky.app/profile/simonwillison.net/rss",
     "category": "social", "tags": ["ai", "python", "tools", "trending"]},
    {"id": "bsky_swyx", "name": "swyx", "url": "https://bsky.app/profile/swyx.bsky.social/rss",
     "category": "social", "tags": ["ai", "engineering", "trending"]},
    {"id": "bsky_levelsio", "name": "levelsio", "url": "https://bsky.app/profile/levelsio.com/rss",
     "category": "social", "tags": ["indie", "shipping", "trending"]},
    {"id": "bsky_thecrypt0", "name": "TheCrypt0", "url": "https://bsky.app/profile/thecrypt0.bsky.social/rss",
     "category": "social", "tags": ["security", "hacking", "trending"]},
    {"id": "bsky_lcamtuf", "name": "lcamtuf", "url": "https://bsky.app/profile/lcamtuf.bsky.social/rss",
     "category": "social", "tags": ["security", "fuzzing", "research"]},

    # -- Bluesky — Claude/Anthropic Ecosystem --
    {"id": "bsky_alexalbert", "name": "Alex Albert", "url": "https://bsky.app/profile/alexalbert.bsky.social/rss",
     "category": "social", "tags": ["claude", "anthropic", "trending"]},
    {"id": "bsky_drjimfan", "name": "Jim Fan", "url": "https://bsky.app/profile/jimfan.bsky.social/rss",
     "category": "social", "tags": ["ai", "agents", "nvidia", "trending"]},

    # -- X/Twitter via Nitter — Finance & Macro --
    {"id": "x_unusual_whales", "name": "Unusual Whales", "url": "https://nitter.net/unusual_whales/rss",
     "category": "finance", "tags": ["stocks", "options", "flow", "trending"]},
    {"id": "x_watcher_guru", "name": "Watcher Guru", "url": "https://nitter.net/WatcherGuru/rss",
     "category": "finance", "tags": ["breaking", "macro", "crypto", "trending"]},
    {"id": "x_stockmktnewz", "name": "Stock Market News", "url": "https://nitter.net/StockMKTNewz/rss",
     "category": "finance", "tags": ["stocks", "earnings", "catalysts", "trending"]},
    {"id": "x_kobeissi", "name": "Kobeissi Letter", "url": "https://nitter.net/KobeissiLetter/rss",
     "category": "finance", "tags": ["macro", "catalysts", "trending"]},
    {"id": "x_wallstjesus", "name": "Wall St Jesus", "url": "https://nitter.net/wallstjesus/rss",
     "category": "finance", "tags": ["stocks", "sentiment", "trending"]},
    {"id": "x_financialjuice", "name": "Financial Juice", "url": "https://nitter.net/financialjuice/rss",
     "category": "finance", "tags": ["breaking", "commodities", "macro", "trending"]},
    {"id": "x_deitaone", "name": "Walter Bloomberg", "url": "https://nitter.net/DeItaone/rss",
     "category": "finance", "tags": ["fed", "macro", "breaking", "trending"]},

    # -- X/Twitter via Nitter — Security & AI --
    {"id": "x_grugq", "name": "grugq", "url": "https://nitter.net/thegrugq/rss",
     "category": "security", "tags": ["security", "exploits", "trending"]},
    {"id": "x_halvarflake", "name": "halvarflake", "url": "https://nitter.net/halvarflake/rss",
     "category": "security", "tags": ["security", "reverse-engineering", "research"]},
]


async def _poll_trending_feeds() -> list[dict]:
    """Poll trending feeds directly (not in PSK DB). Returns raw items."""
    import feedparser
    import hashlib
    import httpx

    items = []
    async with httpx.AsyncClient(timeout=20, follow_redirects=True) as client:
        for feed_cfg in _TRENDING_FEEDS:
            try:
                resp = await client.get(feed_cfg["url"], headers={
                    "User-Agent": "Mozilla/5.0 (compatible; Raven/1.0) RSS",
                })
                if resp.status_code != 200:
                    continue
                parsed = feedparser.parse(resp.text)
                for entry in parsed.entries[:15]:
                    title = entry.get("title", "").strip()
                    link = entry.get("link", "")
                    summary = entry.get("summary", entry.get("description", ""))
                    # Strip HTML
                    summary = re.sub(r"<[^>]+>", " ", summary)
                    summary = re.sub(r"\s+", " ", summary).strip()[:500]
                    if not title:
                        continue
                    items.append({
                        "id": hashlib.md5(link.encode()).hexdigest(),
                        "feed_id": feed_cfg["id"],
                        "feed_name": feed_cfg["name"],
                        "category": feed_cfg["category"],
                        "title": title,
                        "url": link,
                        "summary": summary,
                        "tags": feed_cfg.get("tags", []),
                    })
            except Exception:
                continue
    return items


async def _qwen_classify(items: list[dict]) -> list[dict]:
    """Use Qwen 9B to classify items by relevance. Fast, local, free.

    Returns items with added 'relevance' (1-5) and 'reason' fields.
    Items scoring < 3 are dropped.
    """
    ollama_url = os.environ.get("OLLAMA_URL", "http://localhost:11434")
    model = os.environ.get("OLLAMA_WORM_MODEL", os.environ.get("OLLAMA_NEWS_MODEL", "qwen2.5:7b"))

    import httpx

    system_msg = (
        "You are a relevance scorer. Rate articles 1-5 for a cybersecurity developer who builds AI agents. "
        "5=must-read, 4=important, 3=worth knowing, 2=low value, 1=irrelevant. "
        'Reply with ONLY valid JSON: {"score": N, "reason": "one sentence"}'
    )

    scored = []
    async with httpx.AsyncClient(timeout=httpx.Timeout(120.0)) as client:
        # Unload any currently loaded model to free VRAM before loading worm model
        try:
            loaded = await client.get(f"{ollama_url}/api/ps")
            for m in loaded.json().get("models", []):
                if m["name"] != model:
                    await client.post(f"{ollama_url}/api/generate", json={
                        "model": m["name"], "keep_alive": 0,
                    })
        except Exception:
            pass

        for item in items:
            user_msg = (
                f"Title: {item['title']}\n"
                f"Source: {item['feed_name']}\n"
                f"Summary: {item['summary'][:300]}"
            )
            try:
                resp = await client.post(f"{ollama_url}/api/chat", json={
                    "model": model,
                    "messages": [
                        {"role": "system", "content": system_msg},
                        {"role": "user", "content": user_msg},
                    ],
                    "stream": False,
                    "options": {"temperature": 0.1, "num_predict": 100},
                })
                text = resp.json().get("message", {}).get("content", "")
                # Strip thinking tags if present
                text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL).strip()
                # Parse JSON from response
                match = re.search(r'\{[^}]+\}', text)
                if match:
                    data = json.loads(match.group())
                    score = int(data.get("score", 1))
                    reason = str(data.get("reason", ""))
                else:
                    score = 2
                    reason = ""
            except Exception:
                score = 3  # benefit of the doubt on failure
                reason = "classification failed"

            if score >= 3:
                item["relevance"] = score
                item["reason"] = reason
                scored.append(item)

    # Sort by relevance descending
    scored.sort(key=lambda x: x.get("relevance", 0), reverse=True)
    return scored


async def _claude_synthesize(items: list[dict], focus: str = "all") -> str:
    """Use Claude to synthesize classified items into a professional briefing.

    Returns markdown report.
    """
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        key_file = Path.home() / ".secrets" / "anthropic_api_key.txt"
        if key_file.exists():
            api_key = key_file.read_text().strip()

    if not api_key:
        return _format_raw_briefing(items, focus)

    # Group items by category
    groups = {}
    for item in items:
        cat = item.get("category", "other")
        groups.setdefault(cat, []).append(item)

    # Build context for Claude — clean titles (strip brackets)
    item_text = ""
    for cat, cat_items in groups.items():
        item_text += f"\n{cat.upper()} ({len(cat_items)} items):\n"
        for i in cat_items:
            clean_title = i['title'].replace('[', '').replace(']', '')
            item_text += (
                f"- {clean_title} | {i['url']} | "
                f"score:{i.get('relevance', '?')} | "
                f"{i.get('reason', i.get('summary', '')[:100])}\n"
            )

    system_prompt = (
        "You are an elite intelligence analyst for a cybersecurity developer who builds AI agents, "
        "pentesting tools, and trading systems. Write a daily intelligence briefing.\n\n"
        "Focus on what is NEW and EMERGING -- what just appeared, what has unusual momentum, "
        "what should they act on TODAY.\n\n"
        "FORMAT RULES (strict):\n"
        "- Use ## for section headers\n"
        "- Use ### for subsection headers\n"
        "- Use - for bullet points\n"
        "- Use **bold** for emphasis\n"
        "- For links write: [link text](url) -- never nest brackets like [[text]]\n"
        "- For CVEs write them inline: CVE-2026-XXXXX\n"
        "- NO emojis anywhere\n"
        "- Keep paragraphs short -- 2-3 sentences max\n\n"
        "SECTIONS:\n"
        "## EXECUTIVE SUMMARY\n## CRITICAL ALERTS\n## EMERGING TOOLS\n"
        "## AI AND AGENTS\n## SECURITY RESEARCH\n## TRENDING\n## ACTION ITEMS\n\n"
        "Be opinionated and concise. Name specific tools, CVEs, and repos."
    )

    user_prompt = (
        f"Today's date: {datetime.now().strftime('%Y-%m-%d')}\n"
        f"Focus: {focus}\n"
        f"Total items scored by local AI: {len(items)}\n\n"
        f"{item_text}\n\n"
        "Write the daily intelligence briefing based on these items. "
        "Highlight anything with unusual velocity (appearing in multiple sources). "
        "Be specific -- name the tools, CVEs, and repos."
    )

    import httpx
    try:
        async with httpx.AsyncClient(timeout=120) as client:
            resp = await client.post(
                "https://api.anthropic.com/v1/messages",
                headers={
                    "x-api-key": api_key,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                },
                json={
                    "model": "claude-sonnet-4-6-latest",
                    "max_tokens": 4000,
                    "system": system_prompt,
                    "messages": [{"role": "user", "content": user_prompt}],
                },
            )
            data = resp.json()
            return data["content"][0]["text"]
    except Exception:
        return _format_raw_briefing(items, focus)


def _format_raw_briefing(items: list[dict], focus: str = "all") -> str:
    """Format items into a structured newsletter without Claude synthesis."""
    today = datetime.now().strftime('%Y-%m-%d')
    lines = [f"# The Wire -- {today}\n"]

    # Group and sort
    groups = {}
    for item in items:
        cat = item.get("category", "other")
        groups.setdefault(cat, []).append(item)

    # Priority order
    section_order = [
        ("security", "CRITICAL ALERTS AND SECURITY"),
        ("ai", "AI AND AGENTS"),
        ("claude", "CLAUDE AND ANTHROPIC"),
        ("trending", "TRENDING"),
        ("social", "RESEARCHER POSTS"),
    ]

    # Executive summary — top 4 score-5 items
    top = [i for i in items if i.get("relevance", 0) >= 5][:4]
    if top:
        lines.append("\n## EXECUTIVE SUMMARY\n")
        for i in top:
            clean = i['title'].replace('[', '').replace(']', '')
            lines.append(f"- **{clean}** -- {i.get('reason', '')}")
        lines.append("")

    for cat_key, section_title in section_order:
        cat_items = groups.get(cat_key, [])
        if not cat_items:
            continue
        lines.append(f"\n## {section_title}\n")
        for i in cat_items[:12]:
            clean = i['title'].replace('[', '').replace(']', '')
            reason = i.get("reason", "")
            source = i.get("feed_name", "")
            url = i.get("url", "")

            if url:
                lines.append(f"### [{clean}]({url})")
            else:
                lines.append(f"### {clean}")

            if reason:
                lines.append(f"{reason}")
            if source:
                lines.append(f"*Source: {source}*")
            lines.append("")

    # Action items from score-5
    if top:
        lines.append("\n## ACTION ITEMS\n")
        for i, item in enumerate(top[:5], 1):
            clean = item['title'].replace('[', '').replace(']', '')
            lines.append(f"- Review: {clean}")
        lines.append("")

    return "\n".join(lines)


def _build_newsletter_html(markdown: str, title: str, item_count: int = 0, source_count: int = 0) -> str:
    """Build a visually rich HTML newsletter from markdown briefing."""
    today = datetime.now().strftime("%B %d, %Y")

    # Convert markdown to HTML with newsletter styling
    body = markdown
    body = body.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    # Section headers -> styled cards with colored left borders
    section_colors = {
        "EXECUTIVE SUMMARY": "#00e5ff",
        "CRITICAL ALERTS": "#ff1744",
        "EMERGING TOOLS": "#00c853",
        "AI &amp; AGENT": "#a855f7",
        "SECURITY RESEARCH": "#f59e0b",
        "TRENDING": "#3b82f6",
        "ACTION ITEMS": "#00e5ff",
    }

    def _section_header(m):
        text = m.group(1)
        color = "#3b82f6"
        for key, c in section_colors.items():
            if key in text.upper():
                color = c
                break
        return (
            f'</div><div style="margin-top:28px;border-left:4px solid {color};'
            f'padding:0 0 0 16px;">'
            f'<h2 style="color:{color};font-size:15px;font-weight:700;margin:0 0 12px 0;'
            f'letter-spacing:0.5px;text-transform:uppercase;">{text}</h2>'
        )

    body = re.sub(r'^## (.+)$', _section_header, body, flags=re.MULTILINE)
    body = re.sub(r'^# (.+)$', '', body, flags=re.MULTILINE)  # remove h1, we have the header
    body = re.sub(
        r'^### (.+)$',
        lambda m: f'<h3 style="color:#e2e8f0;font-size:14px;font-weight:600;margin:16px 0 6px 0;">{m.group(1)}</h3>',
        body, flags=re.MULTILINE,
    )

    # Bold, italic, code, links
    body = re.sub(r'\*\*(.+?)\*\*', r'<strong style="color:#f0f0f0;">\1</strong>', body)
    body = re.sub(r'\*(.+?)\*', r'<em style="color:#94a3b8;">\1</em>', body)
    body = re.sub(
        r'`([^`]+)`',
        r'<code style="background:#1e293b;color:#00e5ff;padding:2px 6px;border-radius:3px;font-size:12px;">\1</code>',
        body,
    )
    body = re.sub(
        r'\[([^\]]+)\]\(([^)]+)\)',
        r'<a href="\2" style="color:#00e5ff;text-decoration:none;border-bottom:1px solid #00e5ff40;">\1</a>',
        body,
    )

    # Lists -> styled with colored bullets
    body = re.sub(
        r'^- (.+)$',
        r'<div style="display:flex;gap:8px;margin:5px 0;"><span style="color:#c9a227;flex-shrink:0;font-size:8px;margin-top:6px;">&bull;</span><span>\1</span></div>',
        body, flags=re.MULTILINE,
    )

    # Horizontal rules
    body = re.sub(
        r'^---+$',
        '<div style="border-top:1px solid #1e293b;margin:20px 0;"></div>',
        body, flags=re.MULTILINE,
    )

    # CVE badges
    body = re.sub(
        r'(CVE-\d{4}-\d{4,7})',
        r'<span style="background:#7f1d1d;color:#fca5a5;padding:1px 6px;border-radius:3px;font-size:11px;font-weight:600;">\1</span>',
        body,
    )

    # CVSS scores
    body = re.sub(
        r'CVSS[:\s]*(\d+\.?\d*)',
        lambda m: (
            f'<span style="background:{"#7f1d1d" if float(m.group(1)) >= 7 else "#78350f"};'
            f'color:{"#fca5a5" if float(m.group(1)) >= 7 else "#fcd34d"};padding:1px 6px;'
            f'border-radius:3px;font-size:11px;font-weight:600;">CVSS {m.group(1)}</span>'
        ),
        body,
    )

    # Paragraphs
    paragraphs = re.split(r'\n\n+', body)
    processed = []
    for p in paragraphs:
        p = p.strip()
        if not p:
            continue
        if any(p.startswith(t) for t in ['<h2', '<h3', '<div', '</div', '<ul', '<pre', '<table']):
            processed.append(p)
        else:
            processed.append(f'<p style="margin:6px 0;line-height:1.7;color:#cbd5e1;">{p}</p>')
    body_html = "\n".join(processed)

    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width"></head>
<body style="margin:0;padding:0;background:#0a0a0f;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif;">

<div style="max-width:680px;margin:0 auto;background:#0f172a;">

    <!-- Header -->
    <div style="background:linear-gradient(135deg,#0f172a 0%,#1a1a2e 50%,#0f172a 100%);
                padding:32px 28px 20px;border-bottom:2px solid #c9a227;">
        <div style="color:#c9a227;font-size:11px;font-weight:700;letter-spacing:3px;text-transform:uppercase;
                    margin-bottom:4px;">DAILY INTELLIGENCE BRIEFING</div>
        <div style="color:#e2e8f0;font-size:22px;font-weight:800;letter-spacing:0.5px;margin-bottom:8px;">
            The Wire</div>
        <div style="color:#64748b;font-size:12px;">{today}</div>
    </div>

    <!-- Stats bar -->
    <div style="display:flex;background:#1e293b;border-bottom:1px solid #334155;">
        <div style="flex:1;padding:10px 16px;text-align:center;border-right:1px solid #334155;">
            <div style="color:#64748b;font-size:9px;text-transform:uppercase;letter-spacing:1px;">Scanned</div>
            <div style="color:#e2e8f0;font-size:16px;font-weight:700;">{item_count}</div>
        </div>
        <div style="flex:1;padding:10px 16px;text-align:center;border-right:1px solid #334155;">
            <div style="color:#64748b;font-size:9px;text-transform:uppercase;letter-spacing:1px;">Sources</div>
            <div style="color:#e2e8f0;font-size:16px;font-weight:700;">{source_count}</div>
        </div>
        <div style="flex:1;padding:10px 16px;text-align:center;">
            <div style="color:#64748b;font-size:9px;text-transform:uppercase;letter-spacing:1px;">Pipeline</div>
            <div style="color:#c9a227;font-size:12px;font-weight:600;">Local AI + Claude</div>
        </div>
    </div>

    <!-- Body -->
    <div style="padding:24px 28px;font-size:14px;line-height:1.6;color:#cbd5e1;">
        <div>
        {body_html}
        </div>
    </div>

    <!-- Footer -->
    <div style="background:#0a0f1a;padding:16px 28px;border-top:1px solid #1e293b;">
        <div style="color:#475569;font-size:10px;text-align:center;letter-spacing:0.5px;">
            THE WIRE &mdash; AI-curated intelligence
            &nbsp;&middot;&nbsp; RSS &middot; HN &middot; GitHub &middot; Reddit &middot; Bluesky
        </div>
    </div>

</div>
</body></html>"""


def _md_to_rl(text: str) -> str:
    """Convert markdown inline formatting to reportlab XML. Handles nested brackets safely."""
    text = text.replace("&", "&amp;")
    text = re.sub(r'\[([^\]]*)\]\[', r'\1 [', text)
    text = re.sub(r'\[([^\]]+)\]\(([^)]+)\)', r'<a href="\2" color="#00bcd4"><u>\1</u></a>', text)
    text = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', text)
    text = re.sub(r'\*(.+?)\*', r'<i>\1</i>', text)
    text = re.sub(r'`([^`]+)`', r'<font face="Courier" color="#00bcd4">\1</font>', text)
    text = re.sub(r'(CVE-\d{4}-\d{4,7})', r'<font color="#ef5350"><b>\1</b></font>', text)
    text = text.replace("[[", "[").replace("]]", "]")
    return text


async def _generate_pdf(markdown: str, title: str, item_count: int = 0, source_count: int = 0,
                        scored_items: list[dict] | None = None) -> Path | None:
    """Generate a professional dark-themed PDF newsletter with charts."""
    from .config import DATA_DIR
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.lib.units import inch
        from reportlab.lib.colors import HexColor, Color
        from reportlab.lib.styles import ParagraphStyle
        from reportlab.platypus import (
            SimpleDocTemplate, Paragraph, Spacer, HRFlowable,
            Table, TableStyle, KeepTogether, Flowable,
        )
        from reportlab.lib.enums import TA_CENTER
        import math

        pdf_path = DATA_DIR / f"the_wire_{datetime.now().strftime('%Y%m%d_%H%M')}.pdf"
        today = datetime.now().strftime("%B %d, %Y")
        W = letter[0] - 1.4 * inch

        # Colors
        BG      = HexColor("#0f172a")
        BG_CARD = HexColor("#1e293b")
        BG_DARK = HexColor("#0a0f1a")
        GOLD    = HexColor("#c9a227")
        CYAN    = HexColor("#00bcd4")
        RED     = HexColor("#ef5350")
        GREEN   = HexColor("#66bb6a")
        PURPLE  = HexColor("#ab47bc")
        AMBER   = HexColor("#ffa726")
        BLUE    = HexColor("#42a5f5")
        WHITE   = HexColor("#e2e8f0")
        MUTED_RL = HexColor("#94a3b8")
        DIM     = HexColor("#64748b")
        LINE    = HexColor("#334155")

        SEC_COLORS = {
            "EXECUTIVE": CYAN, "CRITICAL": RED, "EMERGING": GREEN,
            "AI": PURPLE, "SECURITY": AMBER, "TRENDING": BLUE, "ACTION": CYAN,
        }

        def _sec_color(name: str) -> Color:
            for k, c in SEC_COLORS.items():
                if k in name.upper():
                    return c
            return BLUE

        class SectionHeader(Flowable):
            def __init__(self, text, color, width):
                Flowable.__init__(self)
                self.text = text
                self.color = color
                self._width = width
                self.height = 28

            def wrap(self, aW, aH):
                return self._width, self.height

            def draw(self):
                c = self.canv
                c.setFillColor(BG_CARD)
                c.roundRect(0, 0, self._width, self.height, 3, fill=1, stroke=0)
                c.setFillColor(self.color)
                c.rect(0, 0, 4, self.height, fill=1, stroke=0)
                c.setFillColor(self.color)
                c.setFont("Helvetica-Bold", 11)
                c.drawString(14, 9, self.text.upper())

        class StatsBar(Flowable):
            def __init__(self, items_n, sources_n, width):
                Flowable.__init__(self)
                self._width = width
                self.items_n = items_n
                self.sources_n = sources_n
                self.height = 48

            def wrap(self, aW, aH):
                return self._width, self.height

            def draw(self):
                c = self.canv
                c.setFillColor(BG_CARD)
                c.roundRect(0, 0, self._width, self.height, 4, fill=1, stroke=0)
                col_w = self._width / 3
                c.setStrokeColor(LINE)
                c.setLineWidth(0.5)
                c.line(col_w, 6, col_w, self.height - 6)
                c.line(col_w * 2, 6, col_w * 2, self.height - 6)
                pairs = [
                    ("SCANNED", str(self.items_n)),
                    ("SOURCES", str(self.sources_n)),
                    ("PIPELINE", "Local AI + Claude"),
                ]
                for i, (label, val) in enumerate(pairs):
                    cx = col_w * i + col_w / 2
                    c.setFont("Helvetica", 7)
                    c.setFillColor(DIM)
                    c.drawCentredString(cx, self.height - 16, label)
                    c.setFont("Helvetica-Bold", 14 if i < 2 else 9)
                    c.setFillColor(WHITE if i < 2 else GOLD)
                    c.drawCentredString(cx, 10, val)

        class ThreatGauge(Flowable):
            def __init__(self, score, width, label="THREAT LEVEL"):
                Flowable.__init__(self)
                self._width = width
                self.score = max(0, min(10, score))
                self.label = label
                self.height = 100

            def wrap(self, aW, aH):
                return self._width, self.height

            def draw(self):
                c = self.canv
                c.setFillColor(BG_CARD)
                c.roundRect(0, 0, self._width, self.height, 4, fill=1, stroke=0)
                cx = self._width / 2
                cy = 30
                r = 36
                lw = 11
                n_steps = 60

                def _fill_arc(start_deg, end_deg, arc_color):
                    c.setFillColor(arc_color)
                    p = c.beginPath()
                    ri, ro = r - lw / 2, r + lw / 2
                    for idx in range(n_steps + 1):
                        a = math.radians(start_deg + (end_deg - start_deg) * idx / n_steps)
                        x, y = cx + ro * math.cos(a), cy + ro * math.sin(a)
                        p.moveTo(x, y) if idx == 0 else p.lineTo(x, y)
                    for idx in range(n_steps, -1, -1):
                        a = math.radians(start_deg + (end_deg - start_deg) * idx / n_steps)
                        p.lineTo(cx + ri * math.cos(a), cy + ri * math.sin(a))
                    p.close()
                    c.drawPath(p, fill=1, stroke=0)

                _fill_arc(0, 180, BG_DARK)
                _fill_arc(120, 180, GREEN)
                _fill_arc(60, 120, AMBER)
                _fill_arc(0, 60, RED)

                needle_deg = 180.0 - (self.score / 10.0) * 180.0
                needle_rad = math.radians(needle_deg)
                nl = r + 2
                nx = cx + nl * math.cos(needle_rad)
                ny = cy + nl * math.sin(needle_rad)
                perp = needle_rad + math.pi / 2
                bw = 3
                p = c.beginPath()
                p.moveTo(nx, ny)
                p.lineTo(cx + bw * math.cos(perp), cy + bw * math.sin(perp))
                p.lineTo(cx - bw * math.cos(perp), cy - bw * math.sin(perp))
                p.close()
                c.setFillColor(WHITE)
                c.drawPath(p, fill=1, stroke=0)
                c.circle(cx, cy, 4, fill=1, stroke=0)

                c.setFont("Helvetica", 6)
                c.setFillColor(GREEN)
                c.drawString(cx - r - lw / 2 - 2, cy - 8, "LOW")
                c.setFillColor(RED)
                c.drawRightString(cx + r + lw / 2 + 2, cy - 8, "HIGH")

                level_color = GREEN if self.score < 4 else AMBER if self.score < 7 else RED
                level_text = ("LOW" if self.score < 3 else "MODERATE" if self.score < 5
                              else "ELEVATED" if self.score < 7 else "HIGH" if self.score < 9 else "CRITICAL")
                c.setFont("Helvetica-Bold", 13)
                c.setFillColor(level_color)
                c.drawCentredString(cx, self.height - 14, level_text)
                c.setFont("Helvetica", 7)
                c.setFillColor(DIM)
                c.drawCentredString(cx, 10, self.label)

        class BarChart(Flowable):
            def __init__(self, data, width, bar_height=14, chart_title=""):
                Flowable.__init__(self)
                self._width = width
                self.data = data
                self.bar_h = bar_height
                self.chart_title = chart_title
                self.height = len(data) * (bar_height + 6) + (20 if chart_title else 0) + 8

            def wrap(self, aW, aH):
                return self._width, self.height

            def draw(self):
                c = self.canv
                c.setFillColor(BG_CARD)
                c.roundRect(0, 0, self._width, self.height, 4, fill=1, stroke=0)
                y = self.height - 8
                if self.chart_title:
                    c.setFont("Helvetica-Bold", 8)
                    c.setFillColor(DIM)
                    c.drawString(12, y - 6, self.chart_title)
                    y -= 20
                max_val = max((v for _, v, _ in self.data), default=1)
                label_w = 120
                bar_w = self._width - label_w - 40
                for label, val, bar_color in self.data:
                    y -= (self.bar_h + 6)
                    c.setFont("Helvetica", 8)
                    c.setFillColor(MUTED_RL)
                    c.drawString(12, y + 3, label[:20])
                    c.setFillColor(BG_DARK)
                    c.roundRect(label_w, y, bar_w, self.bar_h, 2, fill=1, stroke=0)
                    fill_w = max(4, (val / max_val) * bar_w)
                    c.setFillColor(bar_color)
                    c.roundRect(label_w, y, fill_w, self.bar_h, 2, fill=1, stroke=0)
                    c.setFont("Helvetica-Bold", 8)
                    c.setFillColor(WHITE)
                    c.drawString(label_w + bar_w + 6, y + 3, str(val))

        class DonutChart(Flowable):
            def __init__(self, data, width, chart_title=""):
                Flowable.__init__(self)
                self._width = width
                self.data = data
                self.chart_title = chart_title
                self.height = 110

            def wrap(self, aW, aH):
                return self._width, self.height

            def draw(self):
                c = self.canv
                c.setFillColor(BG_CARD)
                c.roundRect(0, 0, self._width, self.height, 4, fill=1, stroke=0)
                cx = 55
                cy = self.height / 2
                r_outer = 38
                r_inner = 22
                total = sum(v for _, v, _ in self.data) or 1
                start = 90
                for label, val, donut_color in self.data:
                    extent = (val / total) * 360
                    c.setFillColor(donut_color)
                    p = c.beginPath()
                    p.moveTo(cx + r_inner * math.cos(math.radians(start)),
                             cy + r_inner * math.sin(math.radians(start)))
                    for a in range(int(start), int(start + extent) + 1, 2):
                        rad = math.radians(a)
                        p.lineTo(cx + r_outer * math.cos(rad), cy + r_outer * math.sin(rad))
                    for a in range(int(start + extent), int(start) - 1, -2):
                        rad = math.radians(a)
                        p.lineTo(cx + r_inner * math.cos(rad), cy + r_inner * math.sin(rad))
                    p.close()
                    c.drawPath(p, fill=1, stroke=0)
                    start += extent
                c.setFillColor(BG_CARD)
                c.circle(cx, cy, r_inner - 1, fill=1, stroke=0)
                c.setFont("Helvetica-Bold", 14)
                c.setFillColor(WHITE)
                c.drawCentredString(cx, cy - 4, str(total))
                c.setFont("Helvetica", 6)
                c.setFillColor(DIM)
                c.drawCentredString(cx, cy - 14, "ITEMS")
                lx = 110
                ly = self.height - 18
                for label, val, donut_color in self.data:
                    c.setFillColor(donut_color)
                    c.rect(lx, ly, 8, 8, fill=1, stroke=0)
                    c.setFont("Helvetica", 7.5)
                    c.setFillColor(MUTED_RL)
                    c.drawString(lx + 12, ly + 1, f"{label} ({val})")
                    ly -= 14
                if self.chart_title:
                    c.setFont("Helvetica-Bold", 7)
                    c.setFillColor(DIM)
                    c.drawString(12, self.height - 10, self.chart_title)

        # Styles
        s_body = ParagraphStyle("Body", fontName="Helvetica", fontSize=9.5,
            textColor=MUTED_RL, spaceAfter=5, leading=14.5)
        s_bullet = ParagraphStyle("Bullet", fontName="Helvetica", fontSize=9.5,
            textColor=MUTED_RL, spaceAfter=3, leading=14, leftIndent=12,
            firstLineIndent=-12, spaceBefore=1)
        s_h3 = ParagraphStyle("H3", fontName="Helvetica-Bold", fontSize=10.5,
            textColor=WHITE, spaceBefore=10, spaceAfter=4, leading=14)
        s_footer = ParagraphStyle("Footer", fontName="Helvetica", fontSize=7.5,
            textColor=DIM, alignment=TA_CENTER, spaceBefore=12)

        elements = []

        # Header
        elements.append(Paragraph(
            '<font color="#c9a227" size="8"><b>DAILY INTELLIGENCE BRIEFING</b></font>',
            ParagraphStyle("Sub", fontName="Helvetica", fontSize=8, textColor=GOLD, leading=12, spaceBefore=0)))
        elements.append(Spacer(1, 2))
        elements.append(Paragraph("The Wire",
            ParagraphStyle("T", fontName="Helvetica-Bold", fontSize=26, textColor=WHITE, leading=30)))
        elements.append(Paragraph(today,
            ParagraphStyle("D", fontName="Helvetica", fontSize=10, textColor=DIM, spaceAfter=12)))
        elements.append(HRFlowable(width="100%", thickness=2, color=GOLD, spaceAfter=10))

        elements.append(StatsBar(item_count, source_count, W))
        elements.append(Spacer(1, 14))

        # Visual dashboard
        items_data = scored_items or []
        if items_data:
            cat_counts = {}
            cat_colors_map = {
                "security": RED, "ai": PURPLE, "trending": BLUE,
                "social": AMBER, "claude": CYAN, "other": DIM,
            }
            for it in items_data:
                cat = it.get("category", "other")
                cat_counts[cat] = cat_counts.get(cat, 0) + 1
            donut_data = [(k.title(), v, cat_colors_map.get(k, DIM))
                          for k, v in sorted(cat_counts.items(), key=lambda x: -x[1])]

            src_counts = {}
            for it in items_data:
                src = it.get("feed_name", "?")
                src_counts[src] = src_counts.get(src, 0) + 1
            top_sources = sorted(src_counts.items(), key=lambda x: -x[1])[:6]
            src_palette = [CYAN, BLUE, GREEN, AMBER, PURPLE, RED]
            bar_data = [(s, n, src_palette[i % len(src_palette)]) for i, (s, n) in enumerate(top_sources)]

            scores = [it.get("relevance", 3) for it in items_data]
            n5 = sum(1 for s in scores if s == 5)
            n_sec = cat_counts.get("security", 0)
            threat = min(10, (n5 * 1.5) + (n_sec * 0.3))

            half_w = W / 2 - 4

            row1 = Table(
                [[ThreatGauge(threat, half_w), DonutChart(donut_data, half_w, "CATEGORY BREAKDOWN")]],
                colWidths=[half_w, half_w],
            )
            row1.setStyle(TableStyle([
                ("LEFTPADDING", (0, 0), (-1, -1), 2),
                ("RIGHTPADDING", (0, 0), (-1, -1), 2),
                ("TOPPADDING", (0, 0), (-1, -1), 0),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]))
            elements.append(row1)
            elements.append(Spacer(1, 8))
            elements.append(BarChart(bar_data, W, chart_title="TOP SOURCES"))
            elements.append(Spacer(1, 14))
            elements.append(HRFlowable(width="100%", thickness=0.5, color=LINE))
            elements.append(Spacer(1, 6))

        # Parse markdown
        md_lines = markdown.split("\n")
        buffer = []

        def _flush_para():
            if not buffer:
                return
            text = " ".join(buffer)
            buffer.clear()
            text = _md_to_rl(text)
            elements.append(Paragraph(text, s_body))

        for md_line in md_lines:
            stripped = md_line.strip()

            if stripped.startswith("# ") and not stripped.startswith("## "):
                _flush_para()
                continue

            m = re.match(r'^##\s+(.+)$', stripped)
            if m:
                _flush_para()
                name = m.group(1).strip()
                elements.append(Spacer(1, 12))
                elements.append(SectionHeader(name, _sec_color(name), W))
                elements.append(Spacer(1, 6))
                continue

            m = re.match(r'^###\s+(.+)$', stripped)
            if m:
                _flush_para()
                elements.append(Paragraph(_md_to_rl(m.group(1)), s_h3))
                continue

            if re.match(r'^---', stripped):
                _flush_para()
                elements.append(Spacer(1, 4))
                elements.append(HRFlowable(width="100%", thickness=0.5, color=LINE))
                elements.append(Spacer(1, 4))
                continue

            m = re.match(r'^[-*]\s+(.+)$', stripped)
            if m:
                _flush_para()
                text = _md_to_rl(m.group(1))
                elements.append(Paragraph(
                    f'<font color="#c9a227">&bull;</font> {text}', s_bullet))
                continue

            if not stripped:
                _flush_para()
                continue

            buffer.append(stripped)

        _flush_para()

        # Footer
        footer_block = KeepTogether([
            Spacer(1, 12),
            HRFlowable(width="100%", thickness=0.5, color=LINE),
            Paragraph(
                "THE WIRE  /  AI-curated intelligence  /  RSS  /  HN  /  GitHub  /  Reddit  /  Bluesky",
                s_footer),
        ])
        elements.append(footer_block)

        # Build
        doc = SimpleDocTemplate(str(pdf_path), pagesize=letter,
            topMargin=0.6*inch, bottomMargin=0.5*inch,
            leftMargin=0.7*inch, rightMargin=0.7*inch)

        def _bg(canvas, doc_ref):
            canvas.saveState()
            canvas.setFillColor(BG)
            canvas.rect(0, 0, letter[0], letter[1], fill=1, stroke=0)
            canvas.setStrokeColor(GOLD)
            canvas.setLineWidth(1.5)
            canvas.line(0.7*inch, letter[1] - 0.45*inch, letter[0] - 0.7*inch, letter[1] - 0.45*inch)
            canvas.setFont("Helvetica", 7)
            canvas.setFillColor(DIM)
            canvas.drawRightString(letter[0] - 0.7*inch, 0.35*inch, f"{doc_ref.page}")
            canvas.drawString(0.7*inch, 0.35*inch, "The Wire")
            canvas.restoreState()

        doc.build(elements, onFirstPage=_bg, onLaterPages=_bg)
        return pdf_path

    except Exception:
        import traceback
        traceback.print_exc()
        return None


# ── Scanner Embed Builder ────────────────────────────────────────────

_SETUP_EMOJI = {
    "basing": "\U0001f4e6", "accumulation": "\U0001f4e5",
    "oversold": "\U0001f534", "overbought": "\U0001f7e2",
    "breakout": "\U0001f680", "momentum": "\u26a1",
    "movers": "\U0001f4ca", "reversal": "\U0001f504",
    "qullamaggie": "\U0001f3af", "pullback_8w": "\U0001f4c9",
    "coiling": "\U0001f300",
}

_SETUP_LABELS = {
    "basing": "BASING (watch for breakout)",
    "breakout": "BREAKOUT (entry candidates)",
}


def _load_per_symbol_cache() -> dict:
    """Load cached per-symbol backtest data for enriching scan output."""
    from .config import DATA_DIR
    cache = DATA_DIR / "portfolio_backtest_latest.json"
    if not cache.exists():
        return {}
    try:
        import json
        with open(cache) as f:
            data = json.load(f)
        return data.get("per_symbol", {})
    except Exception:
        return {}


def _build_scanner_embed(data: dict, title: str) -> discord.Embed:
    """Build a Discord embed from screener JSON output."""
    total = data.get("total_flagged", 0)
    results = data.get("results", {})
    screens_run = len(data.get("screens_run", []))
    per_sym = _load_per_symbol_cache()

    e = embed(title=f"{title} -- {total} flags", color=BRAND_COLOR)

    for screen, stocks in results.items():
        if not stocks:
            continue
        emoji = _SETUP_EMOJI.get(screen, "\U0001f4cc")
        lines = []
        for s in stocks[:6]:
            name = s.get("name", "?")
            price = s.get("close", 0)
            chg = s.get("change", 0)
            rsi = s.get("RSI", 0)
            rvol = s.get("relative_volume_10d_calc", 0)
            arrow = "+" if chg >= 0 else ""
            line = f"`{name:6s}` ${price:<8.2f} RSI:{rsi:<5.1f} {arrow}{chg:.1f}% RV:{rvol:.1f}x"
            # Append per-symbol backtest data if available
            sym_data = per_sym.get(name, {})
            if sym_data and sym_data.get("sharpe", 0) != 0:
                line += f" S:{sym_data['sharpe']:+.1f}"
            lines.append(line)
        if len(stocks) > 6:
            lines.append(f"*+{len(stocks)-6} more*")

        label = _SETUP_LABELS.get(screen, screen.upper())
        e.add_field(
            name=f"{emoji} {label} ({len(stocks)})",
            value="\n".join(lines),
            inline=False,
        )

    e.set_footer(text=f"Strategy: Base-Watch-Break \u2022 {screens_run} screens \u2022 {BOT_FOOTER}")
    return e


# ── Daily Scanner Background Loop ────────────────────────────────────

async def daily_scanner_loop(bot):
    """Background loop: run the Raven scanner at 9:30 AM ET on weekdays.

    Posts results to #scanner-alerts. Called from bot.py on_ready.
    """
    import json
    from datetime import datetime, timedelta
    try:
        from zoneinfo import ZoneInfo
    except ImportError:
        from backports.zoneinfo import ZoneInfo

    et = ZoneInfo("America/New_York")
    await bot.wait_until_ready()

    while not bot.is_closed():
        now = datetime.now(et)
        # Calculate next 9:30 AM ET
        target = now.replace(hour=9, minute=30, second=0, microsecond=0)
        if now >= target:
            target += timedelta(days=1)
        # Skip weekends
        while target.weekday() >= 5:
            target += timedelta(days=1)

        wait_secs = (target - now).total_seconds()
        log.info(f"  Scanner: next scan at {target.strftime('%Y-%m-%d %H:%M ET')} ({wait_secs/3600:.1f}h)")
        await asyncio.sleep(wait_secs)

        # Run the screener
        try:
            from .config import SCREENER_SCRIPT
            proc = await asyncio.create_subprocess_exec(
                "python", str(SCREENER_SCRIPT), "--list", "solo_picks", "--mode", "all",
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
                cwd=str(SCREENER_SCRIPT.parent),
            )
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=60)
            data = json.loads(stdout.decode())
        except Exception as ex:
            log.error(f"  Scanner error: {ex}")
            await asyncio.sleep(60)
            continue

        total = data.get("total_flagged", 0)

        if total == 0:
            await asyncio.sleep(60)
            continue

        # Dedup against prior scans within 48h so cycles only surface new
        # (ticker, screen) pairs. State lives in data/daily_scanner_state.json
        # and survives restarts.
        scanner_state_path = Path("data/daily_scanner_state.json")
        scanner_state: dict = {}
        if scanner_state_path.exists():
            try:
                scanner_state = json.loads(scanner_state_path.read_text(encoding="utf-8"))
            except Exception:
                scanner_state = {}

        def _iso_parse(ts: str):
            if not ts:
                return None
            try:
                return datetime.fromisoformat(ts.replace("Z", ""))
            except Exception:
                return None

        window_hours = 48
        cutoff = datetime.utcnow() - timedelta(hours=window_hours)
        # Prune stale entries so the file doesn't grow unbounded.
        scanner_state = {
            k: v for k, v in scanner_state.items()
            if isinstance(v, dict)
            and (_iso_parse(v.get("last_posted", "")) or datetime.min) >= cutoff
        }

        original_results = data.get("results", {}) or {}
        filtered_results: dict = {}
        skipped_repeats = 0
        for screen, stocks in original_results.items():
            kept = []
            for s in (stocks or []):
                name = s.get("name", "")
                if not name:
                    continue
                if f"{name}|{screen}" in scanner_state:
                    skipped_repeats += 1
                else:
                    kept.append(s)
            if kept:
                filtered_results[screen] = kept

        filtered_total = sum(len(v) for v in filtered_results.values())

        if filtered_total == 0:
            if feeds.scanner_channel:
                try:
                    await feeds.scanner_channel.send(
                        f"\U0001f501 No new scanner hits — all {total} flags "
                        f"were repeats of the last {window_hours}h."
                    )
                    log.info(f"  Scanner: all {total} flags were repeats; posted one-liner")
                except Exception as ex:
                    log.warning(f"  Scanner: no-new-hits notice failed: {ex}")
            await asyncio.sleep(60)
            continue

        # Build embed from the filtered view (title reflects the new count).
        filtered_data = {**data, "results": filtered_results,
                         "total_flagged": filtered_total}
        e = _build_scanner_embed(filtered_data, "Daily Scan (solo_picks)")
        stamp = datetime.now(et).strftime('%A %B %d, %Y %I:%M %p ET')
        if skipped_repeats:
            e.description = (f"{stamp} · {skipped_repeats} repeat"
                             f"{'s' if skipped_repeats != 1 else ''} hidden")
        else:
            e.description = stamp

        # Post to scanner channel
        if feeds.scanner_channel:
            try:
                await feeds.scanner_channel.send(embed=e)
                log.info(f"  Scanner: posted {filtered_total} new flags "
                      f"(hid {skipped_repeats} repeats) to #{feeds.scanner_channel.name}")
                # Mark the new posts so the next fire skips them.
                now_iso = datetime.utcnow().isoformat() + "Z"
                for screen, stocks in filtered_results.items():
                    for s in stocks:
                        name = s.get("name", "")
                        if name:
                            scanner_state[f"{name}|{screen}"] = {"last_posted": now_iso}
                try:
                    scanner_state_path.parent.mkdir(parents=True, exist_ok=True)
                    scanner_state_path.write_text(
                        json.dumps(scanner_state, sort_keys=True, indent=2),
                        encoding="utf-8",
                    )
                except Exception as ex:
                    log.warning(f"  Scanner: dedup state save failed: {ex}")
            except Exception as ex:
                log.warning(f"  Scanner: failed to post: {ex}")

        # Save to file for web access
        try:
            from .config import DATA_DIR
            out_path = DATA_DIR / "scanner_daily_latest.json"
            with open(out_path, "w") as f:
                json.dump({"timestamp": datetime.now(et).isoformat(), "data": data}, f, indent=2, default=str)
        except Exception:
            pass

        # Wait 60s before recalculating next fire time
        await asyncio.sleep(60)


# ── Daily Signal Loop (Wave14) ───────────────────────────────────────

async def daily_signal_loop(bot):
    """Background loop: generate and deliver Wave14 signals at 4:05 PM ET on weekdays.

    Also runs outcome resolution for predictions from 21 trading days ago.
    Called from bot.py on_ready.
    """
    try:
        from zoneinfo import ZoneInfo
    except ImportError:
        from backports.zoneinfo import ZoneInfo

    et = ZoneInfo("America/New_York")
    await bot.wait_until_ready()

    from datetime import timedelta

    while not bot.is_closed():
        now = datetime.now(et)
        # Calculate next 4:05 PM ET
        target = now.replace(hour=16, minute=5, second=0, microsecond=0)
        if now >= target:
            target += timedelta(days=1)
        # Skip weekends
        while target.weekday() >= 5:
            target += timedelta(days=1)

        wait_secs = (target - now).total_seconds()
        log.info(f"  Wave14 signals: next run at {target.strftime('%Y-%m-%d %H:%M ET')} ({wait_secs/3600:.1f}h)")
        await asyncio.sleep(wait_secs)

        # Generate and deliver signals
        try:
            await feeds.deliver_daily_signals()

            # Also fill outcomes for old predictions
            from src.tracking import fill_ensemble_outcomes
            filled = await asyncio.to_thread(fill_ensemble_outcomes)
            if filled:
                log.info(f"  Resolved {filled} prediction outcomes")
        except Exception as ex:
            log.error(f"  Daily signal loop error: {ex}")
            import traceback
            traceback.print_exc()

        await asyncio.sleep(60)


# ── 2x-Daily Setup Pipeline (scan → chart → Discord) ─────────────────

def _build_setup_embed_dict(pick, preview_image: bool = True) -> dict:
    """Build the scanner-setup embed dict via format_scanner_setup."""
    alert = feeds.format_scanner_setup(
        ticker=pick.ticker,
        setup_type=pick.preset_display,
        price=pick.price,
        change_pct=pick.change_pct,
        rsi=pick.rsi,
        rel_volume=pick.rel_volume,
        market_cap=pick.market_cap,
        verdict=pick.verdict,
        summary=pick.backtest_summary or f"{pick.group_label} · {pick.preset_display}",
        entry=pick.entry,
        stop=pick.stop,
        target=pick.target,
        perf_week=pick.perf_week,
        perf_month=pick.perf_month,
        smart_score=pick.smart_score or None,
        entry_timing=pick.entry_timing,
        wf_consistency=pick.wf_consistency or None,
        convergence_score=len(pick.convergence_presets) + 1 if pick.convergence_presets else None,
        eps=pick.eps,
        roe=pick.roe,
    )
    return alert


def _classify_fire_type() -> str:
    """Return 'morning' if before 14:00 ET, else 'afternoon'."""
    try:
        from zoneinfo import ZoneInfo
    except ImportError:
        from backports.zoneinfo import ZoneInfo
    et = ZoneInfo("America/New_York")
    hour = datetime.now(et).hour
    return "morning" if hour < 14 else "afternoon"


def _history_dir():
    from pathlib import Path as _Path
    p = _Path("data/setup_pipeline_history")
    p.mkdir(parents=True, exist_ok=True)
    return p


def _history_path(fire_type: str, date: str | None = None) -> "Path":
    """Return data/setup_pipeline_history/{YYYY-MM-DD}_{fire_type}.json."""
    try:
        from zoneinfo import ZoneInfo
    except ImportError:
        from backports.zoneinfo import ZoneInfo
    et = ZoneInfo("America/New_York")
    d = date or datetime.now(et).strftime("%Y-%m-%d")
    return _history_dir() / f"{d}_{fire_type}.json"


async def recap_morning_picks(bot, channel) -> int:
    """Post an intraday-performance recap of this morning's picks.

    Reads today's `_morning.json` archive, batch-fetches current prices via
    yfinance, computes pct move since archive timestamp, scores each pick
    against its verdict's implied direction, and posts one summary embed.
    Returns message count posted (0 or 1).
    """
    import json as _json

    morning_path = _history_path("morning")
    if not morning_path.exists():
        return 0
    try:
        morning = _json.loads(morning_path.read_text(encoding="utf-8"))
    except Exception:
        return 0

    # Flatten picks across groups
    flat: list[dict] = []
    for g in morning.get("groups") or []:
        for p in g.get("picks") or []:
            flat.append({**p, "_group": g.get("label", "")})
    if not flat:
        return 0

    tickers = sorted({p["ticker"] for p in flat if p.get("ticker")})
    from src.scanner_runner import _batch_fetch_prices
    current = await asyncio.to_thread(_batch_fetch_prices, tickers)

    # Score each pick
    def implied_direction(verdict: str) -> int:
        v = (verdict or "").upper()
        if v == "EDGE":
            return +1     # bullish expected
        if v == "TRAP":
            return -1     # bearish expected
        return 0          # NEUTRAL — unscored

    hits = 0
    misses = 0
    unscored = 0
    rows = []
    for p in flat:
        morning_price = float(p.get("price") or 0)
        cur_info = current.get(p["ticker"], {})
        cur_price = float(cur_info.get("price") or 0)
        if morning_price <= 0 or cur_price <= 0:
            continue
        pct = (cur_price / morning_price - 1) * 100
        direction = implied_direction(p.get("verdict"))
        DEAD_ZONE = 0.25  # % — movements smaller than this count as noise / unscored
        if direction == 0:
            outcome = "—"
            unscored += 1
        elif abs(pct) < DEAD_ZONE:
            outcome = "~"
            unscored += 1
        elif (direction > 0 and pct > 0) or (direction < 0 and pct < 0):
            outcome = "✓"
            hits += 1
        else:
            outcome = "✗"
            misses += 1
        rows.append({
            "ticker": p["ticker"],
            "group": p.get("_group", ""),
            "verdict": p.get("verdict", ""),
            "morning_price": morning_price,
            "cur_price": cur_price,
            "pct": pct,
            "outcome": outcome,
            "bullishness": float(p.get("bullishness") or 0),
        })

    if not rows:
        return 0

    # Sort: hits first (by |pct| desc), then misses, then unscored
    rows.sort(key=lambda r: (
        0 if r["outcome"] == "✓" else (1 if r["outcome"] == "✗" else 2),
        -abs(r["pct"]),
    ))

    scored = hits + misses
    hit_rate = (hits / scored * 100) if scored else 0.0
    avg_move = sum(r["pct"] for r in rows) / len(rows) if rows else 0
    best = max(rows, key=lambda r: r["pct"])
    worst = min(rows, key=lambda r: r["pct"])

    # Top 12 for the embed
    top_rows = rows[:12]
    lines = []
    for r in top_rows:
        lines.append(
            f"`{r['ticker']:<5}` {r['outcome']} "
            f"{r['verdict']:<7}  "
            f"${r['morning_price']:.2f}→${r['cur_price']:.2f}  "
            f"**{r['pct']:+.1f}%**"
        )

    morning_ts = morning.get("timestamp", "")
    try:
        e = discord.Embed(
            title="Morning Picks · Intraday Recap",
            description=(
                f"Scored: **{hits}/{scored}** ({hit_rate:.0f}% hit rate)  ·  "
                f"avg move **{avg_move:+.1f}%**  ·  "
                f"best `{best['ticker']}` **{best['pct']:+.1f}%**  ·  "
                f"worst `{worst['ticker']}` **{worst['pct']:+.1f}%**"
            ),
            color=0x22c55e if hit_rate >= 55 else (0xc9a227 if hit_rate >= 45 else 0xef4444),
            timestamp=datetime.utcnow(),
        )
        e.add_field(
            name=f"Top moves ({len(top_rows)} of {len(rows)})",
            value="\n".join(lines) if lines else "—",
            inline=False,
        )
        e.set_footer(text=f"Morning fire: {morning_ts[:16] if morning_ts else '?'}  ·  {unscored} unscored (NEUTRAL)")
        await channel.send(embed=e)
        return 1
    except Exception as ex:
        log.warning(f"  Recap send failed: {ex}")
        return 0


# ── Dedup state for daily_setup_pipeline ─────────────────────────────
# Across cycles we skip (ticker, preset) combos already posted in the last
# ~36h with the same verdict. A verdict change (e.g. NEUTRAL → EDGE) still
# re-posts because that's a genuine signal change worth surfacing.

_POSTED_STATE_WINDOW_HOURS = 36
_POSTED_STATE_MAX_AGE_DAYS = 14


def _posted_state_path() -> Path:
    p = Path("data/posted_setups_state.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _load_posted_state() -> dict:
    path = _posted_state_path()
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_posted_state(state: dict) -> None:
    try:
        _posted_state_path().write_text(
            json.dumps(state, indent=2, sort_keys=True), encoding="utf-8"
        )
    except Exception as ex:
        log.warning(f"  posted_state save failed: {ex}")


def _parse_iso(ts: str) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", ""))
    except Exception:
        return None


def _prune_posted_state(state: dict, max_age_days: int = _POSTED_STATE_MAX_AGE_DAYS) -> None:
    from datetime import timedelta
    cutoff = datetime.utcnow() - timedelta(days=max_age_days)
    stale = [k for k, rec in state.items()
             if (parsed := _parse_iso(rec.get("last_posted", ""))) is None or parsed < cutoff]
    for k in stale:
        state.pop(k, None)


def _is_recently_posted(state: dict, ticker: str, preset: str, verdict: str,
                        window_hours: int = _POSTED_STATE_WINDOW_HOURS) -> bool:
    from datetime import timedelta
    rec = state.get(f"{ticker}:{preset}")
    if not rec or rec.get("verdict") != verdict:
        return False
    posted_at = _parse_iso(rec.get("last_posted", ""))
    if posted_at is None:
        return False
    return (datetime.utcnow() - posted_at) < timedelta(hours=window_hours)


def _mark_posted(state: dict, ticker: str, preset: str, verdict: str,
                 fire_type: str) -> None:
    state[f"{ticker}:{preset}"] = {
        "last_posted": datetime.utcnow().isoformat() + "Z",
        "verdict": verdict,
        "fire_type": fire_type,
    }


async def daily_setup_pipeline(bot, top_n: int = 3, throttle_ms: int = 250,
                                fire_type: str | None = None) -> dict:
    """Run the scanner against solo_picks, chart top setups, dump to #scanner-alerts.

    Pipeline:
      - Classify fire as 'morning' (before 14:00 ET) or 'afternoon' (14:00+)
      - On afternoon fires: post intraday recap of this morning's picks first
      - Load ~177 tickers from solo_picks, validate against 6 setup patterns
      - Pick top `top_n` per group by bullishness score (most bullish first)
      - Filter out picks already posted in the last 36h (same verdict) so
        cycles only surface *new* setups. Verdict changes re-post.
      - Chart each remaining, post to #scanner-alerts
      - Persist manifest + archive copy for next-fire recap (unfiltered —
        grading/recap want the full scanner truth, not just what Discord saw)
    """
    from src.scanner_runner import run_solo_picks_pipeline, GROUPS

    fire_type = fire_type or _classify_fire_type()
    result = await asyncio.to_thread(run_solo_picks_pipeline, top_n, True, 20)

    # Dedup against prior cycles: build a filtered view of result.groups.
    # result.groups itself stays untouched so the manifest/archive below
    # still reflects the full scanner output.
    posted_state = _load_posted_state()
    _prune_posted_state(posted_state)
    filtered_groups: dict[str, list] = {}
    skipped_repeats = 0
    for group in GROUPS:
        picks = result.groups.get(group.key) or []
        kept = []
        for pick in picks:
            if _is_recently_posted(posted_state, pick.ticker, pick.preset, pick.verdict):
                skipped_repeats += 1
            else:
                kept.append(pick)
        filtered_groups[group.key] = kept
    filtered_total = sum(len(v) for v in filtered_groups.values())
    if skipped_repeats:
        log.warning(f"  Dedup: skipped {skipped_repeats} picks already posted in prior cycle "
              f"(within {_POSTED_STATE_WINDOW_HOURS}h, same verdict)")

    channel = feeds.scanner_channel
    if channel is None:
        # Try by name as fallback
        for guild in bot.guilds:
            ch = discord.utils.get(guild.text_channels, name="scanner-alerts")
            if ch:
                channel = ch
                break
    if channel is None:
        log.info("  Setup pipeline: no #scanner-alerts channel available")
        return {"posted": 0, "total_selected": result.total_selected}

    posted = 0
    throttle = max(0.0, throttle_ms / 1000.0)
    chartable_groups = [g for g in GROUPS if g.chart]

    # 0. If this is the afternoon fire, recap the morning picks FIRST
    if fire_type == "afternoon":
        try:
            recap_count = await recap_morning_picks(bot, channel)
            posted += recap_count
            if recap_count:
                await asyncio.sleep(throttle)
        except Exception as ex:
            log.warning(f"  Recap failed: {ex}")

    # 1. Summary embed — groups × top tickers (filtered to new-only)
    if filtered_total == 0 and result.total_selected > 0:
        # Everything was a repeat; post a one-liner so the channel isn't
        # silent and proceed to manifest persist so the web tab still refreshes.
        try:
            await channel.send(
                f"🔁 No new setups this cycle — all {result.total_selected} "
                f"picks were repeats of a prior cycle (last {_POSTED_STATE_WINDOW_HOURS}h, same verdict)."
            )
            posted += 1
            await asyncio.sleep(throttle)
        except Exception as ex:
            log.warning(f"  Setup pipeline: no-new-setups notice failed: {ex}")
    elif filtered_total > 0:
        try:
            if skipped_repeats:
                title = (f"Raven Setup Scan · {filtered_total} new picks "
                         f"({result.total_selected} total, {skipped_repeats} repeats hidden)")
            else:
                title = f"Raven Setup Scan · {filtered_total} picks from solo_picks"
            e = discord.Embed(
                title=title,
                description=f"{result.universe_size} tickers · {result.total_validated} validator passes · top {top_n}/group",
                color=0xC9A227,
                timestamp=datetime.utcnow(),
            )
            for group in chartable_groups:
                picks = filtered_groups.get(group.key) or []
                if not picks:
                    continue
                tickers_str = " · ".join(f"**{p.ticker}** ({p.verdict})" for p in picks)
                e.add_field(name=group.label, value=tickers_str, inline=False)
            e.set_footer(text="Raven · 2x-daily · solo_picks only · new-only")
            await channel.send(embed=e)
            posted += 1
            await asyncio.sleep(throttle)
        except Exception as ex:
            log.warning(f"  Setup pipeline: summary send failed: {ex}")

    # 2. Per-group sections — divider + per-pick embeds with chart (new-only)
    for group in chartable_groups:
        picks = filtered_groups.get(group.key) or []
        if not picks:
            continue
        try:
            await channel.send(f"═══ **{group.label}** · {len(picks)} picks ═══")
            posted += 1
            await asyncio.sleep(throttle)
        except Exception:
            pass

        for pick in picks:
            # Use the TV service first (same screenshot source as the
            # /chart tab and the scanner → TV pipeline). Falls back to
            # matplotlib when TV Desktop is closed so posts still have
            # a chart attached. fetch_chart audits internally — bad TV
            # captures auto-retry then fall through to matplotlib.
            from src.analysis.chart_service import fetch_chart as _fetch_chart
            try:
                chart_result = await _fetch_chart(pick.ticker, "D")
                img_bytes = chart_result.bytes_
                if chart_result.source != "tv" and chart_result.error:
                    log.info(f"  Chart source fallback for {pick.ticker}: {chart_result.error}")
                if chart_result.audit_passed is False:
                    log.warning(f"  Chart audit failed for {pick.ticker} "
                          f"(reasons={chart_result.audit_reasons}, "
                          f"attempts={chart_result.audit_attempts}) — "
                          "posting embed without chart image.")
                    img_bytes = None
            except Exception as ex:
                log.warning(f"  Chart gen failed for {pick.ticker}: {ex}")
                img_bytes = None

            try:
                alert_dict = _build_setup_embed_dict(pick)
                if alert_dict.get("embeds"):
                    inner = alert_dict["embeds"][0]
                    inner["title"] = f"[{group.label}] {inner.get('title', pick.ticker)}"
                await feeds.deliver_scanner_setup(
                    bot, alert_dict,
                    ticker=pick.ticker, setup_type=pick.preset_display,
                    verdict=pick.verdict,
                    channel_name="scanner-alerts",
                    image_bytes=img_bytes,
                    image_filename=f"{pick.ticker}_{group.key}.png",
                    skip_dedup=True,
                )
                posted += 1
                _mark_posted(posted_state, pick.ticker, pick.preset,
                             pick.verdict, fire_type)
            except Exception as ex:
                log.warning(f"  Post failed for {pick.ticker}: {ex}")
            await asyncio.sleep(throttle)

    # 2b. Persist dedup state so the next cycle knows what we just posted.
    _save_posted_state(posted_state)

    # 3. Persist manifest + charts for the web /scanner tab
    try:
        from pathlib import Path as _Path
        from datetime import datetime as _dt
        import json as _json

        data_dir = _Path("data")
        web_charts = _Path("web/charts/pipeline")
        web_charts.mkdir(parents=True, exist_ok=True)

        manifest = {
            "timestamp": _dt.utcnow().isoformat() + "Z",
            "universe_size": result.universe_size,
            "total_validated": result.total_validated,
            "total_selected": result.total_selected,
            "groups": [],
        }
        for group in chartable_groups:
            picks = result.groups.get(group.key) or []
            g_entry = {"key": group.key, "label": group.label, "picks": []}
            for pick in picks:
                # Re-render for the web /scanner tab — same TV-first logic
                # as the Discord post, so web and Discord show identical
                # screenshots. Skip writing if the audit rejected it.
                from src.analysis.chart_service import fetch_chart as _fetch_chart
                chart_url = None
                try:
                    persist_result = await _fetch_chart(pick.ticker, "D")
                    if persist_result.bytes_ is not None and persist_result.audit_passed is not False:
                        fname = f"{pick.ticker}_{group.key}.png"
                        (web_charts / fname).write_bytes(persist_result.bytes_)
                        chart_url = f"/charts/pipeline/{fname}"
                    elif persist_result.audit_passed is False:
                        log.warning(f"  Chart persist skipped for {pick.ticker}: "
                              f"audit failed {persist_result.audit_reasons}")
                except Exception as ex:
                    log.warning(f"  Chart persist failed for {pick.ticker}: {ex}")

                g_entry["picks"].append({
                    "ticker": pick.ticker,
                    "preset": pick.preset,
                    "preset_display": pick.preset_display,
                    "price": pick.price,
                    "change_pct": pick.change_pct,
                    "rel_volume": pick.rel_volume,
                    "market_cap": pick.market_cap,
                    "verdict": pick.verdict,
                    "backtest_summary": pick.backtest_summary,
                    "sector": pick.sector,
                    "wf_consistency": pick.wf_consistency,
                    "hr_5d": pick.hr_5d, "hr_10d": pick.hr_10d, "hr_20d": pick.hr_20d,
                    "pf_10d": pick.pf_10d,
                    "bullishness": pick.bullishness,
                    "chart_url": chart_url,
                })
            manifest["groups"].append(g_entry)

        out_path = data_dir / "setup_pipeline_latest.json"
        out_path.write_text(_json.dumps(manifest, indent=2), encoding="utf-8")
        # Archive per fire (morning/afternoon) so the NEXT fire can recap today's
        # earlier picks. Overwrites same-day same-slot if re-run manually.
        manifest["fire_type"] = fire_type
        archive_path = _history_path(fire_type)
        archive_path.write_text(_json.dumps(manifest, indent=2), encoding="utf-8")
        log.info(f"  Setup pipeline: wrote {out_path}, archived to {archive_path}, {result.total_selected} charts")
    except Exception as ex:
        log.warning(f"  Setup pipeline: manifest persist failed: {ex}")

    log.info(f"  Setup pipeline: {posted} messages posted ({result.total_selected} picks from solo_picks)")
    return {"posted": posted, "total_selected": result.total_selected,
            "universe_size": result.universe_size}


async def daily_setup_loop(bot):
    """Background loop: fires the setup pipeline 2x daily on weekdays.

    Fire times (ET):
      - 09:35 — post-open setup scan
      - 15:30 — pre-close EOD scan
    """
    try:
        from zoneinfo import ZoneInfo
    except ImportError:
        from backports.zoneinfo import ZoneInfo
    from datetime import timedelta

    et = ZoneInfo("America/New_York")
    fire_slots = [(9, 35), (15, 30)]
    await bot.wait_until_ready()

    while not bot.is_closed():
        now = datetime.now(et)
        # Find the next fire slot
        candidates = []
        for h, m in fire_slots:
            target = now.replace(hour=h, minute=m, second=0, microsecond=0)
            if now >= target:
                target = target + timedelta(days=1)
            while target.weekday() >= 5:  # skip weekends
                target += timedelta(days=1)
            candidates.append(target)
        next_fire = min(candidates)

        wait_secs = (next_fire - now).total_seconds()
        log.info(f"  Setup pipeline: next fire at {next_fire.strftime('%Y-%m-%d %H:%M ET')} ({wait_secs/3600:.1f}h)")
        await asyncio.sleep(wait_secs)

        try:
            await daily_setup_pipeline(bot, top_n=20)
        except Exception as ex:
            log.error(f"  Setup pipeline error: {ex}")
            import traceback
            traceback.print_exc()

        # Sleep 60s before recalculating next fire time
        await asyncio.sleep(60)


# === WEEKLY SCOREBOARD SCHEDULER ===
async def weekly_scoreboard_loop(bot):
    """Background loop: post weekly scoreboard Sunday 6 PM ET."""
    try:
        from zoneinfo import ZoneInfo
    except ImportError:
        from backports.zoneinfo import ZoneInfo

    et = ZoneInfo("America/New_York")
    await bot.wait_until_ready()

    while not bot.is_closed():
        now = datetime.now(et)
        # Calculate next Sunday 6 PM ET
        from datetime import timedelta
        days_until_sunday = (6 - now.weekday()) % 7
        if days_until_sunday == 0 and now.hour >= 18:
            days_until_sunday = 7
        target = (now + timedelta(days=days_until_sunday)).replace(
            hour=18, minute=0, second=0, microsecond=0)

        wait_secs = (target - now).total_seconds()
        log.info(f"  Scoreboard: next post at {target.strftime('%Y-%m-%d %H:%M ET')} ({wait_secs/3600:.1f}h)")
        await asyncio.sleep(wait_secs)

        try:
            from src.tracking import get_weekly_stats
            stats = await asyncio.to_thread(get_weekly_stats)
            if stats.get('total', 0) > 0 and feeds.alert_channel:
                scoreboard = feeds.format_weekly_scoreboard(stats)
                await feeds.alert_channel.send(embed=scoreboard)
                log.info(f"  Posted weekly scoreboard: {stats['correct']}/{stats['total']}")
        except Exception as ex:
            log.error(f"  Weekly scoreboard error: {ex}")

        await asyncio.sleep(60)


# === BACKTEST SCHEDULER ===
# Extracted to schedulers.py (audit HIGH #4). Re-exported so bot.py
# rom .commands import weekly_backtest_loop keeps working.
from .schedulers import weekly_backtest_loop  # noqa: F401


# === WEEKLY DISCOVERY SCHEDULER ===
# ── Weekly Discovery Loop ────────────────────────────────────────────

async def weekly_discovery_loop(bot):
    """Background loop: full market scan Wednesday 12 PM ET to find new spec tickers."""
    try:
        from zoneinfo import ZoneInfo
    except ImportError:
        from backports.zoneinfo import ZoneInfo

    et = ZoneInfo("America/New_York")
    await bot.wait_until_ready()

    while not bot.is_closed():
        now = datetime.now(et)
        from datetime import timedelta
        # Next Wednesday 12:07 PM ET
        days_until_wed = (2 - now.weekday()) % 7
        if days_until_wed == 0 and now.hour >= 12:
            days_until_wed = 7
        target = (now + timedelta(days=days_until_wed)).replace(
            hour=12, minute=7, second=0, microsecond=0)

        wait_secs = (target - now).total_seconds()
        log.info(f"  Discovery: next scan at {target.strftime('%Y-%m-%d %H:%M ET')} ({wait_secs/3600:.1f}h)")
        await asyncio.sleep(wait_secs)

        try:
            import json
            import yaml
            from .config import SCREENER_SCRIPT, WATCHLISTS_FILE

            proc = await asyncio.create_subprocess_exec(
                "python", str(SCREENER_SCRIPT), "--smallcap", "--mode", "all",
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
                cwd=str(SCREENER_SCRIPT.parent),
            )
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=60)
            data = json.loads(stdout.decode())

            # Load existing watchlist
            with open(WATCHLISTS_FILE) as f:
                wl = yaml.safe_load(f) or {}
            existing = set(wl.get("solo_picks", []))

            # Collect new tickers
            discoveries = {}
            for screen, stocks in data.get("results", {}).items():
                for s in stocks:
                    name = s.get("name", "")
                    if name in existing or not name:
                        continue
                    mcap = s.get("market_cap_basic", 0) or 0
                    if mcap > 30e9:
                        continue
                    if name not in discoveries:
                        discoveries[name] = {
                            "price": s.get("close", 0),
                            "change": s.get("change", 0),
                            "rvol": s.get("relative_volume_10d_calc", 0),
                            "mcap": mcap,
                            "desc": s.get("description", "")[:30],
                            "setups": [],
                        }
                    discoveries[name]["setups"].append(screen)

            if not discoveries or not feeds.scanner_channel:
                await asyncio.sleep(60)
                continue

            # Build embed with top candidates
            multi = sorted(
                [(n, d) for n, d in discoveries.items() if len(d["setups"]) >= 2],
                key=lambda x: -len(x[1]["setups"])
            )

            e = embed(
                title=f"Weekly Discovery -- {len(discoveries)} new tickers",
                desc=(
                    f"{datetime.now(et).strftime('%B %d, %Y')}\n"
                    f"Full market scan found {len(discoveries)} spec names (<$30B) "
                    f"not in solo_picks. Use `!finbot add TICK` to add."
                ),
                color=BRAND_COLOR,
            )

            if multi:
                lines = []
                for name, d in multi[:12]:
                    mcap_str = f"${d['mcap']/1e9:.1f}B" if d['mcap'] > 1e9 else f"${d['mcap']/1e6:.0f}M"
                    lines.append(
                        f"`{name:6s}` ${d['price']:<8.2f} {d['change']:+5.1f}% "
                        f"{mcap_str:>7s} {' + '.join(d['setups'][:3])}"
                    )
                e.add_field(
                    name=f"Multi-Setup Candidates ({len(multi)})",
                    value="\n".join(lines),
                    inline=False,
                )

            single_breakout = [
                (n, d) for n, d in discoveries.items()
                if "breakout" in d["setups"] and len(d["setups"]) < 2
            ][:8]
            if single_breakout:
                lines = []
                for name, d in single_breakout:
                    mcap_str = f"${d['mcap']/1e9:.1f}B" if d['mcap'] > 1e9 else f"${d['mcap']/1e6:.0f}M"
                    lines.append(f"`{name:6s}` ${d['price']:<8.2f} {d['change']:+5.1f}% RV:{d['rvol']:.1f}x {mcap_str}")
                e.add_field(name=f"Breakouts ({len(single_breakout)})", value="\n".join(lines), inline=False)

            e.set_footer(text=f"!finbot add TICK to add \u2022 {BOT_FOOTER}")
            await feeds.scanner_channel.send(embed=e)
            log.info(f"  Discovery: posted {len(discoveries)} candidates to #{feeds.scanner_channel.name}")

        except Exception as ex:
            log.error(f"  Discovery error: {ex}")

        await asyncio.sleep(60)


# ── Rumor Scanner Background Loops ───────────────────────────────────

async def scan_rumors_loop(bot):
    """Background loop: scan all subscribed tickers for rumors every 5 min.

    Called from bot.py on_ready.
    """
    global _rumor_channel, _last_rumor_hashes
    await bot.wait_until_ready()

    # Wait for alert channel to be set up
    await asyncio.sleep(10)

    # Find or create rumor channel
    for guild in bot.guilds:
        for ch in guild.text_channels:
            if ch.name == RUMOR_CHANNEL_NAME:
                _rumor_channel = ch
                break
        if not _rumor_channel:
            try:
                _rumor_channel = await guild.create_text_channel(
                    RUMOR_CHANNEL_NAME,
                    topic="Automated rumor detection & BS filtering",
                )
                log.info(f"  Created #{RUMOR_CHANNEL_NAME}")
            except discord.Forbidden:
                log.warning(f"  Cannot create #{RUMOR_CHANNEL_NAME}")
                _rumor_channel = feeds.alert_channel
        break

    if not _rumor_channel:
        log.info("  Rumor scanner: no channel available, using alert channel")
        _rumor_channel = feeds.alert_channel

    log.info(f"  Rumor scanner started (every {RUMOR_SCAN_INTERVAL}s)")

    while not bot.is_closed():
        try:
            await _run_rumor_scan()
        except Exception as e:
            log.error(f"  Rumor scan error: {e}")
        # Resolve hit-rate outcomes (piggyback on existing loop)
        try:
            from src.alerts.hit_tracker import resolve_pending
            resolve_pending()
        except Exception:
            pass
        await asyncio.sleep(RUMOR_SCAN_INTERVAL)


_scan_offset = 0  # rotate through tickers across cycles

async def _run_rumor_scan():
    """Scan subscribed tickers for rumors and alert subscribers.

    Rotates through the full ticker list 5 at a time so every ticker
    gets scanned within a few cycles instead of always hitting the first 3.
    """
    global _last_rumor_hashes, _scan_offset

    if not feeds.subscriptions:
        return

    tickers = sorted(feeds.subscriptions.keys())
    if not tickers:
        return

    from src.social import get_cashtag_tweets
    from src.rumor_detector import analyze_rumors
    from src.social_intel import generate_intelligence_brief
    from src.social_volume import record_snapshot, check_volume_anomaly, get_sentiment_shift

    # Rotate 5 tickers per cycle through the full list
    batch_size = 5
    start = _scan_offset % len(tickers)
    scan_batch = (tickers + tickers)[start:start + batch_size]
    _scan_offset += batch_size

    for ticker in scan_batch:
        try:
            raw = await get_cashtag_tweets(ticker, 20)
            if raw.get("error"):
                continue

            tweet_count = len(raw.get("tweets", []))

            # Always record snapshot for volume baseline
            record_snapshot(ticker, raw)

            # Check volume anomaly
            volume_check = check_volume_anomaly(ticker, tweet_count)
            if volume_check.get("alert"):
                sentiment_shift = get_sentiment_shift(ticker)
                await _send_volume_alert(ticker, volume_check, sentiment_shift)

            # Check for rumors
            result = analyze_rumors(ticker, raw)

            if not result.get("rumors_detected"):
                await asyncio.sleep(2)
                continue

            # Check for NEW rumors (dedup against last scan)
            if ticker not in _last_rumor_hashes:
                _last_rumor_hashes[ticker] = set()

            new_rumors = []
            for rumor in result.get("rumors", []):
                rumor_hash = f"{rumor['category']}:{rumor['source']['handle']}"
                if rumor_hash not in _last_rumor_hashes[ticker]:
                    _last_rumor_hashes[ticker].add(rumor_hash)
                    new_rumors.append(rumor)

            if not new_rumors:
                await asyncio.sleep(2)
                continue

            # Build the alert embed (detailed version with BS analysis)
            rumor_embed = _format_detailed_rumor_embed(ticker, new_rumors, result)

            # Find subscribed users to @mention
            subscribed_users = feeds.subscriptions.get(ticker, [])
            mention_parts = [f"<@{uid}>" for uid in subscribed_users]
            mention_str = " ".join(mention_parts) if mention_parts else None

            intel = generate_intelligence_brief(ticker, raw)

            if _rumor_channel:
                content = f"\U0001f50d **RUMOR DETECTED** -- ${ticker}"
                if mention_str:
                    content += f"\n{mention_str}"
                await _rumor_channel.send(content=content, embed=rumor_embed)

                intel_embed = _format_detailed_intel_embed(ticker, intel)
                await _rumor_channel.send(embed=intel_embed)

            await asyncio.sleep(2)

        except Exception as e:
            log.info(f"  Rumor scan {ticker}: {e}")
            continue


async def _send_volume_alert(ticker: str, volume_check: dict, sentiment_shift: dict):
    """Send a social volume anomaly alert to Discord."""
    if not _rumor_channel:
        return

    level = volume_check.get("level", "HIGH")
    multiplier = volume_check.get("multiplier", 0)

    if level == "VIRAL":
        color = DANGER_COLOR
        level_emoji = "\U0001f6a8"
    elif level == "EXTREME":
        color = DANGER_COLOR
        level_emoji = "\u26a1"
    else:
        color = WARNING_COLOR
        level_emoji = "\U0001f4c8"

    desc = volume_check.get("message", "")

    if sentiment_shift.get("shift_detected"):
        desc += f"\n\n**Sentiment shift:** {sentiment_shift.get('direction', '')}\n"
        desc += sentiment_shift.get("message", "")

    e = discord.Embed(
        title=f"{level_emoji} ${ticker} -- Social Volume {multiplier}x Normal",
        description=desc,
        color=color,
        timestamp=datetime.utcnow(),
    )
    e.set_footer(text=BOT_FOOTER)

    e.add_field(
        name="Volume",
        value=(
            f"Current: **{volume_check.get('current', 0)}** tweets\n"
            f"Baseline: **{volume_check.get('baseline', 0)}**/scan\n"
            f"Multiplier: **{multiplier}x**"
        ),
        inline=True,
    )

    if sentiment_shift.get("shift_detected"):
        e.add_field(
            name="Sentiment",
            value=(
                f"Now: **{sentiment_shift.get('recent_sentiment', 0)}**\n"
                f"Was: **{sentiment_shift.get('previous_sentiment', 0)}**\n"
                f"Delta: **{sentiment_shift.get('delta', 0):+.2f}**"
            ),
            inline=True,
        )

    # @mention subscribed users for HIGH+ volume
    subscribed_users = feeds.subscriptions.get(ticker, [])
    mention_parts = [f"<@{uid}>" for uid in subscribed_users]
    mention_str = " ".join(mention_parts) if mention_parts else None

    content = f"{level_emoji} **UNUSUAL SOCIAL VOLUME** -- ${ticker}"
    if mention_str:
        content += f"\n{mention_str}"

    await _rumor_channel.send(content=content, embed=e)


# ── Quant Engine Runner ──────────────────────────────────────────────

async def _run_engine():
    """Run the quant engine in background."""
    if quant_engine:
        try:
            await quant_engine.start()
        except Exception:
            if feeds.alert_channel:
                err_embed = embed(
                    title="\u26a0\ufe0f  Engine Error",
                    desc="Quant engine stopped unexpectedly. Restart with `!alerts start`.",
                    color=DANGER_COLOR,
                )
                try:
                    await feeds.alert_channel.send(embed=err_embed)
                except Exception:
                    pass


# ======================================================================
#  COMMAND REGISTRATION
# ======================================================================

