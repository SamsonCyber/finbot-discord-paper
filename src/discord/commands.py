"""
Raven Discord Bot — Commands

Every bot command lives here. The bot instance is created in bot.py and
passed via register_commands(). To add a new command:

1. Define an async function with @bot_instance.command(name="xxx")
2. Use embed() from utils for consistent branding
3. Wire any new feeds in the "alerts start" section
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

def register_commands(bot_ref):
    """Register all bot commands. Called from bot.py before bot.run()."""
    global bot_instance
    bot_instance = bot_ref

    # ── !help ────────────────────────────────────────────────────────

    @bot_ref.command(name="help")
    async def cmd_help(ctx):
        """Show all available agent commands, grouped by category."""
        e = embed(
            title="agent — command reference",
            desc=(
                "Quantitative scanner, live-engine alerts, chart AI, and a "
                "backtested setup pipeline. All commands take `!` prefix.\n\n"
                "**First time?** Run `!mode simple`, then `!finbot scan`.\n"
                "**Jargon?** `!finbot strategy` explains Base-Watch-Break.\n"
                "**Argument style:** `[optional]`  `<required>`  (caret) = flag."
            ),
            color=BRAND_COLOR,
        )

        e.add_field(
            name="\U0001f9ed  Scanner — find the setups",
            value=(
                "`!finbot scan [list]` · screen a watchlist (11 screens)\n"
                "`!finbot discover` · full-market scan (3,600+ names)\n"
                "`!finbot strategy` · Base-Watch-Break doctrine, explained\n"
                "`!finbot lists` · every named watchlist\n"
                "`!scan [preset]` · 17 TV-screener presets (oversold, breakout, coiling…)\n"
                "`!push <n>` · push scan result #n into a focused alert channel\n"
                "_Scheduled: daily 9:30 AM ET · weekly discovery Wed 12 PM_"
            ),
            inline=False,
        )

        e.add_field(
            name="\U0001f3af  Setups — daily / on-demand pipeline",
            value=(
                "`!setups` · run the 2×-daily setup pipeline now\n"
                "`!setups <n>` · top N per group (default 3)\n"
                "`!setups recap` · how this morning's picks played out\n"
                "`!solo` · your thematic `solo_picks` watchlist\n"
                "`!solo add IONQ RDW` · add to solo_picks\n"
                "`!solo remove TSLA` · drop from solo_picks\n"
                "`!finbot add IONQ BBAI` / `!finbot remove IONQ` · edit via scanner CLI"
            ),
            inline=False,
        )

        e.add_field(
            name="\U0001f52c  Charts & Technicals",
            value=(
                "`!chart <TICKER>` · fast single daily chart (TV or matplotlib)\n"
                "`!chart <TICKER> multi` · multi-timeframe AI read (D / W / M)\n"
                "`!chart <TICKER> daily` · single daily chart + 12 indicators\n"
                "`!tvchart <TICKER> [tf]` · live TradingView screenshot (your layout)\n"
                "`!indicators <TICKER>` · raw indicator panel, no narrative\n"
                "`!analyze <TICKER>` · 4-analyst LLM deep dive (tech / fund / flow / macro)"
            ),
            inline=False,
        )

        e.add_field(
            name="\U0001f4e1  Live-engine alerts",
            value=(
                "`!alerts start` · spin up the quant engine (VPIN, flow, momentum)\n"
                "`!alerts stop` · halt monitoring\n"
                "`!alerts status` · engine health + recent fires\n"
                "`!mode simple` · plain-English alerts (new traders)\n"
                "`!mode normal` · default detail level\n"
                "`!mode pro` · full firehose (quant nerds)"
            ),
            inline=False,
        )

        e.add_field(
            name="\U0001f441  Personal watch & price alerts",
            value=(
                "`!watch AAPL NVDA` · subscribe to volume anomaly alerts\n"
                "`!unwatch AAPL` · unsubscribe\n"
                "`!watchlist` · your subscriptions\n"
                "`!price NVDA 130` · alert me when NVDA crosses $130"
            ),
            inline=False,
        )

        e.add_field(
            name="\U0001f4ca  Market intel",
            value=(
                "`!top` · live quant leaderboard (ranked by confidence)\n"
                "`!vix` · VIX regime, term structure, 52w context\n"
                "`!sentiment <TICKER>` · rolling social sentiment\n"
                "`!rumors <TICKER>` · M&A whispers + corroboration\n"
                "`!short <TICKER>` · short interest, DTC, squeeze risk\n"
                "`!crypto [BTC]` · crypto prices + trending"
            ),
            inline=False,
        )

        e.add_field(
            name="\U0001f4bc  Portfolio & performance",
            value=(
                "`!portfolio` · positions + P&L\n"
                "`!portfolio add NVDA 100 180.50` · record a position\n"
                "`!signals` · generate Wave14 signals on demand\n"
                "`!scoreboard` · weekly signal performance\n"
                "`!hitrate` · alert accuracy by horizon (1h / 4h / 1d)\n"
                "`!session` · live session monitor"
            ),
            inline=False,
        )

        e.add_field(
            name="\U0001f3df\ufe0f  Intelligence & meta",
            value=(
                "`!briefing` · full briefing (72 RSS feeds → Qwen classify → Claude synthesize → PDF)\n"
                "`!feedback bug \"title\" \"desc\"` · file an issue\n"
                "`!help` · you're looking at it"
            ),
            inline=False,
        )

        e.set_footer(text=BOT_FOOTER)
        await ctx.send(embed=e)

    # ── !watch ───────────────────────────────────────────────────────

    @bot_ref.command(name="watch")
    async def cmd_watch(ctx, *tickers):
        """Subscribe to volume alerts for tickers."""
        if not tickers:
            e = embed(desc="Provide tickers to watch.\n\n**Usage:** `!watch AAPL NVDA TSLA`", color=MUTED_COLOR)
            await ctx.send(embed=e)
            return

        added = []
        already = []
        for ticker in tickers:
            t = ticker.upper().strip()
            if not t or len(t) > 5 or not re.match(r'^[A-Z]{1,5}$', t):
                continue
            if t not in feeds.subscriptions:
                feeds.subscriptions[t] = []
            if ctx.author.id not in feeds.subscriptions[t]:
                feeds.subscriptions[t].append(ctx.author.id)
                added.append(t)
            else:
                already.append(t)

        save_subs(feeds.subscriptions)

        if added:
            tickers_fmt = "  ".join(f"`{t}`" for t in added)
            desc = f"Added to your watchlist:\n{tickers_fmt}"
            if already:
                desc += f"\n\nAlready watching: {', '.join(f'`{t}`' for t in already)}"

            # Dynamically add to quant engine if running
            if quant_engine and hasattr(quant_engine, '_running') and quant_engine._running:
                for t in added:
                    try:
                        quant_engine.add_symbol(t)
                    except Exception:
                        pass
            else:
                desc += "\n\n*Run `!alerts start` to begin monitoring.*"

            # Auto-cache historical data in background
            caching = []
            try:
                from src.feeds.market_cache import start_cache_job, MarketCache
                for t in added:
                    cache = MarketCache(t)
                    if not cache.get_status()["cached"]:
                        start_cache_job(t, days=90)
                        caching.append(t)
            except Exception:
                pass
            if caching:
                desc += f"\n\n\U0001f4e6 Caching historical data for {', '.join(f'`{t}`' for t in caching)}..."

            e = embed(title="\u2705  Watchlist Updated", desc=desc, color=SUCCESS_COLOR)
        else:
            e = embed(desc="You're already watching all of those.", color=MUTED_COLOR)

        await ctx.send(embed=e)

    # ── !unwatch ─────────────────────────────────────────────────────

    @bot_ref.command(name="unwatch")
    async def cmd_unwatch(ctx, *tickers):
        """Remove tickers from your watchlist."""
        if not tickers:
            e = embed(desc="**Usage:** `!unwatch AAPL NVDA`", color=MUTED_COLOR)
            await ctx.send(embed=e)
            return

        removed = []
        for ticker in tickers:
            t = ticker.upper().strip()
            if t in feeds.subscriptions and ctx.author.id in feeds.subscriptions[t]:
                feeds.subscriptions[t].remove(ctx.author.id)
                if not feeds.subscriptions[t]:
                    del feeds.subscriptions[t]
                removed.append(t)

        save_subs(feeds.subscriptions)

        if removed:
            e = embed(
                title="\U0001f5d1  Removed",
                desc="  ".join(f"`{t}`" for t in removed),
                color=MUTED_COLOR,
            )
        else:
            e = embed(desc="You weren't watching any of those.", color=MUTED_COLOR)

        await ctx.send(embed=e)

    # ── !watchlist ───────────────────────────────────────────────────

    @bot_ref.command(name="watchlist")
    async def cmd_watchlist(ctx):
        """Show your current watchlist."""
        user_tickers = sorted(_get_user_tickers(ctx.author.id))

        e = embed(title=f"\U0001f441  {ctx.author.display_name}'s Watchlist")

        if user_tickers:
            e.add_field(
                name="Your Tickers",
                value="  ".join(f"`{t}`" for t in user_tickers),
                inline=False,
            )
        else:
            e.add_field(
                name="Your Tickers",
                value="*None -- use `!watch AAPL` to add*",
                inline=False,
            )

        e.add_field(
            name="Default (always monitored)",
            value="  ".join(f"`{t}`" for t in DEFAULT_SYMBOLS),
            inline=False,
        )

        await ctx.send(embed=e)

    # ── !alerts start|stop|status ────────────────────────────────────

    @bot_ref.command(name="alerts")
    async def cmd_alerts(ctx, action: str = "status"):
        """Control the quant engine."""
        global quant_engine, news_aggregator

        if action == "start":
            if quant_engine and hasattr(quant_engine, '_running') and quant_engine._running:
                e = embed(
                    title="\U0001f4e1  Already Running",
                    desc="Quant engine is active. Use `!alerts status` to see current state.",
                    color=MUTED_COLOR,
                )
                await ctx.send(embed=e)
                return

            symbols = _get_all_watched_symbols()
            api_key = os.environ.get("ALPACA_API_KEY", "")
            api_secret = os.environ.get("ALPACA_API_SECRET", "")

            if not api_key:
                e = embed(
                    title="\u26a0\ufe0f  Missing API Keys",
                    desc="Set `ALPACA_API_KEY` and `ALPACA_API_SECRET` in the `.env` file.",
                    color=DANGER_COLOR,
                )
                await ctx.send(embed=e)
                return

            symbols_fmt = "  ".join(f"`{s}`" for s in symbols)
            e = embed(
                title="\U0001f4e1  Starting Quant Engine",
                desc=f"Connecting to Alpaca IEX feed...\n\n**Symbols ({len(symbols)}):**\n{symbols_fmt}",
                color=BRAND_COLOR,
                fields=[
                    ("Signals", "7 alert types", True),
                    ("Metrics", "VPIN \u2022 OFI \u2022 Momentum \u2022 VWAP \u2022 MR", True),
                    ("News", "Real-time WebSocket", True),
                ],
            )
            await ctx.send(embed=e)

            # -- Wire quant engine --
            from src.feeds.quant_engine import QuantEngine

            def on_quant_alert(alert):
                bot_ref.loop.call_soon_threadsafe(
                    asyncio.ensure_future,
                    feeds.deliver_alert(alert),
                )

            def on_news_item(news: dict):
                bot_ref.loop.call_soon_threadsafe(
                    asyncio.ensure_future,
                    feeds.deliver_news(news),
                )

            quant_engine = QuantEngine(
                symbols=symbols,
                api_key=api_key,
                api_secret=api_secret,
                on_alert=on_quant_alert,
                on_news=on_news_item,
            )

            asyncio.ensure_future(_run_engine())

            # -- Wire multi-source news aggregator --
            from src.feeds.news_aggregator import NewsAggregator

            def on_agg_news(news: dict):
                bot_ref.loop.call_soon_threadsafe(
                    asyncio.ensure_future,
                    feeds.deliver_news(news),
                )

            def on_agg_filing(filing: dict):
                bot_ref.loop.call_soon_threadsafe(
                    asyncio.ensure_future,
                    feeds.deliver_filing(filing),
                )

            news_aggregator = NewsAggregator(
                symbols=symbols,
                on_news=on_agg_news,
                on_filing=on_agg_filing,
            )
            asyncio.ensure_future(news_aggregator.start())

            # -- Finnhub real-time news --
            from src.feeds.finnhub_news import FinnhubNews

            def on_finnhub_news(news: dict):
                bot_ref.loop.call_soon_threadsafe(asyncio.ensure_future, feeds.deliver_news(news))

            finnhub = FinnhubNews(symbols=symbols, on_news=on_finnhub_news)
            asyncio.ensure_future(finnhub.start())

            # -- Congress trade tracker --
            from src.feeds.congress_tracker import CongressTracker

            def on_congress(trade: dict):
                bot_ref.loop.call_soon_threadsafe(asyncio.ensure_future, feeds.deliver_congress_trade(trade))

            congress = CongressTracker(symbols=symbols, on_trade=on_congress)
            asyncio.ensure_future(congress.start())

            # -- Earnings calendar --
            from src.feeds.earnings_calendar import EarningsTracker

            def on_earnings(data: dict):
                bot_ref.loop.call_soon_threadsafe(asyncio.ensure_future, feeds.deliver_earnings(data))

            earnings = EarningsTracker(symbols=symbols, on_earnings=on_earnings)
            asyncio.ensure_future(earnings.start())

            # -- Economic calendar --
            from src.feeds.economic_calendar import EconomicCalendar

            def on_econ(data: dict):
                bot_ref.loop.call_soon_threadsafe(asyncio.ensure_future, feeds.deliver_economic_event(data))

            econ = EconomicCalendar(on_event=on_econ)
            asyncio.ensure_future(econ.start())

            # -- Options unusual activity scanner --
            from src.feeds.options_scanner import OptionsScanner

            def on_options(data: dict):
                bot_ref.loop.call_soon_threadsafe(asyncio.ensure_future, feeds.deliver_options_unusual(data))

            options = OptionsScanner(symbols=symbols, on_unusual=on_options)
            asyncio.ensure_future(options.start())

            # -- 13F institutional holdings tracker --
            from src.feeds.institutional_tracker import InstitutionalTracker

            def on_institutional(data: dict):
                bot_ref.loop.call_soon_threadsafe(asyncio.ensure_future, feeds.deliver_institutional(data))

            institutional = InstitutionalTracker(symbols=symbols, on_change=on_institutional)
            asyncio.ensure_future(institutional.start())

            # -- Form 4 insider trade tracker --
            from src.feeds.insider_trades import InsiderTradeTracker

            def on_insider_trade(data: dict):
                bot_ref.loop.call_soon_threadsafe(asyncio.ensure_future, feeds.deliver_insider_trade(data))

            insider_tracker = InsiderTradeTracker(symbols=symbols, on_trade=on_insider_trade)
            asyncio.ensure_future(insider_tracker.start())

            # -- Price alert checker (runs every 30s) --
            async def _price_check_loop():
                while not bot_ref.is_closed():
                    await feeds.check_price_alerts(bot_ref)
                    await asyncio.sleep(30)
            bot_ref.loop.create_task(_price_check_loop())

            # -- Portfolio milestone checker (runs every 5min) --
            async def _portfolio_check_loop():
                while not bot_ref.is_closed():
                    await feeds.check_portfolio_milestones(bot_ref)
                    await asyncio.sleep(300)
            bot_ref.loop.create_task(_portfolio_check_loop())

            # -- VIX regime monitor (runs every 2min) --
            async def _vix_check_loop():
                while not bot_ref.is_closed():
                    await feeds.check_vix_alerts()
                    await asyncio.sleep(120)
            bot_ref.loop.create_task(_vix_check_loop())

        elif action == "stop":
            if quant_engine:
                quant_engine.stop()
                quant_engine = None
            if news_aggregator:
                news_aggregator.stop()
                news_aggregator = None
            e = embed(title="\u23f9  Stopped", desc="All engines deactivated.", color=MUTED_COLOR)
            await ctx.send(embed=e)

        elif action == "status":
            if not quant_engine:
                e = embed(
                    title="\U0001f4e1  Quant Engine",
                    desc="Engine is **offline**. Use `!alerts start` to begin.",
                    color=MUTED_COLOR,
                )
                await ctx.send(embed=e)
                return

            status = quant_engine.get_status()
            connected = status["connected"]
            symbols_data = status.get("symbols", {})

            ranked = sorted(
                symbols_data.values(),
                key=lambda x: abs(x.get("confidence", 50) - 50),
                reverse=True,
            )[:8]

            conn_text = "\U0001f7e2 Connected" if connected else "\U0001f7e1 Connecting..."
            e = embed(
                title="\U0001f4e1  Quant Engine Status",
                desc=(
                    f"{conn_text} -- "
                    f"**{len(symbols_data)}** symbols \u2022 **{status['alert_count']}** alerts fired"
                ),
                color=SUCCESS_COLOR if connected else WARNING_COLOR,
            )

            if ranked:
                lines = []
                for s in ranked:
                    conf = s.get("confidence", 50)
                    verdict = s.get("verdict", "NEUTRAL")
                    vpin = s.get("vpin", 0)
                    flow = s.get("flow", "N/A")
                    dir_e = DIRECTION_EMOJI.get(verdict, "\u26aa")
                    conf_bar = bar(conf, 100, 6)

                    lines.append(
                        f"{dir_e} `{s['symbol']:5s}` **{conf:.0f}%** {conf_bar}  "
                        f"${s.get('price', 0):.2f} `{s.get('price_change', 0):+.1f}%`\n"
                        f"\u3000\u3000\u3000\u3000VPIN:`{vpin:.2f}` Flow:`{flow}` Mom:`{s.get('momentum', 'N/A')}`"
                    )
                e.add_field(name="Live Signals", value="\n".join(lines), inline=False)

            recent = status.get("recent_alerts", [])[-5:]
            if recent:
                alert_lines = []
                for a in recent:
                    acfg = QUANT_ALERT_CONFIG.get(a.get("type", ""), {"emoji": "\U0001f4ca"})
                    dir_e = DIRECTION_EMOJI.get(a.get("direction", ""), "\u26aa")
                    ago = a.get("age_seconds", 0)
                    ago_str = f"{ago}s" if ago < 60 else f"{ago // 60}m"
                    alert_lines.append(
                        f"{acfg['emoji']} {dir_e} **{a['symbol']}** -- {a.get('headline', '')[:60]}\n"
                        f"\u3000\u3000Confidence: `{a.get('confidence', 0):.0f}%` \u2022 {ago_str} ago"
                    )
                e.add_field(name="Recent Alerts", value="\n".join(alert_lines), inline=False)

            await ctx.send(embed=e)

        else:
            e = embed(
                desc="**Usage:**\n`!alerts start` \u00b7 `!alerts stop` \u00b7 `!alerts status`",
                color=MUTED_COLOR,
            )
            await ctx.send(embed=e)

    # ── !top ─────────────────────────────────────────────────────────

    @bot_ref.command(name="top")
    async def cmd_top(ctx):
        """Show live quant leaderboard."""
        if not quant_engine or not getattr(quant_engine, '_connected', False):
            e = embed(
                title="\U0001f4ca  Quant Leaderboard",
                desc="Engine is offline. Use `!alerts start` first.",
                color=MUTED_COLOR,
            )
            await ctx.send(embed=e)
            return

        status = quant_engine.get_status()
        symbols_data = status.get("symbols", {})

        if not symbols_data:
            e = embed(desc="No data yet -- waiting for trades.", color=MUTED_COLOR)
            await ctx.send(embed=e)
            return

        ranked = sorted(
            symbols_data.values(),
            key=lambda x: abs(x.get("confidence", 50) - 50),
            reverse=True,
        )

        # Get VIX context for the header
        vix_header = ""
        try:
            from .feeds import _get_cached_vix
            vd = _get_cached_vix()
            vix_val = vd.get('vix_current', 0)
            if vix_val > 30:
                vix_header = f"\n> VIX **{vix_val:.0f}** \u2014 contrarian buy zone. Fear is your edge."
            elif vix_val > 20:
                vix_header = f"\n> VIX **{vix_val:.0f}** \u2014 elevated. Signals noisier, size down."
            elif 0 < vix_val < 13:
                vix_header = f"\n> VIX **{vix_val:.0f}** \u2014 calm. Mean reversion signals strong."
            elif vix_val > 0:
                vix_header = f"\n> VIX **{vix_val:.0f}**"
        except Exception:
            pass

        e = embed(
            title="\U0001f4ca  Quant Leaderboard",
            desc=f"Ranked by signal strength \u2014 strongest conviction first.{vix_header}",
        )

        lines = []
        for i, s in enumerate(ranked[:12], 1):
            conf = s.get("confidence", 50)
            verdict = s.get("verdict", "NEUTRAL")
            dir_e = DIRECTION_EMOJI.get(verdict, "\u26aa")
            vpin = s.get("vpin", 0)
            flow = s.get("flow", "N/A")
            mom = s.get("momentum", "N/A")
            vol_m = s.get("volume_mult", 0)

            if conf >= 50:
                conf_bar = "\u2591" * 5 + "\u2593" * min(int((conf - 50) / 10), 5)
            else:
                conf_bar = "\u2593" * min(int((50 - conf) / 10), 5) + "\u2591" * 5

            medal = ["\U0001f947", "\U0001f948", "\U0001f949"][i - 1] if i <= 3 else f"`{i:2d}`"

            lines.append(
                f"{medal} {dir_e} `{s['symbol']:5s}` **{conf:.0f}%** {conf_bar}  "
                f"${s.get('price', 0):.2f} `{s.get('price_change', 0):+.1f}%`\n"
                f"\u3000\u3000 VPIN `{vpin:.2f}` | {str(flow)[:4]} | {str(mom)[:6]} | Vol {vol_m:.1f}x"
            )

        e.add_field(name="\u200b", value="\n".join(lines), inline=False)
        await ctx.send(embed=e)

    # ── !vix ─────────────────────────────────────────────────────────

    @bot_ref.command(name="vix")
    async def cmd_vix(ctx):
        """Show current VIX analysis and regime."""
        try:
            import yfinance as yf

            vix_ticker = yf.Ticker('^VIX')
            vix_hist = vix_ticker.history(period='1y', interval='1d')

            if vix_hist.empty:
                await ctx.send(embed=embed(desc="Could not fetch VIX data.", color=DANGER_COLOR))
                return

            current = float(vix_hist['Close'].iloc[-1])
            prev = float(vix_hist['Close'].iloc[-2])
            change = current - prev
            change_pct = (change / prev) * 100

            # 52-week stats
            high_52w = float(vix_hist['Close'].max())
            low_52w = float(vix_hist['Close'].min())
            mean_52w = float(vix_hist['Close'].mean())
            percentile = float((vix_hist['Close'] <= current).mean())

            # Regime
            if current > 35:
                regime, color = 'CONTRARIAN BUY \U0001f4b0', 0x22C55E
            elif current > 30:
                regime, color = 'HIGH FEAR \U0001f534', 0xFF4444
            elif current > 25:
                regime, color = 'ELEVATED \u26a0\ufe0f', 0xC9A227
            elif current > 18:
                regime, color = 'NORMAL \U0001f4ca', 0x6B7280
            elif current > 12:
                regime, color = 'CALM \U0001f7e2', 0x22C55E
            else:
                regime, color = 'COMPLACENT \U0001f634', 0xC9A227

            # VIX3M for term structure
            try:
                vix3m_data = yf.download('^VIX3M', period='5d', progress=False)
                vix3m = float(vix3m_data['Close'].iloc[-1]) if len(vix3m_data) > 0 else current
            except Exception:
                vix3m = current
            term_ratio = current / vix3m if vix3m > 0 else 1.0
            term_str = 'BACKWARDATION (fear)' if term_ratio > 1.0 else 'Contango (calm)'

            arrow = '\u25b2' if change > 0 else '\u25bc'

            e = discord.Embed(
                title=f'VIX: {current:.1f} {arrow} {change:+.1f} ({change_pct:+.1f}%)',
                description=f'**Regime: {regime}**',
                color=color,
            )
            e.add_field(
                name='52-Week Range',
                value=f'{low_52w:.1f} \u2014 **{current:.1f}** \u2014 {high_52w:.1f}',
                inline=False,
            )
            e.add_field(
                name='Percentile',
                value=f'{percentile:.0%} ({"elevated" if percentile > 0.7 else "normal" if percentile > 0.3 else "low"})',
                inline=True,
            )
            e.add_field(name='52W Average', value=f'{mean_52w:.1f}', inline=True)
            e.add_field(name='Term Structure', value=f'{term_str} ({term_ratio:.2f})', inline=True)

            # Historical context
            if current > 30:
                e.add_field(
                    name='\U0001f4b0 Historical Edge',
                    value='VIX > 30: S&P 500 averages +22% over next 12 months (since 1990)',
                    inline=False,
                )
            elif current < 12:
                e.add_field(
                    name='\u26a0\ufe0f Complacency Warning',
                    value='VIX < 12 has preceded 7 of the last 10 corrections within 6 months',
                    inline=False,
                )

            e.set_footer(text='Raven VIX Intelligence')
            await ctx.send(embed=e)
        except Exception as ex:
            await ctx.send(embed=embed(
                desc=f'Error fetching VIX data: {str(ex)[:100]}',
                color=DANGER_COLOR,
            ))

    # ── !mode ────────────────────────────────────────────────────────

    @bot_ref.command(name="mode")
    async def cmd_mode(ctx, tier: str = ""):
        """Set your alert detail level."""
        tier = tier.lower().strip()
        valid_tiers = {"simple", "normal", "pro"}

        if tier not in valid_tiers:
            current = get_user_tier(feeds.user_prefs, ctx.author.id)
            tier_descriptions = {
                "simple": "Plain English -- only important alerts, no jargon",
                "normal": "Standard -- metrics + context for most alerts",
                "pro": "Everything -- all severity levels with raw data",
            }
            e = embed(
                title="\U0001f4cb  Alert Mode",
                desc=f"Your current mode: **{current}**\n*{tier_descriptions[current]}*",
                color=BRAND_COLOR,
            )
            e.add_field(
                name="Change your mode",
                value=(
                    "`!mode simple` -- **Best for beginners**\n"
                    "Plain English explanations. Tells you what's happening,\n"
                    "why it matters, and what you might do. No jargon.\n"
                    "Only fires for important events.\n\n"
                    "`!mode normal` -- **Default**\n"
                    "Metrics + context. Shows confidence scores, direction,\n"
                    "and key data points. Skips low-priority noise.\n\n"
                    "`!mode pro` -- **Full firehose**\n"
                    "Every alert, every severity level. Raw VPIN, OFI,\n"
                    "z-scores, flow deltas. Built for quant traders."
                ),
                inline=False,
            )
            await ctx.send(embed=e)
            return

        feeds.user_prefs[str(ctx.author.id)] = {"tier": tier}
        save_prefs(feeds.user_prefs)

        tier_emoji = {"simple": "\U0001f7e2", "normal": "\U0001f535", "pro": "\U0001f7e3"}
        tier_desc = {
            "simple": "You'll get plain English alerts for important events only. No jargon, just what you need to know.",
            "normal": "Standard alerts with metrics and context. Balanced signal-to-noise.",
            "pro": "Full firehose -- every alert, every severity, all raw data.",
        }

        e = embed(
            title=f"{tier_emoji[tier]}  Mode set to {tier.upper()}",
            desc=tier_desc[tier],
            color=SUCCESS_COLOR,
        )
        await ctx.send(embed=e)

    # ── !scan ────────────────────────────────────────────────────────

    @bot_ref.command(name="scan")
    async def cmd_scan(ctx, *, query: str = ""):
        """Stock screener."""
        from src.feeds.stock_screener import scan as run_screen, get_preset_list

        if not query:
            presets = get_preset_list()
            lines = [f"`!scan {k}` -- {v}" for k, v in list(presets.items())[:15]]
            e = embed(
                title="\U0001f4e1  Stock Screener",
                desc=(
                    "Scan the market with natural language or presets.\n\n"
                    "**Presets:**\n" + "\n".join(lines) +
                    "\n\n**Custom:**\n"
                    "`!scan tech stocks under $50`\n"
                    "`!scan P/E under 20 large cap`\n"
                    "`!scan high volume growth stocks`"
                ),
                color=BRAND_COLOR,
            )
            await ctx.send(embed=e)
            return

        msg = await ctx.send(embed=embed(desc=f"Scanning: *{query}*...", color=BRAND_COLOR))

        result = await run_screen(query)

        if result.get("error"):
            e = embed(desc=result["error"], color=DANGER_COLOR)
            await msg.edit(embed=e)
            return

        stocks = result.get("results", [])
        total = result.get("total_found", 0)

        if not stocks:
            e = embed(desc=f"No results for: *{query}*\nTry `!scan` to see presets.", color=MUTED_COLOR)
            await msg.edit(embed=e)
            return

        e = embed(title=f"\U0001f4e1  {result['scan_name']}", desc=f"**{total}** stocks found -- showing top {len(stocks)}")
        lines = []
        for i, s in enumerate(stocks[:12], 1):
            chg = s.get("change_pct", 0)
            arrow = "+" if chg >= 0 else ""
            pe_str = f"P/E {s['pe']:.0f}" if s.get("pe") else ""
            conv = s.get("convergence_score", 0)
            conv_str = f" \U0001f3af{conv}" if conv else ""
            lines.append(
                f"`{i:2d}` **{s['ticker']:5s}** ${s['price']:.2f} `{arrow}{chg:.1f}%` {s.get('market_cap', '')} {pe_str}{conv_str}"
            )
        e.add_field(name="Results", value="\n".join(lines), inline=False)
        e.set_footer(text=f"Use `!push N` to send result #N to alerts \u2022 {BOT_FOOTER}")

        # Cache results for !push
        _last_scan_results[ctx.channel.id] = stocks[:12]

        await msg.edit(embed=e)

    # ── !push ────────────────────────────────────────────────────────

    # ── !solo — solo_picks watchlist management ─────────────────────

    @bot_ref.command(name="solo")
    async def cmd_solo(ctx, action: str = "", *, args: str = ""):
        """Manage your solo_picks watchlist (used by the 2x-daily setup pipeline).

        `!solo`                     -- show current watchlist + count
        `!solo add IONQ RDW ASTS`   -- add tickers
        `!solo remove TSLA GME`     -- remove tickers
        `!solo clear`               -- empty the list (admin-ish — prompts)
        `!solo size`                -- just the count
        """
        import re, yaml as _yaml
        from .config import WATCHLISTS_FILE

        action = (action or "").lower().strip()

        def _load():
            if not WATCHLISTS_FILE.exists():
                return {}
            with open(WATCHLISTS_FILE, encoding="utf-8") as f:
                return _yaml.safe_load(f) or {}

        def _save(data):
            with open(WATCHLISTS_FILE, "w", encoding="utf-8") as f:
                _yaml.dump(data, f, default_flow_style=False, sort_keys=False)

        wl = _load()
        current = list(wl.get("solo_picks") or [])

        # No-action: show current list
        if not action or action in ("show", "list", "view"):
            if not current:
                await ctx.send(embed=embed(
                    title="solo_picks — empty",
                    desc="No tickers yet. Add with `!solo add IONQ RDW ASTS`.",
                    color=BRAND_COLOR,
                ))
                return
            cols = 6
            rows = [current[i:i+cols] for i in range(0, len(current), cols)]
            table = "\n".join(" ".join(f"`{t:<5}`" for t in r) for r in rows)
            await ctx.send(embed=embed(
                title=f"solo_picks — {len(current)} tickers",
                desc=table,
                color=BRAND_COLOR,
            ))
            return

        if action == "size":
            await ctx.send(embed=embed(
                desc=f"solo_picks has **{len(current)}** tickers.",
                color=BRAND_COLOR,
            ))
            return

        if action in ("add", "+"):
            if not args.strip():
                await ctx.send(embed=embed(desc="Usage: `!solo add IONQ RDW ASTS`", color=MUTED_COLOR))
                return
            raw = [t.upper().strip() for t in re.split(r"[\s,]+", args) if t.strip()]
            valid = re.compile(r"^[A-Z]{1,6}(?:\.[A-Z])?$")
            new_tickers = [t for t in raw if valid.match(t)]
            rejected = [t for t in raw if not valid.match(t)]
            added = []
            already = []
            for t in new_tickers:
                if t in current:
                    already.append(t)
                else:
                    current.append(t)
                    added.append(t)
            wl["solo_picks"] = current
            _save(wl)
            parts = []
            if added:
                parts.append(f"**Added** ({len(added)}): " + ", ".join(f"`{t}`" for t in added))
            if already:
                parts.append(f"Already there ({len(already)}): " + ", ".join(f"`{t}`" for t in already[:8]) + ("…" if len(already) > 8 else ""))
            if rejected:
                parts.append(f"Rejected ({len(rejected)}): " + ", ".join(f"`{t}`" for t in rejected[:5]))
            parts.append(f"**solo_picks now at {len(current)} tickers** — will be used on the next `!setups` or 09:35/15:30 ET cron.")
            color = SUCCESS_COLOR if added else MUTED_COLOR
            await ctx.send(embed=embed(title="solo_picks · add", desc="\n".join(parts), color=color))
            return

        if action in ("remove", "rm", "del", "-"):
            if not args.strip():
                await ctx.send(embed=embed(desc="Usage: `!solo remove TSLA GME`", color=MUTED_COLOR))
                return
            raw = [t.upper().strip() for t in re.split(r"[\s,]+", args) if t.strip()]
            removed = []
            not_found = []
            for t in raw:
                if t in current:
                    current.remove(t)
                    removed.append(t)
                else:
                    not_found.append(t)
            wl["solo_picks"] = current
            _save(wl)
            parts = []
            if removed:
                parts.append(f"**Removed** ({len(removed)}): " + ", ".join(f"`{t}`" for t in removed))
            if not_found:
                parts.append(f"Not in list ({len(not_found)}): " + ", ".join(f"`{t}`" for t in not_found[:8]))
            parts.append(f"**solo_picks now at {len(current)} tickers.**")
            color = WARNING_COLOR if removed else MUTED_COLOR
            await ctx.send(embed=embed(title="solo_picks · remove", desc="\n".join(parts), color=color))
            return

        if action == "clear":
            # Require confirmation via arg
            if args.strip().lower() != "confirm":
                await ctx.send(embed=embed(
                    title="solo_picks · clear",
                    desc=(
                        f"This will remove all **{len(current)}** tickers from solo_picks.\n"
                        "Type `!solo clear confirm` to proceed, or `!solo` to view the list first."
                    ),
                    color=WARNING_COLOR,
                ))
                return
            wl["solo_picks"] = []
            _save(wl)
            await ctx.send(embed=embed(
                title="solo_picks · cleared",
                desc=f"Removed all {len(current)} tickers.",
                color=DANGER_COLOR,
            ))
            return

        await ctx.send(embed=embed(
            desc=(
                "**solo_picks watchlist — commands:**\n"
                "`!solo`                -- show the list\n"
                "`!solo add TICK1 TICK2` -- add tickers\n"
                "`!solo remove TICK1`   -- remove tickers\n"
                "`!solo size`           -- count\n"
                "`!solo clear confirm`  -- wipe the list"
            ),
            color=BRAND_COLOR,
        ))

    # ── !setups ──────────────────────────────────────────────────────

    @bot_ref.command(name="setups")
    async def cmd_setups(ctx, arg: str = ""):
        """Manually trigger the 2x-daily setup pipeline right now.

        `!setups`           — run the pipeline with top 3 per group
        `!setups 5`         — top 5 per group
        `!setups recap`     — only post the intraday recap of this morning's picks
        `!setups morning`   — run as morning fire (no recap)
        `!setups afternoon` — run as afternoon fire (includes recap)
        """
        a = (arg or "").lower().strip()

        # Recap-only mode
        if a == "recap":
            ch = feeds.scanner_channel
            if ch is None:
                for guild in ctx.bot.guilds:
                    found = discord.utils.get(guild.text_channels, name="scanner-alerts")
                    if found:
                        ch = found; break
            if ch is None:
                await ctx.send(embed=embed(desc="No #scanner-alerts channel available.", color=DANGER_COLOR))
                return
            n = await recap_morning_picks(ctx.bot, ch)
            if n:
                await ctx.send(embed=embed(desc="Morning recap posted to #scanner-alerts.", color=SUCCESS_COLOR))
            else:
                await ctx.send(embed=embed(
                    desc="No morning manifest found for today. Run `!setups morning` first or wait for the 09:35 ET cron.",
                    color=MUTED_COLOR,
                ))
            return

        # Force-classify fire type
        forced_fire_type: str | None = None
        if a in ("morning", "afternoon"):
            forced_fire_type = a
            a = ""

        try:
            n = int(a) if a else 3
            n = max(1, min(10, n))
        except ValueError:
            n = 3

        status = await ctx.send(embed=embed(
            title="Running setup scan…",
            desc=f"All 10 groups · scanning + validating + charting top {n}.\nThis takes 60-120s.",
            color=BRAND_COLOR,
        ))

        try:
            result = await daily_setup_pipeline(ctx.bot, top_n=n, fire_type=forced_fire_type)
            ft_label = forced_fire_type or _classify_fire_type()
            await status.edit(embed=embed(
                title=f"Setup scan complete · {ft_label}",
                desc=(
                    f"Posted **{result['posted']}** messages to `#scanner-alerts`\n"
                    f"Selected **{result['total_selected']}** picks from **{result.get('universe_size','?')}** solo_picks\n"
                    + ("Included morning recap." if ft_label == "afternoon" else "Archived as morning fire — next afternoon fire will recap it.")
                ),
                color=SUCCESS_COLOR,
            ))
        except Exception as ex:
            await status.edit(embed=embed(
                title="Setup scan failed",
                desc=f"{type(ex).__name__}: {str(ex)[:200]}",
                color=DANGER_COLOR,
            ))

    @bot_ref.command(name="push")
    async def cmd_push(ctx, num: str = ""):
        """Push a scan result to #volume-alerts.

        !push 3    — push result #3 from the last scan
        !push all  — push all results
        """
        if not num:
            await ctx.send(embed=embed(desc="**Usage:** `!push 3` — push scan result #3 to alerts", color=MUTED_COLOR))
            return

        results = _last_scan_results.get(ctx.channel.id, [])
        if not results:
            await ctx.send(embed=embed(desc="No recent scan results. Run `!scan` first.", color=MUTED_COLOR))
            return

        if num.lower() == "all":
            targets = results[:5]  # Max 5
        else:
            try:
                idx = int(num) - 1
                if idx < 0 or idx >= len(results):
                    await ctx.send(embed=embed(desc=f"Invalid. Results are numbered 1-{len(results)}.", color=DANGER_COLOR))
                    return
                targets = [results[idx]]
            except ValueError:
                await ctx.send(embed=embed(desc="**Usage:** `!push 3` or `!push all`", color=MUTED_COLOR))
                return

        if not feeds.alert_channel:
            await ctx.send(embed=embed(desc="Alert channel not available.", color=DANGER_COLOR))
            return

        for r in targets:
            # Build alert embed
            ticker = r.get("ticker", r.get("symbol", "?"))
            price = r.get("price", 0)
            chg = r.get("change_pct", 0)
            convergence = r.get("convergence_score", 0)
            signals = r.get("convergence_signals", [])
            congress_flag = r.get("congress_flag", False)

            color_val = SUCCESS_COLOR if chg >= 0 else DANGER_COLOR

            e = embed(
                title=f"Scanner Alert: {ticker}",
                desc=f"**${price:.2f}** ({'+' if chg >= 0 else ''}{chg:.1f}%)",
                color=color_val,
            )

            if convergence > 0:
                e.add_field(name=f"Convergence ({convergence} signals)", value="\n".join(signals[:5]) or "\u2014", inline=False)

            if congress_flag:
                e.add_field(name="Congress", value="Recent congressional trading detected", inline=True)

            e.set_footer(text=f"Pushed by {ctx.author.display_name} \u2022 {BOT_FOOTER}")

            await feeds.alert_channel.send(embed=e)

        await ctx.send(embed=embed(
            desc=f"Pushed {len(targets)} result{'s' if len(targets) > 1 else ''} to #volume-alerts",
            color=SUCCESS_COLOR,
        ))

    # ── !short ───────────────────────────────────────────────────────

    @bot_ref.command(name="short")
    async def cmd_short(ctx, ticker: str = ""):
        """Show short interest data."""
        if not ticker:
            await ctx.send(embed=embed(desc="Usage: `!short NVDA`", color=MUTED_COLOR))
            return

        from src.feeds.short_interest import get_short_data
        ticker = ticker.upper().strip()
        data = await asyncio.to_thread(get_short_data, ticker)

        signal_colors = {
            "SQUEEZE_RISK": DANGER_COLOR, "EXTREME": 0xFF8C00,
            "ELEVATED": WARNING_COLOR, "NORMAL": MUTED_COLOR, "LOW": SUCCESS_COLOR,
        }
        signal_emoji = {
            "SQUEEZE_RISK": "\U0001f6a8", "EXTREME": "\U0001f525",
            "ELEVATED": "\U0001f4ca", "NORMAL": "\U0001f4cc", "LOW": "\u2705",
        }

        default_emoji = "\U0001f4ca"
        e = embed(
            title=f"{signal_emoji.get(data['signal'], default_emoji)}  ${ticker} Short Interest",
            desc=data["description"],
            color=signal_colors.get(data["signal"], MUTED_COLOR),
        )
        if data["short_pct_float"]:
            e.add_field(name="Short % Float", value=f"**{data['short_pct_float']:.1%}**", inline=True)
        if data["short_ratio"]:
            e.add_field(name="Days to Cover", value=f"**{data['short_ratio']:.1f}**", inline=True)
        if data["short_interest"]:
            e.add_field(name="Shares Short", value=f"{data['short_interest']:,}", inline=True)
        await ctx.send(embed=e)

    # ── !sentiment ───────────────────────────────────────────────────

    @bot_ref.command(name="sentiment")
    async def cmd_sentiment(ctx, *tickers):
        """Show rolling sentiment consensus."""
        from .utils import _sentiment_log

        if not tickers:
            tickers = sorted(_sentiment_log.keys())[:15]
            if not tickers:
                await ctx.send(embed=embed(
                    desc="No sentiment data yet. Run `!alerts start` and wait for news to flow.",
                    color=MUTED_COLOR,
                ))
                return

        e = embed(title="\U0001f4ca  Sentiment Consensus (1hr rolling)")
        lines = []
        for t in tickers:
            t = t.upper().strip()
            cons = get_sentiment_consensus(t)
            if cons["total"] == 0:
                lines.append(f"**${t}** -- no data")
                continue

            total = cons["total"]
            bull_pct = cons["bullish"] / total if total else 0
            bear_pct = cons["bearish"] / total if total else 0
            bull_blocks = int(bull_pct * 10)
            bear_blocks = int(bear_pct * 10)
            neutral_blocks = 10 - bull_blocks - bear_blocks

            sent_bar = "\U0001f7e2" * bull_blocks + "\u26aa" * neutral_blocks + "\U0001f534" * bear_blocks

            strength = cons["strength"]
            arrow = "+" if strength >= 0 else ""

            consensus_emoji = {
                "BULLISH": "\U0001f7e2", "BEARISH": "\U0001f534", "NEUTRAL": "\u26aa"
            }.get(cons["consensus"], "\u26aa")

            lines.append(
                f"{consensus_emoji} **${t}** -- **{cons['consensus']}** ({arrow}{strength:.0%})\n"
                f"\u3000{sent_bar}  ({cons['bullish']}B / {cons['neutral']}N / {cons['bearish']}Be) "
                f"\u2022 {cons['total']} signals from {len(cons['sources'])} sources"
            )

        # Add VIX context to sentiment
        vix_line = ""
        try:
            from .feeds import _get_cached_vix
            vd = _get_cached_vix()
            vv = vd.get('vix_current', 0)
            if vv > 30:
                vix_line = f"\n\n> **Market fear: VIX {vv:.0f}** \u2014 bearish sentiment may be overdone. Contrarian window."
            elif vv > 20:
                vix_line = f"\n\n> **VIX {vv:.0f}** (elevated) \u2014 sentiment shifts faster in volatile markets."
            elif 0 < vv < 13:
                vix_line = f"\n\n> **VIX {vv:.0f}** (calm) \u2014 sentiment trends tend to persist in calm markets."
        except Exception:
            pass

        e.description = "\n\n".join(lines) + vix_line
        e.set_footer(text=f"Rolling 1hr window across all news sources  \u2022  {BOT_FOOTER}")
        await ctx.send(embed=e)

    # ── !portfolio ───────────────────────────────────────────────────

    @bot_ref.command(name="portfolio")
    async def cmd_portfolio(ctx, action: str = "show", *args):
        """Manage your portfolio."""
        from src.portfolio.tracker import PortfolioTracker

        _portfolio = PortfolioTracker()
        user_id = str(ctx.author.id)

        if action == "add" and len(args) >= 2:
            symbol = args[0].upper()
            try:
                shares = float(args[1])
                price = float(args[2]) if len(args) > 2 else 0
                if price == 0:
                    import yfinance as _yf
                    t = _yf.Ticker(symbol)
                    info = t.info
                    price = info.get("regularMarketPrice", info.get("currentPrice", 0))
                _portfolio.add_position(user_id, symbol, shares, price)
                e = embed(
                    title=f"Added {shares:.0f} {symbol} @ ${price:.2f}",
                    desc=f"Total value: **${shares * price:,.2f}**",
                    color=SUCCESS_COLOR,
                )
            except Exception as ex:
                e = embed(desc=f"Error: {ex}\n\nUsage: `!portfolio add NVDA 100 180.50`", color=DANGER_COLOR)
            await ctx.send(embed=e)
            return

        if action == "remove" and len(args) >= 1:
            symbol = args[0].upper()
            shares = float(args[1]) if len(args) > 1 else None
            _portfolio.remove_position(user_id, symbol, shares)
            label = f"Sold {shares:.0f} shares of" if shares else "Closed position in"
            e = embed(title=f"{label} {symbol}", color=MUTED_COLOR)
            await ctx.send(embed=e)
            return

        # Show positions
        positions = await asyncio.to_thread(_portfolio.get_positions, user_id)
        if not positions:
            e = embed(
                title="Your Portfolio",
                desc="Empty. Use `!portfolio add NVDA 100 180.50` to add positions.",
                color=MUTED_COLOR,
            )
            await ctx.send(embed=e)
            return

        summary = await asyncio.to_thread(_portfolio.get_summary, user_id)
        total_val = summary.get("total_value", 0)
        total_pnl = summary.get("total_pnl", 0)
        pnl_color = SUCCESS_COLOR if total_pnl >= 0 else DANGER_COLOR

        e = embed(
            title=f"Portfolio -- ${total_val:,.2f}",
            desc=f"P&L: **{'+'if total_pnl>=0 else ''}{total_pnl:,.2f}** ({summary.get('total_pnl_pct', 0):+.1f}%)",
            color=pnl_color,
        )

        lines = []
        for p in positions[:15]:
            pnl = p.get("pnl_dollars", 0)
            pnl_pct = p.get("pnl_pct", 0)
            arrow = "+" if pnl >= 0 else ""
            pos_emoji = "\U0001f7e2" if pnl >= 0 else "\U0001f534"
            lines.append(
                f"{pos_emoji} **{p['symbol']}** -- {p['shares']:.0f} shares @ ${p['avg_price']:.2f}\n"
                f"\u3000Now ${p.get('current_price', 0):.2f} ({arrow}{pnl_pct:.1f}%) = "
                f"**{arrow}${pnl:,.2f}** \u2022 {p.get('allocation_pct', 0):.0f}% alloc"
            )
        e.add_field(name="Positions", value="\n\n".join(lines), inline=False)
        await ctx.send(embed=e)

    # ── !crypto ──────────────────────────────────────────────────────

    @bot_ref.command(name="crypto")
    async def cmd_crypto(ctx, coin: str = ""):
        """Crypto prices."""
        from src.feeds.crypto_feed import CryptoFeed

        feed = CryptoFeed()

        if coin.lower() == "trending" or not coin:
            trending = await feed.get_trending()
            if not trending:
                await ctx.send(embed=embed(desc="Could not fetch trending coins.", color=MUTED_COLOR))
                return
            lines = []
            for i, t in enumerate(trending[:10], 1):
                lines.append(f"`{i:2d}` **{t.get('symbol', '?')}** -- {t.get('name', '?')} (#{t.get('market_cap_rank', '?')})")
            e = embed(title="Trending Crypto", desc="\n".join(lines), color=BRAND_COLOR)
            await ctx.send(embed=e)
            return

        data = await feed.get_price(coin.upper())
        if not data or data.get("error"):
            await ctx.send(embed=embed(desc=f"Could not find {coin}. Try: BTC, ETH, SOL, DOGE", color=MUTED_COLOR))
            return

        chg = data.get("change_24h", 0)
        color = SUCCESS_COLOR if chg >= 0 else DANGER_COLOR
        e = embed(
            title=f"${data.get('symbol', coin)} -- ${data.get('price', 0):,.2f}",
            color=color,
        )
        e.add_field(name="24h Change", value=f"**{'+' if chg>=0 else ''}{chg:.1f}%**", inline=True)
        e.add_field(
            name="Market Cap",
            value=f"${data.get('market_cap', 0)/1e9:.1f}B" if data.get('market_cap') else "N/A",
            inline=True,
        )
        e.add_field(
            name="24h Volume",
            value=f"${data.get('volume_24h', 0)/1e9:.1f}B" if data.get('volume_24h') else "N/A",
            inline=True,
        )
        await ctx.send(embed=e)

    # ── !chart ───────────────────────────────────────────────────────

    @bot_ref.command(name="chart")
    async def cmd_chart(ctx, ticker: str = "", *, extra: str = ""):
        """Chart pull: default is a fast single-TF image; multi is explicit."""
        if not ticker:
            e = embed(
                title="Chart Analysis",
                desc=(
                    "`!chart NVDA` -- **fast chart** (daily image, TV then matplotlib)\n"
                    "`!chart NVDA multi` -- multi-timeframe AI read (daily + weekly + monthly)\n"
                    "`!chart NVDA daily` -- single daily chart + indicators + AI read\n"
                    "`!chart NVDA weekly` -- single weekly timeframe\n"
                    "`!chart NVDA monthly` -- single monthly timeframe\n\n"
                    "Plain `!chart TICKER` searches the symbol and attaches the chart.\n"
                    "Use `multi` / `mtf` / `all` only when you want the slow D+W+M AI path."
                ),
                color=BRAND_COLOR,
            )
            await ctx.send(embed=e)
            return

        ticker = ticker.upper()
        mode = extra.strip().lower()

        from src.agent.chart_tools import is_simple_chart_request, wants_mtf_chart

        # Product default: single daily image only (no MTF LLM, no 30–60s path).
        if is_simple_chart_request(mode):
            import io as _io
            import time as _time

            msg = await ctx.send(embed=embed(
                desc=f"Pulling **{ticker}** chart...",
                color=BRAND_COLOR,
            ))
            t0 = _time.monotonic()
            try:
                from src.analysis.chart_service import fetch_chart as _fetch_chart

                chart_result = await _fetch_chart(
                    ticker, "D", fail_fast=True, allow_fallback=True
                )
            except Exception as _ce:
                log.warning("simple chart fetch raised for %s: %s", ticker, _ce)
                chart_result = None
            elapsed = _time.monotonic() - t0
            # Durable product labels (TV vs fallback) — never invent TradingView for mpl
            try:
                from src.analysis.chart_snapshot import source_display_label

                src_tag = (
                    chart_result.source_label
                    if chart_result is not None
                    else source_display_label("none")
                )
            except Exception:
                src = (chart_result.source if chart_result else "none") or "none"
                src_tag = {
                    "tv": "TradingView",
                    "matplotlib": "fallback (matplotlib)",
                    "none": "no image",
                }.get(src, "no image")
            if chart_result and chart_result.bytes_:
                e = embed(
                    title=f"{ticker} — Daily Chart",
                    desc=f"Source: **{src_tag}** · {elapsed:.1f}s",
                    color=BRAND_COLOR,
                )
                e.set_footer(text=f"simple chart · {src_tag} · {BOT_FOOTER}")
                buf = _io.BytesIO(chart_result.bytes_)
                fname = f"{ticker}_D.png"
                e.set_image(url=f"attachment://{fname}")
                try:
                    await msg.delete()
                except Exception:
                    pass
                await ctx.send(embed=e, file=discord.File(buf, filename=fname))
            else:
                err = (chart_result.error if chart_result else "chart unavailable") or "chart unavailable"
                await msg.edit(embed=embed(
                    desc=f"Could not pull chart for **{ticker}**: {err}",
                    color=DANGER_COLOR,
                ))
            return

        # Multi-Timeframe Mode (explicit multi / mtf / all only)
        if wants_mtf_chart(mode):
            msg = await ctx.send(embed=embed(
                desc=(
                    f"Running multi-timeframe analysis for **{ticker}**...\n"
                    "Analyzing daily + weekly + monthly charts. This takes 30-60 seconds."
                ),
                color=BRAND_COLOR,
            ))

            posted_count = 0
            chart_sources: set[str] = set()
            try:
                from src.analysis.chart_agent import multi_timeframe_chart
                result = await multi_timeframe_chart(ticker, timeframes=["daily", "weekly", "monthly"])

                trend_color = {
                    "BULLISH": SUCCESS_COLOR, "BEARISH": DANGER_COLOR
                }.get(result.dominant_trend, WARNING_COLOR)
                align_emoji = {
                    "ALIGNED": "\U0001f3af", "PARTIAL": "\U0001f500", "DIVERGENT": "\u26a0\ufe0f"
                }.get(result.alignment, "\u2753")
                trend_emoji = {
                    "BULLISH": "\U0001f7e2", "BEARISH": "\U0001f534", "NEUTRAL": "\u26aa"
                }.get(result.dominant_trend, "\u26aa")

                header = embed(
                    title=f"{align_emoji}  {ticker} -- Multi-Timeframe Analysis",
                    desc=(
                        f"{trend_emoji} **{result.dominant_trend}** \u2022 "
                        f"Alignment: **{result.alignment}** \u2022 Conviction: **{result.conviction}**"
                    ),
                    color=trend_color,
                )
                await msg.edit(embed=header)
                posted_count += 1

                tf_colors = {"daily": 0x3b82f6, "weekly": 0x8b5cf6, "monthly": 0xf59e0b}
                tf_emojis = {"daily": "\U0001f4ca", "weekly": "\U0001f4c8", "monthly": "\U0001f5d3\ufe0f"}
                tf_chart_params = {
                    "daily": ("3mo", "1d", "Daily"),
                    "weekly": ("1y", "1wk", "Weekly"),
                    "monthly": ("5y", "1mo", "Monthly"),
                }

                for tf_name in ["daily", "weekly", "monthly"]:
                    if tf_name not in result.timeframe_reads:
                        continue

                    read = result.timeframe_reads[tf_name]
                    ind = result.timeframe_indicators.get(tf_name, {})
                    summary = ind.get("summary", {})
                    consensus = summary.get("consensus", "MIXED")
                    cons_emoji = {
                        "BULLISH": "\U0001f7e2", "BEARISH": "\U0001f534", "MIXED": "\U0001f7e1"
                    }.get(consensus, "\u26aa")

                    tf_embed = discord.Embed(color=tf_colors.get(tf_name, BRAND_COLOR))
                    default_tf_emoji = "\U0001f4ca"
                    tf_embed.set_author(name=f"{tf_emojis.get(tf_name, default_tf_emoji)}  {tf_name.upper()}")
                    tf_embed.description = read

                    rsi_val = ind.get("rsi", {}).get("value")
                    macd = ind.get("macd", {}).get("crossover", "")
                    adx = ind.get("adx", {}).get("value")
                    adx_dir = ind.get("adx", {}).get("direction", "")

                    nums = []
                    if rsi_val:
                        nums.append(f"RSI **{rsi_val:.0f}**")
                    if macd and macd not in ("NONE", "NO_DATA"):
                        nums.append(f"MACD **{macd}**")
                    if adx:
                        nums.append(f"ADX **{adx:.0f}** ({adx_dir})")
                    nums.append(f"TA: {cons_emoji} **{consensus}**")

                    # Attach TV-first chart (fail-fast then matplotlib).
                    import io as _io
                    from src.analysis.chart_service import fetch_chart as _fetch_chart
                    try:
                        chart_result = await _fetch_chart(
                            ticker, tf_name, fail_fast=True, allow_fallback=True
                        )
                    except Exception as _ce:
                        log.warning("chart fetch raised for %s %s: %s", ticker, tf_name, _ce)
                        chart_result = None

                    chart_buf = None
                    if chart_result is not None:
                        chart_sources.add(chart_result.source or "none")
                        if chart_result.bytes_:
                            chart_buf = _io.BytesIO(chart_result.bytes_)

                    src_tag = {"tv": "TradingView", "matplotlib": "fallback (matplotlib)", "none": "no image"}.get(
                        chart_result.source if chart_result else "none", "no image"
                    )
                    tf_embed.add_field(name="Indicators", value=" \u2022 ".join(nums), inline=False)
                    tf_embed.set_footer(text=f"chart: {src_tag} \u2022 {BOT_FOOTER}")

                    try:
                        if chart_buf:
                            chart_buf.seek(0)
                            fname = f"{ticker}_{tf_name}.png"
                            tf_embed.set_image(url=f"attachment://{fname}")
                            await ctx.send(embed=tf_embed, file=discord.File(chart_buf, filename=fname))
                        else:
                            await ctx.send(embed=tf_embed)
                        posted_count += 1
                    except Exception as _se:
                        log.warning("send tf embed failed for %s %s: %s", ticker, tf_name, _se)

                synth_embed = discord.Embed(
                    title=f"\U0001f9e0  Synthesis -- {ticker}",
                    description=result.synthesis,
                    color=trend_color,
                )
                # Surface chart provenance in the synthesis footer so users
                # can tell at a glance whether they got TV or matplotlib.
                src_summary = (
                    "TradingView" if chart_sources == {"tv"}
                    else "fallback (matplotlib)" if chart_sources == {"matplotlib"}
                    else f"mixed: {', '.join(sorted(chart_sources))}" if chart_sources
                    else "no charts"
                )
                synth_embed.set_footer(
                    text=f"{result.generation_time:.1f}s \u2022 AI Multi-Timeframe \u2022 charts: {src_summary} \u2022 {BOT_FOOTER}"
                )
                await ctx.send(embed=synth_embed)
                posted_count += 1

            except Exception as ex:
                # Only show the in-channel error when nothing useful went out.
                # Otherwise users see a stale "failed" header above three
                # successful charts \u2014 confusing and misleading.
                log.exception("multi-timeframe analysis raised for %s: %s", ticker, ex)
                if posted_count == 0:
                    try:
                        await msg.edit(embed=embed(
                            desc=f"Multi-timeframe analysis failed: {ex}",
                            color=DANGER_COLOR,
                        ))
                    except Exception:
                        pass
            return

        # Single Timeframe Mode
        from src.analysis.chart_agent import quick_chart_read
        from src.models.technical_indicators import compute_indicators

        tf_map = {
            "weekly": "1y", "week": "1y", "w": "1y",
            "monthly": "5y", "month": "5y", "m": "5y",
            "4h": "1mo", "hourly": "5d", "h": "5d",
        }
        interval_map = {
            "weekly": "1wk", "week": "1wk", "w": "1wk",
            "monthly": "1mo", "month": "1mo", "m": "1mo",
            "4h": "1h", "hourly": "1h", "h": "1h",
        }
        period = tf_map.get(mode, "3mo")
        interval = interval_map.get(mode, "1d")
        tf_label = mode if mode in tf_map else "daily"

        msg = await ctx.send(embed=embed(
            desc=f"Reading the **{tf_label}** chart for **{ticker}**...", color=BRAND_COLOR,
        ))

        try:
            import yfinance as _yf
            stock = _yf.Ticker(ticker)
            hist = await asyncio.to_thread(lambda: stock.history(period=period, interval=interval))
            if hist.empty:
                await msg.edit(embed=embed(desc=f"No data for {ticker}", color=DANGER_COLOR))
                return

            prices = hist['Close'].tolist()
            volumes = hist['Volume'].tolist()

            reading = await quick_chart_read(ticker, prices, volumes)

            indicators = compute_indicators(
                closes=prices,
                highs=hist['High'].tolist(),
                lows=hist['Low'].tolist(),
                volumes=volumes,
            )

            summary = indicators.get("summary", {})
            consensus = summary.get("consensus", "MIXED")
            bull = summary.get("bullish_count", 0)
            bear = summary.get("bearish_count", 0)

            consensus_emoji = {
                "BULLISH": "\U0001f7e2", "BEARISH": "\U0001f534", "MIXED": "\U0001f7e1"
            }.get(consensus, "\u26aa")
            ind_color = (
                SUCCESS_COLOR if consensus == "BULLISH"
                else DANGER_COLOR if consensus == "BEARISH"
                else WARNING_COLOR
            )

            e = embed(
                title=f"{consensus_emoji}  {ticker} -- {tf_label.title()} Chart",
                desc=reading,
                color=ind_color,
            )

            rsi_val = indicators.get("rsi", {}).get("value")
            macd_cross = indicators.get("macd", {}).get("crossover", "")
            bb_signal = indicators.get("bollinger", {}).get("signal", "")
            adx_val = indicators.get("adx", {}).get("value")
            adx_trend = indicators.get("adx", {}).get("trend", "")

            indicator_lines = []
            if rsi_val:
                indicator_lines.append(f"RSI: **{rsi_val:.0f}** ({indicators['rsi']['signal']})")
            if macd_cross and macd_cross != "NONE":
                indicator_lines.append(f"MACD: **{macd_cross}** crossover")
            if bb_signal and bb_signal != "NO_DATA":
                indicator_lines.append(f"Bollinger: **{bb_signal}**")
            if adx_val:
                indicator_lines.append(f"ADX: **{adx_val:.0f}** ({adx_trend})")

            if indicator_lines:
                e.add_field(name="Key Indicators", value="\n".join(indicator_lines), inline=False)
            e.add_field(name="TA Consensus", value=f"**{consensus}** ({bull} bullish / {bear} bearish)", inline=True)
            e.add_field(name="Price", value=f"${prices[-1]:.2f}", inline=True)

            # Token analysis — only shown when signal quality is meaningful.
            # SILENT = tokenizer has nothing useful to say → no embed clutter.
            try:
                from src.models.token_chart import analyze_bars
                bars_for_tokens = [
                    {"open": o, "high": h, "low": l, "close": c, "volume": v}
                    for o, h, l, c, v in zip(
                        hist['Open'].tolist(), hist['High'].tolist(),
                        hist['Low'].tolist(), prices, volumes,
                    )
                ]
                tok = analyze_bars(bars_for_tokens)
                if tok and tok.signal_quality != "SILENT":
                    t = tok.transition
                    # Color-code by dominant direction
                    bias_emoji = (
                        "\U0001f7e2" if t.dominant_direction == "BULLISH"
                        else "\U0001f534" if t.dominant_direction == "BEARISH"
                        else "\u26aa"
                    )
                    quality_badge = {
                        "HIGH": "\U0001f525",    # fire
                        "MEDIUM": "\U0001f4ca",  # chart
                        "LOW": "\u26aa",         # white circle
                    }.get(tok.signal_quality, "")
                    token_lines = []
                    names = tok.token_names[-5:]
                    if names:
                        token_lines.append(" \u2192 ".join(names))

                    # Only show directional bias for MEDIUM+
                    if tok.signal_quality in ("MEDIUM", "HIGH"):
                        token_lines.append(
                            f"{bias_emoji} **{t.dominant_direction}** bias: "
                            f"Bull {t.bullish_prob:.0%} / Bear {t.bearish_prob:.0%} "
                            f"(n={t.sample_size})"
                        )
                    if tok.pattern_match:
                        token_lines.append(f"\U0001f50d Pattern: **{tok.pattern_match}**")
                    if tok.streak and tok.streak["length"] >= 2:
                        s = tok.streak
                        streak_emoji = "\U0001f4c8" if s["direction"] == "BULLISH" else "\U0001f4c9"
                        token_lines.append(f"{streak_emoji} {s['length']}x {s['direction']} streak ({s['strength']})")
                    if tok.momentum_context and tok.momentum_context.startswith("STRONG"):
                        mom_emoji = "\U0001f680" if "UP" in tok.momentum_context else "\U0001f4a5"
                        token_lines.append(f"{mom_emoji} Momentum: **{tok.momentum_context}**")
                    if tok.regime_bias:
                        r = tok.regime_bias
                        regime_emoji = "\U0001f7e2" if r["direction"] == "BULLISH" else "\U0001f534"
                        token_lines.append(
                            f"{regime_emoji} **5-bar regime: {r['direction']}** "
                            f"({r['probability']:.0%}, n={r['n']})"
                        )
                    if tok.transformer_pred:
                        tp = tok.transformer_pred
                        tf_emoji = "\U0001f7e2" if tp["direction"] == "BULLISH" else "\U0001f534" if tp["direction"] == "BEARISH" else "\u26aa"
                        token_lines.append(
                            f"{tf_emoji} **Transformer: {tp['direction']}** "
                            f"(conf={tp['confidence']:.2f})"
                        )

                    e.add_field(
                        name=f"{quality_badge} Token Analysis [{tok.signal_quality}]",
                        value="\n".join(token_lines),
                        inline=False,
                    )
            except Exception:
                pass  # Tokenizer not available — graceful skip

            # Attach TV-first chart image (short TV budget, then matplotlib).
            import io as _io
            from src.analysis.chart_service import fetch_chart as _fetch_chart
            try:
                chart_result = await _fetch_chart(
                    ticker, tf_label, fail_fast=True, allow_fallback=True
                )
            except Exception as _ce:
                log.warning("chart fetch raised for %s %s: %s", ticker, tf_label, _ce)
                chart_result = None

            chart_src = chart_result.source if chart_result else "none"
            src_tag = {"tv": "TradingView", "matplotlib": "fallback (matplotlib)", "none": "no image"}.get(
                chart_src, "no image"
            )
            e.set_footer(text=f"{tf_label} chart \u2022 {src_tag} \u2022 AI + 12 indicators + token analysis \u2022 {BOT_FOOTER}")

            chart_buf = _io.BytesIO(chart_result.bytes_) if (chart_result and chart_result.bytes_) else None
            if chart_buf:
                chart_buf.seek(0)
                fname = f"{ticker}_{tf_label}.png"
                e.set_image(url=f"attachment://{fname}")
                await msg.delete()
                await ctx.send(embed=e, file=discord.File(chart_buf, filename=fname))
            else:
                await msg.edit(embed=e)

        except Exception as ex:
            log.exception("single-tf chart raised for %s: %s", ticker, ex)
            try:
                await msg.edit(embed=embed(desc=f"Chart analysis failed: {ex}", color=DANGER_COLOR))
            except Exception:
                pass

    # ── !tvchart (TradingView live screenshot) ────────────────────────

    @bot_ref.command(name="tvchart", aliases=["tv"])
    async def cmd_tvchart(ctx, ticker: str = "", timeframe: str = "D"):
        """Fetch a live TradingView screenshot of TICKER.

        Hits the chart-render service running on the desktop (where
        TradingView Desktop is open). Preserves whatever indicator layout
        the user has set up in TV.

        Usage:
            !tvchart NVDA
            !tvchart NVDA W
            !tv AAPL 60
        """
        import io
        from pathlib import Path as _P
        import asyncio as _asyncio

        try:
            import requests as _requests
        except ImportError:
            await ctx.send(embed=embed(
                desc="The `requests` package is required for !tvchart. Install with `pip install requests`.",
                color=DANGER_COLOR,
            ))
            return

        if not ticker:
            await ctx.send(embed=embed(
                title="TradingView Chart",
                desc=(
                    "Fetch a live screenshot from your TradingView Desktop layout.\n\n"
                    "`!tvchart NVDA` -- daily\n"
                    "`!tvchart NVDA W` -- weekly\n"
                    "`!tvchart NVDA 60` -- 1-hour\n\n"
                    "Timeframes: 1, 3, 5, 15, 30, 60, 240, D, W, M"
                ),
                color=BRAND_COLOR,
            ))
            return

        ticker = ticker.upper().strip()
        timeframe = timeframe.strip()

        if not re.match(r"^[A-Z]{1,6}(:[A-Z]+)?$", ticker):
            await ctx.send(embed=embed(desc=f"Invalid ticker: `{ticker}`", color=MUTED_COLOR))
            return
        if timeframe not in CHART_SERVICE_TIMEFRAMES:
            valid = ", ".join(sorted(CHART_SERVICE_TIMEFRAMES))
            await ctx.send(embed=embed(
                desc=f"Invalid timeframe `{timeframe}`. Valid: {valid}",
                color=MUTED_COLOR,
            ))
            return

        token_path = _P(CHART_SERVICE_TOKEN_FILE)
        if not token_path.exists():
            await ctx.send(embed=embed(
                desc=(
                    f"Chart service token not configured.\n"
                    f"Expected at: `{token_path}`"
                ),
                color=DANGER_COLOR,
            ))
            return
        token = token_path.read_text(encoding="utf-8").strip()

        status_msg = await ctx.send(embed=embed(
            desc=f"Capturing **{ticker}** ({timeframe}) from TradingView...",
            color=BRAND_COLOR,
        ))

        def _do_request():
            return _requests.post(
                f"{CHART_SERVICE_URL.rstrip('/')}/chart",
                headers={"X-Raven-Token": token, "Content-Type": "application/json"},
                json={"ticker": ticker, "timeframe": timeframe},
                timeout=CHART_SERVICE_TIMEOUT,
            )

        try:
            resp = await _asyncio.to_thread(_do_request)
        except _requests.exceptions.ConnectionError:
            await status_msg.edit(embed=embed(
                title="Chart service unreachable",
                desc=(
                    f"Could not connect to `{CHART_SERVICE_URL}`.\n"
                    "Verify the desktop chart service is running and TradingView Desktop is open."
                ),
                color=DANGER_COLOR,
            ))
            return
        except _requests.exceptions.Timeout:
            await status_msg.edit(embed=embed(
                desc=f"Chart render timed out after {CHART_SERVICE_TIMEOUT}s.",
                color=DANGER_COLOR,
            ))
            return
        except Exception as ex:
            await status_msg.edit(embed=embed(
                desc=f"Chart service error: {ex}",
                color=DANGER_COLOR,
            ))
            return

        if resp.status_code == 200 and resp.headers.get("Content-Type", "").startswith("image/"):
            filename = f"{ticker}_{timeframe}.png"
            file = discord.File(io.BytesIO(resp.content), filename=filename)
            chart_embed = embed(
                title=f"{ticker}  \u2022  {timeframe}",
                desc=f"Live TradingView screenshot. Layout preserved from your desktop session.",
                color=BRAND_COLOR,
            )
            chart_embed.set_image(url=f"attachment://{filename}")
            chart_embed.set_footer(text=BOT_FOOTER)
            await status_msg.edit(embed=chart_embed, attachments=[file])
            return

        try:
            detail = resp.json()
        except Exception:
            detail = {"error": resp.text[:300] if resp.text else f"HTTP {resp.status_code}"}

        if resp.status_code == 503:
            msg = "TradingView Desktop is not connected (CDP). Open TV on the desktop and try again."
        elif resp.status_code == 401:
            msg = "Chart service rejected token. Check `~/.secrets/raven_chart_token.txt` matches on bot and desktop."
        elif resp.status_code == 502:
            msg = f"TradingView capture failed: {detail.get('error', 'unknown')}"
        else:
            msg = f"Chart service returned HTTP {resp.status_code}: {detail.get('error', '')}"

        await status_msg.edit(embed=embed(
            title="Chart capture failed",
            desc=msg,
            color=DANGER_COLOR,
        ))

    # ── !indicators ──────────────────────────────────────────────────

    @bot_ref.command(name="indicators")
    async def cmd_indicators(ctx, ticker: str = ""):
        """Show all technical indicators."""
        if not ticker:
            await ctx.send(embed=embed(desc="Usage: `!indicators NVDA`", color=MUTED_COLOR))
            return

        from src.models.technical_indicators import compute_indicators

        ticker = ticker.upper()
        msg = await ctx.send(embed=embed(desc=f"Computing indicators for **{ticker}**...", color=BRAND_COLOR))

        try:
            import yfinance as _yf
            stock = _yf.Ticker(ticker)
            hist = await asyncio.to_thread(lambda: stock.history(period="6mo"))
            if hist.empty:
                await msg.edit(embed=embed(desc=f"No data for {ticker}", color=DANGER_COLOR))
                return

            ind = compute_indicators(
                closes=hist['Close'].tolist(),
                highs=hist['High'].tolist(),
                lows=hist['Low'].tolist(),
                volumes=hist['Volume'].tolist(),
            )

            summary = ind.get("summary", {})
            consensus = summary.get("consensus", "MIXED")
            ind_color = (
                SUCCESS_COLOR if consensus == "BULLISH"
                else DANGER_COLOR if consensus == "BEARISH"
                else WARNING_COLOR
            )

            e = embed(title=f"Technical Indicators -- {ticker}", color=ind_color)

            # Momentum
            rsi = ind.get("rsi", {})
            macd = ind.get("macd", {})
            stoch = ind.get("stochastic", {})
            cci = ind.get("cci", {})
            wr = ind.get("williams_r", {})
            e.add_field(name="Momentum", value=(
                f"RSI: **{rsi.get('value', '?'):.0f}** ({rsi.get('signal', '?')})\n"
                f"MACD: **{macd.get('crossover', '?')}**\n"
                f"Stochastic: **{stoch.get('k', '?'):.0f}** ({stoch.get('signal', '?')})\n"
                f"CCI: **{cci.get('value', '?'):.0f}** ({cci.get('signal', '?')})\n"
                f"Williams %R: **{wr.get('value', '?'):.0f}** ({wr.get('signal', '?')})"
            ) if rsi.get('value') else "Insufficient data", inline=True)

            # Trend
            adx = ind.get("adx", {})
            bb = ind.get("bollinger", {})
            atr = ind.get("atr", {})
            e.add_field(name="Trend & Volatility", value=(
                f"ADX: **{adx.get('value', '?'):.0f}** ({adx.get('trend', '?')}, {adx.get('direction', '?')})\n"
                f"Bollinger: **{bb.get('signal', '?')}** (%B: {bb.get('pct_b', '?'):.2f})\n"
                f"ATR: **{atr.get('pct', '?'):.1f}%** ({atr.get('volatility', '?')})\n"
                f"OBV: **{ind.get('obv', {}).get('signal', '?')}**"
            ) if adx.get('value') else "Insufficient data", inline=True)

            # Moving Averages
            ma = ind.get("price", {})
            e.add_field(name="Moving Averages", value=(
                f"vs SMA 20: **{ma.get('vs_sma20', '?'):+.1f}%**\n"
                f"vs SMA 50: **{ma.get('vs_sma50', '?'):+.1f}%**\n"
                f"vs SMA 200: **{ma.get('vs_sma200', '?'):+.1f}%**"
            ) if ma.get('vs_sma20') else "Insufficient data", inline=True)

            # Consensus + VIX context
            consensus_text = (
                f"**{consensus}** -- {summary.get('bullish_count', 0)} bullish / "
                f"{summary.get('bearish_count', 0)} bearish / {summary.get('neutral_count', 0)} neutral"
            )
            try:
                from .feeds import _get_cached_vix
                vd = _get_cached_vix()
                vv = vd.get('vix_current', 0)
                if vv > 30:
                    consensus_text += f"\n> VIX **{vv:.0f}** \u2014 extreme fear. Contrarian buy signal if fundamentals intact."
                elif vv > 20:
                    consensus_text += f"\n> VIX **{vv:.0f}** \u2014 elevated vol. Widen stops, reduce size."
                elif 0 < vv < 13:
                    consensus_text += f"\n> VIX **{vv:.0f}** \u2014 calm market. Signals high conviction."
            except Exception:
                pass
            e.add_field(name="TA Consensus", value=consensus_text, inline=False)

            e.set_footer(text=f"12 indicators \u2022 6-month lookback  \u2022  {BOT_FOOTER}")
            await msg.edit(embed=e)

        except Exception as ex:
            await msg.edit(embed=embed(desc=f"Error: {ex}", color=DANGER_COLOR))

    # ── !analyze (retired) ──────────────────────────────────────────

    @bot_ref.command(name="analyze")
    async def cmd_analyze(ctx, ticker: str = None, *, extra: str = ""):
        """Deprecated — use !chart instead."""
        await ctx.send(embed=embed(
            desc="**`!analyze` has been retired.**\n\n"
                 "Use these instead:\n"
                 "`!chart NVDA` \u2014 Fast daily chart (default)\n"
                 "`!chart NVDA multi` \u2014 Multi-timeframe AI analysis\n"
                 "`!chart NVDA daily` \u2014 Single daily chart with indicators\n\n"
                 "For deep analysis, use the web dashboard at `/ticker/NVDA`.",
            color=MUTED_COLOR,
        ))

        if not ticker:
            e = embed(
                title="Multi-Analyst Analysis",
                desc=(
                    "Spawns 4 specialist analysts in parallel, then synthesizes.\n\n"
                    "**Usage:**\n"
                    "`!analyze NVDA` -- 4 analysts + synthesis (Ollama)\n"
                    "`!analyze NVDA claude` -- use Claude API\n\n"
                    "**Analysts:**\n"
                    "\U0001f4c8 Technical -- price action, indicators, chart\n"
                    "\U0001f4ca Fundamental -- valuation, earnings, growth\n"
                    "\U0001f30a Flow -- options, institutional activity\n"
                    "\U0001f30d Macro -- market regime, sector rotation\n\n"
                    "*Reports take 30-90 seconds depending on model.*"
                ),
                color=BRAND_COLOR,
            )
            await ctx.send(embed=e)
            return

        ticker = ticker.upper().strip()

        if ticker in _active_analyses and not _active_analyses[ticker].done():
            e = embed(
                desc=f"Analysis for **{ticker}** is already running. Wait for it to finish.",
                color=WARNING_COLOR,
            )
            await ctx.send(embed=e)
            return

        extra_lower = extra.strip().lower()

        if extra_lower == "claude":
            api_key = os.environ.get("ANTHROPIC_API_KEY", "")
            if not api_key:
                key_file = Path.home() / ".secrets" / "anthropic_api_key.txt"
                if key_file.exists():
                    api_key = key_file.read_text().strip()
            if not api_key:
                e = embed(
                    desc="No Anthropic API key found. Set `ANTHROPIC_API_KEY` or save to `~/.secrets/anthropic_api_key.txt`.",
                    color=DANGER_COLOR,
                )
                await ctx.send(embed=e)
                return
            orch = AnalysisOrchestrator(
                llm_api_key=api_key,
                llm_base_url="https://api.anthropic.com/v1",
                llm_model="claude-sonnet-4-6-latest",
                llm_timeout=30.0,
            )
            model_label = "Claude Sonnet"
        else:
            ollama_url = os.environ.get("OLLAMA_URL", "http://localhost:11434/v1")
            ollama_model = os.environ.get("OLLAMA_MODEL", "qwen3.5:9b")
            orch = AnalysisOrchestrator(
                llm_api_key="ollama",
                llm_base_url=ollama_url,
                llm_model=ollama_model,
                llm_timeout=120.0,
            )
            model_label = f"Ollama ({ollama_model})"

        try:
            thread = await ctx.message.create_thread(
                name=f"Analysis: {ticker}",
                auto_archive_duration=1440,
            )
        except Exception:
            thread = ctx.channel

        mode_icon = "\U0001f52c"

        launch_embed = embed(
            title=f"\U0001f52c Analyzing {ticker}",
            desc=f"Spawning 4 analysts using **{model_label}**...\n\nThis takes 30-90 seconds.",
            color=BRAND_COLOR,
            fields=[
                ("\U0001f4c8 Technical", "Price action & indicators", True),
                ("\U0001f4ca Fundamental", "Valuation & earnings", True),
                ("\U0001f30a Flow", "Options & institutional", True),
                ("\U0001f30d Macro", "Market regime & rotation", True),
            ],
        )
        status_msg = await thread.send(embed=launch_embed)

        async def on_progress(stage: str, detail: str):
            try:
                if stage == "data_done":
                    e = embed(
                        title=f"{mode_icon} {ticker}",
                        desc=f"\u2705 {detail}\n\u23f3 Running 4 analysts...",
                        color=BRAND_COLOR,
                    )
                    await status_msg.edit(embed=e)
                elif stage == "synthesis":
                    e = embed(
                        title=f"{mode_icon} {ticker}",
                        desc="\u2705 All analysts done\n\u23f3 CIO synthesizing...",
                        color=BRAND_COLOR,
                    )
                    await status_msg.edit(embed=e)
            except Exception:
                pass

        async def _run_analysis():
            try:
                result = await orch.analyze(ticker, on_progress=on_progress)

                if result.error:
                    e = embed(
                        title=f"\u274c Analysis Failed: {ticker}",
                        desc=f"```{result.error}```",
                        color=DANGER_COLOR,
                    )
                    await thread.send(embed=e)
                    return

                embeds = format_report_discord(result)
                for embed_data in embeds:
                    e = discord.Embed(
                        title=embed_data.get("title", ""),
                        description=embed_data.get("description", ""),
                        color=embed_data.get("color", BRAND_COLOR),
                    )
                    footer = embed_data.get("footer", {})
                    if footer:
                        e.set_footer(text=footer.get("text", ""))
                    await thread.send(embed=e)

                from .config import DATA_DIR
                report_dir = DATA_DIR / "reports"
                report_dir.mkdir(parents=True, exist_ok=True)
                from src.input_guard import safe_ticker
                report_path = report_dir / f"{safe_ticker(ticker)}_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.md"
                report_path.write_text(format_report_markdown(result))

                verdict_emoji = {"BUY": "\U0001f7e2", "SELL": "\U0001f534", "HOLD": "\U0001f7e1",
                                 "BULLISH": "\U0001f7e2", "BEARISH": "\U0001f534", "NEUTRAL": "\U0001f7e1"}
                verdict_colors = {"BUY": SUCCESS_COLOR, "SELL": DANGER_COLOR, "HOLD": WARNING_COLOR,
                                  "BULLISH": SUCCESS_COLOR, "BEARISH": DANGER_COLOR, "NEUTRAL": WARNING_COLOR}
                summary_embed = embed(
                    title=f"{verdict_emoji.get(result.verdict, chr(0x26aa))} {ticker}: {result.verdict} ({result.confidence}%)",
                    desc=(
                        f"Full analysis in thread. Report saved to `{report_path.name}`.\n"
                        f"*{result.total_time:.1f}s | {model_label}*\n\n"
                        f"*Research signal only \u2014 not financial advice.*"
                    ),
                    color=verdict_colors.get(result.verdict, MUTED_COLOR),
                )
                await ctx.send(embed=summary_embed)

            except Exception:
                err_embed = embed(
                    title=f"\u274c Analysis Error: {ticker}",
                    desc="Analysis failed. Check logs or try again.",
                    color=DANGER_COLOR,
                )
                await thread.send(embed=err_embed)
            finally:
                _active_analyses.pop(ticker, None)

        task = asyncio.create_task(_run_analysis())
        _active_analyses[ticker] = task

    # ── !briefing ────────────────────────────────────────────────────

    @bot_ref.command(name="briefing")
    async def cmd_briefing(ctx, *, args: str = ""):
        """Full intelligence briefing pipeline."""
        parts = args.lower().split()
        focus = "all"
        send_email = False

        for p in parts:
            if p in ("cybersec", "security", "sec", "cve"):
                focus = "cybersec"
            elif p in ("ai", "tools", "skills", "ml"):
                focus = "ai"
            elif p in ("finance", "stocks", "market", "trading", "macro"):
                focus = "finance"
            elif p == "email":
                send_email = True

        # Create thread for output
        try:
            thread = await ctx.message.create_thread(
                name=f"Briefing {datetime.now().strftime('%m/%d %H:%M')}",
                auto_archive_duration=1440,
            )
        except Exception:
            thread = ctx.channel

        # Stage 1: Poll feeds
        stage_msg = await thread.send(embed=embed(
            title="Stage 1/4 -- Polling feeds",
            desc="Fetching RSS, HN, GitHub Trending, Reddit, Bluesky, X/Twitter...",
            color=BRAND_COLOR,
        ))

        # Poll PSK feeds if available
        psk_items = []
        try:
            import sys
            psk_backend = str(PSK_DIR / "backend")
            if psk_backend not in sys.path:
                sys.path.insert(0, psk_backend)
            from app.intel.feeds import poll_all_feeds, get_unreported_items
            await poll_all_feeds()
            psk_items = get_unreported_items(limit=200)
        except Exception:
            pass

        trending_items = await _poll_trending_feeds()

        all_items = psk_items + trending_items

        # Filter by focus
        if focus == "cybersec":
            all_items = [i for i in all_items if i.get("category") in ("security", "social")]
        elif focus == "ai":
            all_items = [i for i in all_items if i.get("category") in ("ai", "claude", "trending")]
        elif focus == "finance":
            all_items = [i for i in all_items if i.get("category") in ("finance", "social")]

        # Normalize Nitter → X links and clean X/Twitter items
        for item in all_items:
            if item.get("url", "").startswith("https://nitter.net/"):
                item["url"] = item["url"].replace("https://nitter.net/", "https://x.com/", 1)
            # Clean low-value Nitter titles
            title = item.get("title", "")
            if title in ("Image", "Video", ""):
                item["title"] = (item.get("summary") or item.get("url", ""))[:120]
            elif title.startswith("RT by @"):
                # Keep the retweet content, strip "RT by @user: " prefix
                item["title"] = title[7:] if ": " not in title[7:] else title.split(": ", 1)[1]

        # Dedup by title similarity
        seen = set()
        deduped = []
        for item in all_items:
            key = item["title"][:80].lower()
            if key not in seen:
                seen.add(key)
                deduped.append(item)
        all_items = deduped

        await stage_msg.edit(embed=embed(
            title="Stage 1/4 -- Feeds polled",
            desc=f"Collected **{len(all_items)}** items from {len(set(i.get('feed_id', '') for i in all_items))} sources",
            color=SUCCESS_COLOR,
        ))

        # Stage 2: Qwen worm
        stage_msg = await thread.send(embed=embed(
            title="Stage 2/4 -- Qwen 9B classifying",
            desc=f"Local AI sorting {len(all_items)} items by relevance...",
            color=BRAND_COLOR,
        ))

        scored_items = await _qwen_classify(all_items)

        await stage_msg.edit(embed=embed(
            title="Stage 2/4 -- Classification complete",
            desc=(
                f"**{len(scored_items)}** items scored 3+ (kept) / {len(all_items)} total\n"
                f"Score 5: {sum(1 for i in scored_items if i.get('relevance') == 5)} | "
                f"Score 4: {sum(1 for i in scored_items if i.get('relevance') == 4)} | "
                f"Score 3: {sum(1 for i in scored_items if i.get('relevance') == 3)}"
            ),
            color=SUCCESS_COLOR,
        ))

        if not scored_items:
            await thread.send(embed=embed(
                title="No notable items today",
                desc="Nothing scored 3+ relevance. Quiet day.",
                color=MUTED_COLOR,
            ))
            return

        # Stage 3: Claude synthesis
        stage_msg = await thread.send(embed=embed(
            title="Stage 3/4 -- Claude synthesizing",
            desc=f"Writing intelligence briefing from {len(scored_items)} items...",
            color=BRAND_COLOR,
        ))

        report_md = await _claude_synthesize(scored_items, focus)

        await stage_msg.edit(embed=embed(
            title="Stage 3/4 -- Synthesis complete",
            desc=f"Report: {len(report_md)} chars",
            color=SUCCESS_COLOR,
        ))

        # Stage 4: Deliver
        stage_msg = await thread.send(embed=embed(
            title="Stage 4/4 -- Delivering",
            desc="Formatting report" + (" + generating PDF + emailing" if send_email else "") + "...",
            color=BRAND_COLOR,
        ))

        # Post to Discord (chunked for 4096 limit)
        chunks = []
        current = ""
        for line in report_md.split("\n"):
            if len(current) + len(line) + 1 > 3900:
                chunks.append(current)
                current = line
            else:
                current += "\n" + line if current else line
        if current:
            chunks.append(current)

        for i, chunk in enumerate(chunks):
            chunk_color = BRAND_COLOR if i == 0 else MUTED_COLOR
            chunk_title = f"Intelligence Briefing -- {datetime.now().strftime('%Y-%m-%d')}" if i == 0 else ""
            await thread.send(embed=embed(title=chunk_title, desc=chunk, color=chunk_color))

        # Email if requested
        if send_email:
            try:
                import smtplib
                from email.mime.text import MIMEText
                from email.mime.multipart import MIMEMultipart
                from email.mime.base import MIMEBase
                from email import encoders

                app_pw_file = Path.home() / ".secrets" / "email_app_password.txt"
                email_addr = "shotgunsamm6@gmail.com"
                password = app_pw_file.read_text().strip()

                n_sources = len(set(i.get("feed_id", "") for i in scored_items))
                newsletter_html = _build_newsletter_html(report_md, focus, len(all_items), n_sources)

                pdf_path = await _generate_pdf(
                    report_md,
                    f"Daily Briefing - {datetime.now().strftime('%Y-%m-%d')}",
                    len(all_items), n_sources, scored_items=scored_items,
                )

                subject = f"The Wire - {datetime.now().strftime('%Y-%m-%d')} ({focus})"
                msg = MIMEMultipart("mixed")
                msg["From"] = email_addr
                msg["To"] = email_addr
                msg["Subject"] = subject
                msg.attach(MIMEText(newsletter_html, "html", "utf-8"))

                if pdf_path and pdf_path.exists():
                    part = MIMEBase("application", "octet-stream")
                    part.set_payload(pdf_path.read_bytes())
                    encoders.encode_base64(part)
                    part.add_header("Content-Disposition", f"attachment; filename={pdf_path.name}")
                    msg.attach(part)

                import tempfile
                md_tmp = Path(tempfile.gettempdir()) / f"briefing_{datetime.now().strftime('%Y%m%d')}.md"
                md_tmp.write_text(report_md, encoding="utf-8")
                md_part = MIMEBase("application", "octet-stream")
                md_part.set_payload(md_tmp.read_bytes())
                encoders.encode_base64(md_part)
                md_part.add_header("Content-Disposition", f"attachment; filename={md_tmp.name}")
                msg.attach(md_part)

                def _send():
                    with smtplib.SMTP("smtp.gmail.com", 587) as s:
                        s.ehlo()
                        s.starttls()
                        s.ehlo()
                        s.login(email_addr, password)
                        s.sendmail(email_addr, email_addr, msg.as_string())

                await asyncio.to_thread(_send)

                await stage_msg.edit(embed=embed(
                    title="Stage 4/4 -- Delivered",
                    desc="Posted to Discord + emailed to inbox" + (" with PDF" if pdf_path else ""),
                    color=SUCCESS_COLOR,
                ))
            except Exception:
                await stage_msg.edit(embed=embed(
                    title="Stage 4/4 -- Partial delivery",
                    desc="Posted to Discord. Email module not available.",
                    color=WARNING_COLOR,
                ))
        else:
            await stage_msg.edit(embed=embed(
                title="Stage 4/4 -- Delivered",
                desc="Posted to Discord. Add `email` to also send to inbox.",
                color=SUCCESS_COLOR,
            ))

        # Mark PSK items as reported
        try:
            from app.intel.feeds import mark_reported
            psk_ids = [i["id"] for i in psk_items if i.get("relevance", 0) >= 3]
            if psk_ids:
                mark_reported(psk_ids)
        except Exception:
            pass

    # ── !rumors ──────────────────────────────────────────────────────

    @bot_ref.command(name="rumors")
    async def cmd_rumors(ctx, ticker: str = None):
        """Check a ticker for deal rumors, M&A whispers, and insider signals."""
        if not ticker:
            await ctx.send(embed=embed(
                desc="**Usage:** `!rumors IREN` -- Check for deal rumors and insider signals",
                color=MUTED_COLOR,
            ))
            return

        ticker = re.sub(r'[^A-Za-z0-9.]', '', ticker).upper()[:10]
        if not ticker:
            await ctx.send(embed=embed(desc="Invalid ticker", color=DANGER_COLOR))
            return

        loading = await ctx.send(embed=embed(
            title=f"\U0001f50d Scanning ${ticker}",
            desc="Scraping X for rumors, filtering BS, checking corroboration...",
            color=BRAND_COLOR,
        ))

        try:
            from src.social import get_cashtag_tweets
            from src.rumor_detector import analyze_rumors
            from src.social_intel import generate_intelligence_brief

            raw = await get_cashtag_tweets(ticker, 25)
            if raw.get("error"):
                await loading.edit(embed=embed(
                    title=f"${ticker} -- Error",
                    desc=f"Failed to fetch tweets: {raw['error']}",
                    color=DANGER_COLOR,
                ))
                return

            result = analyze_rumors(ticker, raw)
            intel = generate_intelligence_brief(ticker, raw)

            if result.get("rumors_detected"):
                # Use the detailed embed with BS analysis
                rumor_e = _format_detailed_rumor_embed(ticker, result["rumors"], result)
                await loading.edit(embed=rumor_e)
            else:
                bs = result.get("bs_summary", {})
                await loading.edit(embed=embed(
                    title=f"\U0001f50d ${ticker} -- No Rumors Detected",
                    desc=(
                        f"Scanned **{bs.get('total_analyzed', 0)}** tweets, "
                        f"no deal rumors or insider signals found.\n\n"
                        f"Source quality: "
                        f"{bs.get('medium_credibility', 0) + bs.get('high_credibility', 0) + bs.get('institutional', 0)} "
                        f"credible / {bs.get('suspect', 0)} suspect / {bs.get('total_analyzed', 0)} total"
                    ),
                    color=MUTED_COLOR,
                ))

            # Send intel as follow-up (detailed version)
            intel_e = _format_detailed_intel_embed(ticker, intel)
            await ctx.send(embed=intel_e)

        except Exception as ex:
            await loading.edit(embed=embed(
                title=f"${ticker} -- Error",
                desc=str(ex)[:200],
                color=DANGER_COLOR,
            ))

    # ── !price (NEW) ─────────────────────────────────────────────────

    @bot_ref.command(name="price")
    async def cmd_price(ctx, ticker: str = None, target: str = None):
        """Set a price alert. Usage: !price NVDA 130"""
        if not ticker or not target:
            await ctx.send(embed=embed(
                desc=(
                    "**Usage:** `!price NVDA 130` -- alert when NVDA hits $130\n\n"
                    "Automatically detects whether you want above or below based on current price."
                ),
                color=MUTED_COLOR,
            ))
            return

        ticker = ticker.upper().strip()
        try:
            target_price = float(target.replace("$", ""))
        except ValueError:
            await ctx.send(embed=embed(desc=f"Invalid price: {target}", color=DANGER_COLOR))
            return

        # Fetch current price to determine direction
        try:
            import yfinance as _yf
            stock = _yf.Ticker(ticker)
            info = await asyncio.to_thread(lambda: stock.info)
            current_price = info.get("regularMarketPrice", info.get("currentPrice", 0))
            if not current_price:
                await ctx.send(embed=embed(desc=f"Could not fetch current price for {ticker}", color=DANGER_COLOR))
                return
        except Exception as ex:
            await ctx.send(embed=embed(desc=f"Error fetching price: {ex}", color=DANGER_COLOR))
            return

        # Determine direction
        direction = "above" if target_price > current_price else "below"

        # Save the alert
        alerts = load_price_alerts()
        user_key = str(ctx.author.id)
        if user_key not in alerts:
            alerts[user_key] = []

        alerts[user_key].append({
            "symbol": ticker,
            "target": target_price,
            "direction": direction,
            "created": datetime.utcnow().isoformat(),
        })
        save_price_alerts(alerts)

        # Confirmation
        dir_word = "rises above" if direction == "above" else "drops below"
        dir_emoji = "\U0001f4c8" if direction == "above" else "\U0001f4c9"
        e = embed(
            title="\U0001f3af  Price Alert Set",
            desc=(
                f"{dir_emoji} You'll be notified when **${ticker}** {dir_word} **${target_price:.2f}**\n\n"
                f"Current price: **${current_price:.2f}**\n"
                f"Distance: **{abs(target_price - current_price):.2f}** "
                f"({abs(target_price - current_price) / current_price * 100:.1f}%)"
            ),
            color=SUCCESS_COLOR,
        )
        await ctx.send(embed=e)

    # ── !hitrate ──────────────────────────────────────────────────

    @bot_ref.command(name="hitrate")
    async def cmd_hitrate(ctx, alert_type: str = ""):
        """Show alert accuracy stats. Usage: !hitrate [type]"""
        from src.alerts.hit_tracker import get_hit_rate

        stats = get_hit_rate(alert_type=alert_type or None, days=30)

        if not stats['sufficient_data']:
            e = embed(
                title="Alert Hit Rate",
                desc=f"Need more data — {stats['resolved']} resolved out of {stats['total_alerts']} alerts. (Need 15+)",
                color=MUTED_COLOR,
            )
            await ctx.send(embed=e)
            return

        acc_1h = stats['accuracy_1h']
        acc_4h = stats['accuracy_4h']
        acc_1d = stats['accuracy_1d']

        e = embed(
            title=f"Alert Hit Rate — {'All Types' if not alert_type else alert_type}",
            desc=f"Last 30 days | {stats['resolved']} resolved alerts | {stats['pending']} pending",
            color=BRAND_COLOR,
        )
        e.add_field(
            name="1 Hour",
            value=f"**{acc_1h['rate']:.0%}** ({acc_1h['correct']}W / {acc_1h['wrong']}L / {acc_1h['flat']}F)",
            inline=True,
        )
        e.add_field(
            name="4 Hour",
            value=f"**{acc_4h['rate']:.0%}** ({acc_4h['correct']}W / {acc_4h['wrong']}L / {acc_4h['flat']}F)",
            inline=True,
        )
        e.add_field(
            name="1 Day",
            value=f"**{acc_1d['rate']:.0%}** ({acc_1d['correct']}W / {acc_1d['wrong']}L / {acc_1d['flat']}F)",
            inline=True,
        )

        # Per-type breakdown
        by_type = stats.get('by_type', {})
        if by_type:
            lines = []
            for t, data in sorted(by_type.items(), key=lambda x: x[1].get('rate_1d', 0), reverse=True):
                rate = data.get('rate_1d', 0)
                total = data.get('total', 0)
                lines.append(f"`{t}` — **{rate:.0%}** ({total} alerts)")
            if lines:
                e.add_field(name="By Type (1D)", value='\n'.join(lines[:6]), inline=False)

        await ctx.send(embed=e)

    # ── !signals ─────────────────────────────────────────────────

    @bot_ref.command(name="signals")
    async def cmd_signals(ctx):
        """Manually trigger Wave14 daily signal generation. Usage: !signals"""
        e = embed(desc="Generating Wave14 signals... (this takes 2-4 minutes)", color=BRAND_COLOR)
        msg = await ctx.send(embed=e)

        try:
            await feeds.deliver_daily_signals()

            # Also resolve any pending outcomes
            from src.tracking import fill_ensemble_outcomes
            filled = await asyncio.to_thread(fill_ensemble_outcomes)

            result_text = "Signal generation complete."
            if filled:
                result_text += f" Resolved {filled} pending outcomes."
            e = embed(desc=result_text, color=SUCCESS_COLOR)
            await msg.edit(embed=e)
        except Exception as ex:
            e = embed(desc=f"Signal generation failed: {ex}", color=DANGER_COLOR)
            await msg.edit(embed=e)

    # ── !scoreboard ──────────────────────────────────────────────

    @bot_ref.command(name="scoreboard")
    async def cmd_scoreboard(ctx):
        """Show weekly signal performance scoreboard. Usage: !scoreboard"""
        try:
            from src.tracking import get_weekly_stats
            from src.discord.formatters import format_weekly_scoreboard
            stats = await asyncio.to_thread(get_weekly_stats)

            if stats.get('total', 0) == 0:
                e = embed(
                    desc="No resolved signals this week. Predictions take 21 trading days to resolve.",
                    color=MUTED_COLOR,
                )
                await ctx.send(embed=e)
                return

            scoreboard = format_weekly_scoreboard(stats)
            await ctx.send(embed=scoreboard)
        except Exception as ex:
            e = embed(desc=f"Scoreboard error: {ex}", color=DANGER_COLOR)
            await ctx.send(embed=e)

    # ── !session ──────────────────────────────────────────────────

    @bot_ref.command(name="session")
    async def cmd_session(ctx, action: str = ""):
        """Show current session monitor status. Usage: !session [summary|history]"""
        import httpx

        base = os.environ.get("RAVEN_API_URL", "http://localhost:8765")

        if action == "summary":
            try:
                async with httpx.AsyncClient(timeout=10) as client:
                    resp = await client.get(f"{base}/api/session/summary")
                    data = resp.json()
            except Exception as ex:
                await ctx.send(embed=embed(title="Session Summary", desc=f"Error: {ex}", color=DANGER_COLOR))
                return

            signals = data.get("signals", [])
            signal_lines = []
            for sig in signals[:5]:
                signal_lines.append(
                    f"`{sig['time']}` {sig['direction']} {sig['aligned']}/5 — score {sig['score']:.1f} @ ${sig['price']:.2f}"
                )

            e = embed(
                title=f"Session Summary — {data.get('date', 'today')}",
                desc=(
                    f"Signals fired: **{data.get('signals_fired', 0)}**\n"
                    f"VPIN spikes: {data.get('vpin_spikes', 0)} | "
                    f"Regime shifts: {data.get('regime_shifts', 0)}\n\n"
                    + ('\n'.join(signal_lines) if signal_lines else 'No signals fired today.')
                ),
                color=BRAND_COLOR,
            )
            await ctx.send(embed=e)
            return

        if action == "history":
            try:
                async with httpx.AsyncClient(timeout=10) as client:
                    resp = await client.get(f"{base}/api/session/history")
                    data = resp.json()
            except Exception as ex:
                await ctx.send(embed=embed(title="Session History", desc=f"Error: {ex}", color=DANGER_COLOR))
                return

            events = data.get("events", [])
            if not events:
                await ctx.send(embed=embed(title="Session History", desc="No events today.", color=MUTED_COLOR))
                return

            lines = []
            for ev in events[-10:]:
                ts = ev.get('timestamp', '')
                if 'T' in ts:
                    ts = ts.split('T')[1][:5]
                lines.append(f"`{ts}` **{ev['type']}** — {ev['detail']}")

            e = embed(
                title="Session History (last 10)",
                desc='\n'.join(lines),
                color=BRAND_COLOR,
            )
            await ctx.send(embed=e)
            return

        # Default: current status
        try:
            async with httpx.AsyncClient(timeout=10) as client:
                resp = await client.get(f"{base}/api/session/status")
                data = resp.json()
        except Exception as ex:
            await ctx.send(embed=embed(title="Session Status", desc=f"Error: {ex}", color=DANGER_COLOR))
            return

        if data.get('status') == 'no_active_session':
            await ctx.send(embed=embed(
                title=f"Session: {data.get('phase_label', '?')}",
                desc=data.get('phase_description', 'No active session.'),
                color=MUTED_COLOR,
            ))
            return

        conf = data.get('confluence', {})
        regime = data.get('regime', {})
        risk = data.get('risk', {})

        # Confluence dots as text
        aligned = conf.get('aligned', 0)
        total = conf.get('total', 5)
        dots = '\u25CF' * aligned + '\u25CB' * (total - aligned)

        e = embed(
            title=f"Session: {data.get('phase_label', '?')} ({data.get('minutes_remaining', 0)}m left)",
            desc=(
                f"**Market:** {'Stable' if regime.get('gex') == 'POSITIVE' else 'Volatile'} | Fear {regime.get('vix', 0):.1f} | "
                f"Gap {regime.get('gap_pct', 0):+.1f}%\n\n"
                f"**Confluence:** {dots}  {aligned}/{total} {conf.get('direction', 'NEUTRAL')}\n"
            ),
            color={"BULLISH": SUCCESS_COLOR, "BEARISH": DANGER_COLOR}.get(conf.get('direction', ''), MUTED_COLOR),
        )

        # Category breakdown
        cats = conf.get('categories', [])
        if cats:
            cat_lines = []
            for cat in cats:
                mark = '\u2713' if cat['aligned'] else '\u25CB'
                cat_lines.append(f"{mark} **{cat['name']}** — {cat['narrative']}")
            e.add_field(name="Categories", value='\n'.join(cat_lines), inline=False)

        e.add_field(
            name="Signal",
            value=f"Score: **{data.get('signal_score', 5):.1f}**/10 {data.get('signal_direction', 'NEUTRAL')}",
            inline=True,
        )
        danger_emoji = " \u26a0\ufe0f DANGER"
        e.add_field(
            name="Risk",
            value=f"VPIN: **{risk.get('vpin', 0):.2f}**{danger_emoji if risk.get('vpin_danger') else ''} | "
                  f"Dark Pool: {'ACTIVE' if risk.get('dark_pool_alert') else 'Clear'}",
            inline=True,
        )

        # Trade plan if present
        tp = data.get('trade_plan')
        if tp:
            e.add_field(
                name="Trade Plan",
                value=(
                    f"{tp['direction']} @ ${tp['entry']:.2f}\n"
                    f"Stop ${tp['stop']:.2f} | Target ${tp['target']:.2f}\n"
                    f"Size: {tp['suggested_shares']} shares at 1% risk"
                ),
                inline=False,
            )

        await ctx.send(embed=e)

    # ── !feedback ─────────────────────────────────────────────────

    @bot_ref.command(name="feedback")
    async def cmd_feedback(ctx, action: str = "", *, args: str = ""):
        """Submit bug reports and suggestions, manage feedback.

        !feedback bug "title" "description"     — report a bug
        !feedback suggest "title" "description"  — suggest a feature
        !feedback list                          — show open items
        !feedback ack N                         — acknowledge item #N
        !feedback resolve N                     — mark item #N done
        !feedback wontfix N                     — mark item #N wont-fix
        """
        from src.discord.guild_authz import (
            feedback_action_allowed,
            feedback_list_scope,
        )
        from src.feedback import get_feedback_db

        if not action:
            await ctx.send(embed=embed(
                title="Feedback Commands",
                desc=(
                    "**Submit:**\n"
                    '`!feedback bug "title" "description"` \u2014 Report a bug\n'
                    '`!feedback suggest "title" "description"` \u2014 Suggest a feature\n\n'
                    "**Manage (owner):**\n"
                    "`!feedback list` \u2014 Show open items (yours only unless owner)\n"
                    "`!feedback ack N` \u2014 Acknowledge item #N\n"
                    "`!feedback resolve N` \u2014 Mark done\n"
                    "`!feedback wontfix N` \u2014 Mark won't fix"
                ),
                color=BRAND_COLOR,
            ))
            return

        db = get_feedback_db()
        is_owner = await _is_guild_owner(ctx)
        action_l = (action or "").strip().lower()

        # ── Submit bug or suggestion ──
        if action_l in ("bug", "suggest", "suggestion", "other"):
            fb_type = "suggestion" if action_l in ("suggest", "suggestion") else action_l
            # Parse title and description from quoted args
            parts = re.findall(r'"([^"]*)"', args)
            if len(parts) >= 2:
                title, description = parts[0], parts[1]
            elif len(parts) == 1:
                title, description = parts[0], parts[0]
            elif args.strip():
                title = args.strip()[:200]
                description = args.strip()
            else:
                await ctx.send(embed=embed(
                    desc=f'**Usage:** `!feedback {action} "title" "description"`',
                    color=MUTED_COLOR,
                ))
                return

            # Rate limit
            user_id = str(ctx.author.id)
            if db.count_recent(user_id) >= 5:
                await ctx.send(embed=embed(
                    desc="Rate limited \u2014 max 5 submissions per hour.",
                    color=DANGER_COLOR,
                ))
                return

            try:
                item = db.create(user_id, ctx.author.display_name, fb_type, title, description)
            except ValueError as ex:
                await ctx.send(embed=embed(desc=f"Error: {ex}", color=DANGER_COLOR))
                return

            # Confirm to user
            type_emoji = {
                "bug": "\U0001f41b", "suggestion": "\U0001f4a1", "other": "\U0001f4ac",
            }.get(fb_type, "\U0001f4ac")
            e = embed(
                title=f"{type_emoji}  #{item['id']} \u2014 {item['title']}",
                desc=f"**Type:** {fb_type.title()}\n**Status:** Open\n\nThank you for your feedback!",
                color=SUCCESS_COLOR,
            )
            if fb_type == "bug":
                e.add_field(
                    name="\U0001f916 Auto-Fix Agent",
                    value="A diagnostic agent will investigate this bug and email the results.",
                    inline=False,
                )
            await ctx.send(embed=e)

            # Notify #user-feedback channel
            from . import feeds
            await feeds.deliver_feedback(item)

            # Spawn bugfix agent for bugs.
            # SECURITY: spawn_bugfix_agent launches an autonomous Claude Code
            # subprocess at the repo root on attacker-controllable text — this is
            # the same RCE surface the web tier (server.py) gates. Mirror that
            # gate here: only spawn when ENABLE_BUGFIX_AGENT is opted-in AND the
            # invoking user is the bot owner. Otherwise the feedback is still
            # stored (above) and acknowledged; we just don't spawn the agent.
            if fb_type == "bug":
                bugfix_enabled = os.getenv("ENABLE_BUGFIX_AGENT", "0").lower() in ("1", "true", "yes")
                is_admin = await _is_bugfix_authorized(ctx)
                if bugfix_enabled and is_admin:
                    try:
                        from src.bugfix_agent import spawn_bugfix_agent
                        asyncio.create_task(spawn_bugfix_agent(
                            feedback_id=item["id"],
                            title=item["title"],
                            description=item["description"],
                            username=ctx.author.display_name,
                        ))
                    except ImportError:
                        pass

        # ── List feedback ──
        elif action_l == "list":
            # Non-owners only see their own items; owners see all open.
            if feedback_list_scope(is_owner=is_owner) == "all":
                items = db.list_open(limit=10)
            else:
                items = [
                    i
                    for i in db.list_by_user(str(ctx.author.id), limit=20)
                    if i.get("status") not in ("done", "wont-fix")
                ][:10]
            if not items:
                await ctx.send(embed=embed(desc="No open feedback items.", color=MUTED_COLOR))
                return

            lines = []
            status_emoji = {
                "open": "\u26aa", "acknowledged": "\U0001f535",
                "investigating": "\U0001f7e1", "auto-fixed": "\U0001f7e2",
                "needs-human": "\U0001f7e0", "done": "\u2705", "wont-fix": "\u274c",
            }
            type_emoji = {
                "bug": "\U0001f41b", "suggestion": "\U0001f4a1", "other": "\U0001f4ac",
            }
            for item in items:
                se = status_emoji.get(item["status"], "\u26aa")
                te = type_emoji.get(item["type"], "\U0001f4ac")
                lines.append(
                    f"{se} {te} **#{item['id']}** \u2014 {item['title'][:60]}\n"
                    f"\u3000by {item['username']} \u2022 {item['status']}"
                )

            e = embed(
                title=f"\U0001f4cb  Open Feedback ({len(items)} items)",
                desc="\n\n".join(lines),
                color=BRAND_COLOR,
            )
            await ctx.send(embed=e)

        # ── Status updates (ack, resolve, wontfix) — owner only ──
        elif action_l in (
            "ack",
            "acknowledge",
            "resolve",
            "done",
            "wontfix",
            "wont-fix",
            "investigating",
        ):
            if not feedback_action_allowed(action_l, is_owner=is_owner):
                await ctx.send(embed=embed(
                    desc="Owner only: feedback status changes require bot owner.",
                    color=DANGER_COLOR,
                ))
                return
            status_map = {
                "ack": "acknowledged", "acknowledge": "acknowledged",
                "resolve": "done", "done": "done",
                "wontfix": "wont-fix", "wont-fix": "wont-fix",
                "investigating": "investigating",
            }
            new_status = status_map.get(action_l, "acknowledged")

            try:
                fid = int(args.strip().split()[0])
            except (ValueError, IndexError):
                await ctx.send(embed=embed(desc=f"**Usage:** `!feedback {action} N`", color=MUTED_COLOR))
                return

            item = db.update_status(fid, new_status)
            if not item:
                await ctx.send(embed=embed(desc=f"Feedback #{fid} not found.", color=DANGER_COLOR))
                return

            se = {
                "acknowledged": "\U0001f535", "done": "\u2705",
                "wont-fix": "\u274c", "investigating": "\U0001f7e1",
            }.get(new_status, "\u26aa")

            await ctx.send(embed=embed(
                title=f"{se}  #{fid} \u2192 {new_status}",
                desc=f"**{item['title']}**\nStatus updated.",
                color=SUCCESS_COLOR,
            ))

        else:
            await ctx.send(embed=embed(
                desc="Unknown action. Use `!feedback` for help.",
                color=MUTED_COLOR,
            ))

    # ── !finbot (scanner commands) ────────────────────────────────────

    @bot_ref.command(name="finbot")
    async def cmd_raven(ctx, action: str = "", *, args: str = ""):
        """Scanner watchlist & daily scan commands.

        !finbot help          -- show scanner commands
        !finbot scan          -- run scanner on solo_picks watchlist
        !finbot scan <list>   -- run scanner on a named watchlist
        !finbot watchlist     -- show current watchlist
        !finbot add TICK1 TICK2  -- add tickers to solo_picks
        !finbot remove TICK1  -- remove ticker from solo_picks
        !finbot lists         -- show all named watchlists
        """
        import yaml
        from .config import WATCHLISTS_FILE, SCREENER_SCRIPT

        def _load_watchlists():
            if not WATCHLISTS_FILE.exists():
                return {}
            with open(WATCHLISTS_FILE) as f:
                return yaml.safe_load(f) or {}

        def _save_watchlists(data):
            with open(WATCHLISTS_FILE, 'w') as f:
                yaml.dump(data, f, default_flow_style=False)

        action = action.lower()

        # ── !finbot help ──
        if not action or action == "help":
            e = embed(
                title="Raven Scanner",
                desc=(
                    "Quantitative scanner with backtested edge detection.\n"
                    "Runs 11 screens across your watchlist, validates each "
                    "setup against 3 years of history, and separates real "
                    "edges from traps.\n"
                ),
                color=BRAND_COLOR,
            )
            e.add_field(
                name="Scanning",
                value=(
                    "`!finbot scan` -- scan solo_picks (default)\n"
                    "`!finbot scan <list>` -- scan a named watchlist\n"
                    "`!finbot discover` -- full market scan (3,600+ stocks), find new spec names"
                ),
                inline=False,
            )
            e.add_field(
                name="Watchlist",
                value=(
                    "`!finbot watchlist` -- show tickers\n"
                    "`!finbot add IONQ BBAI` -- add tickers\n"
                    "`!finbot remove LAES` -- remove tickers\n"
                    "`!finbot lists` -- all named watchlists"
                ),
                inline=False,
            )
            e.add_field(
                name="Learn & Track Record",
                value=(
                    "`!finbot strategy` -- how Base-Watch-Break works\n"
                    "`!finbot setups` -- what each screen detects\n"
                    "`!finbot stats` -- system track record (Sharpe, DD, SPY corr)\n"
                    "`!finbot status` -- scan schedule & last run"
                ),
                inline=False,
            )
            e.set_footer(text=f"Daily auto-scan at 9:30 AM ET in #scanner-alerts \u2022 {BOT_FOOTER}")
            await ctx.send(embed=e)
            return

        # ── !finbot strategy ──
        if action == "strategy":
            e = embed(
                title="Base-Watch-Break Strategy",
                desc=(
                    "A two-phase system for spec/high-risk stocks. "
                    "Backtested across 3 years of data on 120+ tickers."
                ),
                color=BRAND_COLOR,
            )
            e.add_field(
                name="Phase 1: Watch the Base",
                value=(
                    "The scanner identifies **basing** stocks: beaten down "
                    "(RSI 35-50), MACD flipping bullish, down >10% on the month, "
                    "but posting a green day. These are coiling.\n\n"
                    "**Do not buy the base.** Backtest data shows basing entries on "
                    "spec names have mixed results. The base tells you the stock is "
                    "compressing energy. Put it on the watchlist."
                ),
                inline=False,
            )
            e.add_field(
                name="Phase 2: Buy the Break",
                value=(
                    "When a basing candidate fires a **breakout** signal "
                    "(MACD cross + volume spike >1.5x + RSI >55 + green candle), "
                    "that's the entry.\n\n"
                    "Breakout entries on this watchlist show **65-77% hit rates** "
                    "on 10-day forward returns with profit factors of 2-17x."
                ),
                inline=False,
            )
            e.add_field(
                name="What to Avoid",
                value=(
                    "**Oversold buys on spec names are traps.** "
                    "Example: LAES has a 25% 20-day hit rate from oversold "
                    "across 91 instances. These stocks trend, they don't "
                    "mean-revert.\n\n"
                    "**Chasing breakouts that already moved 15%+.** "
                    "The backtest measures from the signal's close price. "
                    "Buying the next morning after a gap erodes the edge."
                ),
                inline=False,
            )
            e.set_footer(text=BOT_FOOTER)
            await ctx.send(embed=e)
            return

        # ── !finbot setups ──
        if action == "setups":
            e = embed(
                title="Scanner Screens (11 total)",
                desc="Each screen filters for a specific technical condition.",
                color=BRAND_COLOR,
            )
            e.add_field(
                name="\U0001f4e6  Basing",
                value="RSI 35-50, MACD flipping bullish, down >10% monthly, green today. **Watch, don't buy.**",
                inline=False,
            )
            e.add_field(
                name="\U0001f680  Breakout",
                value="MACD bullish cross + relative volume >1.5x + RSI >55 + positive change. **Entry signal.**",
                inline=False,
            )
            e.add_field(
                name="\u26a1  Momentum Shift",
                value="MACD crossing zero from below + RSI crossing 50 + above-avg volume. Trend change starting.",
                inline=False,
            )
            e.add_field(
                name="\U0001f3af  Qullamaggie",
                value="Perfect MA stack (EMA10 > 20 > 50), 3M performance >50%, price near EMA10. Mark Minervini / Qullamaggie pattern.",
                inline=False,
            )
            e.add_field(
                name="\U0001f534  Oversold / \U0001f7e2 Overbought",
                value="RSI <30 (oversold) or >70 (overbought). **Oversold on spec = usually a trap.** Overbought = potential fade.",
                inline=False,
            )
            e.add_field(
                name="\U0001f4ca  Big Movers",
                value="Change >5% (gainer) or <-5% (loser) on high volume. News-driven, investigate the catalyst.",
                inline=False,
            )
            e.add_field(
                name="\U0001f300  Coiling / \U0001f4e5 Accumulation / \U0001f504 Reversal / \U0001f4c9 Pullback",
                value=(
                    "Coiling: low vol + bullish MACD + above EMA50.\n"
                    "Accumulation: volume spike + stable price.\n"
                    "Reversal: extreme RSI (<25) + 2x volume.\n"
                    "Pullback: momentum stock pulling back to 50-day MA."
                ),
                inline=False,
            )
            e.set_footer(text=BOT_FOOTER)
            await ctx.send(embed=e)
            return

        # ── !finbot status ──
        if action == "status":
            import json
            from .config import DATA_DIR
            e = embed(title="Scanner Status", color=BRAND_COLOR)

            # Check last scan
            scan_file = DATA_DIR / "scanner_daily_latest.json"
            if scan_file.exists():
                try:
                    with open(scan_file) as f:
                        last = json.load(f)
                    ts = last.get("timestamp", "unknown")
                    total = last.get("data", {}).get("total_flagged", 0)
                    e.add_field(
                        name="Last Daily Scan",
                        value=f"{ts}\n{total} flags found",
                        inline=False,
                    )
                except Exception:
                    e.add_field(name="Last Daily Scan", value="Error reading last scan", inline=False)
            else:
                e.add_field(name="Last Daily Scan", value="No scan run yet", inline=False)

            # Watchlist stats
            wl = _load_watchlists()
            wl_lines = [f"`{name}`: {len(tickers)} tickers" for name, tickers in wl.items()]
            e.add_field(name="Watchlists", value="\n".join(wl_lines) if wl_lines else "None", inline=False)

            e.add_field(
                name="Schedule",
                value="Daily at 9:30 AM ET (weekdays) in #scanner-alerts",
                inline=False,
            )
            e.add_field(
                name="Strategy",
                value="Base-Watch-Break (see `!finbot strategy`)",
                inline=False,
            )
            e.set_footer(text=BOT_FOOTER)
            await ctx.send(embed=e)
            return

        # ── !finbot lists ──
        if action == "lists":
            wl = _load_watchlists()
            if not wl:
                await ctx.send(embed=embed(desc="No watchlists found.", color=MUTED_COLOR))
                return
            lines = [f"`{name}` -- {len(tickers)} tickers" for name, tickers in wl.items()]
            await ctx.send(embed=embed(
                title="Watchlists",
                desc="\n".join(lines),
                color=BRAND_COLOR,
            ))
            return

        # ── !finbot watchlist [name] ──
        if action == "watchlist":
            list_name = args.strip() or "solo_picks"
            wl = _load_watchlists()
            tickers = wl.get(list_name, [])
            if not tickers:
                await ctx.send(embed=embed(desc=f"Watchlist `{list_name}` not found or empty.", color=MUTED_COLOR))
                return
            # chunk into rows of 8
            chunks = [tickers[i:i+8] for i in range(0, len(tickers), 8)]
            ticker_str = "\n".join([" ".join(f"`{t}`" for t in chunk) for chunk in chunks])
            await ctx.send(embed=embed(
                title=f"Watchlist: {list_name} ({len(tickers)} tickers)",
                desc=ticker_str,
                color=BRAND_COLOR,
            ))
            return

        # ── !finbot add TICK1 TICK2 ... ──
        if action == "add":
            from src.discord.guild_authz import watchlist_mutate_allowed

            if not watchlist_mutate_allowed("add", is_owner=await _is_guild_owner(ctx)):
                await ctx.send(embed=embed(
                    desc="Owner only: watchlist changes require bot owner.",
                    color=DANGER_COLOR,
                ))
                return
            if not args.strip():
                await ctx.send(embed=embed(desc="Usage: `!finbot add AAPL NVDA TSLA`", color=MUTED_COLOR))
                return
            import re
            raw = [t.upper().strip() for t in args.split() if t.strip()]
            valid_ticker = re.compile(r'^[A-Z]{1,5}$')
            new_tickers = [t for t in raw if valid_ticker.match(t)]
            rejected = [t for t in raw if not valid_ticker.match(t)]
            if rejected:
                await ctx.send(embed=embed(
                    desc=f"Skipped invalid: {', '.join(f'`{t}`' for t in rejected[:5])}. Tickers must be 1-5 letters.",
                    color=WARNING_COLOR,
                ))
            if not new_tickers:
                return
            wl = _load_watchlists()
            current = wl.get("solo_picks", [])
            added = []
            for t in new_tickers:
                if t not in current:
                    current.append(t)
                    added.append(t)
            wl["solo_picks"] = current
            _save_watchlists(wl)
            if added:
                await ctx.send(embed=embed(
                    title="Tickers Added",
                    desc=f"Added {', '.join(f'`{t}`' for t in added)} to solo_picks.\n{len(current)} tickers total.",
                    color=SUCCESS_COLOR,
                ))
            else:
                await ctx.send(embed=embed(desc="All tickers already in watchlist.", color=MUTED_COLOR))
            return

        # ── !finbot remove TICK1 ... ──
        if action == "remove":
            from src.discord.guild_authz import watchlist_mutate_allowed

            if not watchlist_mutate_allowed("remove", is_owner=await _is_guild_owner(ctx)):
                await ctx.send(embed=embed(
                    desc="Owner only: watchlist changes require bot owner.",
                    color=DANGER_COLOR,
                ))
                return
            if not args.strip():
                await ctx.send(embed=embed(desc="Usage: `!finbot remove AAPL`", color=MUTED_COLOR))
                return
            rm_tickers = [t.upper().strip() for t in args.split() if t.strip()]
            wl = _load_watchlists()
            current = wl.get("solo_picks", [])
            removed = []
            for t in rm_tickers:
                if t in current:
                    current.remove(t)
                    removed.append(t)
            wl["solo_picks"] = current
            _save_watchlists(wl)
            if removed:
                await ctx.send(embed=embed(
                    title="Tickers Removed",
                    desc=f"Removed {', '.join(f'`{t}`' for t in removed)} from solo_picks.\n{len(current)} tickers remaining.",
                    color=WARNING_COLOR,
                ))
            else:
                await ctx.send(embed=embed(desc="None of those tickers were in the watchlist.", color=MUTED_COLOR))
            return

        # ── !finbot scan [list_name] ──
        if action == "scan":
            list_name = args.strip() or "solo_picks"
            wl = _load_watchlists()
            if list_name not in wl:
                await ctx.send(embed=embed(desc=f"Watchlist `{list_name}` not found.", color=DANGER_COLOR))
                return

            ticker_count = len(wl[list_name])
            msg = await ctx.send(embed=embed(
                desc=f"Scanning `{list_name}` ({ticker_count} tickers) across 11 screens...",
                color=BRAND_COLOR,
            ))

            # Run screener
            import json
            try:
                proc = await asyncio.create_subprocess_exec(
                    "python", str(SCREENER_SCRIPT), "--list", list_name, "--mode", "all",
                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
                    cwd=str(SCREENER_SCRIPT.parent),
                )
                stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=60)
                output = stdout.decode()
                data = json.loads(output)
            except asyncio.TimeoutError:
                await msg.edit(embed=embed(desc="Scanner timed out (30s).", color=DANGER_COLOR))
                return
            except Exception as ex:
                await msg.edit(embed=embed(desc=f"Scanner error: {ex}", color=DANGER_COLOR))
                return

            total = data.get("total_flagged", 0)

            if total == 0:
                await msg.edit(embed=embed(
                    desc=f"No setups found across {ticker_count} tickers. Markets quiet.",
                    color=MUTED_COLOR,
                ))
                return

            e = _build_scanner_embed(data, f"Raven Scanner ({list_name})")
            await msg.edit(embed=e)

            # Also post to scanner channel if available
            if feeds.scanner_channel and feeds.scanner_channel != ctx.channel:
                try:
                    await feeds.scanner_channel.send(embed=e)
                except Exception:
                    pass

            return

        # ── !finbot discover ──
        if action == "discover":
            from src.discord.guild_authz import watchlist_mutate_allowed

            if not watchlist_mutate_allowed("discover", is_owner=await _is_guild_owner(ctx)):
                await ctx.send(embed=embed(
                    desc="Owner only: discover rewrites watchlists.",
                    color=DANGER_COLOR,
                ))
                return
            import json

            msg = await ctx.send(embed=embed(
                desc="Running full market scan (3,600+ stocks)...",
                color=BRAND_COLOR,
            ))

            from .config import SCREENER_SCRIPT
            try:
                proc = await asyncio.create_subprocess_exec(
                    "python", str(SCREENER_SCRIPT), "--smallcap", "--mode", "all",
                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
                    cwd=str(SCREENER_SCRIPT.parent),
                )
                stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=60)
                data = json.loads(stdout.decode())
            except asyncio.TimeoutError:
                await msg.edit(embed=embed(desc="Market scan timed out (60s).", color=DANGER_COLOR))
                return
            except Exception as ex:
                await msg.edit(embed=embed(desc=f"Scan error: {ex}", color=DANGER_COLOR))
                return

            # Load existing watchlist
            wl = _load_watchlists()
            existing = set(wl.get("solo_picks", []))

            # Collect all flagged tickers not in solo_picks
            discoveries = {}
            for screen, stocks in data.get("results", {}).items():
                for s in stocks:
                    name = s.get("name", "")
                    if name in existing or not name:
                        continue
                    mcap = s.get("market_cap_basic", 0) or 0
                    if mcap > 30e9:
                        continue  # skip large caps
                    if name not in discoveries:
                        discoveries[name] = {
                            "price": s.get("close", 0),
                            "rsi": s.get("RSI", 0),
                            "change": s.get("change", 0),
                            "rvol": s.get("relative_volume_10d_calc", 0),
                            "mcap": mcap,
                            "desc": s.get("description", "")[:30],
                            "setups": [],
                        }
                    discoveries[name]["setups"].append(screen)

            if not discoveries:
                await msg.edit(embed=embed(
                    desc="No new spec tickers found outside your watchlist.",
                    color=MUTED_COLOR,
                ))
                return

            # Sort by number of setups (multi-hit first), then by relative volume
            sorted_disc = sorted(
                discoveries.items(),
                key=lambda x: (-len(x[1]["setups"]), -x[1]["rvol"])
            )

            # Build embeds by category
            e = embed(
                title=f"Market Discovery -- {len(discoveries)} new tickers",
                desc=(
                    f"Scanned 3,600+ stocks. Showing names not in solo_picks "
                    f"(under $30B cap).\n"
                    f"Use `!finbot add TICK1 TICK2` to add any to the watchlist."
                ),
                color=BRAND_COLOR,
            )

            # Multi-setup hits (best candidates)
            multi = [(n, d) for n, d in sorted_disc if len(d["setups"]) >= 2]
            if multi:
                lines = []
                for name, d in multi[:10]:
                    mcap_str = f"${d['mcap']/1e9:.1f}B" if d['mcap'] > 1e9 else f"${d['mcap']/1e6:.0f}M"
                    lines.append(
                        f"`{name:6s}` ${d['price']:<8.2f} {d['change']:+5.1f}% "
                        f"{mcap_str:>7s} {' + '.join(d['setups'][:3])}"
                    )
                e.add_field(
                    name=f"\U0001f3af Multi-Setup ({len(multi)})",
                    value="\n".join(lines),
                    inline=False,
                )

            # Breakouts
            breakouts = [(n, d) for n, d in sorted_disc if "breakout" in d["setups"] and len(d["setups"]) < 2]
            if breakouts:
                lines = []
                for name, d in breakouts[:8]:
                    mcap_str = f"${d['mcap']/1e9:.1f}B" if d['mcap'] > 1e9 else f"${d['mcap']/1e6:.0f}M"
                    lines.append(
                        f"`{name:6s}` ${d['price']:<8.2f} {d['change']:+5.1f}% RV:{d['rvol']:.1f}x {mcap_str}"
                    )
                e.add_field(
                    name=f"\U0001f680 Breakout ({len(breakouts)})",
                    value="\n".join(lines),
                    inline=False,
                )

            # Basing
            basing = [(n, d) for n, d in sorted_disc if "basing" in d["setups"] and len(d["setups"]) < 2]
            if basing:
                lines = []
                for name, d in basing[:8]:
                    mcap_str = f"${d['mcap']/1e9:.1f}B" if d['mcap'] > 1e9 else f"${d['mcap']/1e6:.0f}M"
                    lines.append(
                        f"`{name:6s}` ${d['price']:<8.2f} RSI:{d['rsi']:.0f} {d['change']:+5.1f}% {mcap_str}"
                    )
                e.add_field(
                    name=f"\U0001f4e6 Basing ({len(basing)})",
                    value="\n".join(lines),
                    inline=False,
                )

            # Momentum
            momentum = [(n, d) for n, d in sorted_disc if "momentum" in d["setups"] and len(d["setups"]) < 2]
            if momentum:
                lines = []
                for name, d in momentum[:8]:
                    mcap_str = f"${d['mcap']/1e9:.1f}B" if d['mcap'] > 1e9 else f"${d['mcap']/1e6:.0f}M"
                    lines.append(
                        f"`{name:6s}` ${d['price']:<8.2f} {d['change']:+5.1f}% RV:{d['rvol']:.1f}x {mcap_str}"
                    )
                e.add_field(
                    name=f"\u26a1 Momentum ({len(momentum)})",
                    value="\n".join(lines),
                    inline=False,
                )

            # Qullamaggie
            qmag = [(n, d) for n, d in sorted_disc if "qullamaggie" in d["setups"] and len(d["setups"]) < 2]
            if qmag:
                lines = []
                for name, d in qmag[:8]:
                    mcap_str = f"${d['mcap']/1e9:.1f}B" if d['mcap'] > 1e9 else f"${d['mcap']/1e6:.0f}M"
                    lines.append(
                        f"`{name:6s}` ${d['price']:<8.2f} {d['change']:+5.1f}% {mcap_str} {d['desc']}"
                    )
                e.add_field(
                    name=f"\U0001f3af Qullamaggie ({len(qmag)})",
                    value="\n".join(lines),
                    inline=False,
                )

            total_shown = len(multi) + len(breakouts) + len(basing) + len(momentum) + len(qmag)
            remaining = len(discoveries) - total_shown
            if remaining > 0:
                e.add_field(
                    name="Also flagged",
                    value=f"+{remaining} more across coiling, oversold, overbought, movers, pullback screens",
                    inline=False,
                )

            e.set_footer(text=f"!finbot add TICK to add | Filtered: <$30B cap, not in solo_picks \u2022 {BOT_FOOTER}")
            await msg.edit(embed=e)

            # Also post to scanner channel
            if feeds.scanner_channel and feeds.scanner_channel != ctx.channel:
                try:
                    await feeds.scanner_channel.send(embed=e)
                except Exception:
                    pass

            return

        # ── !finbot stats ──
        if action == "stats":
            import json
            from .config import DATA_DIR

            # Check for cached results first
            cache_file = DATA_DIR / "portfolio_backtest_latest.json"
            if cache_file.exists():
                try:
                    with open(cache_file) as f:
                        r = json.load(f)
                except Exception:
                    r = None
            else:
                r = None

            if not r:
                await ctx.send(embed=embed(
                    desc="No backtest results cached yet. Run the portfolio backtester first:\n"
                         "`PYTHONPATH=. python -u run_portfolio_backtest.py`",
                    color=MUTED_COLOR,
                ))
                return

            e = embed(
                title="Raven System Track Record",
                desc=f"{r.get('n_periods', '?')} trading periods across {len(r.get('symbols', []))} symbols",
                color=BRAND_COLOR,
            )

            # Core metrics
            sharpe = r.get('sharpe_ratio', 0)
            sortino = r.get('sortino_ratio', 0)
            calmar = r.get('calmar_ratio', 0)
            dd = r.get('max_drawdown', 0)
            ret = r.get('total_return', 0)
            hr = r.get('hit_rate', 0)
            spy_corr = r.get('spy_correlation', 0)
            spy_beta = r.get('spy_beta', 0)

            e.add_field(
                name="Performance",
                value=(
                    f"Total Return: **{ret*100:+.2f}%**\n"
                    f"Annualized: **{r.get('ann_return', 0)*100:+.1f}%**\n"
                    f"Hit Rate: **{hr:.1%}**\n"
                    f"W/L Ratio: **{r.get('win_loss_ratio', 0):.2f}**"
                ),
                inline=True,
            )
            e.add_field(
                name="Risk",
                value=(
                    f"Max Drawdown: **{dd*100:.1f}%**\n"
                    f"Ann. Volatility: **{r.get('ann_volatility', 0)*100:.1f}%**\n"
                    f"SPY Correlation: **{spy_corr:+.3f}**\n"
                    f"SPY Beta: **{spy_beta:+.2f}**"
                ),
                inline=True,
            )
            e.add_field(
                name="Ratios",
                value=(
                    f"Sharpe (net): **{sharpe:+.2f}**\n"
                    f"Sharpe (gross): **{r.get('gross_sharpe', 0):+.2f}**\n"
                    f"Sortino: **{sortino:+.2f}**\n"
                    f"Calmar: **{calmar:+.2f}**"
                ),
                inline=True,
            )

            # Cost sensitivity
            cs = r.get('cost_sensitivity', {})
            if cs:
                cs_lines = []
                for bps in ['0', '5', '10', '20', '50']:
                    if bps in cs:
                        label = "gross" if bps == "0" else f"{bps}bps"
                        cs_lines.append(f"`{label:>5s}`: {cs[bps]:+.3f}")
                if cs_lines:
                    e.add_field(
                        name="Cost Sensitivity (Sharpe at different cost levels)",
                        value="\n".join(cs_lines),
                        inline=False,
                    )

            # Top/bottom symbols
            ps = r.get('per_symbol', {})
            if ps:
                sorted_syms = sorted(ps.items(), key=lambda x: x[1].get('sharpe', 0), reverse=True)
                top = sorted_syms[:3]
                bottom = sorted_syms[-3:]
                top_lines = [f"`{s:5s}` Sharpe {d['sharpe']:+.2f}  HR {d['hr']:.0%}  Return {d['return']*100:+.1f}%" for s, d in top]
                bot_lines = [f"`{s:5s}` Sharpe {d['sharpe']:+.2f}  HR {d['hr']:.0%}  Return {d['return']*100:+.1f}%" for s, d in bottom]
                e.add_field(name="Top Performers", value="\n".join(top_lines), inline=True)
                e.add_field(name="Worst Performers", value="\n".join(bot_lines), inline=True)

            e.set_footer(text=f"h={r.get('horizon', '?')} bars | {r.get('n_trades', '?')} total flips | {BOT_FOOTER}")
            await ctx.send(embed=e)
            return

        # Unknown subcommand
        await ctx.send(embed=embed(
            desc=f"Unknown action `{action}`. Use `!finbot help`.",
            color=MUTED_COLOR,
        ))
