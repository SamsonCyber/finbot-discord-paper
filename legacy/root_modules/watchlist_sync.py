"""
Watchlist Sync — Bidirectional sync between web UI and Discord bot.

The web app stores: data/watchlists/user_{web_id}.json  → {list_name: [tickers]}
The Discord bot stores: data/discord_subscriptions.json → {ticker: [discord_ids]}

This module provides:
1. A link table mapping Discord user IDs ↔ web user IDs
2. Sync functions that push changes in either direction
3. API endpoints for linking accounts

Flow:
  - User links Discord account on web Settings page
  - !watch AAPL on Discord → also appears on web watchlist
  - Add TSLA on web dashboard → also subscribed on Discord
"""

import json
from pathlib import Path
from typing import Optional, List, Dict

DATA_DIR = Path("data")
LINK_FILE = DATA_DIR / "discord_links.json"
SUBS_FILE = DATA_DIR / "discord_subscriptions.json"
WATCHLIST_DIR = DATA_DIR / "watchlists"


def _load_links() -> Dict[str, int]:
    """Load Discord ID → web user ID mappings. Returns {discord_id_str: web_user_id}."""
    if LINK_FILE.exists():
        try:
            return json.loads(LINK_FILE.read_text())
        except Exception:
            pass
    return {}


def _save_links(links: Dict[str, int]):
    LINK_FILE.write_text(json.dumps(links, indent=2))


def _load_discord_subs() -> Dict[str, List[int]]:
    """Load Discord subscriptions. Returns {ticker: [discord_user_ids]}."""
    if SUBS_FILE.exists():
        try:
            return json.loads(SUBS_FILE.read_text())
        except Exception:
            pass
    return {}


def _save_discord_subs(subs: Dict[str, List[int]]):
    SUBS_FILE.write_text(json.dumps(subs, indent=2))


def _load_web_watchlist(web_user_id: int) -> Dict[str, List[str]]:
    """Load web watchlists for a user."""
    path = WATCHLIST_DIR / f"user_{web_user_id}.json"
    if path.exists():
        try:
            return json.loads(path.read_text())
        except Exception:
            pass
    return {"Default": ["AAPL", "NVDA", "SPY", "TSLA", "MSFT"]}


def _save_web_watchlist(web_user_id: int, watchlists: Dict[str, List[str]]):
    WATCHLIST_DIR.mkdir(exist_ok=True)
    path = WATCHLIST_DIR / f"user_{web_user_id}.json"
    path.write_text(json.dumps(watchlists, indent=2))


# ─── Account Linking ───

def link_accounts(discord_id: int, web_user_id: int):
    """Link a Discord user ID to a web user ID."""
    links = _load_links()
    links[str(discord_id)] = web_user_id
    _save_links(links)


def unlink_discord(discord_id: int):
    """Unlink a Discord account."""
    links = _load_links()
    links.pop(str(discord_id), None)
    _save_links(links)


def get_web_user_for_discord(discord_id: int) -> Optional[int]:
    """Get the web user ID linked to a Discord user, or None."""
    links = _load_links()
    return links.get(str(discord_id))


def get_discord_for_web_user(web_user_id: int) -> Optional[int]:
    """Get the Discord ID linked to a web user, or None."""
    links = _load_links()
    for did, wid in links.items():
        if wid == web_user_id:
            return int(did)
    return None


def get_all_links() -> Dict[str, int]:
    """Get all Discord ↔ web links."""
    return _load_links()


# ─── Sync: Discord → Web ───

def sync_discord_to_web(discord_id: int, tickers: List[str]):
    """
    When a Discord user updates their watchlist (!watch, !unwatch),
    sync those tickers to their linked web account's Default list.
    """
    web_user_id = get_web_user_for_discord(discord_id)
    if web_user_id is None:
        return  # not linked

    wl = _load_web_watchlist(web_user_id)
    current = set(wl.get("Default", []))
    updated = current | set(t.upper() for t in tickers)
    wl["Default"] = sorted(updated)
    _save_web_watchlist(web_user_id, wl)


def sync_discord_unwatch_to_web(discord_id: int, tickers: List[str]):
    """When a Discord user unwatches, remove from web too."""
    web_user_id = get_web_user_for_discord(discord_id)
    if web_user_id is None:
        return

    wl = _load_web_watchlist(web_user_id)
    remove = set(t.upper() for t in tickers)
    wl["Default"] = [t for t in wl.get("Default", []) if t not in remove]
    _save_web_watchlist(web_user_id, wl)


# ─── Sync: Web → Discord ───

def sync_web_to_discord(web_user_id: int, tickers: List[str]):
    """
    When a web user updates their watchlist,
    sync those tickers to their linked Discord subscriptions.
    """
    discord_id = get_discord_for_web_user(web_user_id)
    if discord_id is None:
        return  # not linked

    subs = _load_discord_subs()
    for ticker in tickers:
        t = ticker.upper()
        if t not in subs:
            subs[t] = []
        if discord_id not in subs[t]:
            subs[t].append(discord_id)
    _save_discord_subs(subs)


def sync_web_unwatch_to_discord(web_user_id: int, tickers: List[str]):
    """When a web user removes tickers, unsubscribe from Discord too."""
    discord_id = get_discord_for_web_user(web_user_id)
    if discord_id is None:
        return

    subs = _load_discord_subs()
    for ticker in tickers:
        t = ticker.upper()
        if t in subs and discord_id in subs[t]:
            subs[t].remove(discord_id)
            if not subs[t]:
                del subs[t]
    _save_discord_subs(subs)


# ─── Full Sync (merge both directions) ───

def full_sync(discord_id: int, web_user_id: int):
    """
    Merge watchlists in both directions.
    Union of Discord subscriptions + web Default list.
    """
    # Get Discord tickers for this user
    subs = _load_discord_subs()
    discord_tickers = set(t for t, users in subs.items() if discord_id in users)

    # Get web tickers
    wl = _load_web_watchlist(web_user_id)
    web_tickers = set(wl.get("Default", []))

    # Union
    all_tickers = sorted(discord_tickers | web_tickers)

    # Write to web
    wl["Default"] = all_tickers
    _save_web_watchlist(web_user_id, wl)

    # Write to Discord
    for t in all_tickers:
        if t not in subs:
            subs[t] = []
        if discord_id not in subs[t]:
            subs[t].append(discord_id)
    _save_discord_subs(subs)

    return all_tickers
