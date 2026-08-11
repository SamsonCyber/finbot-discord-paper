"""
Raven Discord Bot — Configuration & Constants

All colors, channel IDs, emoji maps, and styling in one place.
To change the look of any alert type, edit the dicts here.
"""

from pathlib import Path

# ── Token & Data ──────────────────────────────────────────────────────

def _bot_token_file() -> Path:
    try:
        from src.agent.secrets_paths import prefer_secrets_dir, resolve_secret_file

        found = resolve_secret_file("trading_bot_token.txt")
        if found:
            return found
        return prefer_secrets_dir() / "trading_bot_token.txt"
    except Exception:
        return Path.home() / ".secrets" / "trading_bot_token.txt"


BOT_TOKEN_FILE = _bot_token_file()
DATA_DIR = Path(__file__).parents[2] / "data"
DATA_DIR.mkdir(exist_ok=True)
SUBS_FILE = DATA_DIR / "discord_subscriptions.json"
PREFS_FILE = DATA_DIR / "discord_user_prefs.json"
PRICE_ALERTS_FILE = DATA_DIR / "discord_price_alerts.json"

# ── Channels ──────────────────────────────────────────────────────────

ALERT_CHANNEL_NAME = "volume-alerts"
ALERT_CHANNEL_ID = 1484905683383222315
NEWS_CHANNEL_NAME = "stock-news"
NEWS_CHANNEL_ID = 1484970855955169492
RUMOR_CHANNEL_NAME = "rumor-intel"
SCANNER_CHANNEL_NAME = "scanner-alerts"
FEEDBACK_CHANNEL_NAME = "user-feedback"

# ── Scanner ──────────────────────────────────────────────────────────

WATCHLISTS_FILE = Path.home() / ".claude" / "skills" / "watchlists.yaml"
SCREENER_SCRIPT = Path.home() / ".claude" / "skills" / "market-scanner" / "screener.py"
BACKTESTER_SCRIPT = Path.home() / ".claude" / "skills" / "market-scanner" / "backtest_setups.py"

# ── Optional remote chart-render service (TradingView capture) ────────
# Default EMPTY so PVE/CT agent runs fully self-contained (matplotlib + yfinance).
# Desktop TV capture is opt-in only:
#   export RAVEN_CHART_SERVICE_URL=http://192.168.1.247:8765
#   export RAVEN_CHART_REMOTE=1
# Never hard-require a desktop host for agentic mode.

import os as _os

CHART_SERVICE_URL = _os.environ.get("RAVEN_CHART_SERVICE_URL", "").strip()
# Explicit off even if URL set
if _os.environ.get("RAVEN_CHART_REMOTE", "auto").strip().lower() in ("0", "false", "off", "no"):
    CHART_SERVICE_URL = ""
CHART_REMOTE_ENABLED = bool(CHART_SERVICE_URL)
def _chart_token_file() -> Path:
    env = _os.environ.get("RAVEN_CHART_TOKEN_FILE", "").strip()
    if env:
        return Path(env)
    try:
        from src.agent.secrets_paths import prefer_secrets_dir, resolve_secret_file

        found = resolve_secret_file("raven_chart_token.txt")
        if found:
            return found
        return prefer_secrets_dir() / "raven_chart_token.txt"
    except Exception:
        return Path.home() / ".secrets" / "raven_chart_token.txt"


CHART_SERVICE_TOKEN_FILE = _chart_token_file()
# TV hard capture (set_symbol + layout + zoom + gate retries) often lands
# 30–90s. 12s forced matplotlib; 50s still killed slow but healthy runs.
# Default 120s — only genuine errors should fail the chart path.
CHART_SERVICE_TIMEOUT = int(_os.environ.get("RAVEN_CHART_TIMEOUT", "120"))
CHART_SERVICE_CONNECT_TIMEOUT = float(_os.environ.get("RAVEN_CHART_CONNECT_TIMEOUT", "3"))
CHART_SERVICE_TIMEFRAMES = {"1", "3", "5", "15", "30", "60", "240", "D", "W", "M"}


# ── Branding ──────────────────────────────────────────────────────────

BRAND_COLOR = 0x2563EB       # Blue
SUCCESS_COLOR = 0x059669     # Green
WARNING_COLOR = 0xD97706     # Amber
DANGER_COLOR = 0xDC2626      # Red
MUTED_COLOR = 0x6B7280       # Gray
BOT_FOOTER = "Raven \u2022 Research platform \u2022 Not financial advice"

# ── Default Symbols ───────────────────────────────────────────────────

DEFAULT_SYMBOLS = [
    "SPY", "QQQ", "AAPL", "NVDA", "TSLA",
    "MSFT", "AMZN", "META", "AMD", "GOOGL",
]

# ── Volume Alert Styling ──────────────────────────────────────────────

LEVEL_CONFIG = {
    "EXTREME": {"color": 0xDC2626, "emoji": "\U0001f6a8", "label": "EXTREME VOLUME"},
    "HIGH":    {"color": 0xFF8C00, "emoji": "\U0001f525", "label": "HIGH VOLUME"},
    "ELEVATED":{"color": 0xD97706, "emoji": "\U0001f4ca", "label": "ELEVATED VOLUME"},
}

# ── Quant Alert Styling ──────────────────────────────────────────────

QUANT_ALERT_CONFIG = {
    "VOLUME_SPIKE":     {"emoji": "\U0001f4ca", "color": 0xD97706, "label": "Volume Spike"},
    "SIGNAL_FLIP":      {"emoji": "\U0001f504", "color": 0x7C3AED, "label": "Signal Flip"},
    "VPIN_WARNING":     {"emoji": "\U0001f575\ufe0f", "color": 0xDC2626, "label": "Informed Flow"},
    "FLOW_SHIFT":       {"emoji": "\U0001f30a", "color": 0x2563EB, "label": "Flow Shift"},
    "MOMENTUM_BREAK":   {"emoji": "\u26a1", "color": 0x059669, "label": "Momentum Break"},
    "MEAN_REV_EXTREME": {"emoji": "\U0001f3af", "color": 0x0891B2, "label": "Mean Reversion"},
    "NEWS_CATALYST":    {"emoji": "\U0001f4f0", "color": 0x6366F1, "label": "News + Volume"},
    "VIX_SPIKE":        {"emoji": "\U0001f30b", "color": 0xFF4444, "label": "VIX SPIKE", "severity": "HIGH"},
    "VIX_CRASH":        {"emoji": "\U0001f7e2", "color": 0x22C55E, "label": "VIX CRUSH", "severity": "MEDIUM"},
    "VIX_CONTRARIAN":   {"emoji": "\U0001f4b0", "color": 0x22C55E, "label": "CONTRARIAN BUY", "severity": "CRITICAL"},
    "REGIME_SHIFT":     {"emoji": "\u26a1", "color": 0xC9A227, "label": "REGIME SHIFT", "severity": "HIGH"},
}

SEVERITY_COLORS = {
    "CRITICAL": 0xDC2626,
    "HIGH": 0xFF8C00,
    "MEDIUM": 0xD97706,
    "LOW": 0x6B7280,
}

DIRECTION_EMOJI = {
    "BULLISH": "\U0001f7e2",
    "BEARISH": "\U0001f534",
    "NEUTRAL": "\u26aa",
}

SENTIMENT_CONFIG = {
    "BULLISH": {"emoji": "\U0001f7e2", "color": 0x059669, "word": "Bullish"},
    "BEARISH": {"emoji": "\U0001f534", "color": 0xDC2626, "word": "Bearish"},
    "NEUTRAL": {"emoji": "\u26aa", "color": 0x6B7280, "word": "Neutral"},
}

IMPACT_EMOJI = {"HIGH": "\U0001f525", "MEDIUM": "\U0001f4cc", "LOW": "\U0001f4ce"}

FILING_COLORS = {
    "8-K": 0xDC2626, "10-Q": 0x2563EB, "10-K": 0x2563EB,
    "4": 0x7C3AED, "SC 13D": 0xFF8C00, "S-1": 0x059669,
}

FILING_EMOJI = {
    "8-K": "\U0001f6a8", "10-Q": "\U0001f4ca", "10-K": "\U0001f4cb",
    "4": "\U0001f464", "SC 13D": "\U0001f988", "SC 13G": "\U0001f3e6",
    "SCHEDULE 13G/A": "\U0001f3e6", "S-1": "\U0001f195",
    "S-3": "\U0001f4c4", "424B5": "\U0001f4b0", "DEF 14A": "\U0001f5f3\ufe0f",
}

# ── Tier Severity Filters ─────────────────────────────────────────────

TIER_MIN_SEVERITY = {
    "simple": {"HIGH", "CRITICAL", "EXTREME"},
    "normal": {"MEDIUM", "HIGH", "CRITICAL", "EXTREME"},
    "pro": {"LOW", "MEDIUM", "HIGH", "CRITICAL", "EXTREME"},
}

# ── Dedup & Sentiment Windows ─────────────────────────────────────────

NEWS_DEDUP_WINDOW = 600      # 10 minutes
NEWS_SEEN_MAX = 2000
SENTIMENT_WINDOW = 3600      # 1 hour rolling
RUMOR_SCAN_INTERVAL = 300    # 5 minutes

# ── Real-Time Scanner ─────────────────────────────────────────────────
# Continuous intraday engine (src/feeds/realtime_scanner.py). Polls the TV
# screener on a short interval during market hours, fires event-driven alerts,
# fuses flow/insider into a confluence conviction score, and routes by tier.

REALTIME_SCANNER_CONFIG = {
    "enabled": True,
    "poll_interval": 90,             # seconds between scans during RTH
    "scan_premarket": False,         # also scan the premarket session
    "scan_afterhours": False,
    "market_tz": "America/New_York",
    "session": {
        "premarket_open": "07:00", "open": "09:30",
        "close": "16:00", "afterhours_close": "20:00",
    },
    "universe_limit": 300,           # rows pulled per scan (ordered by RVOL desc)
    # ── detector thresholds (VIX regime in scanner.py scales these further) ──
    "min_dollar_volume": 5_000_000,  # liquidity floor for a real-time alert
    "rvol_spike": 3.0,               # relative_volume_10d_calc trigger
    "gap_pct": 3.0,                  # gap-and-go gap size
    "breakout_eps": 0.001,           # within 0.1% of 52w high counts as breakout
    "momentum_rsi": [55, 72],
    # ── fine-tuned composite setup thresholds (finbot-signal-indicators spec) ──
    "oversold_reclaim_rsi": [35, 52],     # #1 reclaim-bar healthy RSI band (regime-flexible)
    "oversold_reclaim_rvol": 1.5,
    "first_leg_off_low": [3.0, 15.0],     # #2 % above 52w low — be EARLY, not extended
    "first_leg_drawdown_min": 25.0,       # Perf.6M <= -this (deep base)
    "first_leg_dist52w_min": 40.0,        # OR >= this far below 52w high
    "qulla_rsi": [40, 60],                # #3 cooled-but-trending band
    "qulla_rs_pct": 90,                   # 3M RS percentile within active universe
    "qulla_ext_adr_max": 1.0,             # within 1x ADR above EMA10 (not extended)
    "episodic_gap": 8.0,                  # #4 gap size off a base
    "episodic_rvol": 3.0,
    "episodic_base_perf1m": 20.0,         # |Perf.1M| <= this = quiet base (not already run)
    "vcp_rvol": 2.0,                      # #5 volume expansion on the coil break
    "breakout52_adx": 20,                 # #6 trend-strength floor (regime-scaled to 25 in LOW VIX)
    "breakout52_rvol": 2.0,
    "squeeze_float_max": 50_000_000,      # #9 low-float fuel proxy (DTC/GEX = P4 enrichment)
    "squeeze_rvol": 3.0,
    "stealth_change_max": 2.0,            # #10 |change| under this = flat tape
    "stealth_rvol": 2.0,
    # ── chase / extension guard (KB-validated: breakout + >10% = -1.1% median, do NOT soften) ──
    "chase_change": 10.0,                 # intraday change >= this demotes breakout-family to #research
    "chase_rsi": 65,                      # RSI >= this AND close > upper-BB = exhaustion (tightened from 68)
    "extension_adr_mult": 1.0,            # close > EMA10 by > this x ADR = extended
    # ── UW flow cluster (#8 FLOW_ACCUMULATION) ──
    "flow_cluster_count": 3,              # >= this many distinct same-dir sweeps -> cluster
    "flow_cluster_premium": 1_000_000,    # OR >= this aggregate premium
    "flow_cluster_window": 14400,         # session window (4h) to accrue prints
    # ── confluence multipliers ──
    "premium_pair_mult": 1.4,             # FIRST_LEG_RECOVERY + QULLA_PULLBACK (the 100%/184 pair)
    "flow_amplifier_mult": 1.5,           # same-direction flow confirming a technical setup
    # ── dedup / cooldowns (seconds) — one (ticker, signal) per window ──
    "cooldown": {
        "RVOL_SPIKE": 3600, "BREAKOUT": 5400, "GAP_AND_GO": 7200,
        "MOMENTUM_ACCEL": 7200, "OPTIONS_FLOW": 1800, "UW_FLOW": 1800,
        "INSIDER_BUY": 86400, "CONGRESS": 86400, "DARK_POOL": 3600,
        "OVERSOLD_RECLAIM": 3600, "FIRST_LEG_RECOVERY": 7200, "QULLA_PULLBACK": 5400,
        "EPISODIC_PIVOT": 7200, "VCP_BREAKOUT": 5400, "HIGH_52W_BREAKOUT": 5400,
        "FLOW_ACCUMULATION": 1800, "SQUEEZE_SETUP": 5400, "STEALTH_ACCUMULATION": 3600,
        "default": 3600,
    },
    # ── confluence ──
    "confluence_window": 1800,       # rolling seconds to accrue signals per ticker
    "signal_weights": {
        "BREAKOUT": 1.0, "RVOL_SPIKE": 0.8, "GAP_AND_GO": 0.9,
        "MOMENTUM_ACCEL": 0.7, "OPTIONS_FLOW": 1.2, "UW_FLOW": 1.4,
        "INSIDER_BUY": 1.3, "CONGRESS": 0.6, "DARK_POOL": 0.7,
        "OVERSOLD_RECLAIM": 0.9, "FIRST_LEG_RECOVERY": 1.1, "QULLA_PULLBACK": 1.0,
        "EPISODIC_PIVOT": 1.1, "VCP_BREAKOUT": 1.0, "HIGH_52W_BREAKOUT": 1.0,
        "FLOW_ACCUMULATION": 1.4, "SQUEEZE_SETUP": 1.2, "STEALTH_ACCUMULATION": 1.0,
    },
    "bias_miss_factor": 0.4,         # conviction multiplier when a ticker fails TECH_BIAS
    "conviction_high": 1.8,          # >= -> #alerts (mention-eligible)
    "conviction_medium": 0.75,       # >= -> #watch ; below -> #research
    # ── routing (channel names; bot resolves, falls back to scanner/alert ch) ──
    "channel_high": "scanner-alerts",
    "channel_medium": "scanner-alerts",
    "channel_low": "scanner-research",
    # ── UnusualWhales Premium Discord bridge (bot-to-bot, ToS-legit) ──
    "uw_bridge_enabled": True,
    "uw_raw_channel_id": 1495592346723811388,  # #uw-flow-raw — UW Premium bot posts live flow here
    "uw_min_premium": 50_000,        # ignore UW flow prints below this $ premium
    "apply_tech_bias": True,
    # ── TEST MODE: route EVERY real-time alert privately, never @-ping anyone ──
    # Flip test_mode to False to go live (alerts split across alert/scanner/research
    # and ping subscribed users). While True, friends are never pinged or spammed.
    "test_mode": True,
    # Preferred test sink: DM the alerts straight to one user (no channel at all).
    "dm_mode": True,
    "dm_user_id": 1417603639618306098,    # Solo's Discord user ID — DM RT alerts here (no pings)
    "dm_min_route": "high",               # in test/DM mode, only DM high-conviction setups
                                          #   (PREMIUM pairs + flow-confirmed); med/low stay silent.
                                          #   Set "medium" or "low" to widen the firehose.
    # Fallback test sink if dm_mode is off / DM target unresolved: a test channel.
    "test_channel_name": "finbot-test",   # bot finds this channel by name (or creates it)
    "test_channel_id": 0,                 # optional explicit channel ID (overrides name)
}

# ── Agentic DM chat (Grok + Raven tools) ──────────────────────────────
# Private research chatbot for Solo and friends. Grok only (xAI SuperGrok
# OAuth via Hermes auth.json or XAI_API_KEY). Not a channel bot mode.

DM_CHAT_CONFIG = {
    "enabled": True,
    # Discord snowflakes allowed to DM the agent. Merge with
    # FINBOT_DM_ALLOWLIST env, ~/.secrets/finbot_dm_allowlist.txt, and owners.
    "allowed_user_ids": [
        1417603639618306098,  # Solo / wattoinvests
    ],
    # Owner IDs: skip PIN, can /kill and /unkill
    "owner_ids": [
        1417603639618306098,  # wattoinvests
    ],
    # Model: MiniMax default (FINBOT_LLM_PROVIDER=minimax). SuperGrok optional.
    "model": "MiniMax-M3",
    "max_tool_rounds": 8,
    "max_history_messages": 40,
    # deep_research pack (SEC + chart) needs headroom
    # Progressive intent walls (90/180/300/600) via timeout_for_text.
    # Do NOT pin turn_timeout_s / timeout unless you want one fixed wall for all
    # intents (that hid deep packs at 180/300s on 2026-07-24).
    # default_turn_timeout_s is the fallback when intent classify fails.
    "default_turn_timeout_s": 300,
    "turn_timeout_s": None,
    "timeout": None,
    # Soft warn before wall (fraction of effective wall). 0 disables.
    "turn_timeout_warn_frac": 0.75,
    # Progress: no immediate ping. First line only after delay or first tool.
    # Short/banter turns stay clean (typing only). Chart captures can take
    # 30–90s so we allow a few status lines once the agent starts tools.
    "progress_delay_s": 12,
    # Heartbeat while tools run (seconds). 0 = only emit on_progress events.
    "progress_heartbeat_s": 25,
    # Cap mid-turn status lines (0 = typing only, never post progress text).
    "progress_max_messages": 4,
    # Debug only: appends `_tools: foo, bar` to Discord replies. Off in prod.
    "show_tool_footer": False,
    "reply_as_embed": False,
    # False = silent drop for non-allowlisted DMs (recommended)
    "deny_message": False,
    # ── security ──
    "pin_enabled": False,          # no PIN gate; allowlist-only for friends
    "pin_ttl_hours": 72,
    # Casual stock chat: allow a real back-and-forth without tripping rate limit
    "rate_limit_per_minute": 20,
    "rate_limit_per_hour": 200,
    "max_input_chars": 3000,
    # deep_research Discord packs are multi-section
    "max_output_chunks": 8,
    "block_injection": True,
    "audit_log": True,
    # ── thesis notes + shared board (security without neutering research) ──
    # FINBOT_NOTE_RATE_PER_HOUR / FINBOT_NOTE_RATE_PER_MINUTE env override these.
    "note_rate_per_hour": 20,
    "note_rate_per_minute": 5,
    # Friend board writes: dry_run (default) | live | off. Owner always live if board on.
    # Env: FINBOT_BOARD_SYNC_FRIENDS, FINBOT_BOARD_AUTHOR_OWNER, FINBOT_BOARD_AUTHOR_FRIEND
    "board_sync_friends": "dry_run",
    "board_author_owner": "finbot",
    "board_author_friend": "finbot-friend",
    # Guild @mentions: ONLY when someone @agent in a server channel.
    # No free-for-all chat. Still requires allowlist. DMs unchanged.
    "guild_mentions_enabled": True,
    # If set, only these channel IDs accept @mentions (empty = any channel).
    # Env FINBOT_GUILD_CHANNEL_IDS=id1,id2 overrides.
    "guild_mention_channel_ids": [],
}

# ── Process mode ──────────────────────────────────────────────────────
# AGENTIC_ONLY=True: DM research agent only.
#   Off: scanners, UW bridge, daily/weekly loops, channel wiring, !commands.
# Flip to False to restore full Raven/agent (alerts + scanners + commands).
AGENTIC_ONLY = True

# Guild @agent (main chat in front of the boys) — only when mentioned.
import os as _os_gm

_gm = (_os_gm.environ.get("FINBOT_GUILD_MENTIONS") or "1").strip().lower()
DM_CHAT_CONFIG["guild_mentions_enabled"] = _gm not in ("0", "false", "off", "no")
_gch = (_os_gm.environ.get("FINBOT_GUILD_CHANNEL_IDS") or "").strip()
if _gch:
    DM_CHAT_CONFIG["guild_mention_channel_ids"] = [
        int(x.strip()) for x in _gch.split(",") if x.strip().isdigit()
    ]

# Hard-disable real-time scanner while agentic-only (belt + suspenders;
# bot.py also skips starting it when AGENTIC_ONLY is True).
if AGENTIC_ONLY:
    REALTIME_SCANNER_CONFIG["enabled"] = False
    REALTIME_SCANNER_CONFIG["uw_bridge_enabled"] = False
