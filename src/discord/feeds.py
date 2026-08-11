"""
Raven Discord Bot — Feed Delivery

Each deliver_* function takes raw data from a feed, formats it via formatters,
and sends it to the appropriate Discord channel. To wire a new feed:

1. Add a formatter in formatters.py
2. Add a deliver_* here
3. Wire it in commands.py cmd_alerts "start" section
"""

from __future__ import annotations

import asyncio
import json
import time
from datetime import datetime, timedelta
from pathlib import Path

import discord
from src.feeds.quant_engine import QuantAlert

from .config import (
    QUANT_ALERT_CONFIG,
    REALTIME_SCANNER_CONFIG,
    TIER_MIN_SEVERITY,
)
from .formatters import (
    format_bugfix_result_embed,
    format_congress_trade,
    format_earnings,
    format_economic_event,
    format_feedback_embed,
    format_filing_embed,
    format_insider_trade,
    format_institutional,
    format_news_embed,
    format_options_unusual,
    format_pead_signal,
    format_portfolio_milestone,
    format_price_alert,
    format_quant_alert,
    format_realtime_alert,
    format_signal_briefing,
    format_signal_prediction,
    format_simple_alert,
    format_volume_alert,
)
from .utils import (
    get_user_tier,
    is_news_duplicate,
    load_price_alerts,
    log_sentiment,
    save_price_alerts,
    summarize_news,
)

# ── Dedup persistence helpers ────────────────────────────────────────
# Daily loops keep a small JSON state file under data/ so repeats survive bot
# restarts. Each file stores {"<key>": {"last_posted": iso, ...}} and is
# pruned by window on load.

_DEDUP_DIR = Path("data")


def _load_dedup_file(name: str) -> dict:
    p = _DEDUP_DIR / name
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_dedup_file(name: str, state: dict) -> None:
    try:
        _DEDUP_DIR.mkdir(parents=True, exist_ok=True)
        (_DEDUP_DIR / name).write_text(
            json.dumps(state, sort_keys=True, indent=2), encoding="utf-8"
        )
    except Exception as ex:
        print(f"  dedup save failed ({name}): {ex}")


def _parse_iso(ts: str):
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", ""))
    except Exception:
        return None


# ── Shared State (set by bot.py on_ready) ─────────────────────────────
# These are set externally so feeds.py doesn't import the bot directly.

alert_channel: discord.TextChannel | None = None
news_channel: discord.TextChannel | None = None
rumor_channel: discord.TextChannel | None = None
feedback_channel: discord.TextChannel | None = None
scanner_channel: discord.TextChannel | None = None
research_channel: discord.TextChannel | None = None
test_channel: discord.TextChannel | None = None   # test_mode channel sink (no pings)
dm_target = None                                     # discord.User to DM in test_mode (no pings)
subscriptions: dict[str, list[int]] = {}
user_prefs: dict[str, dict] = {}

# Engine references (set by commands.py when !alerts start)
quant_engine = None
news_aggregator = None
realtime_scanner = None  # RealtimeScanner instance (set by bot.py on first boot)


# ── Real-Time Scanner Delivery ────────────────────────────────────────

async def deliver_realtime_alert(alert: dict):
    """Route a real-time scanner confluence alert to a channel by conviction tier.

    high   -> #alerts   (most prominent, mention-eligible)
    medium -> #scanner  (watch)
    low    -> #research (radar firehose)

    Channel handles are set by bot.py on_ready; each tier falls back to a live
    channel so an alert is never silently dropped because one channel is missing.

    TEST MODE (REALTIME_SCANNER_CONFIG["test_mode"]): every alert, regardless of
    tier, goes to a private sink and NO user is ever @-pinged. The sink is a DM to
    dm_user_id when dm_mode is on (preferred), else a single test channel — so the
    new setups can be validated live without spamming the main channels/friends.
    A discord.User supports .send() exactly like a channel, so DM routing reuses
    the same send path below.
    """
    route = alert.get("route", "low")
    cfg = REALTIME_SCANNER_CONFIG
    test_mode = bool(cfg.get("test_mode"))
    if test_mode:
        # Conviction gate: in test/DM mode only deliver setups at/above dm_min_route
        # (default "high"), so the DMs stay signal-rich instead of a firehose.
        _rank = {"low": 0, "medium": 1, "high": 2}
        if _rank.get(route, 0) < _rank.get(cfg.get("dm_min_route", "high"), 2):
            return
        # Preferred: DM the user directly (no channel involved at all).
        if cfg.get("dm_mode") and dm_target is not None:
            channel = dm_target
        elif test_channel is not None:
            channel = test_channel
        else:
            # Fail SAFE: test_mode requested but no private sink resolved -> DROP
            # rather than fall back to live channels and spam people.
            print("  realtime alert dropped: test_mode ON but no DM/test sink resolved")
            return
    elif route == "high":
        channel = alert_channel or scanner_channel or research_channel
    elif route == "medium":
        channel = scanner_channel or alert_channel or research_channel
    else:
        channel = research_channel or scanner_channel or alert_channel
    if not channel:
        return

    try:
        emb = format_realtime_alert(alert)
    except Exception as ex:
        print(f"  realtime format failed: {ex}")
        return

    # High-conviction breakouts get a 5m chart so the move is visible in context.
    chart_file = None
    if route == "high":
        try:
            import io

            from src.analysis.chart_service import fetch_chart
            res = await fetch_chart(alert["symbol"], "5")
            if res.ok:
                chart_file = discord.File(
                    io.BytesIO(res.bytes_), filename=f"{alert['symbol']}_5m.png"
                )
        except Exception as ex:
            print(f"  realtime chart fetch failed for {alert.get('symbol')}: {ex}")

    # Ping users subscribed to this ticker on bullish high-conviction events.
    # Never ping in test mode — the whole point is to not spam people.
    content = None
    if not test_mode and route == "high" and (alert.get("sentiment") or "").upper() == "BULLISH":
        subs = subscriptions.get(alert.get("symbol", ""), [])
        if subs:
            content = " ".join(f"<@{u}>" for u in subs)

    try:
        if chart_file:
            await channel.send(content=content, embed=emb, file=chart_file)
        else:
            await channel.send(content=content, embed=emb)
    except Exception as ex:
        print(f"  realtime alert send failed: {ex}")


# ── Feedback Delivery ─────────────────────────────────────────────────

async def deliver_feedback(feedback: dict):
    """Post a new feedback submission to #user-feedback."""
    if not feedback_channel:
        return
    try:
        await feedback_channel.send(embed=format_feedback_embed(feedback))
    except Exception as ex:
        print(f"  Feedback send failed: {ex}")


async def deliver_bugfix_result(result: dict):
    """Post bugfix agent result to #user-feedback."""
    if not feedback_channel:
        return
    try:
        await feedback_channel.send(embed=format_bugfix_result_embed(result))
    except Exception as ex:
        print(f"  Bugfix result send failed: {ex}")


# ── Quant Alert Delivery ──────────────────────────────────────────────

async def deliver_alert(alert):
    """Post alert to #volume-alerts with tier-appropriate formatting."""
    if not alert_channel:
        return

    # Inject VIX context into alert data
    if isinstance(alert, QuantAlert):
        try:
            vix_data = _get_cached_vix()
            if vix_data:
                alert.details['vix_current'] = vix_data.get('vix_current', 0)
                alert.details['vix_regime'] = vix_data.get('vix_regime', 'UNKNOWN')
                alert.details['vix_percentile'] = vix_data.get('vix_percentile', 0.5)
        except Exception:
            pass  # VIX data unavailable — continue without it

    if isinstance(alert, QuantAlert):
        symbol, severity = alert.symbol, alert.severity
    else:
        symbol, severity = alert.symbol, alert.level

    subscribed_users = subscriptions.get(symbol, [])

    has_simple = has_normal = has_pro = False
    mention_users = []

    for user_id in subscribed_users:
        tier = get_user_tier(user_prefs, user_id)
        if severity in TIER_MIN_SEVERITY.get(tier, TIER_MIN_SEVERITY["normal"]):
            mention_users.append((user_id, tier))
            if tier == "simple":
                has_simple = True
            elif tier == "pro":
                has_pro = True
            else:
                has_normal = True

    channel_tier = "normal"
    if severity not in TIER_MIN_SEVERITY[channel_tier]:
        if not has_pro:
            return

    if isinstance(alert, QuantAlert):
        full_embed = format_quant_alert(alert)
        simple_embed = format_simple_alert(alert) if has_simple else None
    else:
        full_embed = format_volume_alert(alert)
        simple_embed = None

    mention_parts = []
    if severity in ("HIGH", "CRITICAL", "EXTREME"):
        for user_id, tier in mention_users:
            mention_parts.append(f"<@{user_id}>")
    mention_str = " ".join(mention_parts) if mention_parts else None

    # Attach a 5m chart for volume spikes so the spike is visible in context.
    # 5m is the sweet spot — 1m is too zoomed, 15m smooths the event away.
    # Chart fetch is best-effort: on failure we post text-only rather than
    # losing the alert.
    chart_file = None
    if isinstance(alert, QuantAlert) and alert.alert_type == "VOLUME_SPIKE":
        try:
            import io

            from src.analysis.chart_service import fetch_chart
            chart_result = await fetch_chart(symbol, "5")
            if chart_result.ok:
                chart_file = discord.File(
                    io.BytesIO(chart_result.bytes_),
                    filename=f"{symbol}_5m.png",
                )
        except Exception as e:
            print(f"  Volume spike chart fetch failed for {symbol}: {e}")

    try:
        if simple_embed and has_simple:
            await alert_channel.send(content=mention_str, embed=simple_embed)
            if has_normal or has_pro:
                if chart_file:
                    await alert_channel.send(embed=full_embed, file=chart_file)
                else:
                    await alert_channel.send(embed=full_embed)
        else:
            if chart_file:
                await alert_channel.send(content=mention_str, embed=full_embed, file=chart_file)
            else:
                await alert_channel.send(content=mention_str, embed=full_embed)
    except Exception as e:
        print(f"  Alert send failed: {e}")


# ── News Delivery ─────────────────────────────────────────────────────

async def deliver_news(news: dict):
    """Process and post a news item to #stock-news."""
    if not news_channel:
        return

    headline = news.get("headline", "")
    summary = news.get("summary", "")
    symbols = news.get("symbols", [])

    if not headline or not symbols:
        return

    if is_news_duplicate(headline):
        return

    source_type = news.get("source_type", "alpaca")

    if source_type == "stocktwits":
        st_sentiment = news.get("sentiment_tag", "neutral").upper()
        analysis = {
            "sentiment": st_sentiment if st_sentiment in ("BULLISH", "BEARISH") else "NEUTRAL",
            "impact": "LOW",
            "summary": headline,
            "action": f"Retail sentiment is {st_sentiment.lower()}." if st_sentiment != "NEUTRAL" else "",
        }
        likes = news.get("likes", 0)
        if likes:
            news["source"] = f"{news.get('source', 'StockTwits')} \u2022 {likes} likes"
    else:
        analysis = await summarize_news(headline, summary, symbols)

    sentiment = analysis.get("sentiment", "NEUTRAL")
    for sym in symbols:
        log_sentiment(sym, sentiment, source_type)

    e = format_news_embed(news, analysis, tier="normal")

    try:
        await news_channel.send(embed=e)
    except Exception as ex:
        print(f"  News send failed: {ex}")


# ── Filing Delivery ───────────────────────────────────────────────────

async def deliver_filing(filing: dict):
    # Persist every filing (parsed or not) to the rolling feed for the web /filings tab
    try:
        _persist_filing(filing)
    except Exception as e:
        print(f"  Filing persist failed: {e}")

    if not news_channel:
        return
    try:
        await news_channel.send(embed=format_filing_embed(filing))
    except Exception as e:
        print(f"  Filing send failed: {e}")


def _persist_filing(filing: dict):
    """Append a filing to data/filings_latest.jsonl (rolling last 500 entries).

    Stored shape matches the in-memory `filing` dict used by format_filing_embed,
    plus a `received_at` ISO timestamp so the web UI can sort by recency.
    """
    import json as _json
    from datetime import datetime as _dt
    from pathlib import Path as _Path

    path = _Path("data/filings_latest.jsonl")
    path.parent.mkdir(parents=True, exist_ok=True)

    entry = dict(filing)
    entry["received_at"] = _dt.utcnow().isoformat() + "Z"

    # Rolling window: read existing, append new, keep last 500
    MAX = 500
    lines: list[str] = []
    if path.exists():
        lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    lines.append(_json.dumps(entry, separators=(",", ":"), default=str))
    if len(lines) > MAX:
        lines = lines[-MAX:]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ── Congress Trade Delivery ───────────────────────────────────────────

async def deliver_congress_trade(trade: dict):
    if not news_channel:
        return
    try:
        await news_channel.send(embed=format_congress_trade(trade))
    except Exception as ex:
        print(f"  Congress trade send failed: {ex}")


# ── Earnings Delivery ────────────────────────────────────────────────

async def deliver_earnings(earnings: dict):
    if not alert_channel:
        return
    try:
        await alert_channel.send(embed=format_earnings(earnings))
    except Exception as ex:
        print(f"  Earnings alert send failed: {ex}")


# ── Economic Event Delivery ──────────────────────────────────────────

async def deliver_economic_event(event: dict):
    if not alert_channel:
        return
    try:
        await alert_channel.send(embed=format_economic_event(event))
    except Exception as ex:
        print(f"  Economic event send failed: {ex}")


# ── Options Delivery ─────────────────────────────────────────────────

async def deliver_options_unusual(alert_data: dict):
    if not alert_channel:
        return
    try:
        await alert_channel.send(embed=format_options_unusual(alert_data))
    except Exception as ex:
        print(f"  Options alert send failed: {ex}")


# ── Institutional Delivery ───────────────────────────────────────────

async def deliver_institutional(change: dict):
    if not news_channel:
        return
    try:
        await news_channel.send(embed=format_institutional(change))
    except Exception as ex:
        print(f"  Institutional alert send failed: {ex}")


# ── Insider Trade Delivery ──────────────────────────────────────────

async def deliver_insider_trade(trade: dict):
    if not news_channel:
        return
    try:
        await news_channel.send(embed=format_insider_trade(trade))
    except Exception as ex:
        print(f"  Insider trade alert send failed: {ex}")


# ── Price Alert Check (NEW) ──────────────────────────────────────────

_last_price_check = 0.0
_PRICE_CHECK_INTERVAL = 30.0  # seconds


async def check_price_alerts(bot):
    """Check all active price alerts against current prices. Called periodically."""
    global _last_price_check
    now = time.time()
    if now - _last_price_check < _PRICE_CHECK_INTERVAL:
        return
    _last_price_check = now

    alerts = load_price_alerts()
    if not alerts:
        return

    # Gather all unique symbols
    symbols = set()
    for user_alerts in alerts.values():
        for a in user_alerts:
            symbols.add(a["symbol"])

    if not symbols:
        return

    # Fetch prices in thread pool (yfinance is blocking)
    import asyncio
    try:
        from src.portfolio.tracker import _get_prices_batch
        prices = await asyncio.to_thread(_get_prices_batch, list(symbols))
    except Exception:
        return

    triggered = []
    for user_id, user_alerts in list(alerts.items()):
        remaining = []
        for a in user_alerts:
            price = prices.get(a["symbol"])
            if price is None:
                remaining.append(a)
                continue

            hit = False
            if a["direction"] == "above" and price >= a["target"]:
                hit = True
            elif a["direction"] == "below" and price <= a["target"]:
                hit = True

            if hit:
                triggered.append((user_id, a, price))
            else:
                remaining.append(a)
        alerts[user_id] = remaining

    if triggered:
        save_price_alerts(alerts)
        for user_id, a, current_price in triggered:
            e = format_price_alert(a["symbol"], a["target"], current_price, a["direction"])
            try:
                if alert_channel:
                    await alert_channel.send(content=f"<@{user_id}>", embed=e)
            except Exception as ex:
                print(f"  Price alert send failed: {ex}")


# ── Portfolio Milestone Check (NEW) ───────────────────────────────────

_last_portfolio_check = 0.0
_PORTFOLIO_CHECK_INTERVAL = 300.0  # 5 minutes
_notified_milestones: dict[str, set] = {}  # user_id -> set of "SYMBOL_5%" etc

MILESTONE_THRESHOLDS = [5, 10, 20, 50]  # percent


async def check_portfolio_milestones(bot):
    """Check portfolio positions for P&L milestones."""
    global _last_portfolio_check
    now = time.time()
    if now - _last_portfolio_check < _PORTFOLIO_CHECK_INTERVAL:
        return
    _last_portfolio_check = now

    try:
        import asyncio

        from src.portfolio.tracker import PortfolioTracker
        pt = PortfolioTracker()

        # Get all users with positions
        import sqlite3
        conn = sqlite3.connect(str(pt.db_path))
        users = [row[0] for row in conn.execute("SELECT DISTINCT user_id FROM positions").fetchall()]
        conn.close()

        for user_id in users:
            positions = await asyncio.to_thread(pt.get_positions, user_id)
            if user_id not in _notified_milestones:
                _notified_milestones[user_id] = set()

            for p in positions:
                pnl_pct = p.get("pnl_pct", 0)
                symbol = p["symbol"]

                for threshold in MILESTONE_THRESHOLDS:
                    key_pos = f"{symbol}_{threshold}%"
                    key_neg = f"{symbol}_-{threshold}%"

                    if pnl_pct >= threshold and key_pos not in _notified_milestones[user_id]:
                        _notified_milestones[user_id].add(key_pos)
                        e = format_portfolio_milestone(int(user_id), symbol, pnl_pct, p.get("pnl_dollars", 0))
                        if alert_channel:
                            try:
                                await alert_channel.send(embed=e)
                            except Exception:
                                pass

                    if pnl_pct <= -threshold and key_neg not in _notified_milestones[user_id]:
                        _notified_milestones[user_id].add(key_neg)
                        e = format_portfolio_milestone(int(user_id), symbol, pnl_pct, p.get("pnl_dollars", 0))
                        if alert_channel:
                            try:
                                await alert_channel.send(embed=e)
                            except Exception:
                                pass

    except Exception:
        pass  # Portfolio module may not be available


# ── VIX Intelligence ─────────────────────────────────────────────────

_vix_cache: dict = {}
_vix_cache_ts: float = 0.0
_VIX_CACHE_TTL = 120.0  # 2 minutes
_last_vix_regime: str = 'NORMAL'


def _get_cached_vix() -> dict:
    """Return cached VIX data, refreshing if stale."""
    global _vix_cache, _vix_cache_ts
    now = time.time()
    if _vix_cache and (now - _vix_cache_ts) < _VIX_CACHE_TTL:
        return _vix_cache

    try:
        import yfinance as yf
        vix_ticker = yf.Ticker('^VIX')
        vix_hist = vix_ticker.history(period='1y', interval='1d')
        if vix_hist.empty:
            return _vix_cache

        current = float(vix_hist['Close'].iloc[-1])
        percentile = float((vix_hist['Close'] <= current).mean())

        if current > 35:
            regime = 'CRISIS_CONTRARIAN_BUY'
        elif current > 30:
            regime = 'SPIKE_CONTRARIAN_BUY'
        elif current > 25:
            regime = 'HIGH'
        elif current > 18:
            regime = 'NORMAL'
        elif current > 12:
            regime = 'CALM'
        else:
            regime = 'CALM'

        # Try to get VIX3M for term structure
        term_ratio = 1.0
        try:
            vix3m_data = yf.download('^VIX3M', period='5d', progress=False)
            if len(vix3m_data) > 0:
                val = vix3m_data['Close'].iloc[-1]
                vix3m = float(val.iloc[0]) if hasattr(val, 'iloc') else float(val)
                if vix3m > 0:
                    term_ratio = current / vix3m
        except Exception:
            pass

        _vix_cache = {
            'vix_current': current,
            'vix_regime': regime,
            'vix_percentile': percentile,
            'vix_term_ratio': term_ratio,
        }
        _vix_cache_ts = now
        return _vix_cache
    except Exception:
        return _vix_cache


def check_vix_transition(vix_data: dict) -> bool:
    """Fire alerts when VIX crosses key thresholds. Returns True if regime changed."""
    global _last_vix_regime
    current_regime = vix_data.get('vix_regime', 'NORMAL')
    if current_regime != _last_vix_regime:
        _last_vix_regime = current_regime
        return True
    return False


async def deliver_vix_alert(vix_data: dict):
    """
    Deliver VIX regime alerts to Discord.

    Called when VIX crosses key thresholds:
    - VIX crosses above 25 (entering elevated)
    - VIX crosses above 30 (entering contrarian buy zone)
    - VIX drops below 13 (entering calm)
    - Regime shift detected (e.g., contango to backwardation)

    Uses the tiered alert system — simple users get plain English,
    pro users get full technical details.
    """
    if not alert_channel:
        return

    vix = vix_data.get('vix_current', 0)
    regime = vix_data.get('vix_regime', 'UNKNOWN')
    percentile = vix_data.get('vix_percentile', 0.5)
    term_ratio = vix_data.get('vix_term_ratio', 1.0)

    # Determine alert type
    if vix > 30:
        alert_type = 'VIX_CONTRARIAN'
        title = f'\U0001f4b0 CONTRARIAN BUY SIGNAL \u2014 VIX at {vix:.1f}'
        # Term label computed outside f-string (backslash escapes illegal in f-expr)
        term_label = "BACKWARDATION \u26a0\ufe0f" if term_ratio > 1 else "contango"
        top_pct = (1 - percentile) * 100
        description = (
            f'VIX has spiked to **{vix:.1f}** (top {top_pct:.0f}% of 52-week range).\n\n'
            f'**Historical edge:** Buying when VIX > 30 has produced positive 12-month returns '
            f'in 92% of cases since 1990.\n\n'
            f'Term structure: {term_label} ({term_ratio:.2f})\n'
            f'This is a rare signal \u2014 VIX above 30 occurs less than 10% of trading days.'
        )
    elif vix > 25:
        alert_type = 'VIX_SPIKE'
        title = f'\U0001f30b VIX SPIKE \u2014 {vix:.1f} (Elevated Fear)'
        description = (
            f'VIX at **{vix:.1f}** \u2014 market stress is elevated.\n'
            f'Percentile: top {(1-percentile)*100:.0f}% of 52-week range.\n'
            f'**Action:** Reduce position sizes. Mean reversion signals less reliable. '
            f'Watch for contrarian buy if VIX pushes above 30.'
        )
    elif vix < 13:
        alert_type = 'VIX_CRASH'
        title = f'\U0001f7e2 VIX CRUSH \u2014 {vix:.1f} (Extreme Calm)'
        description = (
            f'VIX at **{vix:.1f}** \u2014 market is unusually calm.\n'
            f'Percentile: bottom {percentile*100:.0f}% of 52-week range.\n'
            f'**Action:** Mean reversion signals strengthened. Watch for complacency trap \u2014 '
            f'extreme calm often precedes volatility expansion.'
        )
    else:
        return  # Don't alert on normal VIX

    # Build embed
    color = QUANT_ALERT_CONFIG.get(alert_type, {}).get('color', 0xC9A227)
    e = discord.Embed(title=title, description=description, color=color)
    e.set_footer(text='Raven Quant Engine \u2014 VIX Intelligence')

    try:
        await alert_channel.send(embed=e)
    except Exception as ex:
        print(f"  VIX alert send failed: {ex}")


async def check_vix_alerts():
    """Periodic VIX check — fetch data and fire alerts on regime transitions."""
    try:
        vix_data = await asyncio.to_thread(_get_cached_vix)
        if vix_data and check_vix_transition(vix_data):
            await deliver_vix_alert(vix_data)
    except Exception:
        pass


# ── Daily Signal Delivery ────────────────────────────────────────────

# Per-(symbol, direction) dedup window across daily fires. A flip from LONG
# to SHORT still re-posts because that's a genuine signal change. State is
# persisted so restarts don't lose the window.
_SIGNALS_STATE_FILE = "daily_signals_state.json"
_PEAD_STATE_FILE = "daily_pead_state.json"
_SIGNALS_WINDOW_HOURS = 48


def _is_signal_repeat(state: dict, symbol: str, direction: str,
                      window_hours: int = _SIGNALS_WINDOW_HOURS) -> bool:
    rec = state.get(f"{symbol}|{direction}")
    if not rec:
        return False
    posted = _parse_iso(rec.get("last_posted", ""))
    if posted is None:
        return False
    return (datetime.utcnow() - posted) < timedelta(hours=window_hours)


def _mark_signal_posted(state: dict, symbol: str, direction: str,
                        confidence: float) -> None:
    state[f"{symbol}|{direction}"] = {
        "last_posted": datetime.utcnow().isoformat() + "Z",
        "confidence": float(confidence or 0),
    }


def _prune_signal_state(state: dict,
                        window_hours: int = _SIGNALS_WINDOW_HOURS) -> None:
    cutoff = datetime.utcnow() - timedelta(hours=window_hours * 2)
    stale = [
        k for k, rec in state.items()
        if not isinstance(rec, dict)
        or (_parse_iso(rec.get("last_posted", "")) or datetime.min) < cutoff
    ]
    for k in stale:
        state.pop(k, None)


async def deliver_daily_signals():
    """
    Generate ensemble signals and deliver to Discord.

    Runs the production signal pipeline, posts a briefing embed,
    then individual signal embeds for each prediction. Signals with
    the same (symbol, direction) posted within the last 48h are hidden
    from the per-signal list; the briefing still reflects the full
    model output.
    """
    if not alert_channel:
        print("  Signal delivery skipped: no alert channel")
        return

    try:
        from src.production_signals import generate_daily_signals
        from src.tracking import store_ensemble_prediction
        predictions = await asyncio.to_thread(generate_daily_signals)

        # Store predictions in SQLite
        for pred in predictions:
            try:
                store_ensemble_prediction(pred)
            except Exception as ex:
                print(f"  Failed to store prediction for {pred['symbol']}: {ex}")

        # Dedup against the last 48h of per-signal posts. Briefing still
        # reflects the full model output; only the per-signal list is filtered.
        sig_state = _load_dedup_file(_SIGNALS_STATE_FILE)
        _prune_signal_state(sig_state)
        fresh = [p for p in predictions
                 if not _is_signal_repeat(sig_state, p['symbol'], p['direction'])]
        repeats_hidden = len(predictions) - len(fresh)

        # Post briefing (always, even if 0 signals)
        briefing = format_signal_briefing(predictions)
        if repeats_hidden:
            note = (f"\n_{repeats_hidden} repeat{'s' if repeats_hidden != 1 else ''} "
                    f"hidden (last {_SIGNALS_WINDOW_HOURS}h, same direction)_")
            briefing.description = (briefing.description or "") + note
        await alert_channel.send(embed=briefing)

        # Post individual signals (max 10 to avoid spam), dedup-filtered
        for pred in sorted(fresh, key=lambda x: -x['confidence'])[:10]:
            embed = format_signal_prediction(pred)
            await alert_channel.send(embed=embed)
            _mark_signal_posted(sig_state, pred['symbol'], pred['direction'],
                                pred.get('confidence', 0))
            await asyncio.sleep(0.5)  # rate limit courtesy

        _save_dedup_file(_SIGNALS_STATE_FILE, sig_state)
        print(f"  Delivered {len(fresh)}/{len(predictions)} signals "
              f"({repeats_hidden} hidden as repeats)")

        # Also check for PEAD signals — separate state file since the
        # key space doesn't overlap meaningfully with the ensemble signals.
        from src.production_signals import check_earnings_drift
        pead_signals = await asyncio.to_thread(check_earnings_drift)
        pead_state = _load_dedup_file(_PEAD_STATE_FILE)
        _prune_signal_state(pead_state)
        pead_fresh = [p for p in pead_signals
                      if not _is_signal_repeat(pead_state, p['symbol'],
                                               p['direction'])]
        pead_hidden = len(pead_signals) - len(pead_fresh)
        for pead in pead_fresh:
            try:
                store_ensemble_prediction(pead)
                embed = format_pead_signal(pead)
                await alert_channel.send(embed=embed)
                _mark_signal_posted(pead_state, pead['symbol'],
                                    pead['direction'], pead.get('confidence', 0))
                await asyncio.sleep(0.5)
            except Exception as ex:
                print(f"  PEAD delivery failed for {pead['symbol']}: {ex}")

        _save_dedup_file(_PEAD_STATE_FILE, pead_state)
        if pead_signals:
            print(f"  Delivered {len(pead_fresh)}/{len(pead_signals)} PEAD "
                  f"signals ({pead_hidden} hidden as repeats)")

    except Exception as ex:
        print(f"  Daily signal delivery failed: {ex}")
        import traceback
        traceback.print_exc()


# ── Scanner Setup Delivery ──────────────────────────────────────────

# Dedup: track "ticker|setup_type" -> {'verdict': str, 'ts': epoch_float}.
# Only re-alert if the setup changed verdict or 4+ hours have passed.
# State is persisted to data/scanner_dedup_state.json so reboots don't
# lose the cooldown and immediately re-fire the same alerts.
_scanner_dedup: dict = {}
_SCANNER_COOLDOWN = 4 * 3600  # 4 hours between same-setup alerts
_SCANNER_STATE_FILE = "scanner_dedup_state.json"
_scanner_dedup_loaded = False


def _ensure_scanner_dedup_loaded() -> None:
    global _scanner_dedup, _scanner_dedup_loaded
    if _scanner_dedup_loaded:
        return
    raw = _load_dedup_file(_SCANNER_STATE_FILE)
    # Drop entries older than 6x the cooldown so the file doesn't bloat.
    cutoff = time.time() - _SCANNER_COOLDOWN * 6
    _scanner_dedup = {
        k: v for k, v in raw.items()
        if isinstance(v, dict) and float(v.get('ts', 0) or 0) > cutoff
    }
    _scanner_dedup_loaded = True


def should_alert_setup(ticker: str, setup_type: str, verdict: str) -> bool:
    """Check if this setup should fire an alert or is a duplicate."""
    _ensure_scanner_dedup_loaded()
    key = f"{ticker}|{setup_type}"
    now = time.time()
    prev = _scanner_dedup.get(key)

    def _update():
        _scanner_dedup[key] = {'verdict': verdict, 'ts': now}
        _save_dedup_file(_SCANNER_STATE_FILE, _scanner_dedup)

    if prev is None:
        _update()
        return True

    # Re-alert if verdict changed (e.g., NEUTRAL -> EDGE)
    if prev.get('verdict') != verdict:
        _update()
        return True

    # Re-alert if cooldown expired
    if now - float(prev.get('ts', 0) or 0) > _SCANNER_COOLDOWN:
        _update()
        return True

    return False


async def deliver_scanner_setup(bot, alert_embed: dict, ticker: str = '',
                                setup_type: str = '', verdict: str = '',
                                channel_name: str = 'scanner-alerts',
                                image_bytes: bytes | None = None,
                                image_filename: str | None = None,
                                skip_dedup: bool = False):
    """Deliver a scanner setup alert with optional chart image attachment.

    image_bytes: raw PNG bytes to attach. If provided, the embed's image is
    set to attachment://<filename> and the file is sent alongside the embed.
    Falls back to no-image send if attachment fails.
    skip_dedup: bypass the 4-hour per-ticker cooldown (used by the 2x-daily pipeline).
    """
    import io
    if ticker and setup_type and not skip_dedup:
        if not should_alert_setup(ticker, setup_type, verdict):
            return  # deduped

    for guild in bot.guilds:
        channel = discord.utils.get(guild.text_channels, name=channel_name)
        if not channel:
            try:
                channel = await guild.create_text_channel(channel_name)
            except Exception:
                continue
        embed_dict = dict(alert_embed['embeds'][0])
        file = None
        if image_bytes:
            fname = image_filename or f"{ticker or 'setup'}.png"
            file = discord.File(io.BytesIO(image_bytes), filename=fname)
            embed_dict["image"] = {"url": f"attachment://{fname}"}
        try:
            built = discord.Embed.from_dict(embed_dict)
            if file is not None:
                await channel.send(embed=built, file=file)
            else:
                await channel.send(embed=built)
        except Exception:
            # Fallback: text-only retry if attachment flow fails
            try:
                await channel.send(embed=discord.Embed.from_dict(alert_embed['embeds'][0]))
            except Exception:
                pass
