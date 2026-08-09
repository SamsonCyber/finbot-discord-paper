"""
Passive Intelligence Hub — the brain that runs while you're AFK.

Receives 1-minute bars from passive_collector, runs them through BarEngine,
and produces 10 categories of intelligence:

1. Signal alerts → Discord (composite score crosses threshold)
2. Anomaly detection → Discord (volume spikes, VPIN jumps, price gaps)
3. Intraday briefings → Discord (accumulates events, fires summary)
4. Model validation → SQLite (log predictions, check outcomes)
5. Regime detection → Discord (trending/mean-reverting/volatile/compressed)
6. Event reactions → SQLite (earnings/FOMC before/during/after capture)
7. Paper trading → SQLite (signal → hypothetical trade → track P&L)
8. Correlation monitor → Discord (rolling cross-asset correlations)
9. Options flow shadow → SQLite (periodic IV/put-call tracking)
10. Cascade validation → SQLite (log cascade edge predictions, verify against actual price moves)

All Discord delivery uses webhook (no bot client needed).
All data stored in data/passive/*.db.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import sqlite3
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional
from zoneinfo import ZoneInfo

import numpy as np

from src.feeds.bar_engine import BarEngine, BarResult

logger = logging.getLogger("raven.passive_intel")

ET = ZoneInfo("America/New_York")
DATA_DIR = Path("data/passive")
DATA_DIR.mkdir(parents=True, exist_ok=True)

SYMBOLS = ["AAPL", "SPY", "NVDA", "QQQ", "AMZN", "GOOGL", "META", "MSFT", "TSLA"]

# Knowledge graph node → tradeable ticker mapping.
# Used to look up actual prices for cascade validation.
NODE_TO_TICKER = {
    # Sectors → ETFs
    "TECH": "XLK", "FINANCE": "XLF", "ENERGY": "XLE", "HEALTHCARE": "XLV",
    "CONSUMER": "XLY", "INDUSTRIAL": "XLI", "REALESTATE": "XLRE",
    "UTILITIES": "XLU", "DEFENSE": "ITA",
    # Macro → ETFs/instruments
    "VIX": "VIXY", "GOLD": "GLD", "OIL": "USO", "USD": "UUP",
    "TREASURY_10Y": "TLT", "INFLATION": "TIP",
    # Commodities
    "SILVER": "SLV", "COPPER": "CPER", "NATGAS": "UNG", "BRENT": "BNO",
    "PLATINUM": "PPLT", "CORN": "CORN", "WHEAT": "WEAT", "LUMBER": "WOOD",
    "COFFEE": "JO", "SOYBEANS": "SOYB",
    # Futures → ETFs
    "SP500": "SPY", "NASDAQ": "QQQ", "BITCOIN": "BITO",
    # Supply chain
    "SEMIS": "SOXX", "CHINA": "FXI",
    # Events (no direct ticker — use VIX as proxy for shock severity)
    "TARIFFS": "SPY", "EARNINGS": "SPY", "GEOPOLITICAL": "GLD",
    "RECESSION": "SPY", "FED_RATES": "TLT",
}

# ── Discord Webhook ───────────────────────────────────────────────────────

def _get_webhook_url() -> str:
    url = os.environ.get("DISCORD_WEBHOOK_URL", "")
    if not url:
        p = Path.home() / ".secrets" / "discord_webhook.txt"
        if p.exists():
            url = p.read_text().strip()
    return url


def _send_webhook(embeds: list[dict]):
    """Send embeds to Discord webhook (blocking, for use from threads)."""
    url = _get_webhook_url()
    if not url:
        return
    try:
        import httpx
        httpx.post(url, json={"embeds": embeds}, timeout=10)
    except Exception as e:
        logger.debug("Webhook send failed: %s", e)


def _send_alert(title: str, description: str, color: int = 0xc9a227,
                fields: list[dict] | None = None, footer: str = "Raven Passive Intel"):
    """Send a single embed alert to Discord."""
    embed: dict = {
        "title": title,
        "description": description,
        "color": color,
        "timestamp": datetime.now(ET).isoformat(),
        "footer": {"text": footer},
    }
    if fields:
        embed["fields"] = fields
    _send_webhook([embed])


# ── Colors ────────────────────────────────────────────────────────────────

COLOR_BULLISH = 0x22c55e
COLOR_BEARISH = 0xef4444
COLOR_WARNING = 0xD97706
COLOR_INFO = 0x6366f1
COLOR_GOLD = 0xc9a227
COLOR_REGIME = 0x7C3AED


# ── SQLite Database ───────────────────────────────────────────────────────

class PassiveDB:
    """SQLite storage for predictions, paper trades, events, regimes."""

    def __init__(self, path: Path = DATA_DIR / "tracker.db"):
        self.path = path
        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.path))
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def _init_db(self):
        conn = self._conn()
        conn.executescript("""
            -- Signal predictions for validation
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                timestamp REAL NOT NULL,
                signal_score REAL NOT NULL,
                direction TEXT NOT NULL,
                price_at_signal REAL NOT NULL,
                price_after_5 REAL,
                price_after_10 REAL,
                price_after_20 REAL,
                correct_5 INTEGER,
                correct_10 INTEGER,
                correct_20 INTEGER,
                resolved INTEGER DEFAULT 0
            );

            -- Paper trades
            CREATE TABLE IF NOT EXISTS paper_trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                entry_time REAL NOT NULL,
                entry_price REAL NOT NULL,
                direction TEXT NOT NULL,
                signal_score REAL NOT NULL,
                exit_time REAL,
                exit_price REAL,
                pnl_pct REAL,
                exit_reason TEXT,
                open INTEGER DEFAULT 1
            );

            -- Event reactions (earnings, FOMC, etc.)
            CREATE TABLE IF NOT EXISTS event_reactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                event_type TEXT NOT NULL,
                event_time REAL NOT NULL,
                price_before REAL,
                price_at REAL,
                price_after_5m REAL,
                price_after_15m REAL,
                price_after_60m REAL,
                volume_ratio REAL,
                captured INTEGER DEFAULT 0
            );

            -- Regime history
            CREATE TABLE IF NOT EXISTS regimes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                timestamp REAL NOT NULL,
                regime TEXT NOT NULL,
                volatility REAL,
                trend_strength REAL,
                mean_rev_strength REAL
            );

            -- Correlation snapshots
            CREATE TABLE IF NOT EXISTS correlations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp REAL NOT NULL,
                pair TEXT NOT NULL,
                correlation REAL NOT NULL,
                rolling_window INTEGER NOT NULL
            );

            -- Options flow snapshots
            CREATE TABLE IF NOT EXISTS options_flow (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                timestamp REAL NOT NULL,
                iv REAL,
                put_call_ratio REAL,
                unusual_volume INTEGER DEFAULT 0
            );

            -- Intraday event log (for briefing accumulation)
            CREATE TABLE IF NOT EXISTS intraday_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp REAL NOT NULL,
                symbol TEXT NOT NULL,
                event_type TEXT NOT NULL,
                severity TEXT NOT NULL,
                headline TEXT NOT NULL,
                details TEXT
            );

            -- Cascade edge predictions for validation
            CREATE TABLE IF NOT EXISTS cascade_predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp REAL NOT NULL,
                source_node TEXT NOT NULL,
                target_node TEXT NOT NULL,
                source_ticker TEXT,
                target_ticker TEXT,
                edge_weight REAL NOT NULL,
                shock REAL NOT NULL,
                predicted_impact REAL NOT NULL,
                predicted_direction TEXT NOT NULL,
                lag_ticks INTEGER NOT NULL,
                path TEXT,
                headline TEXT,
                -- Prices at prediction time
                source_price_at REAL,
                target_price_at REAL,
                -- Multi-horizon outcomes (filled progressively)
                price_after_1m REAL,
                price_after_5m REAL,
                price_after_15m REAL,
                price_after_60m REAL,
                change_1m REAL,
                change_5m REAL,
                change_15m REAL,
                change_60m REAL,
                -- Legacy single-horizon (kept for backwards compat)
                target_price_after REAL,
                actual_change_pct REAL,
                actual_direction TEXT,
                direction_correct INTEGER,
                magnitude_error REAL,
                -- Timing: which horizon saw peak move in predicted direction?
                peak_horizon TEXT,
                timing_correct INTEGER,
                resolved INTEGER DEFAULT 0,
                resolve_time REAL
            );
        """)
        conn.commit()

        # Migrate: add multi-horizon columns if missing (existing DBs)
        try:
            cols = {row[1] for row in conn.execute("PRAGMA table_info(cascade_predictions)")}
            migrations = [
                ("price_after_1m", "REAL"), ("price_after_5m", "REAL"),
                ("price_after_15m", "REAL"), ("price_after_60m", "REAL"),
                ("change_1m", "REAL"), ("change_5m", "REAL"),
                ("change_15m", "REAL"), ("change_60m", "REAL"),
                ("peak_horizon", "TEXT"), ("timing_correct", "INTEGER"),
            ]
            for col, dtype in migrations:
                if col not in cols:
                    conn.execute(f"ALTER TABLE cascade_predictions ADD COLUMN {col} {dtype}")
            conn.commit()
        except Exception:
            pass

        conn.close()

    def insert(self, table: str, **kwargs):
        conn = self._conn()
        cols = ", ".join(kwargs.keys())
        placeholders = ", ".join(["?"] * len(kwargs))
        conn.execute(f"INSERT INTO {table} ({cols}) VALUES ({placeholders})", list(kwargs.values()))
        conn.commit()
        conn.close()

    def query(self, sql: str, params: tuple = ()) -> list:
        conn = self._conn()
        rows = conn.execute(sql, params).fetchall()
        conn.close()
        return rows

    def execute(self, sql: str, params: tuple = ()):
        conn = self._conn()
        conn.execute(sql, params)
        conn.commit()
        conn.close()


# ── Passive Intelligence Hub ─────────────────────────────────────────────

class PassiveIntel:
    """Central hub that processes bar data and generates all passive intelligence."""

    # Alert cooldowns (seconds)
    COOLDOWNS = {
        "signal": 300,       # 5 min between signal alerts per symbol
        "anomaly": 120,      # 2 min between anomaly alerts per symbol
        "regime": 600,       # 10 min between regime change alerts per symbol
        "correlation": 600,  # 10 min between correlation alerts
        "briefing": 1800,    # 30 min between intraday briefings
    }

    SIGNAL_THRESHOLD_BUY = 7.5
    SIGNAL_THRESHOLD_SELL = 2.5
    PAPER_TRADE_ENTRY = 8.0    # Enter paper long at score >= 8
    PAPER_TRADE_EXIT = 5.0     # Exit paper trade at score <= 5
    PAPER_TRADE_STOP = -2.0    # Stop loss at -2%
    BRIEFING_EVENT_THRESHOLD = 5  # Send briefing after 5 accumulated events

    def __init__(self):
        self.db = PassiveDB()
        self.engines: dict[str, BarEngine] = {}
        self.results: dict[str, BarResult] = {}
        self._cooldowns: dict[str, float] = {}
        self._price_history: dict[str, deque] = {}
        self._event_count_since_briefing = 0
        self._last_briefing_time = 0.0
        self._last_correlation_check = 0.0
        self._last_options_check = 0.0

        for sym in SYMBOLS:
            self.engines[sym] = BarEngine(sym)
            self._price_history[sym] = deque(maxlen=500)

        logger.info("PassiveIntel initialized for %s", SYMBOLS)

    def process_bar(self, symbol: str, bar: dict):
        """Process a single bar and run all intelligence checks."""
        symbol = symbol.upper()
        if symbol not in self.engines:
            self.engines[symbol] = BarEngine(symbol)
            self._price_history[symbol] = deque(maxlen=500)

        engine = self.engines[symbol]
        result = engine.process_bar(bar)
        self.results[symbol] = result
        self._price_history[symbol].append((bar["timestamp"], bar["close"]))

        # Run all intelligence modules
        self._check_signal_alerts(result)
        self._check_anomalies(result)
        self._check_regime(result)
        self._log_prediction(result)
        self._check_paper_trades(result)
        self._resolve_predictions(symbol, bar["timestamp"], bar["close"])

        # Periodic checks (not every bar)
        now = time.time()
        if now - self._last_correlation_check > 300:  # every 5 min
            self._check_correlations()
            self._last_correlation_check = now

        if now - self._last_options_check > 600:  # every 10 min
            self._check_options_flow(symbol)
            self._last_options_check = now

        self._check_intraday_briefing()

    # ── 1. Signal Alerts ──────────────────────────────────────────────

    def _check_signal_alerts(self, r: BarResult):
        if not self._can_fire(f"signal:{r.symbol}"):
            return

        fired = False

        if r.signal_score >= self.SIGNAL_THRESHOLD_BUY:
            _send_alert(
                f"BUY Signal: {r.symbol} ({r.signal_score:.1f}/10)",
                f"Composite signal crossed buy threshold.\n"
                f"Direction: {r.direction} | Confidence: {r.confidence}\n"
                f"Price: ${r.price:.2f} | Momentum: {r.momentum_signal}",
                color=COLOR_BULLISH,
                fields=[
                    {"name": "Score", "value": f"{r.signal_score:.1f}", "inline": True},
                    {"name": "Momentum", "value": r.momentum_signal, "inline": True},
                    {"name": "Mean Rev Z", "value": f"{r.mean_rev_z:.2f}", "inline": True},
                ],
            )
            fired = True

        elif r.signal_score <= self.SIGNAL_THRESHOLD_SELL:
            _send_alert(
                f"SELL Signal: {r.symbol} ({r.signal_score:.1f}/10)",
                f"Composite signal crossed sell threshold.\n"
                f"Direction: {r.direction} | Confidence: {r.confidence}\n"
                f"Price: ${r.price:.2f} | Momentum: {r.momentum_signal}",
                color=COLOR_BEARISH,
                fields=[
                    {"name": "Score", "value": f"{r.signal_score:.1f}", "inline": True},
                    {"name": "Momentum", "value": r.momentum_signal, "inline": True},
                    {"name": "Mean Rev Z", "value": f"{r.mean_rev_z:.2f}", "inline": True},
                ],
            )
            fired = True

        if r.signal_flipped:
            _send_alert(
                f"Signal Flip: {r.symbol} {r.prev_direction} → {r.direction}",
                f"Composite signal changed direction.\n"
                f"Score: {r.signal_score:.1f}/10 | Price: ${r.price:.2f}",
                color=COLOR_WARNING,
            )
            fired = True

        if fired:
            self._mark_fired(f"signal:{r.symbol}")
            self._log_event(r.symbol, "SIGNAL", "HIGH",
                            f"{r.symbol} signal {r.signal_score:.1f}/10 ({r.direction})")

    # ── 2. Anomaly Detection ──────────────────────────────────────────

    def _check_anomalies(self, r: BarResult):
        if not self._can_fire(f"anomaly:{r.symbol}"):
            return

        fired = False

        # Volume spike
        if r.volume_spike >= 3.0:
            severity = "CRITICAL" if r.volume_spike >= 5.0 else "HIGH"
            _send_alert(
                f"Volume Spike: {r.symbol} ({r.volume_spike:.1f}x)",
                f"Volume is {r.volume_spike:.1f}x above baseline.\n"
                f"Price: ${r.price:.2f} | Signal: {r.signal_score:.1f}/10",
                color=COLOR_WARNING,
                fields=[
                    {"name": "Volume Ratio", "value": f"{r.volume_spike:.1f}x", "inline": True},
                    {"name": "Direction", "value": r.direction, "inline": True},
                ],
            )
            fired = True
            self._log_event(r.symbol, "VOLUME_SPIKE", severity,
                            f"{r.symbol} volume {r.volume_spike:.1f}x baseline")

        # VPIN spike (informed flow)
        if r.vpin_spiked:
            _send_alert(
                f"Informed Flow: {r.symbol} (VPIN {r.vpin:.2f})",
                f"VPIN jumped to {r.vpin:.2f} — potential informed trading.\n"
                f"Price: ${r.price:.2f} | OFI: {r.ofi_trend}",
                color=COLOR_BEARISH,
            )
            fired = True
            self._log_event(r.symbol, "VPIN_SPIKE", "HIGH",
                            f"{r.symbol} VPIN spiked to {r.vpin:.2f}")

        # Momentum breakout
        if r.momentum_broke:
            color = COLOR_BULLISH if "UP" in r.momentum_signal else COLOR_BEARISH
            _send_alert(
                f"Momentum Break: {r.symbol} → {r.momentum_signal}",
                f"Momentum shifted from {r.prev_momentum} to {r.momentum_signal}.\n"
                f"Composite: {r.momentum_composite:.4f} | Price: ${r.price:.2f}",
                color=color,
            )
            fired = True
            self._log_event(r.symbol, "MOMENTUM_BREAK", "MEDIUM",
                            f"{r.symbol} momentum → {r.momentum_signal}")

        # Mean reversion extreme
        if r.mean_rev_extreme and abs(r.mean_rev_z) > 2.5:
            signal = "oversold" if r.mean_rev_z < 0 else "overbought"
            _send_alert(
                f"Z-Score Extreme: {r.symbol} ({r.mean_rev_z:+.2f}σ)",
                f"{r.symbol} is {signal} — z-score at {r.mean_rev_z:+.2f}.\n"
                f"Price: ${r.price:.2f} | Signal: {r.mean_rev_signal}",
                color=COLOR_BULLISH if r.mean_rev_z < -2 else COLOR_BEARISH,
            )
            fired = True
            self._log_event(r.symbol, "MEAN_REV_EXTREME", "MEDIUM",
                            f"{r.symbol} z-score {r.mean_rev_z:+.2f}")

        # Price gap detection (>1% jump between bars)
        history = self._price_history[r.symbol]
        if len(history) >= 2:
            prev_price = history[-2][1]
            gap_pct = abs(r.price - prev_price) / prev_price * 100
            if gap_pct > 1.0:
                direction = "UP" if r.price > prev_price else "DOWN"
                _send_alert(
                    f"Price Gap: {r.symbol} {direction} {gap_pct:.1f}%",
                    f"${prev_price:.2f} → ${r.price:.2f} in 1 minute.\n"
                    f"Signal: {r.signal_score:.1f}/10 | Volume: {r.relative_volume:.1f}x",
                    color=COLOR_BULLISH if direction == "UP" else COLOR_BEARISH,
                )
                fired = True
                self._log_event(r.symbol, "PRICE_GAP", "HIGH",
                                f"{r.symbol} gap {direction} {gap_pct:.1f}%")

        if fired:
            self._mark_fired(f"anomaly:{r.symbol}")

    # ── 3. Regime Detection ───────────────────────────────────────────

    def _check_regime(self, r: BarResult):
        """Classify market regime from rolling statistics."""
        history = self._price_history[r.symbol]
        if len(history) < 60:
            return

        prices = np.array([p for _, p in history])[-60:]
        returns = np.diff(prices) / prices[:-1]

        volatility = float(np.std(returns)) * math.sqrt(252 * 390)  # annualized
        trend_strength = abs(float(np.mean(returns))) / (float(np.std(returns)) + 1e-10)
        autocorr = float(np.corrcoef(returns[:-1], returns[1:])[0, 1]) if len(returns) > 2 else 0

        # Classify regime
        if volatility > 0.3 and trend_strength > 0.5:
            regime = "TRENDING_VOLATILE"
        elif volatility > 0.3:
            regime = "VOLATILE"
        elif trend_strength > 0.5:
            regime = "TRENDING"
        elif autocorr < -0.3:
            regime = "MEAN_REVERTING"
        elif volatility < 0.1:
            regime = "COMPRESSED"
        else:
            regime = "NORMAL"

        # Check for regime change
        prev_regimes = self.db.query(
            "SELECT regime FROM regimes WHERE symbol = ? ORDER BY timestamp DESC LIMIT 1",
            (r.symbol,),
        )
        prev_regime = prev_regimes[0][0] if prev_regimes else "UNKNOWN"

        if regime != prev_regime and prev_regime != "UNKNOWN":
            if self._can_fire(f"regime:{r.symbol}"):
                _send_alert(
                    f"Regime Shift: {r.symbol} → {regime}",
                    f"Market regime changed from {prev_regime} to {regime}.\n"
                    f"Volatility: {volatility:.1%} annualized | Trend: {trend_strength:.2f} | Autocorr: {autocorr:.2f}",
                    color=COLOR_REGIME,
                    fields=[
                        {"name": "Volatility", "value": f"{volatility:.1%}", "inline": True},
                        {"name": "Trend Strength", "value": f"{trend_strength:.2f}", "inline": True},
                        {"name": "Autocorrelation", "value": f"{autocorr:.2f}", "inline": True},
                    ],
                )
                self._mark_fired(f"regime:{r.symbol}")
                self._log_event(r.symbol, "REGIME_SHIFT", "MEDIUM",
                                f"{r.symbol} regime → {regime}")

        # Always log regime
        self.db.insert("regimes",
                        symbol=r.symbol, timestamp=r.timestamp,
                        regime=regime, volatility=volatility,
                        trend_strength=trend_strength, mean_rev_strength=autocorr)

    # ── 4. Model Validation (Prediction Logging) ─────────────────────

    def _log_prediction(self, r: BarResult):
        """Log strong signals as predictions for later validation."""
        if r.signal_score >= 7.0 or r.signal_score <= 3.0:
            self.db.insert("predictions",
                            symbol=r.symbol, timestamp=r.timestamp,
                            signal_score=r.signal_score, direction=r.direction,
                            price_at_signal=r.price)

    def _resolve_predictions(self, symbol: str, now_ts: float, current_price: float):
        """Check unresolved predictions and fill in outcomes."""
        unresolved = self.db.query(
            "SELECT id, timestamp, direction, price_at_signal FROM predictions "
            "WHERE symbol = ? AND resolved = 0 AND timestamp < ?",
            (symbol, now_ts - 60 * 5),  # at least 5 min old
        )

        for pred_id, pred_ts, direction, entry_price in unresolved:
            age_bars = int((now_ts - pred_ts) / 60)
            updates = {}

            if age_bars >= 5 and not self.db.query(
                "SELECT price_after_5 FROM predictions WHERE id = ? AND price_after_5 IS NOT NULL", (pred_id,)
            ):
                updates["price_after_5"] = current_price
                correct = (current_price > entry_price) if direction == "BULLISH" else (current_price < entry_price)
                updates["correct_5"] = 1 if correct else 0

            if age_bars >= 10 and not self.db.query(
                "SELECT price_after_10 FROM predictions WHERE id = ? AND price_after_10 IS NOT NULL", (pred_id,)
            ):
                updates["price_after_10"] = current_price
                correct = (current_price > entry_price) if direction == "BULLISH" else (current_price < entry_price)
                updates["correct_10"] = 1 if correct else 0

            if age_bars >= 20:
                updates["price_after_20"] = current_price
                correct = (current_price > entry_price) if direction == "BULLISH" else (current_price < entry_price)
                updates["correct_20"] = 1 if correct else 0
                updates["resolved"] = 1

            if updates:
                set_clause = ", ".join(f"{k} = ?" for k in updates.keys())
                self.db.execute(
                    f"UPDATE predictions SET {set_clause} WHERE id = ?",
                    tuple(updates.values()) + (pred_id,),
                )

    # ── 5. Paper Trading ──────────────────────────────────────────────

    def _check_paper_trades(self, r: BarResult):
        """Manage paper trades — enter on strong signals, exit on reversal or stop."""
        # Check open trades for exit
        open_trades = self.db.query(
            "SELECT id, entry_price, direction, signal_score FROM paper_trades "
            "WHERE symbol = ? AND open = 1", (r.symbol,)
        )

        for trade_id, entry_price, direction, _ in open_trades:
            pnl_pct = ((r.price - entry_price) / entry_price) * 100
            if direction == "BEARISH":
                pnl_pct = -pnl_pct

            exit_reason = None
            if pnl_pct <= self.PAPER_TRADE_STOP:
                exit_reason = "STOP_LOSS"
            elif direction == "BULLISH" and r.signal_score <= self.PAPER_TRADE_EXIT:
                exit_reason = "SIGNAL_REVERSAL"
            elif direction == "BEARISH" and r.signal_score >= (10 - self.PAPER_TRADE_EXIT):
                exit_reason = "SIGNAL_REVERSAL"

            if exit_reason:
                self.db.execute(
                    "UPDATE paper_trades SET exit_time = ?, exit_price = ?, pnl_pct = ?, "
                    "exit_reason = ?, open = 0 WHERE id = ?",
                    (r.timestamp, r.price, pnl_pct, exit_reason, trade_id),
                )
                color = COLOR_BULLISH if pnl_pct > 0 else COLOR_BEARISH
                _send_alert(
                    f"Paper Trade Closed: {r.symbol} {pnl_pct:+.2f}%",
                    f"Exit: ${r.price:.2f} | Entry: ${entry_price:.2f}\n"
                    f"Reason: {exit_reason} | Direction: {direction}",
                    color=color,
                    footer="Raven Paper Trading",
                )

        # Check for new entries (only if no open trade for this symbol)
        has_open = any(True for _ in open_trades)
        if not has_open:
            if r.signal_score >= self.PAPER_TRADE_ENTRY:
                self.db.insert("paper_trades",
                                symbol=r.symbol, entry_time=r.timestamp,
                                entry_price=r.price, direction="BULLISH",
                                signal_score=r.signal_score)
                _send_alert(
                    f"Paper Trade Opened: LONG {r.symbol} @ ${r.price:.2f}",
                    f"Signal: {r.signal_score:.1f}/10 | Confidence: {r.confidence}\n"
                    f"Stop: {self.PAPER_TRADE_STOP}% | Exit signal: ≤{self.PAPER_TRADE_EXIT}",
                    color=COLOR_GOLD,
                    footer="Raven Paper Trading",
                )
            elif r.signal_score <= (10 - self.PAPER_TRADE_ENTRY):
                self.db.insert("paper_trades",
                                symbol=r.symbol, entry_time=r.timestamp,
                                entry_price=r.price, direction="BEARISH",
                                signal_score=r.signal_score)
                _send_alert(
                    f"Paper Trade Opened: SHORT {r.symbol} @ ${r.price:.2f}",
                    f"Signal: {r.signal_score:.1f}/10 | Confidence: {r.confidence}\n"
                    f"Stop: {self.PAPER_TRADE_STOP}% | Exit signal: ≥{10 - self.PAPER_TRADE_EXIT}",
                    color=COLOR_GOLD,
                    footer="Raven Paper Trading",
                )

    # ── 6. Event Reaction Capture ─────────────────────────────────────

    def capture_event(self, symbol: str, event_type: str, event_time: float):
        """Call this when an earnings/FOMC/etc. event is detected.

        Captures current price and schedules follow-up captures at +5m, +15m, +60m.
        """
        r = self.results.get(symbol)
        if not r:
            return
        self.db.insert("event_reactions",
                        symbol=symbol, event_type=event_type,
                        event_time=event_time, price_at=r.price,
                        price_before=r.price)

    def resolve_events(self):
        """Check unresolved events and fill in after-prices. Call periodically."""
        now = time.time()
        unresolved = self.db.query(
            "SELECT id, symbol, event_time FROM event_reactions WHERE captured = 0"
        )
        for ev_id, symbol, event_time in unresolved:
            r = self.results.get(symbol)
            if not r:
                continue
            age_min = (now - event_time) / 60
            updates = {}
            if age_min >= 5:
                updates["price_after_5m"] = r.price
            if age_min >= 15:
                updates["price_after_15m"] = r.price
            if age_min >= 60:
                updates["price_after_60m"] = r.price
                updates["captured"] = 1
            if updates:
                set_clause = ", ".join(f"{k} = ?" for k in updates.keys())
                self.db.execute(
                    f"UPDATE event_reactions SET {set_clause} WHERE id = ?",
                    tuple(updates.values()) + (ev_id,),
                )

    # ── 7. Correlation Monitor ────────────────────────────────────────

    def _check_correlations(self):
        """Compute rolling correlations between all pairs and alert on anomalies."""
        # Need at least 30 bars of data for meaningful correlations
        syms_with_data = [s for s in SYMBOLS if len(self._price_history[s]) >= 30]
        if len(syms_with_data) < 2:
            return

        # Build return arrays
        returns = {}
        for sym in syms_with_data:
            prices = [p for _, p in self._price_history[sym]][-30:]
            if len(prices) < 30:
                continue
            r = np.diff(prices) / np.array(prices[:-1])
            returns[sym] = r

        now = time.time()
        alert_fired = False

        for i, sym_a in enumerate(syms_with_data):
            for sym_b in syms_with_data[i + 1:]:
                if sym_a not in returns or sym_b not in returns:
                    continue
                min_len = min(len(returns[sym_a]), len(returns[sym_b]))
                if min_len < 10:
                    continue

                corr = float(np.corrcoef(
                    returns[sym_a][-min_len:],
                    returns[sym_b][-min_len:]
                )[0, 1])

                # Log to DB
                self.db.insert("correlations",
                                timestamp=now, pair=f"{sym_a}/{sym_b}",
                                correlation=corr, rolling_window=30)

                # Alert on extreme decorrelation for typically correlated pairs
                typically_correlated = {
                    ("SPY", "QQQ"), ("AAPL", "MSFT"), ("GOOGL", "META"),
                    ("NVDA", "QQQ"), ("AMZN", "MSFT"),
                }
                pair_set = frozenset([sym_a, sym_b])
                if pair_set in {frozenset(p) for p in typically_correlated}:
                    if corr < 0.2 and not alert_fired:
                        if self._can_fire("correlation"):
                            _send_alert(
                                f"Correlation Breakdown: {sym_a}/{sym_b} ({corr:.2f})",
                                f"Normally correlated pair has diverged.\n"
                                f"30-bar rolling correlation: {corr:.2f}\n"
                                f"This may indicate a regime shift or stock-specific event.",
                                color=COLOR_REGIME,
                            )
                            self._mark_fired("correlation")
                            alert_fired = True
                            self._log_event(sym_a, "CORRELATION_BREAK", "MEDIUM",
                                            f"{sym_a}/{sym_b} correlation dropped to {corr:.2f}")

    # ── 8. Options Flow Shadow ────────────────────────────────────────

    def _check_options_flow(self, symbol: str):
        """Periodically poll options data and track changes."""
        try:
            import yfinance as yf
            ticker = yf.Ticker(symbol)
            # Get nearest expiry options chain
            expirations = ticker.options
            if not expirations:
                return
            chain = ticker.option_chain(expirations[0])
            calls = chain.calls
            puts = chain.puts

            total_call_vol = int(calls["volume"].sum()) if "volume" in calls.columns else 0
            total_put_vol = int(puts["volume"].sum()) if "volume" in puts.columns else 0
            pc_ratio = total_put_vol / max(total_call_vol, 1)

            # Average IV
            avg_call_iv = float(calls["impliedVolatility"].mean()) if "impliedVolatility" in calls.columns else 0
            avg_put_iv = float(puts["impliedVolatility"].mean()) if "impliedVolatility" in puts.columns else 0
            avg_iv = (avg_call_iv + avg_put_iv) / 2

            # Unusual volume detection (simple: total > 2x open interest)
            total_call_oi = int(calls["openInterest"].sum()) if "openInterest" in calls.columns else 1
            total_put_oi = int(puts["openInterest"].sum()) if "openInterest" in puts.columns else 1
            unusual = (total_call_vol + total_put_vol) > 2 * (total_call_oi + total_put_oi)

            self.db.insert("options_flow",
                            symbol=symbol, timestamp=time.time(),
                            iv=avg_iv, put_call_ratio=pc_ratio,
                            unusual_volume=1 if unusual else 0)

            if unusual and self._can_fire(f"anomaly:{symbol}"):
                _send_alert(
                    f"Unusual Options Volume: {symbol}",
                    f"Options volume is 2x+ open interest.\n"
                    f"P/C Ratio: {pc_ratio:.2f} | Avg IV: {avg_iv:.1%}\n"
                    f"Call Vol: {total_call_vol:,} | Put Vol: {total_put_vol:,}",
                    color=COLOR_WARNING,
                    footer="Raven Options Shadow",
                )
                self._log_event(symbol, "OPTIONS_UNUSUAL", "MEDIUM",
                                f"{symbol} unusual options volume, P/C={pc_ratio:.2f}")

        except Exception as e:
            logger.debug("Options flow check failed for %s: %s", symbol, e)

    # ── 10. Cascade Validation ────────────────────────────────────────

    def log_cascade(self, source_node: str, shock: float, effects: list,
                    headline: str = "", graph=None):
        """Log cascade predictions for later validation.

        Call this whenever a cascade fires (from news events or manual triggers).
        Each edge prediction is stored with current prices for the source and target tickers.

        Args:
            graph: Optional MarketGraph instance — used to look up real edge weights.
        """
        now = time.time()
        logged = 0

        for eff in effects:
            target = eff.get("target") or eff.target if hasattr(eff, "target") else ""
            impact = eff.get("impact") or (eff.impact if hasattr(eff, "impact") else 0)
            delay = eff.get("delay") or (eff.delay if hasattr(eff, "delay") else 0)
            path = eff.get("path") or (eff.path if hasattr(eff, "path") else [])

            if abs(impact) < 0.005:
                continue  # Skip negligible effects

            # Look up real edge weight from the graph
            edge_weight = 0.0
            if graph is not None:
                path_list = path if isinstance(path, list) else list(path)
                if len(path_list) >= 2:
                    # Direct edge: source → target (first hop)
                    w = graph.get_edge_weight(path_list[0], path_list[1])
                    if w is not None:
                        edge_weight = w

            source_ticker = NODE_TO_TICKER.get(source_node, "")
            target_ticker = NODE_TO_TICKER.get(target, "")
            direction = "BULLISH" if impact > 0 else "BEARISH"

            # Get current prices from our bar data
            source_price = None
            target_price = None
            if source_ticker:
                r = self.results.get(source_ticker)
                if r:
                    source_price = r.price
            if target_ticker:
                r = self.results.get(target_ticker)
                if r:
                    target_price = r.price

            # If we don't have live prices, try yfinance (blocking but acceptable for logging)
            if target_price is None and target_ticker:
                try:
                    import yfinance as yf
                    t = yf.Ticker(target_ticker)
                    target_price = getattr(t.fast_info, "last_price", None)
                except Exception:
                    pass

            self.db.insert("cascade_predictions",
                timestamp=now,
                source_node=source_node,
                target_node=target,
                source_ticker=source_ticker,
                target_ticker=target_ticker,
                edge_weight=edge_weight,
                shock=shock,
                predicted_impact=impact,
                predicted_direction=direction,
                lag_ticks=delay,
                path=json.dumps(path if isinstance(path, list) else list(path)),
                headline=headline[:500],
                source_price_at=source_price,
                target_price_at=target_price,
            )
            logged += 1

        logger.info("Logged %d cascade predictions from %s (shock=%.2f)",
                     logged, source_node, shock)

    # Horizons in minutes — each checked progressively
    CASCADE_HORIZONS = [1, 5, 15, 60]

    def resolve_cascades(self):
        """Check unresolved cascade predictions and fill in multi-horizon outcomes.

        Progressively fills price_after_1m, 5m, 15m, 60m as time elapses.
        Fully resolves once 60m has passed — then scores direction, magnitude,
        and timing accuracy (which horizon saw peak move).

        1 tick ≈ 1 minute for bar-mode data.
        """
        now = time.time()
        unresolved = self.db.query(
            "SELECT id, target_ticker, target_price_at, predicted_impact, "
            "predicted_direction, lag_ticks, timestamp, "
            "price_after_1m, price_after_5m, price_after_15m, price_after_60m "
            "FROM cascade_predictions WHERE resolved = 0 AND target_price_at IS NOT NULL"
        )

        resolved_count = 0
        for row in unresolved:
            (pred_id, ticker, price_at, pred_impact, pred_dir, lag, pred_ts,
             p1, p5, p15, p60) = row

            if price_at is None or price_at == 0:
                continue

            age_sec = now - pred_ts
            # Offset by predicted lag — start counting from when the effect should arrive
            lag_offset = lag * 60

            # Map horizon minutes to existing price columns
            horizon_data = {1: p1, 5: p5, 15: p15, 60: p60}
            updates = {}

            for h_min in self.CASCADE_HORIZONS:
                col = f"price_after_{h_min}m"
                if horizon_data[h_min] is not None:
                    continue  # Already filled

                # Check if enough time has passed for this horizon
                required_age = lag_offset + h_min * 60
                if age_sec < required_age:
                    continue

                # Get price
                price = self._get_price(ticker)
                if price is None:
                    continue

                change = (price - price_at) / price_at
                updates[col] = price
                updates[f"change_{h_min}m"] = change
                horizon_data[h_min] = price

            if not updates:
                continue

            # Check if fully resolved (60m horizon filled)
            all_filled = all(horizon_data[h] is not None for h in self.CASCADE_HORIZONS)

            if all_filled:
                # Score: direction, magnitude, timing
                changes = {}
                for h_min in self.CASCADE_HORIZONS:
                    p = horizon_data[h_min]
                    changes[h_min] = (p - price_at) / price_at if p else 0

                # Best horizon = where the move was largest in the predicted direction
                pred_sign = 1 if pred_dir == "BULLISH" else -1
                directed = {h: changes[h] * pred_sign for h in self.CASCADE_HORIZONS}
                peak_h = max(directed, key=directed.get)

                # Direction correct at the predicted-lag horizon
                # Use the horizon closest to lag_ticks minutes
                lag_horizon = min(self.CASCADE_HORIZONS, key=lambda h: abs(h - lag))
                lag_change = changes[lag_horizon]
                actual_dir = "BULLISH" if lag_change > 0 else "BEARISH"
                direction_correct = 1 if actual_dir == pred_dir else 0

                # Magnitude error at the lag horizon
                magnitude_error = abs(lag_change - pred_impact)

                # Timing correct: did the peak move arrive near the predicted lag?
                timing_correct = 1 if peak_h == lag_horizon else 0

                # Use 60m price as the legacy target_price_after
                updates["target_price_after"] = horizon_data[60]
                updates["actual_change_pct"] = changes[lag_horizon]
                updates["actual_direction"] = actual_dir
                updates["direction_correct"] = direction_correct
                updates["magnitude_error"] = magnitude_error
                updates["peak_horizon"] = f"{peak_h}m"
                updates["timing_correct"] = timing_correct
                updates["resolved"] = 1
                updates["resolve_time"] = now
                resolved_count += 1

            # Build UPDATE
            set_clause = ", ".join(f"{k} = ?" for k in updates)
            values = list(updates.values()) + [pred_id]
            self.db.execute(
                f"UPDATE cascade_predictions SET {set_clause} WHERE id = ?",
                tuple(values),
            )

        if resolved_count:
            logger.info("Resolved %d cascade predictions", resolved_count)

    def _get_price(self, ticker: str):
        """Get current price from bar data or yfinance fallback."""
        if not ticker:
            return None
        r = self.results.get(ticker)
        if r:
            return r.price
        try:
            import yfinance as yf
            t = yf.Ticker(ticker)
            return getattr(t.fast_info, "last_price", None)
        except Exception:
            return None

    # ── 9. Intraday Briefing ──────────────────────────────────────────

    def _log_event(self, symbol: str, event_type: str, severity: str, headline: str):
        """Log an event for briefing accumulation."""
        self.db.insert("intraday_events",
                        timestamp=time.time(), symbol=symbol,
                        event_type=event_type, severity=severity,
                        headline=headline)
        self._event_count_since_briefing += 1

    def _check_intraday_briefing(self):
        """Send a mid-day briefing when enough events have accumulated."""
        now = time.time()
        if (self._event_count_since_briefing < self.BRIEFING_EVENT_THRESHOLD
                or now - self._last_briefing_time < self.COOLDOWNS["briefing"]):
            return

        # Gather recent events
        events = self.db.query(
            "SELECT symbol, event_type, severity, headline FROM intraday_events "
            "WHERE timestamp > ? ORDER BY timestamp DESC LIMIT 20",
            (self._last_briefing_time or now - 3600,),
        )

        if not events:
            return

        # Build briefing
        lines = []
        for sym, etype, severity, headline in events[:15]:
            icon = {"HIGH": "🔴", "CRITICAL": "🚨", "MEDIUM": "🟡"}.get(severity, "⚪")
            lines.append(f"{icon} {headline}")

        # Market snapshot
        snapshots = []
        for sym in SYMBOLS:
            r = self.results.get(sym)
            if r:
                snapshots.append(f"**{sym}**: ${r.price:.2f} | Signal {r.signal_score:.1f}/10 | {r.direction}")

        # Paper trade summary
        open_trades = self.db.query(
            "SELECT symbol, direction, entry_price FROM paper_trades WHERE open = 1"
        )
        trade_lines = []
        for sym, direction, entry in open_trades:
            r = self.results.get(sym)
            if r:
                pnl = ((r.price - entry) / entry) * 100
                if direction == "BEARISH":
                    pnl = -pnl
                trade_lines.append(f"{'📈' if pnl > 0 else '📉'} {sym} {direction} {pnl:+.2f}%")

        description = (
            f"**{len(events)} events since last briefing**\n\n"
            + "\n".join(lines[:10])
            + "\n\n**Market Snapshot:**\n"
            + "\n".join(snapshots[:5])
        )

        if trade_lines:
            description += "\n\n**Open Paper Trades:**\n" + "\n".join(trade_lines)

        _send_alert(
            f"Intraday Briefing — {datetime.now(ET).strftime('%I:%M %p ET')}",
            description,
            color=COLOR_INFO,
            footer="Raven Intraday Intelligence",
        )

        self._event_count_since_briefing = 0
        self._last_briefing_time = now

    # ── Cooldown Helpers ──────────────────────────────────────────────

    def _can_fire(self, key: str) -> bool:
        last = self._cooldowns.get(key, 0)
        cooldown_type = key.split(":")[0]
        cooldown_secs = self.COOLDOWNS.get(cooldown_type, 120)
        return time.time() - last >= cooldown_secs

    def _mark_fired(self, key: str):
        self._cooldowns[key] = time.time()

    # ── Status / Stats ────────────────────────────────────────────────

    def get_stats(self) -> dict:
        """Get current passive intel statistics."""
        predictions = self.db.query("SELECT COUNT(*), AVG(correct_5), AVG(correct_10), AVG(correct_20) FROM predictions WHERE resolved = 1")
        p_count, acc_5, acc_10, acc_20 = predictions[0] if predictions else (0, None, None, None)

        trades = self.db.query("SELECT COUNT(*), AVG(pnl_pct) FROM paper_trades WHERE open = 0")
        t_count, avg_pnl = trades[0] if trades else (0, None)

        open_trades = self.db.query("SELECT COUNT(*) FROM paper_trades WHERE open = 1")
        open_count = open_trades[0][0] if open_trades else 0

        return {
            "predictions_resolved": p_count,
            "accuracy_5bar": f"{acc_5:.1%}" if acc_5 is not None else "N/A",
            "accuracy_10bar": f"{acc_10:.1%}" if acc_10 is not None else "N/A",
            "accuracy_20bar": f"{acc_20:.1%}" if acc_20 is not None else "N/A",
            "paper_trades_closed": t_count,
            "paper_avg_pnl": f"{avg_pnl:.2f}%" if avg_pnl is not None else "N/A",
            "paper_trades_open": open_count,
            "symbols_tracked": len(self.engines),
            "events_since_briefing": self._event_count_since_briefing,
        }


# ── Accuracy Report ───────────────────────────────────────────────────────

REPORTS_DIR = DATA_DIR / "accuracy_reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def generate_accuracy_report() -> dict:
    """Compute signal accuracy from resolved predictions. Called daily at 4:30 PM ET.

    Returns full report dict and posts summary to Discord + saves to disk.
    """
    db = PassiveDB()

    # Pull all resolved predictions
    rows = db.query(
        "SELECT symbol, signal_score, direction, price_at_signal, "
        "price_after_5, price_after_10, price_after_20, "
        "correct_5, correct_10, correct_20 "
        "FROM predictions WHERE resolved = 1"
    )

    if not rows:
        _send_alert(
            "Signal Accuracy Report — No Data",
            "No resolved predictions yet. The passive system needs to run during market hours "
            "to accumulate predictions. Check back after a few trading sessions.",
            color=COLOR_INFO,
            footer="Raven Signal Accuracy",
        )
        return {"status": "no_data"}

    # Build structured data
    predictions = []
    for sym, score, direction, entry, p5, p10, p20, c5, c10, c20 in rows:
        predictions.append({
            "symbol": sym, "score": score, "direction": direction,
            "entry": entry, "c5": c5, "c10": c10, "c20": c20,
        })

    total = len(predictions)

    # ── Overall accuracy by horizon ──
    def accuracy(key):
        valid = [p for p in predictions if p[key] is not None]
        if not valid:
            return None, 0
        correct = sum(1 for p in valid if p[key])
        return correct / len(valid), len(valid)

    acc_5, n_5 = accuracy("c5")
    acc_10, n_10 = accuracy("c10")
    acc_20, n_20 = accuracy("c20")

    # ── By direction ──
    def accuracy_by_direction(key):
        result = {}
        for direction in ("BULLISH", "BEARISH"):
            valid = [p for p in predictions if p[key] is not None and p["direction"] == direction]
            if valid:
                correct = sum(1 for p in valid if p[key])
                result[direction] = {"accuracy": correct / len(valid), "n": len(valid)}
            else:
                result[direction] = {"accuracy": None, "n": 0}
        return result

    dir_5 = accuracy_by_direction("c5")
    dir_10 = accuracy_by_direction("c10")
    dir_20 = accuracy_by_direction("c20")

    # ── By symbol ──
    symbols_in_data = sorted(set(p["symbol"] for p in predictions))
    by_symbol = {}
    for sym in symbols_in_data:
        sym_preds = [p for p in predictions if p["symbol"] == sym]
        valid_5 = [p for p in sym_preds if p["c5"] is not None]
        valid_20 = [p for p in sym_preds if p["c20"] is not None]
        by_symbol[sym] = {
            "total": len(sym_preds),
            "acc_5": sum(1 for p in valid_5 if p["c5"]) / len(valid_5) if valid_5 else None,
            "n_5": len(valid_5),
            "acc_20": sum(1 for p in valid_20 if p["c20"]) / len(valid_20) if valid_20 else None,
            "n_20": len(valid_20),
        }

    # ── Tradeable assessment ──
    def tradeable(acc, n, threshold=0.52, min_samples=30):
        if acc is None or n < min_samples:
            return "INSUFFICIENT_DATA"
        return "TRADEABLE" if acc >= threshold else "NOT_TRADEABLE"

    verdict_5 = tradeable(acc_5, n_5)
    verdict_10 = tradeable(acc_10, n_10)
    verdict_20 = tradeable(acc_20, n_20)

    # ── Paper trading stats ──
    closed_trades = db.query(
        "SELECT COUNT(*), AVG(pnl_pct), SUM(CASE WHEN pnl_pct > 0 THEN 1 ELSE 0 END) "
        "FROM paper_trades WHERE open = 0"
    )
    t_count, avg_pnl, t_wins = closed_trades[0] if closed_trades else (0, None, 0)
    win_rate = t_wins / t_count if t_count and t_wins else None

    # ── Cascade edge accuracy (multi-horizon) ──
    cascade_rows = db.query(
        "SELECT source_node, target_node, predicted_direction, direction_correct, "
        "predicted_impact, actual_change_pct, magnitude_error, "
        "peak_horizon, timing_correct "
        "FROM cascade_predictions WHERE resolved = 1"
    )
    cascade_total = len(cascade_rows)
    cascade_direction_acc = None
    cascade_avg_mag_error = None
    cascade_timing_acc = None
    cascade_by_edge: dict = {}

    if cascade_total:
        correct = sum(1 for r in cascade_rows if r[3])
        cascade_direction_acc = correct / cascade_total
        cascade_avg_mag_error = sum(r[6] or 0 for r in cascade_rows) / cascade_total
        timing_valid = [r for r in cascade_rows if r[8] is not None]
        if timing_valid:
            cascade_timing_acc = sum(1 for r in timing_valid if r[8]) / len(timing_valid)

        # Per-edge accuracy
        for src, tgt, pred_dir, dir_correct, pred_imp, actual, mag_err, peak_h, timing_ok in cascade_rows:
            key = f"{src}->{tgt}"
            if key not in cascade_by_edge:
                cascade_by_edge[key] = {
                    "correct": 0, "total": 0, "timing_correct": 0,
                    "avg_mag_err": [],
                }
            cascade_by_edge[key]["total"] += 1
            if dir_correct:
                cascade_by_edge[key]["correct"] += 1
            if timing_ok:
                cascade_by_edge[key]["timing_correct"] += 1
            if mag_err is not None:
                cascade_by_edge[key]["avg_mag_err"].append(mag_err)

        for key in cascade_by_edge:
            e = cascade_by_edge[key]
            e["direction_accuracy"] = e["correct"] / e["total"] if e["total"] else 0
            e["timing_accuracy"] = e["timing_correct"] / e["total"] if e["total"] else 0
            e["avg_mag_err"] = sum(e["avg_mag_err"]) / len(e["avg_mag_err"]) if e["avg_mag_err"] else 0

    cascade_pending = db.query("SELECT COUNT(*) FROM cascade_predictions WHERE resolved = 0")[0][0]

    # ── Build report ──
    report = {
        "date": datetime.now(ET).strftime("%Y-%m-%d"),
        "total_predictions": total,
        "overall": {
            "5_bar": {"accuracy": acc_5, "n": n_5, "verdict": verdict_5},
            "10_bar": {"accuracy": acc_10, "n": n_10, "verdict": verdict_10},
            "20_bar": {"accuracy": acc_20, "n": n_20, "verdict": verdict_20},
        },
        "by_direction": {
            "5_bar": dir_5,
            "10_bar": dir_10,
            "20_bar": dir_20,
        },
        "by_symbol": by_symbol,
        "paper_trading": {
            "closed": t_count,
            "avg_pnl_pct": avg_pnl,
            "win_rate": win_rate,
        },
        "cascade": {
            "resolved": cascade_total,
            "pending": cascade_pending,
            "direction_accuracy": cascade_direction_acc,
            "timing_accuracy": cascade_timing_acc,
            "avg_magnitude_error": cascade_avg_mag_error,
            "by_edge": cascade_by_edge,
        },
    }

    # ── Save to disk ──
    date_str = datetime.now(ET).strftime("%Y-%m-%d")
    report_path = REPORTS_DIR / f"accuracy_{date_str}.json"
    report_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    logger.info("Accuracy report saved to %s", report_path)

    # ── Build markdown for Discord ──
    def fmt_acc(acc, n):
        if acc is None:
            return "N/A"
        return f"{acc:.1%} (n={n})"

    def fmt_verdict(v):
        return {"TRADEABLE": "TRADEABLE", "NOT_TRADEABLE": "NOT TRADEABLE",
                "INSUFFICIENT_DATA": "needs more data"}[v]

    lines = [
        f"**Total predictions resolved:** {total}",
        "",
        "**Overall Accuracy:**",
        f"  5-bar:  {fmt_acc(acc_5, n_5)} — {fmt_verdict(verdict_5)}",
        f"  10-bar: {fmt_acc(acc_10, n_10)} — {fmt_verdict(verdict_10)}",
        f"  20-bar: {fmt_acc(acc_20, n_20)} — {fmt_verdict(verdict_20)}",
        "",
        "**By Direction (5-bar):**",
        f"  BULLISH:  {fmt_acc(dir_5['BULLISH']['accuracy'], dir_5['BULLISH']['n'])}",
        f"  BEARISH:  {fmt_acc(dir_5['BEARISH']['accuracy'], dir_5['BEARISH']['n'])}",
        "",
        "**By Symbol (5-bar / 20-bar):**",
    ]

    for sym in symbols_in_data:
        s = by_symbol[sym]
        lines.append(f"  {sym}: {fmt_acc(s['acc_5'], s['n_5'])} / {fmt_acc(s['acc_20'], s['n_20'])}")

    if t_count:
        lines.extend([
            "",
            "**Paper Trading:**",
            f"  Closed: {t_count} | Avg P&L: {avg_pnl:+.2f}% | Win rate: {win_rate:.0%}" if win_rate else f"  Closed: {t_count}",
        ])

    # Cascade accuracy section
    if cascade_total:
        timing_str = f"{cascade_timing_acc:.1%}" if cascade_timing_acc is not None else "N/A"
        lines.extend([
            "",
            f"**Cascade Edge Accuracy ({cascade_total} resolved, {cascade_pending} pending):**",
            f"  Direction: {cascade_direction_acc:.1%}" if cascade_direction_acc is not None else "  Direction: N/A",
            f"  Timing: {timing_str}",
            f"  Avg magnitude error: {cascade_avg_mag_error:.4f}" if cascade_avg_mag_error is not None else "",
        ])
        # Top 5 best and worst edges
        sorted_edges = sorted(cascade_by_edge.items(), key=lambda x: -x[1]["total"])
        good_edges = [e for e in sorted_edges if e[1]["direction_accuracy"] >= 0.6 and e[1]["total"] >= 3]
        bad_edges = [e for e in sorted_edges if e[1]["direction_accuracy"] < 0.5 and e[1]["total"] >= 3]
        if good_edges:
            lines.append("  Best edges:")
            for key, e in good_edges[:5]:
                lines.append(f"    {key}: dir={e['direction_accuracy']:.0%} time={e['timing_accuracy']:.0%} (n={e['total']})")
        if bad_edges:
            lines.append("  Worst edges (candidates for reweight):")
            for key, e in bad_edges[:5]:
                lines.append(f"    {key}: dir={e['direction_accuracy']:.0%} time={e['timing_accuracy']:.0%} (n={e['total']})")
    elif cascade_pending:
        lines.extend(["", f"**Cascade: {cascade_pending} predictions pending resolution**"])

    # Flag problem areas
    warnings = []
    if verdict_5 == "NOT_TRADEABLE":
        warnings.append("5-bar signals below 52% — not tradeable at this horizon")
    if verdict_20 == "NOT_TRADEABLE":
        warnings.append("20-bar signals below 52% — consider reweighting")
    if dir_5["BULLISH"]["accuracy"] and dir_5["BEARISH"]["accuracy"]:
        if dir_5["BULLISH"]["n"] > 10 and dir_5["BEARISH"]["n"] > 10:
            bull_acc = dir_5["BULLISH"]["accuracy"]
            bear_acc = dir_5["BEARISH"]["accuracy"]
            if abs(bull_acc - bear_acc) > 0.15:
                better = "BULLISH" if bull_acc > bear_acc else "BEARISH"
                warnings.append(f"Direction bias: {better} signals significantly more accurate")

    if cascade_direction_acc is not None and cascade_total >= 20:
        if cascade_direction_acc < 0.52:
            warnings.append(f"Cascade edges below random ({cascade_direction_acc:.0%}) — graph weights need recalibration")
        elif cascade_direction_acc > 0.65:
            warnings.append(f"Cascade edges strong ({cascade_direction_acc:.0%}) — graph model is predictive")

    if warnings:
        lines.extend(["", "**Warnings:**"] + [f"  - {w}" for w in warnings])

    # Color based on verdict
    if verdict_5 == "TRADEABLE" or verdict_20 == "TRADEABLE":
        color = COLOR_BULLISH
    elif verdict_5 == "NOT_TRADEABLE" or verdict_20 == "NOT_TRADEABLE":
        color = COLOR_BEARISH
    else:
        color = COLOR_GOLD

    _send_alert(
        f"Signal Accuracy Report — {date_str}",
        "\n".join(lines),
        color=color,
        footer="Raven Signal Accuracy | Daily 4:30 PM ET",
    )

    # Also save human-readable markdown
    md_path = REPORTS_DIR / f"accuracy_{date_str}.md"
    md_lines = [f"# Signal Accuracy Report — {date_str}", ""] + lines
    md_content = "\n".join(md_lines)
    md_path.write_text(md_content, encoding="utf-8")

    # Email the report
    _email_accuracy_report(f"Raven Signal Accuracy — {date_str}", md_content)

    logger.info("Accuracy report posted to Discord + emailed: %d predictions, 5-bar=%s",
                total, fmt_acc(acc_5, n_5))
    return report


def _email_accuracy_report(subject: str, body_md: str):
    """Send accuracy report via email. Handles async-from-thread."""
    try:
        import sys as _esys
        _esys.path.insert(0, str(Path.home() / "OneDrive" / "Desktop" / "Code" / "pentestsidekick" / ".claude"))
        from email_helper import send_report

        # send_report is async — run it in a new event loop if we're in a thread
        try:
            loop = asyncio.get_running_loop()
            # Already in an async context — schedule it
            asyncio.ensure_future(send_report(subject, body_md))
        except RuntimeError:
            # No event loop (called from scheduler thread) — create one
            asyncio.run(send_report(subject, body_md))

        logger.info("Accuracy report emailed: %s", subject)
    except Exception as e:
        logger.warning("Accuracy report email failed: %s", e)


# ── Singleton ─────────────────────────────────────────────────────────────

_intel: PassiveIntel | None = None


def get_intel() -> PassiveIntel:
    global _intel
    if _intel is None:
        _intel = PassiveIntel()
    return _intel
