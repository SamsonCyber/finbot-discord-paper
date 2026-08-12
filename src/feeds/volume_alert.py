"""
Real-Time Volume Alert Engine

Monitors multiple symbols via Alpaca WebSocket and fires alerts when
volume spikes are detected. Designed to catch institutional flow before
the price move happens — because volume leads price.

Architecture:
  1. Subscribe to trades for watchlist symbols (up to 30, Alpaca free limit)
  2. Accumulate volume in 10-second micro-windows
  3. Compare to historical baseline (fetched at startup)
  4. Fire alerts when volume exceeds threshold (2x, 3x, 5x normal)
  5. Push alerts to frontend via callback (WebSocket)

Alert levels:
  ELEVATED  — 2-3x normal volume (something's stirring)
  HIGH      — 3-5x normal volume (institutional activity)
  EXTREME   — 5x+ normal volume (event-driven, catch the wave NOW)

Usage:
    engine = VolumeAlertEngine(symbols=["AAPL","NVDA","TSLA"], on_alert=callback)
    await engine.start()
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Final

try:
    import websockets
except ImportError:
    websockets = None


@dataclass
class VolumeAlert:
    """A single volume spike alert."""
    symbol: str
    timestamp: float
    level: str  # ELEVATED, HIGH, EXTREME
    current_volume: int
    baseline_volume: int
    multiplier: float
    price: float
    price_change_pct: float
    window_seconds: int
    message: str


@dataclass
class SymbolState:
    """Per-symbol tracking state."""
    # Current window accumulation
    window_volume: int = 0
    window_trades: int = 0
    window_start: float = 0.0
    first_price: float = 0.0
    last_price: float = 0.0

    # Historical baseline (avg volume per 10-sec window at this time of day)
    baseline_volume: float = 1.0

    # Rolling recent windows for local baseline
    recent_windows: deque = field(default_factory=lambda: deque(maxlen=60))

    # Alert cooldown (don't spam)
    last_alert_time: float = 0.0
    last_alert_level: str = ""


class VolumeAlertEngine:
    """Real-time volume spike detector across multiple symbols."""

    WS_URL = "wss://stream.data.alpaca.markets/v2/iex"
    WINDOW_SECONDS = 10  # Micro-window for volume accumulation
    ALERT_COOLDOWN = 30  # Min seconds between alerts for same symbol
    BASELINE_DAYS = 5    # Days of history for baseline

    # Thresholds (multiplier of baseline)
    THRESHOLDS: Final[list[tuple[float, str]]] = [
        (5.0, "EXTREME"),
        (3.0, "HIGH"),
        (2.0, "ELEVATED"),
    ]

    def __init__(
        self,
        symbols: list[str] | None = None,
        api_key: str = "",
        api_secret: str = "",
        on_alert: Callable[[VolumeAlert], None] | None = None,
        on_update: Callable[[dict], None] | None = None,
    ):
        self.symbols = [s.upper() for s in (symbols or ["SPY", "QQQ", "AAPL", "NVDA", "TSLA", "MSFT", "AMZN", "META", "AMD", "GOOGL"])]
        self.api_key = api_key or os.environ.get("ALPACA_API_KEY", "")
        self.api_secret = api_secret or os.environ.get("ALPACA_API_SECRET", "")
        self.on_alert = on_alert
        self.on_update = on_update  # Periodic status updates

        self._states: dict[str, SymbolState] = {}
        self._running = False
        self._alerts: deque[VolumeAlert] = deque(maxlen=200)
        self._connected = False

    async def start(self):
        """Connect to Alpaca and start monitoring."""
        if not websockets:
            raise ImportError("Install websockets: pip install websockets")
        if not self.api_key:
            raise ValueError("Set ALPACA_API_KEY environment variable")

        # Initialize states
        for sym in self.symbols:
            self._states[sym] = SymbolState(window_start=time.time())

        # Fetch historical baselines
        await self._load_baselines()

        self._running = True
        print(f"  Volume alerts: monitoring {len(self.symbols)} symbols")

        # Run WebSocket + periodic update in parallel
        await asyncio.gather(
            self._ws_loop(),
            self._update_loop(),
        )

    def stop(self):
        self._running = False

    def get_status(self) -> dict:
        """Current state of all monitored symbols."""
        now = time.time()
        symbols = {}
        for sym, state in self._states.items():
            elapsed = now - state.window_start
            rate = state.window_volume / max(elapsed, 1) * self.WINDOW_SECONDS
            mult = rate / max(state.baseline_volume, 1)
            symbols[sym] = {
                "symbol": sym,
                "window_volume": state.window_volume,
                "window_trades": state.window_trades,
                "baseline": int(state.baseline_volume),
                "multiplier": round(mult, 2),
                "price": state.last_price,
                "price_change": round(
                    (state.last_price / state.first_price - 1) * 100, 2
                ) if state.first_price > 0 else 0,
            }
        return {
            "connected": self._connected,
            "symbols": symbols,
            "alert_count": len(self._alerts),
            "recent_alerts": [
                {
                    "symbol": a.symbol,
                    "level": a.level,
                    "multiplier": round(a.multiplier, 1),
                    "price": a.price,
                    "price_change_pct": round(a.price_change_pct, 2),
                    "message": a.message,
                    "timestamp": a.timestamp,
                    "age_seconds": int(now - a.timestamp),
                }
                for a in list(self._alerts)[-20:]
            ],
        }

    # ── WebSocket ──────────────────────────────────────────────────

    async def _ws_loop(self):
        """Main WebSocket connection loop with auto-reconnect."""
        while self._running:
            try:
                async with websockets.connect(self.WS_URL) as ws:
                    # Auth
                    await ws.recv()  # welcome
                    await ws.send(json.dumps({
                        "action": "auth",
                        "key": self.api_key,
                        "secret": self.api_secret,
                    }))
                    auth = json.loads(await ws.recv())
                    if not (isinstance(auth, list) and auth[0].get("msg") == "authenticated"):
                        print(f"  Volume alert auth failed: {auth}")
                        return

                    # Subscribe to trades only (quotes too noisy for volume tracking)
                    await ws.send(json.dumps({
                        "action": "subscribe",
                        "trades": self.symbols,
                    }))
                    await ws.recv()  # sub confirmation
                    self._connected = True
                    print(f"  Volume alerts connected: {', '.join(self.symbols[:5])}...")

                    async for message in ws:
                        if not self._running:
                            break
                        try:
                            msgs = json.loads(message)
                            if not isinstance(msgs, list):
                                msgs = [msgs]
                            for msg in msgs:
                                if msg.get("T") == "t":
                                    self._handle_trade(msg)
                        except Exception:
                            pass

            except Exception as e:
                self._connected = False
                if self._running:
                    print(f"  Volume alert reconnecting: {e}")
                    await asyncio.sleep(5)

    def _handle_trade(self, msg):
        """Process a trade and check for volume spikes."""
        symbol = msg.get("S", "")
        price = msg.get("p", 0)
        size = msg.get("s", 0)

        if symbol not in self._states or price <= 0:
            return

        state = self._states[symbol]
        now = time.time()

        # Initialize first price for session
        if state.first_price <= 0:
            state.first_price = price
        state.last_price = price

        # Check if window expired
        if now - state.window_start >= self.WINDOW_SECONDS:
            self._close_window(symbol, state, now)

        # Accumulate
        state.window_volume += size
        state.window_trades += 1

    def _close_window(self, symbol: str, state: SymbolState, now: float):
        """Close current window, check for alerts, start new window."""
        vol = state.window_volume

        if vol > 0:
            state.recent_windows.append(vol)

        # Check threshold
        baseline = max(state.baseline_volume, 1)
        multiplier = vol / baseline

        if vol > 0 and multiplier >= self.THRESHOLDS[-1][0]:  # >= 2x
            # Determine alert level
            level = "ELEVATED"
            for threshold, lvl in self.THRESHOLDS:
                if multiplier >= threshold:
                    level = lvl
                    break

            # Cooldown check
            cooldown_ok = (
                now - state.last_alert_time >= self.ALERT_COOLDOWN
                or level != state.last_alert_level
            )

            if cooldown_ok:
                price_change = (
                    (state.last_price / state.first_price - 1) * 100
                    if state.first_price > 0 else 0
                )

                alert = VolumeAlert(
                    symbol=symbol,
                    timestamp=now,
                    level=level,
                    current_volume=vol,
                    baseline_volume=int(baseline),
                    multiplier=multiplier,
                    price=state.last_price,
                    price_change_pct=price_change,
                    window_seconds=self.WINDOW_SECONDS,
                    message=(
                        f"{symbol} {multiplier:.1f}x volume "
                        f"({vol:,} vs {int(baseline):,} baseline) "
                        f"@ ${state.last_price:.2f} "
                        f"({price_change:+.2f}%)"
                    ),
                )

                self._alerts.append(alert)
                state.last_alert_time = now
                state.last_alert_level = level

                if self.on_alert:
                    self.on_alert(alert)

        # Reset window
        state.window_volume = 0
        state.window_trades = 0
        state.window_start = now

    # ── Periodic Updates ───────────────────────────────────────────

    async def _update_loop(self):
        """Send periodic status updates to frontend."""
        while self._running:
            await asyncio.sleep(2)
            if self.on_update and self._connected:
                self.on_update(self.get_status())

    # ── Historical Baseline ────────────────────────────────────────

    async def _load_baselines(self):
        """Fetch average volume per 10-second window from Alpaca historical."""
        try:
            from alpaca.data.historical import StockHistoricalDataClient
            from alpaca.data.requests import StockBarsRequest
            from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

            client = StockHistoricalDataClient(self.api_key, self.api_secret)

            end = datetime.now() - timedelta(minutes=20)
            start = end - timedelta(days=self.BASELINE_DAYS)

            request = StockBarsRequest(
                symbol_or_symbols=self.symbols,
                timeframe=TimeFrame(1, TimeFrameUnit.Minute),
                start=start,
                end=end,
                feed="sip",
            )

            bars = client.get_stock_bars(request)

            for sym in self.symbols:
                if sym not in bars:
                    continue

                sym_bars = bars[sym]
                if not sym_bars:
                    continue

                # Average volume per minute, scaled to our window size
                volumes = [float(b.volume) for b in sym_bars if b.volume > 0]
                if volumes:
                    avg_per_minute = sum(volumes) / len(volumes)
                    # Scale to our window: 10 seconds = 1/6 of a minute
                    self._states[sym].baseline_volume = avg_per_minute * (self.WINDOW_SECONDS / 60)
                    print(f"    {sym}: baseline {int(self._states[sym].baseline_volume)} vol/{self.WINDOW_SECONDS}s "
                          f"(from {len(volumes)} bars)")

        except Exception as e:
            print(f"  Baseline loading failed: {e}")
            # Fallback: use a default baseline that'll be replaced by rolling data
            for sym in self.symbols:
                self._states[sym].baseline_volume = 100

    def update_symbols(self, symbols: list[str]):
        """Update the watchlist (requires reconnect)."""
        self.symbols = [s.upper() for s in symbols]
        for sym in self.symbols:
            if sym not in self._states:
                self._states[sym] = SymbolState(
                    window_start=time.time(),
                    baseline_volume=100,
                )
