"""
Ticker Hub — Multi-ticker fan-out with reference counting.

Architecture:
    Alpaca WebSocket (1 per ticker)
              │
              ▼
         TickerHub (manages all feeds, caches state)
              │
              ├──→ User 1 WebSocket (subscribed to SPY)
              ├──→ User 2 WebSocket (subscribed to SPY + AAPL)
              └──→ User 3 WebSocket (subscribed to AAPL)

One Alpaca connection per active ticker, broadcast to all subscribers.
When the last subscriber leaves a ticker, unsubscribe after a grace period.

Memory: ~50KB per active ticker (price history + book snapshot).
CPU: Near zero until data arrives.
"""

import asyncio
import json
import os
import time
import threading
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Optional, Callable, Set
from fastapi import WebSocket

from .alpaca_feed import AlpacaFeed


@dataclass
class TickerState:
    """Cached state for a single ticker."""
    symbol: str
    feed: Optional[AlpacaFeed] = None
    feed_thread: Optional[threading.Thread] = None
    subscribers: Set[WebSocket] = field(default_factory=set)
    price_history: deque = field(default_factory=lambda: deque(maxlen=500))
    latest_tick: dict = field(default_factory=dict)
    last_activity: float = field(default_factory=time.time)
    unsubscribe_task: Optional[asyncio.Task] = None
    running: bool = False


GRACE_PERIOD = 60  # seconds before unsubscribing an unused ticker


class TickerHub:
    """
    Manages multiple Alpaca feeds with reference counting.

    Usage:
        hub = TickerHub()
        await hub.subscribe(websocket, "AAPL")
        await hub.subscribe(websocket, "SPY")
        await hub.unsubscribe(websocket, "AAPL")
        await hub.unsubscribe_all(websocket)
    """

    def __init__(self):
        self._tickers: dict[str, TickerState] = {}
        self._lock = asyncio.Lock()
        self._api_key = os.environ.get("ALPACA_API_KEY", "")
        self._api_secret = os.environ.get("ALPACA_API_SECRET", "")
        self._broadcast_loop_started = False

    @property
    def active_tickers(self) -> list[str]:
        """Return list of tickers with active feeds."""
        return [s for s, state in self._tickers.items() if state.running]

    @property
    def total_subscribers(self) -> int:
        """Total subscriber count across all tickers."""
        return sum(len(s.subscribers) for s in self._tickers.values())

    def get_ticker_state(self, symbol: str) -> Optional[dict]:
        """Get latest cached state for a ticker (for REST API)."""
        state = self._tickers.get(symbol.upper())
        if not state or not state.latest_tick:
            return None
        return state.latest_tick

    def get_price_history(self, symbol: str) -> list:
        """Get cached price history for a ticker."""
        state = self._tickers.get(symbol.upper())
        if not state:
            return []
        return list(state.price_history)

    async def subscribe(self, ws: WebSocket, symbol: str):
        """Subscribe a WebSocket client to a ticker's data stream."""
        symbol = symbol.upper()

        async with self._lock:
            if symbol not in self._tickers:
                self._tickers[symbol] = TickerState(symbol=symbol)

            state = self._tickers[symbol]
            state.subscribers.add(ws)
            state.last_activity = time.time()

            # Cancel any pending unsubscribe
            if state.unsubscribe_task and not state.unsubscribe_task.done():
                state.unsubscribe_task.cancel()
                state.unsubscribe_task = None

            # Start feed if not running
            if not state.running:
                await self._start_feed(state)

        # Send cached history to new subscriber immediately
        if state.price_history:
            try:
                await ws.send_text(json.dumps({
                    "type": "history",
                    "symbol": symbol,
                    "data": list(state.price_history),
                }))
            except Exception:
                pass

        # Send latest tick
        if state.latest_tick:
            try:
                await ws.send_text(json.dumps({
                    "type": "tick",
                    "symbol": symbol,
                    "data": state.latest_tick,
                }))
            except Exception:
                pass

    async def unsubscribe(self, ws: WebSocket, symbol: str):
        """Unsubscribe a client from a ticker."""
        symbol = symbol.upper()

        async with self._lock:
            state = self._tickers.get(symbol)
            if not state:
                return

            state.subscribers.discard(ws)

            # If no subscribers left, schedule graceful shutdown
            if not state.subscribers and state.running:
                state.unsubscribe_task = asyncio.create_task(
                    self._delayed_stop(symbol)
                )

    async def unsubscribe_all(self, ws: WebSocket):
        """Remove a client from all tickers (on disconnect)."""
        for symbol in list(self._tickers.keys()):
            await self.unsubscribe(ws, symbol)

    async def _delayed_stop(self, symbol: str):
        """Wait grace period, then stop feed if still no subscribers."""
        await asyncio.sleep(GRACE_PERIOD)

        async with self._lock:
            state = self._tickers.get(symbol)
            if state and not state.subscribers and state.running:
                self._stop_feed(state)

    async def _start_feed(self, state: TickerState):
        """Start an Alpaca feed for a ticker."""
        if not self._api_key or not self._api_secret:
            print(f"[TickerHub] No Alpaca keys — starting SIM mode for {state.symbol}")
            state.running = True
            # Start sim feed in background
            state.feed_thread = threading.Thread(
                target=self._run_sim_feed,
                args=(state,),
                daemon=True,
            )
            state.feed_thread.start()
            return

        state.feed = AlpacaFeed(
            api_key=self._api_key,
            api_secret=self._api_secret,
            symbol=state.symbol,
            on_tick=lambda tick: self._on_tick(state.symbol, tick),
        )
        state.running = True

        def run_feed():
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                loop.run_until_complete(state.feed.connect())
            except Exception as e:
                print(f"[TickerHub] Feed error for {state.symbol}: {e}")
            finally:
                state.running = False
                loop.close()

        state.feed_thread = threading.Thread(target=run_feed, daemon=True)
        state.feed_thread.start()
        print(f"[TickerHub] Started live feed for {state.symbol} ({len(state.subscribers)} subscribers)")

    def _stop_feed(self, state: TickerState):
        """Stop an Alpaca feed."""
        state.running = False
        if state.feed:
            state.feed.stop()
        print(f"[TickerHub] Stopped feed for {state.symbol}")

    def _run_sim_feed(self, state: TickerState):
        """Generate simulated data for a ticker (when no Alpaca keys)."""
        import random
        import math

        # Use symbol hash for deterministic starting price
        sym_hash = sum(ord(c) for c in state.symbol)
        price = 50 + (sym_hash % 400)  # $50-$450 range
        tick_id = 0
        dt = 0.0005  # ~annual vol 25%
        vwap = price

        while state.running:
            # GBM price step
            ret = random.gauss(0, 1) * math.sqrt(dt) * 0.25
            price *= (1 + ret)
            tick_id += 1

            # Simple VWAP approximation
            vwap = vwap * 0.999 + price * 0.001

            # Build minimal tick
            spread = price * 0.0002  # 2 bps spread
            tick = {
                'id': tick_id,
                'symbol': state.symbol,
                'price': round(price, 2),
                'vwap': round(vwap, 4),
                'mid': round(price, 2),
                'bid': round(price - spread / 2, 2),
                'ask': round(price + spread / 2, 2),
                'spread': round(spread, 4),
                'vpin': round(random.uniform(0.15, 0.65), 3),
                'signal_score': round(random.uniform(3, 8), 1),
                'signal_direction': random.choice(['BULLISH', 'NEUTRAL', 'BEARISH']),
                'book_imbalance': round(random.uniform(-0.5, 0.5), 2),
                'ofi_trend': random.choice(['ACCUMULATING', 'DISTRIBUTING', 'NEUTRAL']),
                'relative_volume': round(random.uniform(0.5, 2.5), 1),
                'timestamp': time.time(),
            }

            self._on_tick(state.symbol, tick)
            time.sleep(0.5)  # 2Hz sim rate

    def _on_tick(self, symbol: str, tick: dict):
        """Handle a new tick from any feed — cache and broadcast."""
        state = self._tickers.get(symbol)
        if not state:
            return

        # Add symbol to tick
        tick['symbol'] = symbol

        # Cache
        state.latest_tick = tick
        state.price_history.append({
            'price': tick.get('price', 0),
            'vwap': tick.get('vwap', 0),
            'time': tick.get('timestamp', time.time()),
        })
        state.last_activity = time.time()

        # Broadcast to subscribers (async-safe from thread)
        self._broadcast_tick(symbol, tick)

    def _broadcast_tick(self, symbol: str, tick: dict):
        """Thread-safe broadcast to all subscribers of a ticker."""
        state = self._tickers.get(symbol)
        if not state or not state.subscribers:
            return

        message = json.dumps({"type": "tick", "symbol": symbol, "data": tick})

        # Schedule async sends on the main event loop
        dead = set()
        for ws in list(state.subscribers):
            try:
                # asyncio.run_coroutine_threadsafe requires a running loop
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    asyncio.run_coroutine_threadsafe(
                        self._safe_send(ws, message, dead),
                        loop,
                    )
            except Exception:
                dead.add(ws)

        # Clean dead connections
        state.subscribers -= dead

    @staticmethod
    async def _safe_send(ws: WebSocket, message: str, dead: set):
        """Send a message, mark as dead on failure."""
        try:
            await ws.send_text(message)
        except Exception:
            dead.add(ws)

    async def shutdown(self):
        """Stop all feeds on server shutdown."""
        for state in self._tickers.values():
            self._stop_feed(state)
        self._tickers.clear()

    def status(self) -> dict:
        """Return hub status for diagnostics."""
        return {
            "active_tickers": self.active_tickers,
            "total_subscribers": self.total_subscribers,
            "tickers": {
                sym: {
                    "subscribers": len(s.subscribers),
                    "running": s.running,
                    "ticks": len(s.price_history),
                    "last_price": s.latest_tick.get("price", 0) if s.latest_tick else 0,
                }
                for sym, s in self._tickers.items()
            },
        }
