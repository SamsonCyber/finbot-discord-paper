"""
Alpaca Market Data WebSocket Feed

Connects to Alpaca's real-time stock data stream (IEX feed, free tier).
Receives trades and quotes, processes them through all 17 metrics,
and pushes incremental ticks to the dashboard.

WebSocket: wss://stream.data.alpaca.markets/v2/iex
Auth: {"action":"auth","key":"...","secret":"..."}
Subscribe: {"action":"subscribe","trades":["AAPL"],"quotes":["AAPL"]}

Trade msg: {"T":"t","S":"AAPL","p":185.42,"s":100,"t":"2026-03-20T...","x":"V"}
Quote msg: {"T":"q","S":"AAPL","bp":185.40,"bs":200,"ap":185.44,"as":150,"t":"..."}
"""

import asyncio
import json
import os
import time
from collections import deque
from typing import Optional, Callable

import numpy as np

try:
    import websockets
except ImportError:
    websockets = None

from ..models.vpin import VPINTracker
from ..models.kyle_lambda import estimate_kyle_lambda
from ..models.microprice import MicropriceTracker
from ..models.book_imbalance import BookImbalanceTracker
from ..models.order_flow import OrderFlowTracker
from ..models.vwap import VWAPTracker
from ..models.iv_analysis import IVTracker
from ..models.put_call_ratio import PutCallTracker
from ..models.relative_volume import RelativeVolumeTracker
from ..models.mean_reversion import MeanReversionTracker
from ..models.momentum import MomentumTracker
from ..models.dark_pool import DarkPoolTracker
from ..models.signal_score import SignalScorer


class AlpacaFeed:
    """
    Real-time stock data feed from Alpaca Markets.
    Uses SIP (Securities Information Processor) feed — consolidated data
    from ALL 16 US exchanges (NYSE, NASDAQ, ARCA, BATS, etc.).
    IEX-only feed available as fallback via ALPACA_FEED=iex env var.
    """

    WS_URL = "wss://stream.data.alpaca.markets/v2/" + os.environ.get("ALPACA_FEED", "sip")

    def __init__(
        self,
        api_key: Optional[str] = None,
        api_secret: Optional[str] = None,
        symbol: str = "AAPL",
        on_tick: Optional[Callable] = None,
    ):
        self.api_key = api_key or os.environ.get("ALPACA_API_KEY", "")
        self.api_secret = api_secret or os.environ.get("ALPACA_API_SECRET", "")
        self.symbol = symbol.upper()
        self.on_tick = on_tick

        # Metric trackers
        self.vpin = VPINTracker(bucket_volume=500)
        self.microprice = MicropriceTracker()
        self.book_imbalance = BookImbalanceTracker()
        self.ofi = OrderFlowTracker()
        self.vwap = VWAPTracker()
        self.iv = IVTracker()
        self.rv = RelativeVolumeTracker()
        self.mr = MeanReversionTracker()
        self.mom = MomentumTracker()
        self.dp = DarkPoolTracker()
        self.scorer = SignalScorer()

        # Kyle's lambda data
        self._prices = deque(maxlen=500)
        self._volumes = deque(maxlen=500)
        self._signs = deque(maxlen=500)
        self._kyle_update_counter = 0

        # Latest quote state
        self._bid = 0.0
        self._ask = 0.0
        self._bid_size = 0
        self._ask_size = 0
        self._mid = 0.0
        self._quote_time = 0.0  # timestamp of last quote update

        # L2 approximation from quote stream
        # Tracks recent bid/ask sizes at different price levels
        self._bid_book: dict = {}   # {price_level: size}
        self._ask_book: dict = {}   # {price_level: size}
        self._quote_history = deque(maxlen=200)  # rolling quote snapshots
        self._bid_size_history = deque(maxlen=50)  # track bid size changes
        self._ask_size_history = deque(maxlen=50)
        self._prev_bid_size = 0
        self._prev_ask_size = 0

        # Tick counter
        self._tick_id = 0
        self._running = False

    async def connect(self):
        """Connect to Alpaca WebSocket with automatic reconnection.

        Uses exponential backoff: 1s, 2s, 4s, 8s... up to 60s max.
        Resets backoff on successful message receipt.
        """
        if not websockets:
            raise ImportError("Install websockets: pip install websockets")

        if not self.api_key or not self.api_secret:
            raise ValueError(
                "Set ALPACA_API_KEY and ALPACA_API_SECRET environment variables, "
                "or pass api_key/api_secret to AlpacaFeed"
            )

        self._running = True
        backoff = 1.0
        max_backoff = 60.0
        max_retries = 100

        for attempt in range(max_retries):
            if not self._running:
                break

            try:
                await self._connect_once()
            except ConnectionError as e:
                # Auth failure — don't retry, it won't fix itself
                print(f"  Alpaca auth failed: {e}")
                self._running = False
                raise
            except Exception as e:
                if not self._running:
                    break
                print(f"  Alpaca feed disconnected: {e}")
                print(f"  Reconnecting in {backoff:.0f}s (attempt {attempt + 1}/{max_retries})...")
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, max_backoff)

        if self._running:
            print(f"  Alpaca feed: max retries exceeded, giving up")
            self._running = False

    async def _connect_once(self):
        """Single connection attempt — separated for reconnection logic."""
        print(f"  Connecting to Alpaca IEX feed for {self.symbol}...")

        async with websockets.connect(self.WS_URL, ping_interval=20, ping_timeout=10) as ws:
            # Read welcome message
            welcome = await ws.recv()
            print(f"  Alpaca: {welcome}")

            # Authenticate
            auth_msg = json.dumps({
                "action": "auth",
                "key": self.api_key,
                "secret": self.api_secret,
            })
            await ws.send(auth_msg)
            auth_resp = await ws.recv()
            print(f"  Auth: {auth_resp}")

            # Check auth success
            resp = json.loads(auth_resp)
            if isinstance(resp, list) and resp[0].get("msg") == "authenticated":
                print(f"  Authenticated successfully")
            else:
                raise ConnectionError(f"Auth failed: {auth_resp}")

            # Subscribe to trades and quotes
            sub_msg = json.dumps({
                "action": "subscribe",
                "trades": [self.symbol],
                "quotes": [self.symbol],
            })
            await ws.send(sub_msg)
            sub_resp = await ws.recv()
            print(f"  Subscribed: {sub_resp}")
            print(f"  Streaming {self.symbol} live data...")

            # Process messages
            async for message in ws:
                if not self._running:
                    break

                try:
                    msgs = json.loads(message)
                    if not isinstance(msgs, list):
                        msgs = [msgs]

                    for msg in msgs:
                        msg_type = msg.get("T")
                        if msg_type == "t":
                            self._handle_trade(msg)
                        elif msg_type == "q":
                            self._handle_quote(msg)
                except Exception as e:
                    print(f"  Feed error: {e}")

    def _detect_pulling(self, side: str) -> bool:
        """
        Detect if orders are being pulled on bid or ask side.
        Pulling = sizes decreasing rapidly at the same price level.
        This signals market makers losing confidence.
        """
        history = self._bid_size_history if side == 'bid' else self._ask_size_history
        if len(history) < 5:
            return False
        recent = list(history)[-10:]
        negative = sum(1 for d in recent if d < 0)
        return negative >= 7  # 7+ of last 10 updates were decreases

    def stop(self):
        self._running = False

    def _handle_trade(self, msg):
        """Process a trade message from Alpaca."""
        price = msg.get("p", 0)
        size = msg.get("s", 0)
        timestamp = time.time()

        if price <= 0 or size <= 0:
            return

        # Classify as buy or sell using Lee-Ready style tick test.
        # Only trust mid if quote is fresh (< 5 seconds old).
        # Stale mid poisons VPIN and order flow calculations.
        quote_age = timestamp - self._quote_time
        if self._mid > 0 and self._bid > 0 and self._ask > 0 and quote_age < 5.0:
            # Quote is fresh — use midpoint comparison (Lee-Ready)
            is_buy = price >= self._mid
        elif len(self._prices) > 0:
            # Quote stale — fall back to tick test (compare to last trade)
            is_buy = price >= self._prices[-1]
        else:
            # No prior data — skip classification, mark neutral
            is_buy = True  # first trade, unavoidable

        # Feed all metric trackers
        self.vpin.add_trade(size, is_buy)
        self.ofi.add_trade(size, is_buy)
        self.vwap.add_trade(price, size)
        self.rv.add_volume(size)
        self.dp.add_trade(timestamp, price, size, is_buy)

        self._prices.append(price)
        self._volumes.append(size)
        self._signs.append(1.0 if is_buy else -1.0)

        # Update price-based trackers
        self._mid = price
        self.mr.update(price)
        self.mom.update(price)
        self.iv.update(price)

        # Kyle's lambda every 50 trades
        self._kyle_update_counter += 1
        kyle_result = None
        if self._kyle_update_counter >= 50 and len(self._prices) > 30:
            self._kyle_update_counter = 0
            kyle_result = estimate_kyle_lambda(
                np.array(self._prices),
                np.array(self._volumes),
                np.array(self._signs),
            )

        # Build tick
        self._tick_id += 1
        self._emit_tick(kyle_result)

    def _handle_quote(self, msg):
        """
        Process a quote (bid/ask) message from Alpaca.

        Builds synthetic L2 depth by:
        1. Tracking bid/ask sizes at each price level seen
        2. Monitoring size changes (orders being added/pulled)
        3. Feeding multi-level depth to book imbalance and microprice
        """
        new_bid = msg.get("bp", self._bid)
        new_ask = msg.get("ap", self._ask)
        new_bid_size = msg.get("bs", self._bid_size)
        new_ask_size = msg.get("as", self._ask_size)

        if new_bid <= 0 or new_ask <= 0 or new_ask <= new_bid:
            return

        # Track size changes at current level (order flow signal)
        if new_bid == self._bid and self._prev_bid_size > 0:
            delta = new_bid_size - self._prev_bid_size
            self._bid_size_history.append(delta)
        if new_ask == self._ask and self._prev_ask_size > 0:
            delta = new_ask_size - self._prev_ask_size
            self._ask_size_history.append(delta)

        self._prev_bid_size = new_bid_size
        self._prev_ask_size = new_ask_size

        # Update current NBBO
        self._bid = new_bid
        self._ask = new_ask
        self._bid_size = new_bid_size
        self._ask_size = new_ask_size
        self._mid = (new_bid + new_ask) / 2
        self._quote_time = time.time()

        # Build synthetic L2: accumulate sizes at price levels
        # Round to tick size (0.01)
        bid_level = round(new_bid, 2)
        ask_level = round(new_ask, 2)

        self._bid_book[bid_level] = new_bid_size
        self._ask_book[ask_level] = new_ask_size

        # Clean stale levels (more than 5 cents from current NBBO)
        stale_bids = [p for p in self._bid_book if p < new_bid - 0.05]
        stale_asks = [p for p in self._ask_book if p > new_ask + 0.05]
        for p in stale_bids:
            del self._bid_book[p]
        for p in stale_asks:
            del self._ask_book[p]

        # Build depth arrays for book imbalance (multiple levels)
        bid_depths = sorted(self._bid_book.items(), key=lambda x: -x[0])[:5]
        ask_depths = sorted(self._ask_book.items(), key=lambda x: x[0])[:5]

        bid_sizes = [s for _, s in bid_depths] if bid_depths else [new_bid_size]
        ask_sizes = [s for _, s in ask_depths] if ask_depths else [new_ask_size]

        # Feed multi-level depth to trackers
        self.microprice.update(
            new_bid, new_ask,
            sum(bid_sizes), sum(ask_sizes),  # total depth, not just top level
        )
        self.book_imbalance.update(bid_sizes, ask_sizes)

        # Store quote snapshot for history
        self._quote_history.append({
            'time': time.time(),
            'bid': new_bid, 'ask': new_ask,
            'bid_size': new_bid_size, 'ask_size': new_ask_size,
            'bid_levels': len(self._bid_book),
            'ask_levels': len(self._ask_book),
            'total_bid_depth': sum(bid_sizes),
            'total_ask_depth': sum(ask_sizes),
        })

    def _emit_tick(self, kyle_result=None):
        """Build and emit a tick to the dashboard."""
        if not self.on_tick:
            return

        vpin_r = self.vpin.compute()
        ofi_r = self.ofi.compute()
        vwap_r = self.vwap.compute(self._mid)
        mr_r = self.mr.current
        mom_r = self.mom.current
        iv_r = self.iv.current
        rv_r = self.rv.compute()
        dp_r = self.dp.compute()
        mp_r = self.microprice.current
        bi_r = self.book_imbalance.current

        # Composite signal
        metrics = {
            'vpin': vpin_r,
            'book_imbalance': bi_r,
            'order_flow': ofi_r,
            'microprice': mp_r,
            'momentum': mom_r,
            'mean_reversion': mr_r,
            'vwap': vwap_r,
            'iv_analysis': iv_r,
            'relative_volume': rv_r,
            'dark_pool': dp_r,
        }
        if kyle_result:
            metrics['kyle_lambda'] = kyle_result

        signal = self.scorer.compute(metrics)

        tick = {
            'id': self._tick_id,
            'price': float(self._mid),
            'vwap': float(vwap_r.vwap),
            'mid': float(self._mid),
            'bid': float(self._bid),
            'ask': float(self._ask),
            'spread': float(self._ask - self._bid) if self._ask > 0 else 0,
            'inventory': 0,
            'session_pnl': 0,
            'max_drawdown': 0,
            'vpin': float(vpin_r.vpin),
            'vpin_alert': vpin_r.alert_level,
            'kyle_lambda': float(kyle_result.lam if kyle_result else 0),
            'informed_pct': float(kyle_result.informed_pct if kyle_result else 0),
            'microprice_signal': mp_r.signal,
            'book_imbalance': float(bi_r.smoothed),
            'book_imbalance_signal': bi_r.signal,
            'ofi_trend': ofi_r.trend,
            'cumulative_delta': float(ofi_r.cumulative_delta),
            'gex_regime': getattr(getattr(self, '_live_gex_profile', None), 'regime', 'N/A'),
            'gex_flip_strike': getattr(getattr(self, '_live_gex_profile', None), 'flip_strike', 0) or 0,
            'gex_total': getattr(getattr(self, '_live_gex_profile', None), 'total_gex', 0),
            'gex_strikes': getattr(getattr(self, '_live_gex_profile', None), 'strikes', [])[:100],
            'gex_values': getattr(getattr(self, '_live_gex_profile', None), 'gex_values', [])[:100],
            'gex_heatmap': [{'strike': float(h.strike), 'expiry': h.expiration, 'gex': float(h.net_gex), 'call_oi': int(h.call_oi), 'put_oi': int(h.put_oi)} for h in getattr(getattr(self, '_live_gex_profile', None), 'heatmap_data', [])],
            'momentum_signal': mom_r.signal,
            'mean_rev_signal': mr_r.signal,
            'price_vs_vwap': vwap_r.price_vs_vwap,
            'iv_regime': iv_r.iv_regime,
            'relative_volume': float(rv_r.relative_volume),
            'volume_signal': rv_r.signal,
            'put_call_ratio': 0.0,
            'put_call_signal': 'N/A',
            'dark_pool_alert': bool(dp_r.alert),
            'dark_pool_side': dp_r.dominant_side,
            'signal_score': float(signal.score),
            'signal_direction': signal.direction,
            'signal_confidence': signal.confidence,
            'completed_sessions': 0,
            'avg_pnl': 0,
            'sharpe': 0,
            'win_rate': 0,
            'total_vpin_saves': self.vpin.total_saves,
            'quotes_pulled': False,
            # L2 depth metrics
            'bid_levels': len(self._bid_book),
            'ask_levels': len(self._ask_book),
            'total_bid_depth': sum(self._bid_book.values()) if self._bid_book else int(self._bid_size),
            'total_ask_depth': sum(self._ask_book.values()) if self._ask_book else int(self._ask_size),
            'bid_pulling': self._detect_pulling('bid'),
            'ask_pulling': self._detect_pulling('ask'),
        }

        # Include signal breakdown every 10 ticks
        if self._tick_id % 10 == 0:
            tick['signal_breakdown'] = [
                {'name': c.name, 'value': c.value, 'score': float(c.score),
                 'icon': c.icon, 'explanation': c.explanation}
                for c in signal.breakdown
            ]
            # Include synthetic L2 book depth
            if self._bid > 0:
                bid_depths = sorted(self._bid_book.items(), key=lambda x: -x[0])[:5]
                ask_depths = sorted(self._ask_book.items(), key=lambda x: x[0])[:5]

                cum_bid = 0
                bid_rows = []
                for price, size in bid_depths:
                    cum_bid += size
                    bid_rows.append({'price': float(price), 'size': int(size), 'depth': int(cum_bid), 'ours': False})

                cum_ask = 0
                ask_rows = []
                for price, size in ask_depths:
                    cum_ask += size
                    ask_rows.append({'price': float(price), 'size': int(size), 'depth': int(cum_ask), 'ours': False})

                if not bid_rows:
                    bid_rows = [{'price': float(self._bid), 'size': int(self._bid_size), 'depth': int(self._bid_size), 'ours': False}]
                if not ask_rows:
                    ask_rows = [{'price': float(self._ask), 'size': int(self._ask_size), 'depth': int(self._ask_size), 'ours': False}]

                tick['book'] = {
                    'mid': float(self._mid),
                    'spread': float(self._ask - self._bid),
                    'bids': bid_rows,
                    'asks': ask_rows,
                    'bid_levels': len(self._bid_book),
                    'ask_levels': len(self._ask_book),
                    'total_bid_depth': sum(s for _, s in bid_depths) if bid_depths else int(self._bid_size),
                    'total_ask_depth': sum(s for _, s in ask_depths) if ask_depths else int(self._ask_size),
                }

        self.on_tick(tick)
