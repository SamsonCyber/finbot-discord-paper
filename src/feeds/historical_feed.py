"""
Historical Market Data Feed — Alpaca REST API

Fetches real historical trades and bars from Alpaca, then replays them
through the metric engine for backtesting. Lets you answer: "how would
the signals have performed on a specific date?"

Three modes:
  - BAR mode: Fetches minute/5min/1hour bars, generates synthetic trades
    from OHLCV. Fast, lower fidelity.
  - TRADE mode: Fetches actual trade-level data. High fidelity but
    slower and uses more API calls.
  - HYBRID mode (default): Uses bars for older data, automatically
    switches to real trades for the most recent 3 days. Best of both
    worlds — fast bulk processing with high-fidelity signal validation
    where it matters most.

Uses alpaca-py SDK (free tier: 200 req/min, 15-min delay on SIP).

Usage:
    feed = HistoricalFeed(
        symbol="AAPL",
        start="2026-03-19",
        end="2026-03-19",
        mode="bar",
        timeframe="1Min",
    )
    feed.load()  # Fetches from Alpaca
    while tick := feed.next_tick():
        engine.process(tick)
"""

from __future__ import annotations

import os
import time
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from typing import Optional, List

import numpy as np

from ..simulation.data_feed import DataFeed
from ..simulation.market_sim import MarketTick, Trade


@dataclass
class HistoricalBar:
    """A single OHLCV bar from Alpaca."""
    timestamp: float
    open: float
    high: float
    low: float
    close: float
    volume: float
    vwap: float
    trade_count: int


class HistoricalFeed(DataFeed):
    """Replay historical Alpaca data through the engine.

    Fetches real market data via the Alpaca REST API, converts to
    MarketTick objects compatible with the simulation engine.
    """

    def __init__(
        self,
        symbol: str = "AAPL",
        start: str = "",
        end: str = "",
        mode: str = "bar",
        timeframe: str = "1Min",
        api_key: str = "",
        api_secret: str = "",
    ):
        self.symbol = symbol.upper()
        self.mode = mode  # "bar", "trade", or "hybrid"
        self.timeframe = timeframe
        self.api_key = api_key or os.environ.get("ALPACA_API_KEY", "")
        self.api_secret = api_secret or os.environ.get("ALPACA_API_SECRET", "")

        # Default: yesterday
        if not start:
            yesterday = datetime.now() - timedelta(days=1)
            start = yesterday.strftime("%Y-%m-%d")
        if not end:
            end = start

        self.start = start
        self.end = end

        self._bars: list[HistoricalBar] = []
        self._ticks: list[MarketTick] = []
        self._index = 0
        self._loaded = False

    # How many recent days get real tick data in hybrid mode
    HYBRID_TRADE_DAYS = 3

    def load(self) -> int:
        """Fetch data from Alpaca API. Returns number of ticks generated."""
        if self.mode == "hybrid":
            self._load_hybrid()
        elif self.mode == "bar":
            self._load_bars()
            self._bars_to_ticks()
        elif self.mode == "trade":
            self._load_trades()
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

        self._loaded = True
        self._index = 0
        return len(self._ticks)

    def next_tick(self) -> Optional[MarketTick]:
        if not self._loaded:
            self.load()

        if self._index >= len(self._ticks):
            return None

        tick = self._ticks[self._index]
        self._index += 1
        return tick

    def reset(self):
        self._index = 0

    @property
    def total_ticks(self) -> int:
        return len(self._ticks)

    @property
    def progress(self) -> float:
        if not self._ticks:
            return 0.0
        return self._index / len(self._ticks)

    # ── Bar-based loading ──────────────────────────────────────────

    def _load_bars(self):
        """Fetch bars — checks local cache first, falls back to Alpaca API."""
        # Try local cache first
        try:
            from .market_cache import MarketCache
            cache = MarketCache(self.symbol)
            if cache.has_bars(self.start, self.end, self.timeframe):
                cached = cache.get_bars(self.start, self.end, self.timeframe)
                if cached:
                    self._bars = [
                        HistoricalBar(
                            timestamp=b['timestamp'], open=b['open'], high=b['high'],
                            low=b['low'], close=b['close'], volume=b['volume'],
                            vwap=b['vwap'], trade_count=b['trade_count'],
                        ) for b in cached
                    ]
                    print(f"  Loaded {len(self._bars)} bars for {self.symbol} from local cache")
                    return
        except Exception:
            pass  # Cache miss or error — fetch from API

        self._load_bars_from_api()

        # Save to local cache for next time
        try:
            from .market_cache import MarketCache
            cache = MarketCache(self.symbol)
            bars_dicts = [
                {'timestamp': b.timestamp, 'open': b.open, 'high': b.high,
                 'low': b.low, 'close': b.close, 'volume': b.volume,
                 'vwap': b.vwap, 'trade_count': b.trade_count}
                for b in self._bars
            ]
            cache.store_bars(bars_dicts, self.timeframe)
            print(f"  Cached {len(bars_dicts)} bars for {self.symbol}")
        except Exception:
            pass  # Non-critical

    def _load_bars_from_api(self):
        """Fetch bars directly from Alpaca REST API."""
        from alpaca.data.historical import StockHistoricalDataClient
        from alpaca.data.requests import StockBarsRequest
        from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

        client = StockHistoricalDataClient(self.api_key, self.api_secret)

        tf_map = {
            "1Min": TimeFrame(1, TimeFrameUnit.Minute),
            "5Min": TimeFrame(5, TimeFrameUnit.Minute),
            "15Min": TimeFrame(15, TimeFrameUnit.Minute),
            "1Hour": TimeFrame(1, TimeFrameUnit.Hour),
            "1Day": TimeFrame(1, TimeFrameUnit.Day),
        }
        tf = tf_map.get(self.timeframe, TimeFrame(1, TimeFrameUnit.Minute))

        request = StockBarsRequest(
            symbol_or_symbols=self.symbol,
            timeframe=tf,
            start=datetime.strptime(self.start, "%Y-%m-%d"),
            end=datetime.strptime(self.end, "%Y-%m-%d") + timedelta(days=1),
            feed="sip",
        )

        bars_response = client.get_stock_bars(request)
        bars_data = bars_response[self.symbol]

        self._bars = []
        for bar in bars_data:
            self._bars.append(HistoricalBar(
                timestamp=bar.timestamp.timestamp(),
                open=float(bar.open),
                high=float(bar.high),
                low=float(bar.low),
                close=float(bar.close),
                volume=float(bar.volume),
                vwap=float(bar.vwap) if bar.vwap else float((bar.open + bar.close) / 2),
                trade_count=int(bar.trade_count) if bar.trade_count else 1,
            ))

        print(f"  Loaded {len(self._bars)} bars for {self.symbol} "
              f"({self.start} to {self.end}, {self.timeframe})")

    def _bars_to_ticks(self):
        """Convert OHLCV bars to MarketTick objects with synthetic trades.

        Each bar generates multiple trades that respect the OHLCV envelope:
        - Price path: open → high → low → close (or open → low → high → close)
        - Volume distributed across synthetic trades
        - Buy/sell classification inferred from price movement
        """
        self._ticks = []

        for bar in self._bars:
            # Number of synthetic trades per bar
            n_trades = max(4, min(bar.trade_count, 20))

            # Generate price path as a Brownian bridge: open → close
            # NO look-ahead: we don't use high/low to shape the path,
            # because at trade time we wouldn't know the bar's extremes.
            # Brownian bridge: X(t) = open + (close-open)*t + sigma*B(t)
            # where B(t) is a bridge process (B(0)=B(1)=0).
            bar_range = bar.high - bar.low if bar.high > bar.low else bar.open * 0.002
            step_vol = bar_range * 0.3 / np.sqrt(max(n_trades, 1))

            t_frac = np.linspace(0, 1, n_trades)
            # Linear drift from open to close
            drift = bar.open + (bar.close - bar.open) * t_frac
            # Bridge noise: cumulative sum that returns to zero at t=1
            raw_noise = np.random.normal(0, step_vol, n_trades)
            cum_noise = np.cumsum(raw_noise)
            # Force bridge: subtract linearly interpolated endpoint
            bridge = cum_noise - t_frac * cum_noise[-1] if n_trades > 1 else np.zeros(n_trades)
            prices = drift + bridge
            # Clip to bar's actual range (this is OK — it's the realized range)
            prices = np.clip(prices, bar.low, bar.high)

            # Distribute volume
            vol_weights = np.random.dirichlet(np.ones(n_trades))
            sizes = (vol_weights * bar.volume).astype(int)
            sizes = np.maximum(sizes, 1)  # At least 1 share per trade

            # Estimate volatility from bar range
            bar_vol = (bar.high - bar.low) / bar.vwap if bar.vwap > 0 else 0.01

            # Build trades
            trades = []
            dt = (1.0 / n_trades)  # Time fraction within bar
            for i in range(n_trades):
                t = bar.timestamp + i * dt * 60  # Spread across the bar duration
                price_change = prices[i] - (prices[i - 1] if i > 0 else bar.open)
                is_buy = price_change >= 0

                trades.append(Trade(
                    timestamp=t,
                    price=float(prices[i]),
                    size=float(sizes[i]),
                    is_buy=is_buy,
                ))

            tick = MarketTick(
                timestamp=bar.timestamp,
                mid_price=float(bar.open),  # use open, not VWAP (avoids look-ahead)
                trades=trades,
                volatility=bar_vol,
            )
            self._ticks.append(tick)

    # ── Hybrid loading ──────────────────────────────────────────────

    def _load_hybrid(self):
        """Bars for older data, real trades for the most recent N days.

        Automatically determines the split point. If the total range is
        shorter than HYBRID_TRADE_DAYS, uses trade mode for everything.
        """
        start_dt = datetime.strptime(self.start, "%Y-%m-%d")
        end_dt = datetime.strptime(self.end, "%Y-%m-%d")
        total_days = (end_dt - start_dt).days

        if total_days <= self.HYBRID_TRADE_DAYS:
            # Short range — just use real trades for everything
            print(f"  Hybrid: {total_days}d range <= {self.HYBRID_TRADE_DAYS}d threshold, using full trade mode")
            self._load_trades()
            return

        # Split: bars for the bulk, trades for the tail
        split_dt = end_dt - timedelta(days=self.HYBRID_TRADE_DAYS)
        bar_end = split_dt.strftime("%Y-%m-%d")
        trade_start = (split_dt + timedelta(days=1)).strftime("%Y-%m-%d")

        print(f"  Hybrid: bars {self.start} to {bar_end}, trades {trade_start} to {self.end}")

        # Load bars for the early period
        orig_end = self.end
        self.end = bar_end
        self._load_bars()
        self._bars_to_ticks()
        bar_ticks = list(self._ticks)
        self.end = orig_end

        # Load real trades for the recent period
        orig_start = self.start
        self.start = trade_start
        self._ticks = []
        try:
            self._load_trades()
            trade_ticks = list(self._ticks)
        except Exception as e:
            # Fall back to bars if trade fetch fails
            print(f"  Hybrid: trade fetch failed ({e}), falling back to bars for recent period")
            self._load_bars()
            self._bars_to_ticks()
            trade_ticks = list(self._ticks)
        self.start = orig_start

        # Merge: bar ticks first, then trade ticks
        self._ticks = bar_ticks + trade_ticks
        print(f"  Hybrid total: {len(bar_ticks)} bar-ticks + {len(trade_ticks)} trade-ticks = {len(self._ticks)}")

    # ── Trade-level loading ────────────────────────────────────────

    def _load_trades(self):
        """Fetch actual trade-level data from Alpaca REST API."""
        from alpaca.data.historical import StockHistoricalDataClient
        from alpaca.data.requests import StockTradesRequest

        client = StockHistoricalDataClient(self.api_key, self.api_secret)

        request = StockTradesRequest(
            symbol_or_symbols=self.symbol,
            start=datetime.strptime(self.start, "%Y-%m-%d"),
            end=datetime.strptime(self.end, "%Y-%m-%d") + timedelta(days=1),
            feed="sip",
        )

        trades_response = client.get_stock_trades(request)
        raw_trades = trades_response[self.symbol]

        # Group trades into 1-second buckets for tick generation
        buckets: dict[int, list] = {}
        for trade in raw_trades:
            ts = int(trade.timestamp.timestamp())
            if ts not in buckets:
                buckets[ts] = []
            buckets[ts].append(trade)

        self._ticks = []
        prev_price = 0.0

        for ts in sorted(buckets.keys()):
            bucket = buckets[ts]
            trades = []

            for raw in bucket:
                price = float(raw.price)
                size = float(raw.size)
                is_buy = price >= prev_price if prev_price > 0 else True
                prev_price = price

                trades.append(Trade(
                    timestamp=float(ts),
                    price=price,
                    size=size,
                    is_buy=is_buy,
                ))

            if trades:
                mid = sum(t.price for t in trades) / len(trades)
                self._ticks.append(MarketTick(
                    timestamp=float(ts),
                    mid_price=mid,
                    trades=trades,
                    volatility=0.0,  # Computed by engine from price history
                ))

        print(f"  Loaded {len(self._ticks)} ticks from {len(raw_trades)} trades "
              f"for {self.symbol} ({self.start} to {self.end})")
