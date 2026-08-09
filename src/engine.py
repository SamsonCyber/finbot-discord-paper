"""
Simulation Engine — Main Loop (v2)

Integrates all 17 quantitative metrics:
- Microstructure: VPIN, Kyle's λ, Hawkes, A-S, microprice, book imbalance, OFI
- Options: GEX, IV analysis, put/call ratio
- Price/Volume: VWAP, relative volume, mean reversion, momentum
- Detection: dark pool, composite signal score
"""

import logging
import numpy as np
import time
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Callable, Any

log = logging.getLogger("engine")

from .models.kyle_lambda import estimate_kyle_lambda
from .models.vpin import VPINTracker
from .models.avellaneda_stoikov import AvellanedaStoikovMM
from .models.microprice import MicropriceTracker
from .models.book_imbalance import BookImbalanceTracker
from .models.order_flow import OrderFlowTracker
from .models.gex import compute_gex, generate_synthetic_chain
from .feeds.options_scanner import fetch_live_options_chain
from .models.vwap import VWAPTracker
from .models.iv_analysis import IVTracker
from .models.put_call_ratio import PutCallTracker
from .models.relative_volume import RelativeVolumeTracker
from .models.mean_reversion import MeanReversionTracker
from .models.momentum import MomentumTracker
from .models.dark_pool import DarkPoolTracker
from .models.signal_score import SignalScorer
from .models.hawkes import HawkesProcess

from .simulation.data_feed import SimulatedFeed
from .simulation.order_book import generate_book, OrderBook
from .session_monitor import SessionMonitor


@dataclass
class SessionResult:
    session_id: int
    final_pnl: float
    max_drawdown: float
    n_fills: int
    avg_spread: float
    vpin_saves: int
    final_inventory: float
    profitable: bool


@dataclass
class EngineState:
    """Complete state exposed to the web dashboard via WebSocket."""

    # Tick info
    tick: int = 0
    time_remaining: float = 390.0

    # Market maker
    mid_price: float = 100.0
    bid: float = 99.99
    ask: float = 100.01
    inventory: float = 0.0
    session_pnl: float = 0.0
    max_drawdown: float = 0.0
    spread: float = 0.02
    quotes_pulled: bool = False

    # VPIN
    vpin: float = 0.0
    vpin_alert: str = "NORMAL"

    # Kyle's Lambda
    kyle_lambda: float = 0.0
    informed_pct: float = 0.0

    # Microprice
    microprice: float = 100.0
    microprice_signal: str = "NEUTRAL"
    microprice_premium: float = 0.0

    # Book Imbalance
    book_imbalance: float = 0.5
    book_imbalance_signal: str = "NEUTRAL"

    # Order Flow
    cumulative_delta: float = 0.0
    ofi_trend: str = "BALANCED"
    ofi_buy_ratio: float = 0.5

    # GEX
    gex_regime: str = "POSITIVE"
    gex_flip_strike: float = 0.0
    gex_total: float = 0.0
    gex_strikes: list = field(default_factory=list)
    gex_values: list = field(default_factory=list)
    gex_heatmap: list = field(default_factory=list)  # [{strike, expiry, gex}, ...]

    # VWAP
    vwap: float = 100.0
    vwap_upper_1: float = 100.0
    vwap_lower_1: float = 100.0
    price_vs_vwap: str = "AT"

    # IV Analysis
    current_iv: float = 0.25
    iv_percentile: float = 0.5
    rv_iv_spread: float = 0.0
    iv_regime: str = "NORMAL"

    # Put/Call
    put_call_ratio: float = 0.8
    put_call_signal: str = "NEUTRAL"

    # Relative Volume
    relative_volume: float = 1.0
    volume_signal: str = "NORMAL"

    # Mean Reversion
    z_score: float = 0.0
    mean_rev_signal: str = "NEUTRAL"

    # Momentum
    momentum_composite: float = 0.0
    momentum_signal: str = "FLAT"

    # Dark Pool
    dark_pool_alert: bool = False
    dark_pool_side: str = "MIXED"
    large_print_count: int = 0

    # Hawkes Process (order flow clustering)
    hawkes_branching: float = 0.5
    hawkes_intensity: float = 1.0
    hawkes_regime: str = "CALM"  # CALM / ACTIVE / HOT

    # VIX (macro volatility regime — populated from live data when available)
    vix_current: float = 0.0
    vix_percentile: float = 0.5       # percentile in 52-week range (0-1)
    vix_term_ratio: float = 1.0       # VIX/VIX3M ratio
    vix_regime: str = "NORMAL"        # CALM / NORMAL / ELEVATED / CRISIS

    # RV/IV premium signal (surfaced from iv_analysis)
    premium_signal: str = "NEUTRAL"  # BUY_PREMIUM / SELL_PREMIUM / NEUTRAL

    # Composite Signal
    signal_score: float = 5.0
    signal_direction: str = "NEUTRAL"
    signal_confidence: str = "LOW"
    signal_breakdown: list = field(default_factory=list)

    # Order book
    book: Optional[Any] = None

    # Aggregate stats
    completed_sessions: int = 0
    session_pnls: List[float] = field(default_factory=list)
    avg_pnl: float = 0.0
    sharpe: float = 0.0
    win_rate: float = 0.0
    total_vpin_saves: int = 0

    # Recent fills
    recent_fills: list = field(default_factory=list)

    # Price history for charts
    price_history: list = field(default_factory=list)
    vwap_history: list = field(default_factory=list)
    vpin_history: list = field(default_factory=list)
    ofi_history: list = field(default_factory=list)

    # Control
    running: bool = True
    speed: float = 1.0
    mode: str = "simulation"  # "simulation" or "live"
    symbol: str = "SIM"

    def to_json(self) -> dict:
        """Serialize to JSON-safe dict for WebSocket."""
        def _conv(v):
            """Convert numpy types to native Python."""
            if isinstance(v, (np.bool_,)):
                return bool(v)
            if isinstance(v, (np.integer,)):
                return int(v)
            if isinstance(v, (np.floating,)):
                return float(v)
            if isinstance(v, np.ndarray):
                return [_conv(x) for x in v.tolist()]
            if isinstance(v, list):
                return [_conv(x) for x in v]
            return v

        d = {}
        for key, val in self.__dict__.items():
            if key == 'book' and val is not None:
                d['book'] = {
                    'mid': float(val.mid),
                    'spread': float(val.spread),
                    'bids': [{'price': float(l.price), 'size': int(l.size), 'depth': int(l.cumulative_depth), 'ours': bool(l.is_ours)} for l in val.bids],
                    'asks': [{'price': float(l.price), 'size': int(l.size), 'depth': int(l.cumulative_depth), 'ours': bool(l.is_ours)} for l in val.asks],
                }
            elif key == 'recent_fills':
                d['recent_fills'] = [
                    {'timestamp': float(f.timestamp), 'side': f.side, 'price': float(f.price),
                     'size': float(f.size), 'inventory_after': float(f.inventory_after)}
                    for f in val
                ]
            elif key == 'signal_breakdown':
                d['signal_breakdown'] = [
                    {'name': c.name, 'value': c.value, 'score': float(c.score),
                     'icon': c.icon, 'explanation': c.explanation}
                    for c in val
                ] if val else []
            elif isinstance(val, (int, float, str, bool)):
                d[key] = val
            elif isinstance(val, list):
                d[key] = _conv(val)
            elif val is None:
                d[key] = None
            else:
                d[key] = _conv(val)
        return d


class Engine:
    """Main simulation engine with all 17 metrics."""

    def __init__(
        self,
        initial_price: float = 100.0,
        annual_vol: float = 0.25,
        session_ticks: int = 2000,
        mm_gamma: float = 0.01,
        mm_kappa: float = 1.5,
        max_inventory: int = 500,
        vpin_bucket_volume: float = 500.0,
        kyle_update_interval: int = 100,
        gex_update_interval: int = 200,
        seed: Optional[int] = None,
        live_gex_symbol: Optional[str] = None,
    ):
        self.initial_price = initial_price
        self.annual_vol = annual_vol
        self.session_ticks = session_ticks
        self.kyle_update_interval = kyle_update_interval
        self.gex_update_interval = gex_update_interval
        self.seed = seed

        # Core MM
        self.mm = AvellanedaStoikovMM(
            gamma=mm_gamma, kappa=mm_kappa,
            sigma=annual_vol / np.sqrt(250 * 390),
            T_horizon=session_ticks, max_inventory=max_inventory,
        )

        # All trackers
        self.vpin_tracker = VPINTracker(bucket_volume=vpin_bucket_volume)
        self.microprice_tracker = MicropriceTracker()
        self.book_imbalance_tracker = BookImbalanceTracker()
        self.ofi_tracker = OrderFlowTracker()
        self.vwap_tracker = VWAPTracker()
        self.iv_tracker = IVTracker()
        self.pc_tracker = PutCallTracker()
        self.rv_tracker = RelativeVolumeTracker()
        self.mr_tracker = MeanReversionTracker()
        self.mom_tracker = MomentumTracker()
        self.dp_tracker = DarkPoolTracker()
        self.signal_scorer = SignalScorer()  # symbol set later via state.symbol
        self.hawkes = HawkesProcess(mu=2.0, alpha=0.8, beta=2.5)
        self._trade_timestamps: List[float] = []

        self.state = EngineState()
        self.session_monitor = SessionMonitor()
        self._session_state = None  # Latest SessionState snapshot
        self._strategy_evaluator = None  # Set by server.py after creation
        self._strategy_result = None  # Latest StrategyEvaluator result

        # Kyle's lambda data
        self._prices: List[float] = []
        self._volumes: List[float] = []
        self._signs: List[float] = []

        # GEX cache
        self._gex_profile = None
        self._live_gex_symbol = live_gex_symbol
        self._live_gex_chain: list[dict] | None = None
        self._live_gex_spot: float | None = None
        self._live_gex_last_fetch: float = 0

    async def refresh_live_gex(self):
        """Fetch real options chain for the configured symbol.

        Call this periodically (e.g. every 5 min) from the server's async loop.
        The engine's synchronous tick loop uses the cached chain.
        """
        if not self._live_gex_symbol:
            return

        import time as _time
        now = _time.time()
        # Rate limit: at most once per 5 minutes
        if now - self._live_gex_last_fetch < 300:
            return

        try:
            chain, spot = await fetch_live_options_chain(
                self._live_gex_symbol,
            )
            if chain:
                self._live_gex_chain = chain
                self._live_gex_spot = spot
                self._live_gex_last_fetch = now
                # Immediately recompute GEX with fresh data
                self._gex_profile = compute_gex(spot or self.initial_price, chain)
                log.info("Live GEX updated: %s — %d contracts, spot=%.2f, regime=%s",
                         self._live_gex_symbol, len(chain),
                         spot or 0, self._gex_profile.regime)
        except Exception as e:
            log.warning("Live GEX fetch failed for %s: %s", self._live_gex_symbol, e)

    def run_session(
        self,
        session_id: int,
        on_tick: Optional[Callable] = None,
        tick_delay: float = 0.0,
    ) -> SessionResult:
        """Run one complete trading session with all 17 metrics."""

        # Reset
        self.mm.reset()
        self.vpin_tracker = VPINTracker(bucket_volume=500.0)
        self.ofi_tracker = OrderFlowTracker()
        self.vwap_tracker = VWAPTracker()
        self.microprice_tracker = MicropriceTracker()
        self.book_imbalance_tracker = BookImbalanceTracker()
        self.iv_tracker = IVTracker()
        self.dp_tracker = DarkPoolTracker()
        self.mr_tracker = MeanReversionTracker()
        self.mom_tracker = MomentumTracker()
        self._prices, self._volumes, self._signs = [], [], []
        spreads = []

        # Clear per-session chart histories
        self.state.price_history = []
        self.state.vwap_history = []
        self.state.vpin_history = []
        self.state.ofi_history = []

        feed = SimulatedFeed(
            initial_price=self.initial_price,
            annual_vol=self.annual_vol,
            session_ticks=self.session_ticks,
            seed=(self.seed + session_id) if self.seed else None,
        )

        for tick_num in range(self.session_ticks):
            if not self.state.running:
                break

            tick = feed.next_tick()
            if tick is None:
                break

            time_remaining = max(1, self.session_ticks - tick_num)
            mid = tick.mid_price

            # === Process all trades through metrics ===
            for trade in tick.trades:
                self.vpin_tracker.add_trade(trade.size, trade.is_buy)
                self.ofi_tracker.add_trade(trade.size, trade.is_buy)
                self.vwap_tracker.add_trade(trade.price, trade.size)
                self.rv_tracker.add_volume(trade.size)
                self.dp_tracker.add_trade(tick.timestamp, trade.price, trade.size, trade.is_buy)
                self._prices.append(trade.price)
                self._volumes.append(trade.size)
                self._signs.append(1.0 if trade.is_buy else -1.0)
                self._trade_timestamps.append(tick.timestamp)

            # === Compute all metrics ===
            vpin_reading = self.vpin_tracker.compute()
            ofi_reading = self.ofi_tracker.compute()
            vwap_reading = self.vwap_tracker.compute(mid)
            mr_reading = self.mr_tracker.update(mid)
            mom_reading = self.mom_tracker.update(mid)
            iv_reading = self.iv_tracker.update(mid)
            rv_reading = self.rv_tracker.compute()
            dp_reading = self.dp_tracker.compute()

            # Book imbalance + microprice (from simulated book)
            book = generate_book(mid, self.mm.state.bid or mid - 0.01, self.mm.state.ask or mid + 0.01)
            bid_vols = [l.size for l in book.bids]
            ask_vols = [l.size for l in book.asks]
            bi_reading = self.book_imbalance_tracker.update(bid_vols, ask_vols)

            top_bid_vol = bid_vols[0] if bid_vols else 50
            top_ask_vol = ask_vols[0] if ask_vols else 50
            mp_reading = self.microprice_tracker.update(
                book.bids[0].price if book.bids else mid - 0.01,
                book.asks[0].price if book.asks else mid + 0.01,
                top_bid_vol, top_ask_vol,
            )

            # Kyle's lambda (periodic)
            kyle = None
            if tick_num % self.kyle_update_interval == 0 and len(self._prices) > 50:
                kyle = estimate_kyle_lambda(
                    np.array(self._prices), np.array(self._volumes), np.array(self._signs),
                )

            # Hawkes process (periodic — fit every 50 ticks)
            if tick_num % 50 == 0 and len(self._trade_timestamps) > 20:
                try:
                    recent_ts = self._trade_timestamps[-500:]
                    hawkes_params = self.hawkes.fit(np.array(recent_ts))
                    s = self.state
                    s.hawkes_branching = round(hawkes_params.branching_ratio, 3)
                    s.hawkes_intensity = round(hawkes_params.avg_intensity, 2)
                    if hawkes_params.branching_ratio > 0.85:
                        s.hawkes_regime = "HOT"
                    elif hawkes_params.branching_ratio > 0.7:
                        s.hawkes_regime = "ACTIVE"
                    else:
                        s.hawkes_regime = "CALM"
                except Exception:
                    pass

            # GEX (periodic, expensive)
            if tick_num % self.gex_update_interval == 0:
                if self._live_gex_chain is not None:
                    # Use cached live chain (fetched async by _refresh_live_gex)
                    spot = self._live_gex_spot or mid
                    self._gex_profile = compute_gex(spot, self._live_gex_chain)
                else:
                    chain = generate_synthetic_chain(mid, seed=tick_num)
                    self._gex_profile = compute_gex(mid, chain)

            # Synthetic put/call
            pc_reading = self.pc_tracker.update(
                put_volume=np.random.exponential(5000),
                call_volume=np.random.exponential(6000),
            )

            # === Composite signal ===
            metrics = {
                'vpin': vpin_reading,
                'book_imbalance': bi_reading,
                'order_flow': ofi_reading,
                'microprice': mp_reading,
                'momentum': mom_reading,
                'mean_reversion': mr_reading,
                'vwap': vwap_reading,
                'iv_analysis': iv_reading,
                'relative_volume': rv_reading,
                'put_call_ratio': pc_reading,
                'dark_pool': dp_reading,
            }
            if kyle:
                metrics['kyle_lambda'] = kyle
            if self._gex_profile:
                metrics['gex'] = self._gex_profile

            signal = self.signal_scorer.compute(metrics)

            # Strategy evaluator (every 50 ticks — runs all blueprints in parallel)
            if tick_num % 50 == 0 and hasattr(self, '_strategy_evaluator') and self._strategy_evaluator:
                try:
                    self._strategy_result = self._strategy_evaluator.evaluate(metrics)
                except Exception:
                    pass

            # === Market maker quotes ===
            bid, ask = self.mm.quote(mid, time_remaining, vpin_reading.spread_multiplier)
            spreads.append(ask - bid if ask < float('inf') else 0)

            # === Fill matching ===
            fill_probability = 0.15
            max_fill = 50
            if not self.mm.state.quotes_pulled:
                for trade in tick.trades:
                    if np.random.random() > fill_probability:
                        continue
                    if not trade.is_buy and trade.price <= bid:
                        fs = max(0, min(trade.size, max_fill, self.mm.max_inventory - self.mm.state.inventory))
                        if fs > 0:
                            self.mm.fill_bid(bid, fs, tick.timestamp)
                    elif trade.is_buy and trade.price >= ask:
                        fs = max(0, min(trade.size, max_fill, self.mm.max_inventory + self.mm.state.inventory))
                        if fs > 0:
                            self.mm.fill_ask(ask, fs, tick.timestamp)

            self.mm.mark_to_market(mid)

            # === Update state for dashboard ===
            s = self.state
            s.tick = tick_num
            s.time_remaining = time_remaining
            s.mid_price = mid
            s.bid = bid
            s.ask = ask
            s.inventory = self.mm.state.inventory
            s.session_pnl = self.mm.state.session_pnl
            s.max_drawdown = self.mm.state.max_drawdown
            s.spread = self.mm.state.spread
            s.quotes_pulled = self.mm.state.quotes_pulled

            s.vpin = vpin_reading.vpin
            s.vpin_alert = vpin_reading.alert_level
            s.total_vpin_saves = self.vpin_tracker.total_saves

            if kyle:
                s.kyle_lambda = kyle.lam
                s.informed_pct = kyle.informed_pct

            s.microprice = mp_reading.microprice
            s.microprice_signal = mp_reading.signal
            s.microprice_premium = mp_reading.premium

            s.book_imbalance = bi_reading.smoothed
            s.book_imbalance_signal = bi_reading.signal

            s.cumulative_delta = ofi_reading.cumulative_delta
            s.ofi_trend = ofi_reading.trend
            s.ofi_buy_ratio = ofi_reading.ratio

            if self._gex_profile:
                s.gex_regime = self._gex_profile.regime
                s.gex_flip_strike = self._gex_profile.flip_strike or 0
                s.gex_total = self._gex_profile.total_gex
                s.gex_strikes = self._gex_profile.strikes[:100]
                s.gex_values = self._gex_profile.gex_values[:100]
                # Heatmap: per-expiry breakdown
                heatmap = []
                for h in self._gex_profile.heatmap_data:
                    heatmap.append({
                        'strike': float(h.strike),
                        'expiry': h.expiration,
                        'gex': float(h.net_gex),
                        'call_oi': int(h.call_oi),
                        'put_oi': int(h.put_oi),
                    })
                s.gex_heatmap = heatmap

            s.vwap = vwap_reading.vwap
            s.vwap_upper_1 = vwap_reading.upper_1
            s.vwap_lower_1 = vwap_reading.lower_1
            s.price_vs_vwap = vwap_reading.price_vs_vwap

            s.current_iv = iv_reading.current_iv
            s.iv_percentile = iv_reading.iv_percentile
            s.rv_iv_spread = iv_reading.rv_iv_spread
            s.iv_regime = iv_reading.iv_regime
            s.premium_signal = iv_reading.premium_signal

            s.put_call_ratio = pc_reading.ratio
            s.put_call_signal = pc_reading.signal

            s.relative_volume = rv_reading.relative_volume
            s.volume_signal = rv_reading.signal

            s.z_score = mr_reading.composite_z
            s.mean_rev_signal = mr_reading.signal

            s.momentum_composite = mom_reading.composite
            s.momentum_signal = mom_reading.signal

            s.dark_pool_alert = dp_reading.alert
            s.dark_pool_side = dp_reading.dominant_side
            s.large_print_count = dp_reading.large_print_count

            s.signal_score = signal.score
            s.signal_direction = signal.direction
            s.signal_confidence = signal.confidence
            s.signal_breakdown = signal.breakdown

            s.book = book
            s.recent_fills = self.mm.state.fills[-10:]

            # Chart histories (keep last 300 points for performance)
            s.price_history.append(mid)
            s.vwap_history.append(vwap_reading.vwap)
            s.vpin_history.append(vpin_reading.vpin)
            s.ofi_history.append(ofi_reading.cumulative_delta)
            for hist in [s.price_history, s.vwap_history, s.vpin_history, s.ofi_history]:
                if len(hist) > 300:
                    del hist[0]

            # Session monitor evaluation (throttled — every 50 ticks in sim, every tick in live)
            if tick_num % 50 == 0 or s.mode == "live":
                try:
                    self._session_state = self.session_monitor.evaluate(s)
                except Exception:
                    pass

            if on_tick:
                on_tick(s)

            if tick_delay > 0:
                time.sleep(tick_delay / s.speed)

        # Session complete
        final_pnl = self.mm.state.session_pnl
        self.rv_tracker.end_session()

        result = SessionResult(
            session_id=session_id, final_pnl=final_pnl,
            max_drawdown=self.mm.state.max_drawdown,
            n_fills=self.mm.state.n_fills,
            avg_spread=np.mean(spreads) if spreads else 0,
            vpin_saves=self.vpin_tracker.total_saves,
            final_inventory=self.mm.state.inventory,
            profitable=final_pnl > 0,
        )

        s = self.state
        s.session_pnls.append(final_pnl)
        s.completed_sessions += 1
        s.avg_pnl = np.mean(s.session_pnls)
        pnls = s.session_pnls
        if len(pnls) > 1 and np.std(pnls) > 0:
            s.sharpe = np.mean(pnls) / np.std(pnls)
        s.win_rate = np.mean([p > 0 for p in pnls])

        return result

    def _process_historical_tick(
        self,
        tick,
        on_tick: Optional[Callable] = None,
        tick_delay: float = 0.0,
    ):
        """Process a single historical MarketTick through all metrics.

        Same computation as run_session's inner loop, but designed for
        external feed replay (backtesting). Caller drives the tick-by-tick
        loop; this method just processes and updates state.
        """
        if not self.state.running:
            return

        self.state.tick += 1
        tick_num = self.state.tick
        mid = tick.mid_price

        # Feed trades through all metric trackers
        for trade in tick.trades:
            self.vpin_tracker.add_trade(trade.size, trade.is_buy)
            self.ofi_tracker.add_trade(trade.size, trade.is_buy)
            self.vwap_tracker.add_trade(trade.price, trade.size)
            self.rv_tracker.add_volume(trade.size)
            self.dp_tracker.add_trade(tick.timestamp, trade.price, trade.size, trade.is_buy)
            self._prices.append(trade.price)
            self._volumes.append(trade.size)
            self._signs.append(1.0 if trade.is_buy else -1.0)

        # Compute all metrics
        vpin_reading = self.vpin_tracker.compute()
        ofi_reading = self.ofi_tracker.compute()
        vwap_reading = self.vwap_tracker.compute(mid)
        mr_reading = self.mr_tracker.update(mid)
        mom_reading = self.mom_tracker.update(mid)
        iv_reading = self.iv_tracker.update(mid)
        rv_reading = self.rv_tracker.compute()
        dp_reading = self.dp_tracker.compute()

        # Synthetic book from spread (historical data doesn't have L2)
        spread_est = max(0.01, mid * 0.001)
        book = generate_book(mid, mid - spread_est, mid + spread_est)
        bid_vols = [l.size for l in book.bids]
        ask_vols = [l.size for l in book.asks]
        bi_reading = self.book_imbalance_tracker.update(bid_vols, ask_vols)
        mp_reading = self.microprice_tracker.update(
            book.bids[0].price if book.bids else mid - 0.01,
            book.asks[0].price if book.asks else mid + 0.01,
            bid_vols[0] if bid_vols else 50,
            ask_vols[0] if ask_vols else 50,
        )

        # Kyle's lambda (periodic)
        kyle = None
        if tick_num % self.kyle_update_interval == 0 and len(self._prices) > 50:
            kyle = estimate_kyle_lambda(
                np.array(self._prices), np.array(self._volumes), np.array(self._signs),
            )

        # Synthetic put/call (no options data in historical bars)
        pc_reading = self.pc_tracker.update(
            put_volume=np.random.exponential(5000),
            call_volume=np.random.exponential(6000),
        )

        # Composite signal
        metrics = {
            'vpin': vpin_reading,
            'book_imbalance': bi_reading,
            'order_flow': ofi_reading,
            'microprice': mp_reading,
            'momentum': mom_reading,
            'mean_reversion': mr_reading,
            'vwap': vwap_reading,
            'iv_analysis': iv_reading,
            'relative_volume': rv_reading,
            'put_call_ratio': pc_reading,
            'dark_pool': dp_reading,
        }
        if kyle:
            metrics['kyle_lambda'] = kyle

        signal = self.signal_scorer.compute(metrics)

        # Market maker quotes (still runs, just no real execution)
        time_remaining = max(1, self.session_ticks - tick_num)
        bid_q, ask_q = self.mm.quote(mid, time_remaining, vpin_reading.spread_multiplier)
        self.mm.mark_to_market(mid)

        # Update state (same pattern as run_session)
        s = self.state
        s.time_remaining = time_remaining
        s.mid_price = mid
        s.bid = bid_q
        s.ask = ask_q
        s.inventory = self.mm.state.inventory
        s.session_pnl = self.mm.state.session_pnl
        s.max_drawdown = self.mm.state.max_drawdown
        s.spread = self.mm.state.spread
        s.quotes_pulled = self.mm.state.quotes_pulled
        s.vpin = vpin_reading.vpin
        s.vpin_alert = vpin_reading.alert_level
        s.total_vpin_saves = self.vpin_tracker.total_saves
        if kyle:
            s.kyle_lambda = kyle.lam
            s.informed_pct = kyle.informed_pct
        s.microprice = mp_reading.microprice
        s.microprice_signal = mp_reading.signal
        s.microprice_premium = mp_reading.premium
        s.book_imbalance = bi_reading.smoothed
        s.book_imbalance_signal = bi_reading.signal
        s.cumulative_delta = ofi_reading.cumulative_delta
        s.ofi_trend = ofi_reading.trend
        s.ofi_buy_ratio = ofi_reading.ratio
        s.vwap = vwap_reading.vwap
        s.vwap_upper_1 = vwap_reading.upper_1
        s.vwap_lower_1 = vwap_reading.lower_1
        s.price_vs_vwap = vwap_reading.price_vs_vwap
        s.current_iv = iv_reading.current_iv
        s.iv_percentile = iv_reading.iv_percentile
        s.rv_iv_spread = iv_reading.rv_iv_spread
        s.iv_regime = iv_reading.iv_regime
        s.premium_signal = iv_reading.premium_signal
        s.put_call_ratio = pc_reading.ratio
        s.put_call_signal = pc_reading.signal
        s.relative_volume = rv_reading.relative_volume
        s.volume_signal = rv_reading.signal
        s.z_score = mr_reading.composite_z
        s.mean_rev_signal = mr_reading.signal
        s.momentum_composite = mom_reading.composite
        s.momentum_signal = mom_reading.signal
        s.dark_pool_alert = dp_reading.alert
        s.dark_pool_side = dp_reading.dominant_side
        s.large_print_count = dp_reading.large_print_count
        s.signal_score = signal.score
        s.signal_direction = signal.direction
        s.signal_confidence = signal.confidence
        s.signal_breakdown = signal.breakdown
        s.book = book
        s.recent_fills = self.mm.state.fills[-10:]

        # Chart histories
        s.price_history.append(mid)
        s.vwap_history.append(vwap_reading.vwap)
        s.vpin_history.append(vpin_reading.vpin)
        s.ofi_history.append(ofi_reading.cumulative_delta)
        for hist in [s.price_history, s.vwap_history, s.vpin_history, s.ofi_history]:
            if len(hist) > 300:
                del hist[0]

        # Session monitor evaluation (throttled — every 50 ticks in backtest, every tick in live)
        if tick_num % 50 == 0 or s.mode == "live":
            try:
                self._session_state = self.session_monitor.evaluate(s)
            except Exception:
                pass

        if on_tick:
            on_tick(s)

        if tick_delay > 0:
            time.sleep(tick_delay / max(s.speed, 0.1))
