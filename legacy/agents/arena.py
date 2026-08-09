"""
Arena — Multi-Agent Orchestrator

The Arena is the central coordinator that:
1. Runs the price simulation (GBM with scenario overlays)
2. Ticks all agents and collects their orders
3. Feeds orders into the matching engine
4. Distributes fills back to agents
5. Computes market-wide metrics via the existing quant models
6. Streams state to the frontend
"""

import logging
import numpy as np
import time
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Callable, Any
from collections import defaultdict

from .matching_engine import MatchingEngine
from .base import BaseAgent
from .scenario import ScenarioEngine, SCENARIO_CATALOG
from .types import (
    AGENT_TYPES, AGENT_DESCRIPTIONS,
    MarketMakerAgent, MomentumAgent, MeanReversionAgent,
    InformedTraderAgent, InstitutionalAgent, OptionsDealerAgent,
    NoiseTraderAgent, HFTScalperAgent, SentimentAgent,
    TokenAnalystAgent,
)
from .memory import AgentMemory
from .knowledge_graph import MarketGraph, build_market_graph
from .consensus import ConsensusEngine

from ..models.vpin import VPINTracker
from ..models.microprice import MicropriceTracker
from ..models.book_imbalance import BookImbalanceTracker
from ..models.order_flow import OrderFlowTracker
from ..models.vwap import VWAPTracker
from ..models.mean_reversion import MeanReversionTracker
from ..models.momentum import MomentumTracker
from ..models.relative_volume import RelativeVolumeTracker
from ..models.signal_score import SignalScorer
from ..models.gex import compute_gex, generate_synthetic_chain

log = logging.getLogger(__name__)


@dataclass
class ArenaConfig:
    """Configuration for the multi-agent arena."""
    initial_price: float = 100.0
    annual_vol: float = 0.25
    session_ticks: int = 2000
    mean_reversion: float = 0.001
    tick_delay: float = 0.01        # seconds between ticks
    speed: float = 1.0
    symbol: str = ""                # ticker for calibrated signal weights


@dataclass
class ArenaState:
    """Complete arena state for frontend streaming."""
    tick: int = 0
    time_remaining: int = 2000
    mid_price: float = 100.0
    best_bid: float = 99.99
    best_ask: float = 100.01
    spread: float = 0.02
    last_trade_price: float = 100.0

    # Price history
    price_history: List[float] = field(default_factory=list)
    volume_history: List[float] = field(default_factory=list)

    # Metrics
    vpin: float = 0.0
    vpin_alert: str = "NORMAL"
    book_imbalance: float = 0.5
    microprice: float = 100.0
    cumulative_delta: float = 0.0
    ofi_trend: str = "BALANCED"
    momentum_signal: str = "FLAT"
    mean_rev_signal: str = "NEUTRAL"
    z_score: float = 0.0
    vwap: float = 100.0
    relative_volume: float = 1.0
    signal_score: float = 5.0
    signal_direction: str = "NEUTRAL"
    gex_regime: str = "POSITIVE"
    gex_flip_strike: float = 0.0
    gex_total: float = 0.0
    gex_strikes: List[float] = field(default_factory=list)
    gex_values: List[float] = field(default_factory=list)
    gex_heatmap: List[Dict] = field(default_factory=list)
    iv_regime: str = "NORMAL"

    # Agent states
    agents: List[Dict] = field(default_factory=list)

    # Order book
    book_bids: List[Dict] = field(default_factory=list)
    book_asks: List[Dict] = field(default_factory=list)
    total_bid_depth: float = 0.0
    total_ask_depth: float = 0.0

    # Recent fills (all agents)
    recent_fills: List[Dict] = field(default_factory=list)

    # Active scenarios
    active_scenarios: List[Dict] = field(default_factory=list)
    scenario_history: List[Dict] = field(default_factory=list)

    # Consensus (swarm intelligence)
    consensus: Dict = field(default_factory=dict)

    # Aggregate stats
    total_volume: float = 0.0
    total_trades: int = 0

    # Control
    running: bool = True
    speed: float = 1.0

    def to_json(self) -> dict:
        """Serialize for WebSocket."""
        return {
            'tick': self.tick,
            'time_remaining': self.time_remaining,
            'mid_price': round(self.mid_price, 4),
            'best_bid': round(self.best_bid, 4),
            'best_ask': round(self.best_ask, 4),
            'spread': round(self.spread, 4),
            'last_trade_price': round(self.last_trade_price, 4),
            'price_history': [round(p, 4) for p in self.price_history[-300:]],
            'volume_history': self.volume_history[-300:],
            'vpin': round(self.vpin, 4),
            'vpin_alert': self.vpin_alert,
            'book_imbalance': round(self.book_imbalance, 4),
            'microprice': round(self.microprice, 4),
            'cumulative_delta': round(self.cumulative_delta, 2),
            'ofi_trend': self.ofi_trend,
            'momentum_signal': self.momentum_signal,
            'mean_rev_signal': self.mean_rev_signal,
            'z_score': round(self.z_score, 3),
            'vwap': round(self.vwap, 4),
            'relative_volume': round(self.relative_volume, 2),
            'signal_score': round(self.signal_score, 2),
            'signal_direction': self.signal_direction,
            'gex_regime': self.gex_regime,
            'gex_flip_strike': self.gex_flip_strike,
            'gex_total': round(self.gex_total, 2),
            'gex_strikes': self.gex_strikes,
            'gex_values': [round(v, 2) for v in self.gex_values],
            'gex_heatmap': self.gex_heatmap,
            'iv_regime': self.iv_regime,
            'agents': self.agents,
            'book_bids': self.book_bids,
            'book_asks': self.book_asks,
            'total_bid_depth': round(self.total_bid_depth, 0),
            'total_ask_depth': round(self.total_ask_depth, 0),
            'recent_fills': self.recent_fills[-30:],
            'active_scenarios': self.active_scenarios,
            'scenario_history': self.scenario_history[-10:],
            'total_volume': round(self.total_volume, 0),
            'total_trades': self.total_trades,
            'consensus': self.consensus,
            'running': self.running,
            'speed': self.speed,
        }


class Arena:
    """
    Multi-agent market simulation arena.

    Creates a realistic market ecosystem where different agent types
    interact through a central matching engine, with optional
    scenario injection for stress testing.
    """

    def __init__(self, config: ArenaConfig = None):
        self.config = config or ArenaConfig()
        self.engine = MatchingEngine()
        self.scenario_engine = ScenarioEngine()
        self.agents: List[BaseAgent] = []
        self.state = ArenaState()

        # Price simulation state
        self._price = self.config.initial_price
        self._tick_vol = self.config.annual_vol / np.sqrt(250 * 390)
        self._rng = np.random.RandomState()

        # Knowledge graph for cascade effects
        self.knowledge_graph = build_market_graph()

        # Agent memory system
        self._memory_enabled = True

        # Consensus engine
        self.consensus = ConsensusEngine()
        self._last_consensus = None

        # Quant model trackers (shared market-wide metrics)
        self._vpin = VPINTracker(bucket_volume=300.0)
        self._microprice = MicropriceTracker()
        self._book_imbalance = BookImbalanceTracker()
        self._ofi = OrderFlowTracker()
        self._vwap = VWAPTracker()
        self._mr = MeanReversionTracker()
        self._mom = MomentumTracker()
        self._rv = RelativeVolumeTracker()
        self._scorer = SignalScorer(symbol=self.config.symbol)

    def add_agent(self, agent: BaseAgent):
        """Add an agent to the arena."""
        # Initialize memory for the agent
        if self._memory_enabled:
            agent.memory = AgentMemory(agent.agent_id)
            agent.memory.load()
        self.agents.append(agent)

    def remove_agent(self, agent_id: str):
        """Remove an agent from the arena."""
        self.engine.cancel_all(agent_id)
        self.agents = [a for a in self.agents if a.agent_id != agent_id]

    def setup_default_agents(self):
        """Create the default MiroFish-style agent ecosystem."""
        self.agents = [
            # Two competing market makers
            MarketMakerAgent("mm_1", "MM Alpha", "#00d4ff",
                             {'gamma': 0.01, 'kappa': 1.5, 'base_size': 25}),
            MarketMakerAgent("mm_2", "MM Beta", "#0ea5e9",
                             {'gamma': 0.015, 'kappa': 1.2, 'base_size': 20}),

            # Directional traders
            MomentumAgent("mom_1", "Momentum Bull", "#ff6b35",
                          {'position_size': 40, 'max_position': 200}),
            MeanReversionAgent("mr_1", "Mean Rev", "#a855f7",
                               {'position_size': 35, 'max_position': 150}),

            # Smart money
            InformedTraderAgent("inf_1", "Insider", "#ef4444",
                                {'aggression': 0.6, 'event_size': 80}),
            InstitutionalAgent("inst_1", "BlackRock", "#f59e0b",
                               {'total_size': 1500, 'urgency': 0.4, 'side': 'BUY'}),

            # Derivatives
            OptionsDealerAgent("opt_1", "Citadel Options", "#06b6d4",
                               {'hedge_size': 25}),

            # Background
            NoiseTraderAgent("noise_1", "Retail A", "#6b7280",
                             {'trade_rate': 0.25, 'avg_size': 20}),
            NoiseTraderAgent("noise_2", "Retail B", "#9ca3af",
                             {'trade_rate': 0.2, 'avg_size': 25}),
            NoiseTraderAgent("noise_3", "Retail C", "#d1d5db",
                             {'trade_rate': 0.15, 'avg_size': 15}),

            # Speed
            HFTScalperAgent("hft_1", "Jump Trading", "#22c55e",
                            {'edge_threshold': 0.0006, 'size': 20}),

            # AI Sentiment (MiroFish-inspired LLM agent)
            SentimentAgent("sent_1", "AI Analyst", "#ec4899",
                           {'llm_interval': 20, 'position_size': 35}),

            # Token Analyst (K-Means OHLC regime predictor)
            TokenAnalystAgent("tok_1", "Token Regime", "#c084fc",
                              {'position_size': 30, 'max_position': 150, 'analysis_interval': 10}),
        ]

        # Initialize memory for all default agents
        for agent in self.agents:
            if self._memory_enabled:
                agent.memory = AgentMemory(agent.agent_id)
                agent.memory.load()

    def inject_scenario(self, scenario_type: str, intensity: float = 0.7) -> dict:
        """Inject a scenario event."""
        event = self.scenario_engine.inject(scenario_type, intensity)
        return event.to_dict()

    def run(self, on_tick: Optional[Callable] = None):
        """
        Run the full simulation.

        Args:
            on_tick: callback(ArenaState) called every tick for streaming
        """
        self.state.running = True
        self.state.speed = self.config.speed

        # Seed the book with initial MM quotes
        self._price = self.config.initial_price
        price_history = [self._price]

        for tick_num in range(self.config.session_ticks):
            if not self.state.running:
                break

            time_remaining = self.config.session_ticks - tick_num

            # === 1. Advance price (GARCH + Student-t + Cascade + Scenarios) ===
            # Calibrated via auto-research hypothesis testing (Section 12):
            # GARCH(1,1) creates vol clustering (target: 0.25)
            # Student-t innovations create fat tails (target: kurtosis 7.0)
            # Mild cascade creates crash dynamics (negative skewness)
            scenario_fx = self.scenario_engine.tick()

            # Mean reversion to initial price (weak anchor)
            drift = self.config.mean_reversion * (self.config.initial_price - self._price)

            # GARCH(1,1) conditional variance
            # sigma2_t = omega + alpha * r_{t-1}^2 + beta * sigma2_{t-1}
            # Parameters: alpha=0.10, beta=0.85 (calibrated via auto-research)
            if not hasattr(self, '_garch_sigma2'):
                self._garch_sigma2 = (self._tick_vol * self._price) ** 2
                self._prev_return = 0.0

            garch_alpha = 0.10
            garch_beta = 0.85
            garch_omega = (self._tick_vol * self._price) ** 2 * (1 - garch_alpha - garch_beta)
            self._garch_sigma2 = (garch_omega
                                  + garch_alpha * self._prev_return ** 2
                                  + garch_beta * self._garch_sigma2)
            self._garch_sigma2 *= scenario_fx['vol_multiplier'] ** 2

            vol = max(np.sqrt(self._garch_sigma2), self._tick_vol * self._price * 0.1)

            # Student-t innovation (df=7 — produces kurtosis ~5-7)
            df = 7
            t_shock = self._rng.standard_t(df)
            shock = vol * t_shock / np.sqrt(df / (df - 2))

            # Mild margin cascade: forced selling amplifies drawdowns
            if not hasattr(self, '_peak_price'):
                self._peak_price = self._price
            self._peak_price = max(self._peak_price, self._price)
            drawdown = (self._peak_price - self._price) / max(self._peak_price, 1)
            if drawdown > 0.03:
                shock -= drawdown * 0.015 * self._price
            if drawdown < 0.005:
                self._peak_price = self._price  # Reset after recovery

            self._prev_return = shock
            self._price += drift + shock + self._price * scenario_fx['price_impact']
            self._price = max(self._price, 0.01)

            mid = self._price
            price_history.append(mid)
            if len(price_history) > 500:
                price_history = price_history[-500:]

            # === 2. Build market state for agents ===
            book = self.engine.get_book_snapshot(depth=15)
            recent_engine_fills = self.engine.get_recent_fills(30)

            # Update quant metrics from recent fills
            tick_volume = 0.0
            for fill in recent_engine_fills[-10:]:
                is_buy = fill.aggressor == "BUY"
                self._vpin.add_trade(fill.size, is_buy)
                self._ofi.add_trade(fill.size, is_buy)
                self._vwap.add_trade(fill.price, fill.size)
                self._rv.add_volume(fill.size)
                tick_volume += fill.size

            vpin_reading = self._vpin.compute()
            ofi_reading = self._ofi.compute()
            vwap_reading = self._vwap.compute(mid)
            mr_reading = self._mr.update(mid)
            mom_reading = self._mom.update(mid)
            rv_reading = self._rv.compute()

            # Book imbalance from matching engine
            bid_vols = [b.size for b in book.bids]
            ask_vols = [a.size for a in book.asks]
            bi_reading = self._book_imbalance.update(
                bid_vols if bid_vols else [50],
                ask_vols if ask_vols else [50],
            )

            # Microprice
            if book.bids and book.asks:
                mp_reading = self._microprice.update(
                    book.best_bid, book.best_ask,
                    bid_vols[0] if bid_vols else 50,
                    ask_vols[0] if ask_vols else 50,
                )
            else:
                mp_reading = self._microprice.update(mid - 0.01, mid + 0.01, 50, 50)

            # Composite signal
            metrics = {
                'vpin': vpin_reading,
                'book_imbalance': bi_reading,
                'order_flow': ofi_reading,
                'microprice': mp_reading,
                'momentum': mom_reading,
                'mean_reversion': mr_reading,
                'vwap': vwap_reading,
                'relative_volume': rv_reading,
            }
            signal = self._scorer.compute(metrics)

            # Build market state dict for agents
            market_state = {
                'mid_price': mid,
                'best_bid': book.best_bid,
                'best_ask': book.best_ask,
                'spread': book.spread,
                'book_snapshot': book,
                'recent_trades': recent_engine_fills[-20:],
                'tick_num': tick_num,
                'time_remaining': time_remaining,
                'price_history': price_history,
                'vpin': vpin_reading.vpin,
                'book_imbalance': bi_reading.smoothed,
                'microprice': mp_reading.microprice,
                'ofi_trend': ofi_reading.trend,
                'cumulative_delta': ofi_reading.cumulative_delta,
                'momentum_signal': mom_reading.signal,
                'mean_rev_signal': mr_reading.signal,
                'price_vs_vwap': vwap_reading.price_vs_vwap,
                'vwap': vwap_reading.vwap,
                'relative_volume': rv_reading.relative_volume,
                'gex_regime': self.state.gex_regime,
                'iv_regime': self.state.iv_regime,
                'scenario_flow_bias': scenario_fx['flow_bias'],
                'scenario_spread_mult': scenario_fx['spread_multiplier'],
                'active_scenarios': self.scenario_engine.get_active(),
            }

            # === 3. Tick all agents, collect orders ===
            all_fills_this_tick = []

            for agent in self.agents:
                # Cancel previous resting orders (agents re-quote each tick)
                self.engine.cancel_all(agent.agent_id)

                # Skip agents that have been disabled due to repeated errors
                error_count = getattr(agent.state, 'error_count', 0)
                if error_count > 5:
                    continue

                try:
                    orders = agent.on_tick(market_state)
                except Exception as e:
                    orders = []
                    agent.state.error_count = error_count + 1
                    if agent.state.error_count <= 5:
                        log.warning(
                            "Agent %s (%s) on_tick error #%d: %s",
                            agent.display_name, agent.agent_type,
                            agent.state.error_count, e,
                        )
                    else:
                        log.error(
                            "Agent %s disabled after %d errors",
                            agent.display_name, agent.state.error_count,
                        )
                        continue

                # Submit orders to matching engine
                active_count = 0
                for order in orders:
                    _, fills = self.engine.submit_order(
                        agent.agent_id, order.side, order.price,
                        order.size, order.is_market,
                    )

                    for fill in fills:
                        all_fills_this_tick.append(fill)
                        # Notify buyer
                        buyer = self._find_agent(fill.buyer_id)
                        if buyer:
                            buyer.on_fill(fill.price, fill.size, "BUY")
                        # Notify seller
                        seller = self._find_agent(fill.seller_id)
                        if seller:
                            seller.on_fill(fill.price, fill.size, "SELL")

                    if not fills:
                        active_count += 1

                agent.state.active_orders = active_count
                agent.mark_to_market(mid)

                # Memory: observe tick for adaptation
                if self._memory_enabled and hasattr(agent, 'memory') and agent.memory:
                    agent.memory.observe_tick(
                        market_state, agent.state.pnl,
                        agent.state.strategy_signal, tick_num,
                    )

            # === 4. Inject scenario-driven noise trades ===
            if abs(scenario_fx['flow_bias']) > 0.1:
                n_scenario_trades = int(abs(scenario_fx['flow_bias']) * 5)
                for _ in range(n_scenario_trades):
                    is_buy = scenario_fx['flow_bias'] > 0
                    size = int(self._rng.exponential(40))
                    size = max(5, min(size, 150))
                    if is_buy:
                        price = round((book.best_ask or mid + 0.01) + 0.02, 2)
                        _, fills = self.engine.submit_order(
                            "scenario", "BUY", price, size, True)
                    else:
                        price = round((book.best_bid or mid - 0.01) - 0.02, 2)
                        _, fills = self.engine.submit_order(
                            "scenario", "SELL", price, size, True)

                    for fill in fills:
                        all_fills_this_tick.append(fill)
                        buyer = self._find_agent(fill.buyer_id)
                        if buyer:
                            buyer.on_fill(fill.price, fill.size, "BUY")
                        seller = self._find_agent(fill.seller_id)
                        if seller:
                            seller.on_fill(fill.price, fill.size, "SELL")

            # Update last trade price from fills
            if all_fills_this_tick:
                self._price = all_fills_this_tick[-1].price

            # === 5. Update state ===
            book = self.engine.get_book_snapshot(depth=15)

            s = self.state
            s.tick = tick_num
            s.time_remaining = time_remaining
            s.mid_price = mid
            s.best_bid = book.best_bid
            s.best_ask = book.best_ask
            s.spread = book.spread
            s.last_trade_price = self.engine.last_trade_price

            s.price_history = price_history.copy()
            s.volume_history.append(tick_volume)
            if len(s.volume_history) > 300:
                s.volume_history = s.volume_history[-300:]

            s.vpin = vpin_reading.vpin
            s.vpin_alert = vpin_reading.alert_level
            s.book_imbalance = bi_reading.smoothed
            s.microprice = mp_reading.microprice
            s.cumulative_delta = ofi_reading.cumulative_delta
            s.ofi_trend = ofi_reading.trend
            s.momentum_signal = mom_reading.signal
            s.mean_rev_signal = mr_reading.signal
            s.z_score = mr_reading.composite_z
            s.vwap = vwap_reading.vwap
            s.relative_volume = rv_reading.relative_volume
            s.signal_score = signal.score
            s.signal_direction = signal.direction

            # Compute GEX every 5 ticks (synthetic chain shifts with price)
            if tick_num % 5 == 0:
                gex_seed = int(mid * 100) + tick_num
                chain = generate_synthetic_chain(mid, n_strikes=50, n_expirations=4, seed=gex_seed)
                gex_profile = compute_gex(mid, chain)
                s.gex_regime = gex_profile.regime
                s.gex_flip_strike = gex_profile.flip_strike or 0
                s.gex_total = gex_profile.total_gex
                s.gex_strikes = gex_profile.strikes[:100]
                s.gex_values = gex_profile.gex_values[:100]
                heatmap = []
                for h in gex_profile.heatmap_data:
                    heatmap.append({
                        'strike': float(h.strike),
                        'expiry': h.expiration,
                        'gex': float(h.net_gex),
                        'call_oi': int(h.call_oi),
                        'put_oi': int(h.put_oi),
                    })
                s.gex_heatmap = heatmap

            s.agents = [a.to_dict() for a in self.agents]

            # Compute swarm consensus (every 5 ticks to reduce overhead)
            if tick_num % 5 == 0:
                consensus_result = self.consensus.compute(self.agents, market_state, tick_num)
                s.consensus = self.consensus.to_dict(consensus_result)
                self._last_consensus = consensus_result

            s.book_bids = [{'price': round(b.price, 2), 'size': round(b.size, 0),
                            'cumulative': round(b.cumulative_depth, 0),
                            'orders': b.order_count}
                           for b in book.bids]
            s.book_asks = [{'price': round(a.price, 2), 'size': round(a.size, 0),
                            'cumulative': round(a.cumulative_depth, 0),
                            'orders': a.order_count}
                           for a in book.asks]
            s.total_bid_depth = book.total_bid_depth
            s.total_ask_depth = book.total_ask_depth

            s.recent_fills = [
                {
                    'time': round(f.timestamp, 3),
                    'price': round(f.price, 4),
                    'size': round(f.size, 0),
                    'buyer': f.buyer_id,
                    'seller': f.seller_id,
                    'aggressor': f.aggressor,
                }
                for f in self.engine.get_recent_fills(30)
            ]

            s.active_scenarios = self.scenario_engine.get_active()
            s.scenario_history = self.scenario_engine.history[-10:]

            total_vol = sum(f.size for f in all_fills_this_tick)
            s.total_volume += total_vol
            s.total_trades += len(all_fills_this_tick)

            # === 6. Callback ===
            if on_tick:
                on_tick(s)

            # === 7. Tick delay ===
            if self.config.tick_delay > 0:
                time.sleep(self.config.tick_delay / max(s.speed, 0.1))

        # Save agent memories at end of session
        if self._memory_enabled:
            for agent in self.agents:
                if hasattr(agent, 'memory') and agent.memory:
                    try:
                        agent.memory.save()
                    except Exception:
                        pass

        self.state.running = False

    def get_memory_summaries(self) -> Dict[str, Any]:
        """Get memory summaries for all agents (for report generation)."""
        summaries = {}
        for agent in self.agents:
            if hasattr(agent, 'memory') and agent.memory:
                summaries[agent.agent_id] = agent.memory.summary()
        return summaries

    def _find_agent(self, agent_id: str) -> Optional[BaseAgent]:
        for a in self.agents:
            if a.agent_id == agent_id:
                return a
        return None

    def get_agent_types(self) -> dict:
        return AGENT_DESCRIPTIONS

    def get_scenario_catalog(self) -> dict:
        return SCENARIO_CATALOG
