"""
Arena Backtest — Replay historical data through multi-agent arena.

Bridges the gap between signal backtesting and agent simulation:
- Replays real price bars through the arena matching engine
- Agents trade against each other on real historical prices
- Records per-agent PnL conditioned on signal strength
- Answers: "When signals said BUY, did agents actually profit?"

Usage:
    from src.backtesting.arena_backtest import ArenaBacktest
    bt = ArenaBacktest("AAPL", "2025-06-01", "2026-03-20", resolution="1h")
    result = bt.run()
    print(result.summary())
"""

import time
import numpy as np
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional
from datetime import datetime

from src.agents.arena import Arena, ArenaConfig
from src.agents.matching_engine import MatchingEngine
from src.agents.base import BaseAgent
from src.agents.memory import AgentMemory
from src.agents.types import (
    MarketMakerAgent, MomentumAgent, MeanReversionAgent,
    InformedTraderAgent, InstitutionalAgent, OptionsDealerAgent,
    NoiseTraderAgent, HFTScalperAgent,
)
from src.models.vpin import VPINTracker
from src.models.microprice import MicropriceTracker
from src.models.book_imbalance import BookImbalanceTracker
from src.models.order_flow import OrderFlowTracker
from src.models.vwap import VWAPTracker
from src.models.mean_reversion import MeanReversionTracker
from src.models.momentum import MomentumTracker
from src.models.relative_volume import RelativeVolumeTracker
from src.models.signal_score import SignalScorer


@dataclass
class AgentPerformance:
    """Performance metrics for one agent over the backtest."""
    agent_id: str
    agent_type: str
    display_name: str
    final_pnl: float = 0.0
    max_pnl: float = 0.0
    min_pnl: float = 0.0
    max_drawdown: float = 0.0
    total_traded: float = 0.0
    n_trades: int = 0
    sharpe: float = 0.0
    # PnL conditioned on signal state
    pnl_when_bullish: float = 0.0    # PnL accumulated during BULLISH signals
    pnl_when_bearish: float = 0.0    # PnL accumulated during BEARISH signals
    pnl_when_neutral: float = 0.0    # PnL accumulated during NEUTRAL signals
    trades_when_bullish: int = 0
    trades_when_bearish: int = 0
    trades_when_neutral: int = 0
    # PnL time series for analysis
    pnl_curve: List[float] = field(default_factory=list)


@dataclass
class ArenaBacktestResult:
    """Complete results from an arena backtest."""
    symbol: str
    start_date: str
    end_date: str
    resolution: str
    n_bars: int
    n_ticks_processed: int
    duration_seconds: float
    # Per-agent performance
    agents: List[AgentPerformance] = field(default_factory=list)
    # Market-wide metrics
    total_fills: int = 0
    total_volume: float = 0.0
    # Signal quality vs agent behavior
    signal_agent_correlation: Dict[str, float] = field(default_factory=dict)
    # Price stats
    price_start: float = 0.0
    price_end: float = 0.0
    price_return: float = 0.0
    completed_at: str = ""

    def summary(self) -> str:
        """Human-readable summary."""
        lines = [
            f"Arena Backtest: {self.symbol} ({self.start_date} to {self.end_date})",
            f"Resolution: {self.resolution}, Bars: {self.n_bars}, "
            f"Duration: {self.duration_seconds:.1f}s",
            f"Price: {self.price_start:.2f} -> {self.price_end:.2f} "
            f"({self.price_return:+.2%})",
            f"Total fills: {self.total_fills}, Volume: {self.total_volume:,.0f}",
            "",
            "Agent Performance:",
            f"{'Agent':<20} {'PnL':>10} {'Trades':>8} {'Sharpe':>8} "
            f"{'Bull PnL':>10} {'Bear PnL':>10}",
            "-" * 76,
        ]
        for a in sorted(self.agents, key=lambda x: x.final_pnl, reverse=True):
            lines.append(
                f"{a.display_name:<20} {a.final_pnl:>10.2f} {a.n_trades:>8} "
                f"{a.sharpe:>8.3f} {a.pnl_when_bullish:>10.2f} "
                f"{a.pnl_when_bearish:>10.2f}"
            )

        if self.signal_agent_correlation:
            lines.extend(["", "Signal-Agent Correlation (signal direction vs agent PnL change):"])
            for agent_id, corr in sorted(
                self.signal_agent_correlation.items(), key=lambda x: abs(x[1]), reverse=True
            ):
                lines.append(f"  {agent_id}: {corr:+.4f}")

        return "\n".join(lines)


class ArenaBacktest:
    """
    Replay historical bars through a full multi-agent arena.

    Instead of GBM price simulation, uses real historical prices.
    Agents see real price movements and trade against each other
    through the matching engine.
    """

    def __init__(
        self,
        symbol: str = "AAPL",
        start_date: str = "2025-06-01",
        end_date: str = "2026-03-20",
        resolution: str = "1h",
        disable_llm: bool = True,
        disable_memory: bool = False,
        agent_configs: dict = None,
    ):
        self.symbol = symbol.upper()
        self.start_date = start_date
        self.end_date = end_date
        self.resolution = resolution
        self.disable_llm = disable_llm
        self.disable_memory = disable_memory
        self.agent_configs = agent_configs

    def run(self, on_progress=None) -> ArenaBacktestResult:
        """Execute the arena backtest on historical data."""
        from src.backtesting.data_fetcher import fetch_bars

        t0 = time.time()

        # Fetch historical bars
        bars = fetch_bars(self.symbol, self.start_date, self.end_date, self.resolution)
        if not bars:
            raise ValueError(f"No data for {self.symbol} {self.start_date}-{self.end_date}")

        n_bars = len(bars)

        # Set up arena infrastructure
        engine = MatchingEngine()
        scorer = SignalScorer(symbol=self.symbol)

        # Signal trackers
        vpin = VPINTracker(bucket_volume=300.0)
        microprice = MicropriceTracker()
        book_imb = BookImbalanceTracker()
        ofi = OrderFlowTracker()
        vwap_tracker = VWAPTracker()
        mr = MeanReversionTracker()
        mom = MomentumTracker()
        rv = RelativeVolumeTracker()

        # Create agents (disable LLM reasoning for speed)
        agents = self._create_agents()
        if self.disable_llm:
            for a in agents:
                a._reasoning_enabled = False
        if not self.disable_memory:
            for a in agents:
                a.memory = AgentMemory(a.agent_id)
                a.memory.load()

        # Tracking arrays
        agent_pnl_series = {a.agent_id: [] for a in agents}
        agent_pnl_by_signal = {
            a.agent_id: {"BULLISH": 0.0, "BEARISH": 0.0, "NEUTRAL": 0.0}
            for a in agents
        }
        agent_trades_by_signal = {
            a.agent_id: {"BULLISH": 0, "BEARISH": 0, "NEUTRAL": 0}
            for a in agents
        }
        signal_directions = []
        agent_pnl_deltas = {a.agent_id: [] for a in agents}
        total_fills = 0
        total_volume = 0.0

        price_history = []

        for i, bar in enumerate(bars):
            if on_progress and i % 100 == 0:
                on_progress(i, n_bars, f"Tick {i}/{n_bars}")

            mid = bar.close
            price_history.append(mid)

            # Feed bar data to signal trackers
            bar_vol = max(bar.volume, 1.0)
            is_buy = bar.close >= bar.open
            vpin.add_trade(bar_vol, is_buy)
            ofi.add_trade(bar_vol, is_buy)
            vwap_tracker.add_trade(bar.close, bar_vol)
            rv.add_volume(bar_vol)

            # Compute metrics
            vpin_r = vpin.compute()
            ofi_r = ofi.compute()
            vwap_r = vwap_tracker.compute(mid)
            mr_r = mr.update(mid)
            mom_r = mom.update(mid)
            rv_r = rv.compute()

            # Book from matching engine
            book = engine.get_book_snapshot(depth=15)
            bid_vols = [b.size for b in book.bids]
            ask_vols = [a.size for a in book.asks]
            bi_r = book_imb.update(
                bid_vols if bid_vols else [50],
                ask_vols if ask_vols else [50],
            )
            if book.bids and book.asks:
                mp_r = microprice.update(
                    book.best_bid, book.best_ask,
                    bid_vols[0] if bid_vols else 50,
                    ask_vols[0] if ask_vols else 50,
                )
            else:
                mp_r = microprice.update(mid - 0.01, mid + 0.01, 50, 50)

            # Composite signal
            metrics = {
                'vpin': vpin_r, 'book_imbalance': bi_r,
                'order_flow': ofi_r, 'microprice': mp_r,
                'momentum': mom_r, 'mean_reversion': mr_r,
                'vwap': vwap_r, 'relative_volume': rv_r,
            }
            signal = scorer.compute(metrics)
            signal_dir = signal.direction
            # Bucket into 3 categories
            if "BULLISH" in signal_dir:
                bucket = "BULLISH"
            elif "BEARISH" in signal_dir:
                bucket = "BEARISH"
            else:
                bucket = "NEUTRAL"
            signal_directions.append(bucket)

            # Build market state for agents
            recent_fills = engine.get_recent_fills(30)
            market_state = {
                'mid_price': mid,
                'best_bid': book.best_bid or mid - 0.01,
                'best_ask': book.best_ask or mid + 0.01,
                'spread': book.spread or 0.02,
                'book_snapshot': book,
                'recent_trades': recent_fills[-20:],
                'tick_num': i,
                'time_remaining': n_bars - i,
                'price_history': price_history[-500:],
                'vpin': vpin_r.vpin,
                'book_imbalance': bi_r.smoothed,
                'microprice': mp_r.microprice,
                'ofi_trend': ofi_r.trend,
                'cumulative_delta': ofi_r.cumulative_delta,
                'momentum_signal': mom_r.signal,
                'mean_rev_signal': mr_r.signal,
                'price_vs_vwap': vwap_r.price_vs_vwap,
                'vwap': vwap_r.vwap,
                'relative_volume': rv_r.relative_volume,
                'gex_regime': 'POSITIVE',
                'iv_regime': 'NORMAL',
                'scenario_flow_bias': 0.0,
                'scenario_spread_mult': 1.0,
                'active_scenarios': [],
            }

            # Record pre-tick PnL
            prev_pnls = {a.agent_id: a.state.pnl for a in agents}

            # Tick all agents
            tick_fills = []
            for agent in agents:
                engine.cancel_all(agent.agent_id)
                try:
                    orders = agent.on_tick(market_state)
                except Exception:
                    orders = []

                for order in orders:
                    _, fills = engine.submit_order(
                        agent.agent_id, order.side, order.price,
                        order.size, order.is_market,
                    )
                    for fill in fills:
                        tick_fills.append(fill)
                        buyer = _find_agent(agents, fill.buyer_id)
                        if buyer:
                            buyer.on_fill(fill.price, fill.size, "BUY")
                        seller = _find_agent(agents, fill.seller_id)
                        if seller:
                            seller.on_fill(fill.price, fill.size, "SELL")

                agent.mark_to_market(mid)

            # Record PnL delta per agent, conditioned on signal
            for agent in agents:
                pnl_delta = agent.state.pnl - prev_pnls[agent.agent_id]
                agent_pnl_series[agent.agent_id].append(agent.state.pnl)
                agent_pnl_deltas[agent.agent_id].append(pnl_delta)
                agent_pnl_by_signal[agent.agent_id][bucket] += pnl_delta
                if agent.state.n_trades > 0:
                    # Count trades this tick (approximate)
                    trades_this_tick = sum(
                        1 for f in tick_fills
                        if f.buyer_id == agent.agent_id or f.seller_id == agent.agent_id
                    )
                    agent_trades_by_signal[agent.agent_id][bucket] += trades_this_tick

            total_fills += len(tick_fills)
            total_volume += sum(f.size for f in tick_fills)

        # Save memories
        if not self.disable_memory:
            for agent in agents:
                if agent.memory:
                    try:
                        agent.memory.save()
                    except Exception:
                        pass

        # Compute per-agent metrics
        agent_results = []
        for agent in agents:
            pnl_series = np.array(agent_pnl_series[agent.agent_id])
            pnl_deltas = np.array(agent_pnl_deltas[agent.agent_id])

            # Sharpe ratio of PnL changes
            if len(pnl_deltas) > 1 and np.std(pnl_deltas) > 0:
                sharpe = float(np.mean(pnl_deltas) / np.std(pnl_deltas) * np.sqrt(len(pnl_deltas)))
            else:
                sharpe = 0.0

            # Max drawdown
            if len(pnl_series) > 0:
                peak = np.maximum.accumulate(pnl_series)
                dd = peak - pnl_series
                max_dd = float(np.max(dd)) if len(dd) > 0 else 0.0
            else:
                max_dd = 0.0

            ap = AgentPerformance(
                agent_id=agent.agent_id,
                agent_type=agent.agent_type,
                display_name=agent.display_name,
                final_pnl=round(agent.state.pnl, 2),
                max_pnl=round(float(np.max(pnl_series)) if len(pnl_series) > 0 else 0, 2),
                min_pnl=round(float(np.min(pnl_series)) if len(pnl_series) > 0 else 0, 2),
                max_drawdown=round(max_dd, 2),
                total_traded=round(agent.state.total_traded, 2),
                n_trades=agent.state.n_trades,
                sharpe=round(sharpe, 4),
                pnl_when_bullish=round(agent_pnl_by_signal[agent.agent_id]["BULLISH"], 2),
                pnl_when_bearish=round(agent_pnl_by_signal[agent.agent_id]["BEARISH"], 2),
                pnl_when_neutral=round(agent_pnl_by_signal[agent.agent_id]["NEUTRAL"], 2),
                trades_when_bullish=agent_trades_by_signal[agent.agent_id]["BULLISH"],
                trades_when_bearish=agent_trades_by_signal[agent.agent_id]["BEARISH"],
                trades_when_neutral=agent_trades_by_signal[agent.agent_id]["NEUTRAL"],
                pnl_curve=pnl_series.tolist(),
            )
            agent_results.append(ap)

        # Signal-Agent correlation
        signal_numeric = np.array([
            1.0 if s == "BULLISH" else -1.0 if s == "BEARISH" else 0.0
            for s in signal_directions
        ])
        correlations = {}
        for agent in agents:
            deltas = np.array(agent_pnl_deltas[agent.agent_id])
            if len(deltas) == len(signal_numeric) and np.std(deltas) > 0 and np.std(signal_numeric) > 0:
                corr = float(np.corrcoef(signal_numeric, deltas)[0, 1])
                if not np.isnan(corr):
                    correlations[agent.agent_id] = round(corr, 4)

        duration = time.time() - t0
        price_start = bars[0].close
        price_end = bars[-1].close

        return ArenaBacktestResult(
            symbol=self.symbol,
            start_date=self.start_date,
            end_date=self.end_date,
            resolution=self.resolution,
            n_bars=n_bars,
            n_ticks_processed=n_bars,
            duration_seconds=round(duration, 1),
            agents=agent_results,
            total_fills=total_fills,
            total_volume=round(total_volume, 0),
            signal_agent_correlation=correlations,
            price_start=round(price_start, 2),
            price_end=round(price_end, 2),
            price_return=round((price_end - price_start) / price_start, 4),
            completed_at=datetime.now().isoformat(),
        )

    def _create_agents(self) -> List[BaseAgent]:
        """Create the standard agent ecosystem for backtesting.

        If self.agent_configs is set, overrides are merged into the default
        config for matching agent types.  Keys are agent type strings
        (e.g. "market_maker", "momentum") and values are dicts of param
        overrides.  All agents of that type receive the same overrides.
        """
        # Base configs per agent instance — (constructor, id, name, color, cfg)
        agent_defs = [
            (MarketMakerAgent, "mm_1", "MM Alpha", "#00d4ff",
             {'gamma': 0.01, 'kappa': 1.5, 'base_size': 25}),
            (MarketMakerAgent, "mm_2", "MM Beta", "#0ea5e9",
             {'gamma': 0.015, 'kappa': 1.2, 'base_size': 20}),
            (MomentumAgent, "mom_1", "Momentum", "#ff6b35",
             {'position_size': 40, 'max_position': 200}),
            (MeanReversionAgent, "mr_1", "Mean Rev", "#a855f7",
             {'position_size': 35, 'max_position': 150}),
            (InformedTraderAgent, "inf_1", "Informed", "#ef4444",
             {'aggression': 0.6, 'event_size': 80}),
            (InstitutionalAgent, "inst_1", "Institutional", "#f59e0b",
             {'total_size': 1500, 'urgency': 0.4, 'side': 'BUY'}),
            (OptionsDealerAgent, "opt_1", "Options Dealer", "#06b6d4",
             {'hedge_size': 25}),
            (NoiseTraderAgent, "noise_1", "Retail A", "#6b7280",
             {'trade_rate': 0.25, 'avg_size': 20}),
            (NoiseTraderAgent, "noise_2", "Retail B", "#9ca3af",
             {'trade_rate': 0.2, 'avg_size': 25}),
            (HFTScalperAgent, "hft_1", "HFT", "#22c55e",
             {'edge_threshold': 0.0006, 'size': 20}),
        ]

        # Map constructor class -> agent_type string for override matching
        _type_map = {
            MarketMakerAgent: "market_maker",
            MomentumAgent: "momentum",
            MeanReversionAgent: "mean_reversion",
            InformedTraderAgent: "informed",
            InstitutionalAgent: "institutional",
            OptionsDealerAgent: "options_dealer",
            NoiseTraderAgent: "noise",
            HFTScalperAgent: "hft_scalper",
        }

        agents = []
        for cls, aid, name, color, base_cfg in agent_defs:
            cfg = dict(base_cfg)  # shallow copy
            if self.agent_configs:
                agent_type = _type_map.get(cls)
                if agent_type and agent_type in self.agent_configs:
                    cfg.update(self.agent_configs[agent_type])
            agents.append(cls(aid, name, color, cfg))
        return agents


def _find_agent(agents: List[BaseAgent], agent_id: str) -> Optional[BaseAgent]:
    for a in agents:
        if a.agent_id == agent_id:
            return a
    return None
