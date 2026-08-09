"""
Agent Types — 9 agent archetypes backed by quant models + LLM.

Each agent type uses a specific subset of the quantitative models
to make trading decisions, creating realistic market ecology.

1. MarketMakerAgent      — A-S + VPIN + Microprice + Book Imbalance
2. MomentumAgent         — Momentum + Order Flow + VWAP
3. MeanReversionAgent    — Mean Reversion + Z-scores
4. InformedTraderAgent   — Kyle Lambda + Dark Pool (creates toxicity)
5. InstitutionalAgent    — Almgren-Chriss + VWAP + Dark Pool
6. OptionsDealerAgent    — GEX + IV Analysis + Put/Call Ratio
7. NoiseTraderAgent      — Random walks with relative volume
8. HFTScalperAgent       — Hawkes + Microprice + Book Imbalance
9. SentimentAgent        — LLM-powered sentiment analysis (MiroFish-inspired)
"""

import numpy as np
from typing import List, Dict
from .base import BaseAgent, AgentOrder
from .llm_client import LLMClient, get_llm_client


class MarketMakerAgent(BaseAgent):
    """
    Avellaneda-Stoikov market maker. Quotes two-sided around
    an inventory-adjusted reservation price. Uses VPIN for circuit
    breaking and microprice for fair value estimation.

    Models: A-S, VPIN, Microprice, Book Imbalance
    """

    def __init__(self, agent_id: str, display_name: str = "MM Alpha",
                 color: str = "#00d4ff", config: Dict = None):
        super().__init__(agent_id, "market_maker", display_name, color, config)
        # Defaults optimized via differential evolution (see optimizer.py, Section 11)
        self.gamma = config.get('gamma', 0.05) if config else 0.05
        self.kappa = config.get('kappa', 1.5) if config else 1.5
        self.max_inventory = config.get('max_inventory', 250) if config else 250
        self.base_size = config.get('base_size', 50) if config else 50
        self._tick_vol = 0.02 / np.sqrt(250 * 390)

    def on_tick(self, ms: Dict) -> List[AgentOrder]:
        mid = ms['mid_price']
        time_remaining = ms.get('time_remaining', 1000)
        prices = ms.get('price_history', [])

        # Estimate volatility from recent prices
        if len(prices) > 20:
            rets = np.diff(np.log(prices[-20:]))
            sigma = max(np.std(rets), 1e-6)
        else:
            sigma = self._tick_vol

        # Reservation price (A-S core)
        inv = self.state.inventory
        r = mid - inv * self.gamma * sigma ** 2 * time_remaining

        # Optimal half-spread
        half_spread = (self.gamma * sigma ** 2 * time_remaining +
                       (1.0 / self.gamma) * np.log(1 + self.gamma / self.kappa))
        half_spread = max(half_spread, 0.01)

        # VPIN adjustment: widen spread if toxicity detected
        vpin = ms.get('vpin', 0.0)

        # Memory adaptation: adjust VPIN thresholds based on past experience
        # Optimized: pull earlier to avoid toxic flow losses
        vpin_pull_threshold = 0.55
        vpin_widen_threshold = 0.35
        if hasattr(self, 'memory') and self.memory:
            from .memory import AgentMemory
            regime = AgentMemory.classify_regime(ms)
            adapt = self.memory.get_adaptation_factor(regime)
            if adapt['confidence'] > 0.2:
                # If we've been losing in toxic flow, be more cautious
                if adapt['aggression'] < -0.2:
                    vpin_pull_threshold -= 0.05
                    vpin_widen_threshold -= 0.05

        if vpin > vpin_pull_threshold:
            self.state.strategy_signal = "PULLING_QUOTES"
            self.state.last_action = f"VPIN={vpin:.2f} — quotes pulled"
            self.state.model_readings = {'vpin': vpin, 'reservation': round(r, 4)}
            return []  # Pull quotes
        elif vpin > vpin_widen_threshold:
            half_spread *= 1.5

        # Book imbalance skew
        imbalance = ms.get('book_imbalance', 0.5)
        skew = (imbalance - 0.5) * 0.02 * mid  # shift quotes toward pressure

        bid = round(r - half_spread + skew, 2)
        ask = round(r + half_spread + skew, 2)
        bid = max(bid, 0.01)
        ask = max(ask, bid + 0.01)

        # Inventory limits
        inv_ratio = abs(inv) / self.max_inventory if self.max_inventory else 0
        bid_size = self.base_size if inv < self.max_inventory else 0
        ask_size = self.base_size if inv > -self.max_inventory else 0

        # Aggressive unwind near limits
        if inv_ratio > 0.8:
            if inv > 0:
                ask = min(ask, mid - 0.005)
                ask_size = int(self.base_size * 2)
            else:
                bid = max(bid, mid + 0.005)
                bid_size = int(self.base_size * 2)

        orders = []
        if bid_size > 0:
            orders.append(AgentOrder("BUY", bid, bid_size))
        if ask_size > 0:
            orders.append(AgentOrder("SELL", ask, ask_size))

        signal = "QUOTING"
        action = f"Bid {bid:.2f} / Ask {ask:.2f} (inv={inv:.0f})"

        # LLM reasoning layer
        orders, signal, action = self.apply_reasoning(orders, ms, signal, action)

        self.state.strategy_signal = signal
        self.state.last_action = action
        self.state.model_readings = {
            'reservation_price': round(r, 4),
            'half_spread': round(half_spread, 4),
            'vpin': round(vpin, 3),
            'book_imbalance': round(imbalance, 3),
        }
        return orders


class MomentumAgent(BaseAgent):
    """
    Trend follower. Uses momentum composites, order flow direction,
    and VWAP position to ride trends.

    Models: Momentum, Order Flow, VWAP
    """

    # Abstains in EXTREME_DEVIATION — momentum signals produce false
    # entries when price is mean-reverting from z-score extremes.
    ABSTAIN_REGIMES = {"EXTREME_DEVIATION"}

    def __init__(self, agent_id: str, display_name: str = "Momentum",
                 color: str = "#ff6b35", config: Dict = None):
        super().__init__(agent_id, "momentum", display_name, color, config)
        # Defaults optimized via differential evolution (see optimizer.py, Section 11)
        self.position_size = config.get('position_size', 80) if config else 80
        self.max_position = config.get('max_position', 150) if config else 150
        self._cooldown = 0

    def should_abstain(self, market_state: Dict) -> bool:
        from .memory import AgentMemory
        regime = AgentMemory.classify_regime(market_state)
        return regime in self.ABSTAIN_REGIMES

    def on_tick(self, ms: Dict) -> List[AgentOrder]:
        if self._cooldown > 0:
            self._cooldown -= 1
            return []

        mid = ms['mid_price']
        prices = ms.get('price_history', [])

        if len(prices) < 10:
            return []

        # Momentum composite: optimized timeframe weights (shift toward medium-term)
        roc_5 = (prices[-1] / prices[-5] - 1) if len(prices) >= 5 else 0
        roc_10 = (prices[-1] / prices[-10] - 1) if len(prices) >= 10 else 0
        roc_20 = (prices[-1] / prices[-20] - 1) if len(prices) >= 20 else 0
        composite = roc_5 * 0.15 + roc_10 * 0.45 + roc_20 * 0.40

        # Order flow confirmation
        ofi_trend = ms.get('ofi_trend', 'BALANCED')
        flow_confirms = (composite > 0 and ofi_trend == 'ACCUMULATING') or \
                        (composite < 0 and ofi_trend == 'DISTRIBUTING')

        # VWAP position
        price_vs_vwap = ms.get('price_vs_vwap', 'AT')

        orders = []
        signal = "NEUTRAL"
        action = "Watching"

        threshold = 0.001  # Optimized: catch more small persistent moves
        inv = self.state.inventory

        # Memory adaptation: adjust position size based on past regime performance
        size_mult = 1.0
        if hasattr(self, 'memory') and self.memory:
            from .memory import AgentMemory
            regime = AgentMemory.classify_regime(ms)
            adapt = self.memory.get_adaptation_factor(regime)
            if adapt['confidence'] > 0.2:
                size_mult = adapt['size_mult']

        if composite > threshold and flow_confirms and inv < self.max_position:
            size = int(self.position_size * size_mult)
            # Aggressive entry: cross the spread
            price = round(ms.get('best_ask', mid + 0.01) + 0.01, 2)
            orders.append(AgentOrder("BUY", price, size))
            signal = "LONG"
            action = f"BUY {size} @ {price:.2f} (mom={composite:.4f})"
            self._cooldown = 5

        elif composite < -threshold and flow_confirms and inv > -self.max_position:
            size = int(self.position_size * size_mult)
            price = round(ms.get('best_bid', mid - 0.01) - 0.01, 2)
            orders.append(AgentOrder("SELL", price, size))
            signal = "SHORT"
            action = f"SELL {size} @ {price:.2f} (mom={composite:.4f})"
            self._cooldown = 5

        # Exit: counter-momentum
        elif inv > 0 and composite < -0.001:
            price = round(ms.get('best_bid', mid - 0.01), 2)
            orders.append(AgentOrder("SELL", price, min(abs(inv), self.position_size)))
            action = f"EXIT LONG (mom reversed)"
            self._cooldown = 3

        elif inv < 0 and composite > 0.001:
            price = round(ms.get('best_ask', mid + 0.01), 2)
            orders.append(AgentOrder("BUY", price, min(abs(inv), self.position_size)))
            action = f"EXIT SHORT (mom reversed)"
            self._cooldown = 3

        # LLM reasoning layer
        orders, signal, action = self.apply_reasoning(orders, ms, signal, action)

        self.state.strategy_signal = signal
        self.state.last_action = action
        self.state.model_readings = {
            'momentum_composite': round(composite, 5),
            'roc_5': round(roc_5, 5),
            'ofi_trend': ofi_trend,
            'price_vs_vwap': price_vs_vwap,
        }
        return orders


class MeanReversionAgent(BaseAgent):
    """
    Contrarian. Buys oversold, sells overbought using z-scores
    across multiple timeframes.

    Models: Mean Reversion, Bollinger-style z-scores
    """

    # Abstains in strong trends — fighting the trend with mean reversion
    # is the classic value trap. Momentum regimes invalidate z-score entries.
    ABSTAIN_REGIMES = {"TRENDING_UP", "TRENDING_DOWN"}

    def __init__(self, agent_id: str, display_name: str = "Mean Rev",
                 color: str = "#a855f7", config: Dict = None):
        super().__init__(agent_id, "mean_reversion", display_name, color, config)
        # Defaults optimized via differential evolution (see optimizer.py, Section 11)
        # Higher entry z = more selective, higher exit = take profit earlier
        self.position_size = config.get('position_size', 80) if config else 80
        self.max_position = config.get('max_position', 200) if config else 200
        self.entry_z = config.get('entry_z', 2.6) if config else 2.6
        self.exit_z = config.get('exit_z', 0.75) if config else 0.75
        self._cooldown = 0

    def should_abstain(self, market_state: Dict) -> bool:
        from .memory import AgentMemory
        regime = AgentMemory.classify_regime(market_state)
        return regime in self.ABSTAIN_REGIMES

    def on_tick(self, ms: Dict) -> List[AgentOrder]:
        if self._cooldown > 0:
            self._cooldown -= 1
            return []

        mid = ms['mid_price']
        prices = ms.get('price_history', [])

        if len(prices) < 30:
            return []

        # Multi-timeframe z-scores
        def z_score(window):
            if len(prices) < window:
                return 0.0
            segment = prices[-window:]
            mu = np.mean(segment)
            sigma = np.std(segment)
            return (prices[-1] - mu) / sigma if sigma > 1e-8 else 0.0

        z20 = z_score(20)
        z50 = z_score(50) if len(prices) >= 50 else z20
        composite_z = z20 * 0.6 + z50 * 0.4

        orders = []
        signal = "NEUTRAL"
        action = f"Z={composite_z:.2f}"
        inv = self.state.inventory

        # Entry: overextended
        if composite_z < -self.entry_z and inv < self.max_position:
            size = self.position_size
            price = round(ms.get('best_ask', mid + 0.01), 2)
            orders.append(AgentOrder("BUY", price, size))
            signal = "BUY_OVERSOLD"
            action = f"BUY oversold z={composite_z:.2f}"
            self._cooldown = 8

        elif composite_z > self.entry_z and inv > -self.max_position:
            size = self.position_size
            price = round(ms.get('best_bid', mid - 0.01), 2)
            orders.append(AgentOrder("SELL", price, size))
            signal = "SELL_OVERBOUGHT"
            action = f"SELL overbought z={composite_z:.2f}"
            self._cooldown = 8

        # Exit: mean reversion played out
        elif inv > 0 and composite_z > -self.exit_z:
            price = round(ms.get('best_bid', mid - 0.01), 2)
            orders.append(AgentOrder("SELL", price, min(abs(inv), self.position_size)))
            action = f"EXIT long (z reverted to {composite_z:.2f})"
            self._cooldown = 4

        elif inv < 0 and composite_z < self.exit_z:
            price = round(ms.get('best_ask', mid + 0.01), 2)
            orders.append(AgentOrder("BUY", price, min(abs(inv), self.position_size)))
            action = f"EXIT short (z reverted to {composite_z:.2f})"
            self._cooldown = 4

        orders, signal, action = self.apply_reasoning(orders, ms, signal, action)
        self.state.strategy_signal = signal
        self.state.last_action = action
        self.state.model_readings = {
            'z_score_20': round(z20, 3),
            'z_score_50': round(z50, 3),
            'composite_z': round(composite_z, 3),
        }
        return orders


class InformedTraderAgent(BaseAgent):
    """
    Simulates informed traders who know the "true" price direction.
    Creates flow toxicity that VPIN and Kyle's lambda detect.
    Trades aggressively in one direction during "information events."

    Models: Kyle Lambda (creates it), Dark Pool patterns
    """

    def __init__(self, agent_id: str, display_name: str = "Informed",
                 color: str = "#ef4444", config: Dict = None):
        super().__init__(agent_id, "informed", display_name, color, config)
        # Defaults optimized via differential evolution (see optimizer.py, Section 11)
        self.aggression = config.get('aggression', 0.85) if config else 0.85
        self.event_size = config.get('event_size', 120) if config else 120
        self.max_position = config.get('max_position', 500) if config else 500
        self._target_direction = 0  # +1 = knows price going up, -1 = down
        self._event_ticks_left = 0
        self._rng = np.random.RandomState()

    def on_tick(self, ms: Dict) -> List[AgentOrder]:
        mid = ms['mid_price']

        # Randomly trigger "information events" (mimics insider knowledge)
        if self._event_ticks_left <= 0:
            if self._rng.random() < 0.008:  # ~0.8% chance per tick
                self._target_direction = 1 if self._rng.random() < 0.5 else -1
                self._event_ticks_left = self._rng.randint(10, 40)
            else:
                self.state.strategy_signal = "INACTIVE"
                self.state.last_action = "Waiting for information event"
                return []

        self._event_ticks_left -= 1
        inv = self.state.inventory

        # Trade aggressively in known direction
        orders = []
        if self._rng.random() < self.aggression:
            size = int(self._rng.exponential(self.event_size))
            size = max(10, min(size, 200))

            if self._target_direction > 0 and inv < self.max_position:
                # Buy aggressively — cross the spread
                price = round(ms.get('best_ask', mid + 0.02) + 0.02, 2)
                orders.append(AgentOrder("BUY", price, size))
                self.state.last_action = f"INFO BUY {size} @ {price:.2f} ({self._event_ticks_left} ticks left)"

            elif self._target_direction < 0 and inv > -self.max_position:
                price = round(ms.get('best_bid', mid - 0.02) - 0.02, 2)
                orders.append(AgentOrder("SELL", price, size))
                self.state.last_action = f"INFO SELL {size} @ {price:.2f} ({self._event_ticks_left} ticks left)"

        signal = "BUYING" if self._target_direction > 0 else "SELLING"
        action = self.state.last_action
        orders, signal, action = self.apply_reasoning(orders, ms, signal, action)
        self.state.strategy_signal = signal
        self.state.last_action = action
        self.state.model_readings = {
            'direction': self._target_direction,
            'ticks_remaining': self._event_ticks_left,
            'aggression': self.aggression,
        }
        return orders


class InstitutionalAgent(BaseAgent):
    """
    Large portfolio manager executing a big order over time.
    Uses Almgren-Chriss optimal execution to minimize impact.
    Tracks against VWAP benchmark.

    Models: Almgren-Chriss, VWAP, Dark Pool
    """

    def __init__(self, agent_id: str, display_name: str = "Institution",
                 color: str = "#f59e0b", config: Dict = None):
        super().__init__(agent_id, "institutional", display_name, color, config)
        self.total_to_execute = config.get('total_size', 2000) if config else 2000
        self.urgency = config.get('urgency', 0.5) if config else 0.5
        self._executed = 0
        self._direction = 1 if (config or {}).get('side', 'BUY') == 'BUY' else -1
        self._schedule: List[float] = []
        self._schedule_idx = 0
        self._rng = np.random.RandomState()

    def on_tick(self, ms: Dict) -> List[AgentOrder]:
        mid = ms['mid_price']

        # Build execution schedule on first tick
        if not self._schedule:
            total_ticks = ms.get('time_remaining', 1000)
            n_slices = max(10, int(total_ticks / 20))
            remaining = self.total_to_execute

            # Almgren-Chriss: higher urgency → front-load
            kappa = self.urgency * 2
            times = np.linspace(0, 1, n_slices + 1)
            if kappa > 0.01:
                schedule_remaining = remaining * np.sinh(kappa * (1 - times)) / np.sinh(kappa)
            else:
                schedule_remaining = remaining * (1 - times)

            self._schedule = np.diff(-schedule_remaining).tolist()
            self._schedule_idx = 0

        if self._schedule_idx >= len(self._schedule):
            self.state.strategy_signal = "COMPLETE"
            self.state.last_action = f"Execution complete ({self._executed} filled)"
            return []

        target_size = max(0, self._schedule[self._schedule_idx])
        self._schedule_idx += 1

        if target_size < 5:
            return []

        # Add randomization to avoid detection
        actual_size = int(target_size * self._rng.uniform(0.7, 1.3))
        actual_size = max(5, actual_size)

        orders = []

        # Passive: post at mid or inside spread to minimize impact
        vwap = ms.get('vwap', mid)
        if self._direction > 0:
            # Buy passively at bid or slightly above
            price = round(min(ms.get('best_bid', mid - 0.01) + 0.005, mid), 2)
            orders.append(AgentOrder("BUY", price, actual_size))
        else:
            price = round(max(ms.get('best_ask', mid + 0.01) - 0.005, mid), 2)
            orders.append(AgentOrder("SELL", price, actual_size))

        self._executed += actual_size
        pct = self._executed / self.total_to_execute * 100

        side_str = "BUY" if self._direction > 0 else "SELL"
        signal = f"EXECUTING_{side_str}"
        action = f"{side_str} {actual_size} @ {price:.2f} ({pct:.0f}% done)"
        orders, signal, action = self.apply_reasoning(orders, ms, signal, action)
        self.state.strategy_signal = signal
        self.state.last_action = action
        self.state.model_readings = {
            'executed': self._executed,
            'total': self.total_to_execute,
            'pct_complete': round(pct, 1),
            'urgency': self.urgency,
            'vwap_benchmark': round(vwap, 4),
        }
        return orders


class OptionsDealerAgent(BaseAgent):
    """
    Options market maker hedging gamma exposure. Behavior changes
    dramatically based on GEX regime — dampens in positive gamma,
    amplifies in negative gamma.

    Models: GEX, IV Analysis, Put/Call Ratio
    """

    # Abstains when GEX data isn't the dominant signal.
    # Options dealer's directional view is only meaningful when gamma
    # exposure is driving market dynamics (NEGATIVE_GAMMA regime).
    # In other regimes, its hedging flow is mechanical, not predictive.
    ABSTAIN_REGIMES = {"TOXIC_FLOW", "EXTREME_DEVIATION"}

    def __init__(self, agent_id: str, display_name: str = "Options MM",
                 color: str = "#06b6d4", config: Dict = None):
        super().__init__(agent_id, "options_dealer", display_name, color, config)
        self.hedge_size = config.get('hedge_size', 30) if config else 30
        self.max_position = config.get('max_position', 200) if config else 200
        self._cooldown = 0

    def should_abstain(self, market_state: Dict) -> bool:
        from .memory import AgentMemory
        regime = AgentMemory.classify_regime(market_state)
        return regime in self.ABSTAIN_REGIMES

    def on_tick(self, ms: Dict) -> List[AgentOrder]:
        if self._cooldown > 0:
            self._cooldown -= 1
            return []

        mid = ms['mid_price']
        prices = ms.get('price_history', [])
        gex_regime = ms.get('gex_regime', 'POSITIVE')
        iv_regime = ms.get('iv_regime', 'NORMAL')

        if len(prices) < 5:
            return []

        # Price move since last few ticks
        recent_move = prices[-1] - prices[-3] if len(prices) >= 3 else 0
        move_pct = recent_move / mid

        orders = []
        inv = self.state.inventory
        signal = "HEDGING"
        action = "Monitoring"

        if gex_regime == "POSITIVE":
            # Positive gamma: MMs are LONG gamma → buy dips, sell rallies
            # This DAMPENS volatility (mean-reverting flow)
            if move_pct > 0.002 and inv > -self.max_position:
                size = int(self.hedge_size * abs(move_pct) * 500)
                size = max(10, min(size, 60))
                price = round(ms.get('best_bid', mid - 0.01), 2)
                orders.append(AgentOrder("SELL", price, size))
                action = f"SELL hedge {size} (pos gamma, price up)"
                self._cooldown = 3

            elif move_pct < -0.002 and inv < self.max_position:
                size = int(self.hedge_size * abs(move_pct) * 500)
                size = max(10, min(size, 60))
                price = round(ms.get('best_ask', mid + 0.01), 2)
                orders.append(AgentOrder("BUY", price, size))
                action = f"BUY hedge {size} (pos gamma, price down)"
                self._cooldown = 3

        else:
            # Negative gamma: MMs are SHORT gamma → sell into drops, buy into rallies
            # This AMPLIFIES volatility (trend-following flow)
            if move_pct > 0.001 and inv < self.max_position:
                size = int(self.hedge_size * abs(move_pct) * 800)
                size = max(10, min(size, 80))
                price = round(ms.get('best_ask', mid + 0.01) + 0.01, 2)
                orders.append(AgentOrder("BUY", price, size))
                action = f"BUY chase {size} (neg gamma, price up)"
                signal = "AMPLIFYING"
                self._cooldown = 2

            elif move_pct < -0.001 and inv > -self.max_position:
                size = int(self.hedge_size * abs(move_pct) * 800)
                size = max(10, min(size, 80))
                price = round(ms.get('best_bid', mid - 0.01) - 0.01, 2)
                orders.append(AgentOrder("SELL", price, size))
                action = f"SELL chase {size} (neg gamma, price down)"
                signal = "AMPLIFYING"
                self._cooldown = 2

        orders, signal, action = self.apply_reasoning(orders, ms, signal, action)
        self.state.strategy_signal = signal
        self.state.last_action = action
        self.state.model_readings = {
            'gex_regime': gex_regime,
            'iv_regime': iv_regime,
            'recent_move_pct': round(move_pct, 5),
        }
        return orders


class NoiseTraderAgent(BaseAgent):
    """
    Random trader providing base liquidity and noise.
    Trades without edge — the "dumb money" that market makers
    profit from. Activity scales with relative volume.

    Models: Relative Volume (for activity scaling)
    """

    def __init__(self, agent_id: str, display_name: str = "Noise",
                 color: str = "#6b7280", config: Dict = None):
        super().__init__(agent_id, "noise", display_name, color, config)
        self.base_rate = config.get('trade_rate', 0.3) if config else 0.3
        self.avg_size = config.get('avg_size', 30) if config else 30
        self.max_position = config.get('max_position', 200) if config else 200
        self._rng = np.random.RandomState()

    def on_tick(self, ms: Dict) -> List[AgentOrder]:
        mid = ms['mid_price']
        rel_vol = ms.get('relative_volume', 1.0)

        # Scale activity with market volume
        trade_prob = self.base_rate * min(rel_vol, 3.0)

        if self._rng.random() > trade_prob:
            self.state.strategy_signal = "IDLE"
            self.state.last_action = "No trade this tick"
            return []

        # Random direction with slight mean-reversion (noise traders aren't THAT dumb)
        inv = self.state.inventory
        buy_prob = 0.5 - inv / (self.max_position * 4)  # slight reversion
        is_buy = self._rng.random() < buy_prob

        size = max(5, int(self._rng.exponential(self.avg_size)))
        size = min(size, 100)

        # Noise traders submit at or near the spread
        spread = ms.get('spread', 0.02)
        if is_buy:
            price = round(mid - spread * self._rng.uniform(0, 0.5), 2)
            orders = [AgentOrder("BUY", price, size)]
        else:
            price = round(mid + spread * self._rng.uniform(0, 0.5), 2)
            orders = [AgentOrder("SELL", price, size)]

        side = "BUY" if is_buy else "SELL"
        signal = side
        action = f"{side} {size} @ {price:.2f} (noise)"
        orders, signal, action = self.apply_reasoning(orders, ms, signal, action)
        self.state.strategy_signal = signal
        self.state.last_action = action
        self.state.model_readings = {'relative_volume': round(rel_vol, 2)}
        return orders


class HFTScalperAgent(BaseAgent):
    """
    High-frequency scalper. Uses microprice to detect sub-penny
    fair value shifts and book imbalance for very short-term
    directional bets. Very fast in/out.

    Models: Hawkes, Microprice, Book Imbalance
    """

    # Abstains in TOXIC_FLOW — scalping against informed traders with
    # information edge produces systematic losses. The microprice signal
    # is polluted by one-directional informed order flow.
    ABSTAIN_REGIMES = {"TOXIC_FLOW"}

    def __init__(self, agent_id: str, display_name: str = "HFT Scalp",
                 color: str = "#22c55e", config: Dict = None):
        super().__init__(agent_id, "hft_scalper", display_name, color, config)
        # Defaults optimized via differential evolution (see optimizer.py, Section 11)
        self.edge_threshold = config.get('edge_threshold', 0.002) if config else 0.002
        self.size = config.get('size', 50) if config else 50
        self.max_position = config.get('max_position', 100) if config else 100
        self._holding_ticks = 0
        self._max_hold = config.get('max_hold', 5) if config else 5

    def should_abstain(self, market_state: Dict) -> bool:
        from .memory import AgentMemory
        regime = AgentMemory.classify_regime(market_state)
        return regime in self.ABSTAIN_REGIMES

    def on_tick(self, ms: Dict) -> List[AgentOrder]:
        mid = ms['mid_price']
        inv = self.state.inventory

        # Auto-exit if holding too long
        if abs(inv) > 0:
            self._holding_ticks += 1
            if self._holding_ticks > self._max_hold:
                orders = []
                if inv > 0:
                    price = round(ms.get('best_bid', mid - 0.01), 2)
                    orders.append(AgentOrder("SELL", price, abs(inv), is_market=True))
                else:
                    price = round(ms.get('best_ask', mid + 0.01), 2)
                    orders.append(AgentOrder("BUY", price, abs(inv), is_market=True))
                self.state.last_action = f"TIMEOUT EXIT (held {self._holding_ticks} ticks)"
                self._holding_ticks = 0
                return orders

        # Microprice edge detection
        microprice = ms.get('microprice', mid)
        edge = (microprice - mid) / mid

        # Book imbalance confirmation
        imbalance = ms.get('book_imbalance', 0.5)
        imb_signal = imbalance - 0.5  # positive = buy pressure

        # Combined signal
        combined = edge + imb_signal * 0.003

        orders = []
        signal = "SCANNING"
        action = f"Edge={combined:.5f}"

        if combined > self.edge_threshold and inv < self.max_position:
            price = round(ms.get('best_ask', mid + 0.01), 2)
            orders.append(AgentOrder("BUY", price, self.size))
            signal = "SCALP_LONG"
            action = f"SCALP BUY {self.size} (edge={combined:.5f})"
            self._holding_ticks = 0

        elif combined < -self.edge_threshold and inv > -self.max_position:
            price = round(ms.get('best_bid', mid - 0.01), 2)
            orders.append(AgentOrder("SELL", price, self.size))
            signal = "SCALP_SHORT"
            action = f"SCALP SELL {self.size} (edge={combined:.5f})"
            self._holding_ticks = 0

        orders, signal, action = self.apply_reasoning(orders, ms, signal, action)
        self.state.strategy_signal = signal
        self.state.last_action = action
        self.state.model_readings = {
            'microprice': round(microprice, 4),
            'edge': round(edge, 6),
            'book_imbalance': round(imbalance, 3),
            'combined_signal': round(combined, 6),
        }
        return orders


class SentimentAgent(BaseAgent):
    """
    LLM-powered sentiment analyst. Periodically sends market state
    to an LLM and trades based on the returned sentiment signal.
    Falls back to a heuristic when no API key is configured.

    MiroFish-inspired: agents with reasoning, not just rules.

    Models: LLM Sentiment, Momentum, VPIN (as context)

    Concurrency: LLM inference runs in a background thread so it never
    blocks the arena tick loop. Uses the cached result until the new
    inference completes.
    """

    def __init__(self, agent_id: str, display_name: str = "AI Sentiment",
                 color: str = "#ec4899", config: Dict = None):
        super().__init__(agent_id, "sentiment", display_name, color, config)
        self.llm = get_llm_client()
        self.llm_interval = config.get('llm_interval', 20) if config else 20
        self.position_size = config.get('position_size', 40) if config else 40
        self.max_position = config.get('max_position', 200) if config else 200
        self._tick_count = 0
        self._cached_signal = "HOLD"
        self._cached_confidence = 0.0
        self._cached_reasoning = "Initializing..."
        self._cooldown = 0
        self._rng = np.random.RandomState()
        # Background inference state
        self._inference_pending = False
        self._inference_thread: 'threading.Thread | None' = None

    def on_tick(self, ms: Dict) -> List[AgentOrder]:
        self._tick_count += 1
        mid = ms['mid_price']

        if self._cooldown > 0:
            self._cooldown -= 1

        # Check if background inference finished
        if self._inference_thread and not self._inference_thread.is_alive():
            self._inference_thread = None
            self._inference_pending = False

        # Fire LLM query in background thread every N ticks (non-blocking)
        if self._tick_count % self.llm_interval == 0 and not self._inference_pending:
            self._query_sentiment_background(ms)

        orders = []
        inv = self.state.inventory

        if self._cooldown <= 0 and self._cached_confidence > 0.3:
            size = int(self.position_size * self._cached_confidence)
            size = max(10, min(size, 100))

            if self._cached_signal == "BUY" and inv < self.max_position:
                price = round(ms.get('best_ask', mid + 0.01) + 0.01, 2)
                orders.append(AgentOrder("BUY", price, size))
                self._cooldown = self.llm_interval // 2

            elif self._cached_signal == "SELL" and inv > -self.max_position:
                price = round(ms.get('best_bid', mid - 0.01) - 0.01, 2)
                orders.append(AgentOrder("SELL", price, size))
                self._cooldown = self.llm_interval // 2

        # Inventory unwind when signal is HOLD
        if self._cached_signal == "HOLD" and abs(inv) > 20:
            unwind_size = min(abs(inv), self.position_size)
            if inv > 0:
                price = round(ms.get('best_bid', mid - 0.01), 2)
                orders.append(AgentOrder("SELL", price, unwind_size))
            else:
                price = round(ms.get('best_ask', mid + 0.01), 2)
                orders.append(AgentOrder("BUY", price, unwind_size))

        self.state.strategy_signal = self._cached_signal
        self.state.last_action = f"{self._cached_signal} (conf={self._cached_confidence:.2f})"
        self.state.model_readings = {
            'llm_signal': self._cached_signal,
            'confidence': round(self._cached_confidence, 3),
            'reasoning': self._cached_reasoning[:80],
            'llm_available': self.llm.available,
        }
        return orders

    def _query_sentiment_background(self, ms: Dict):
        """Fire LLM query in a background thread so on_tick never blocks.

        The arena tick loop continues immediately. When the background
        thread completes, it updates the cached signal/confidence/reasoning
        which on_tick will pick up on the next iteration.
        """
        import threading

        if not self.llm.available:
            self._heuristic_sentiment(ms)
            return

        # Snapshot the market state values we need (ms dict may mutate)
        snapshot = {
            'mid_price': ms['mid_price'],
            'price_history': list(ms.get('price_history', [])[-25:]),
            'vpin': ms.get('vpin', 0),
            'book_imbalance': ms.get('book_imbalance', 0.5),
            'momentum_signal': ms.get('momentum_signal', 'FLAT'),
            'z_score': ms.get('z_score', 0),
            'ofi_trend': ms.get('ofi_trend', 'BALANCED'),
            'gex_regime': ms.get('gex_regime', 'POSITIVE'),
            'spread': ms.get('spread', 0.02),
            'active_scenarios': ms.get('active_scenarios', []),
        }

        self._inference_pending = True
        self._inference_thread = threading.Thread(
            target=self._query_sentiment_sync,
            args=(snapshot,),
            daemon=True,
        )
        self._inference_thread.start()

    def _query_sentiment_sync(self, ms: Dict):
        """Synchronous LLM query (runs in background thread)."""
        try:
            prices = ms.get('price_history', [])
            roc_5 = ((prices[-1] / prices[-5] - 1) * 100) if len(prices) >= 5 else 0
            roc_20 = ((prices[-1] / prices[-20] - 1) * 100) if len(prices) >= 20 else 0

            scenarios = ms.get('active_scenarios', [])
            scenario_str = ", ".join(
                s.get('name', '?') for s in scenarios
            ) if scenarios else "None"

            system = (
                "You are a market sentiment analyst for a trading simulation. "
                "Given market data, output ONLY valid JSON with exactly these keys: "
                '{"signal": "BUY" or "SELL" or "HOLD", '
                '"confidence": 0.0-1.0, '
                '"reasoning": "one sentence explanation"}'
            )

            user = (
                f"Price: ${ms['mid_price']:.2f}, "
                f"5-tick change: {roc_5:.3f}%, "
                f"20-tick change: {roc_20:.3f}%, "
                f"VPIN (toxicity): {ms.get('vpin', 0):.3f}, "
                f"Book imbalance: {ms.get('book_imbalance', 0.5):.3f}, "
                f"Momentum: {ms.get('momentum_signal', 'FLAT')}, "
                f"Z-score: {ms.get('z_score', 0):.2f}, "
                f"Order flow: {ms.get('ofi_trend', 'BALANCED')}, "
                f"GEX regime: {ms.get('gex_regime', 'POSITIVE')}, "
                f"Spread: {ms.get('spread', 0.02):.4f}, "
                f"Active scenarios: {scenario_str}"
            )

            result = self.llm.chat_json(
                system, user, temperature=0.3, max_tokens=200,
                default=None,
            )

            if result and 'signal' in result:
                signal = result['signal'].upper()
                if signal in ("BUY", "SELL", "HOLD"):
                    self._cached_signal = signal
                    self._cached_confidence = max(0, min(1, float(result.get('confidence', 0.5))))
                    self._cached_reasoning = result.get('reasoning', 'LLM analysis')
                    return

            # LLM call failed or returned bad data
            self._heuristic_sentiment(ms)
        except Exception:
            self._heuristic_sentiment(ms)

    def _heuristic_sentiment(self, ms: Dict):
        """Simple heuristic fallback when LLM is unavailable."""
        vpin = ms.get('vpin', 0.0)
        momentum = ms.get('momentum_signal', 'FLAT')
        imbalance = ms.get('book_imbalance', 0.5)
        z_score = ms.get('z_score', 0.0)

        score = 0.0

        # VPIN: high toxicity → bearish
        if vpin > 0.6:
            score -= 0.4
        elif vpin > 0.4:
            score -= 0.15

        # Momentum
        if momentum in ('STRONG_UP', 'UP'):
            score += 0.3
        elif momentum in ('STRONG_DOWN', 'DOWN'):
            score -= 0.3

        # Book imbalance (>0.5 = buy pressure)
        score += (imbalance - 0.5) * 0.4

        # Mean reversion component
        if isinstance(z_score, (int, float)):
            if z_score < -1.5:
                score += 0.2
            elif z_score > 1.5:
                score -= 0.2

        if score > 0.15:
            self._cached_signal = "BUY"
            self._cached_confidence = min(abs(score), 0.8)
            self._cached_reasoning = f"Heuristic bullish (score={score:.2f})"
        elif score < -0.15:
            self._cached_signal = "SELL"
            self._cached_confidence = min(abs(score), 0.8)
            self._cached_reasoning = f"Heuristic bearish (score={score:.2f})"
        else:
            self._cached_signal = "HOLD"
            self._cached_confidence = 0.2
            self._cached_reasoning = f"Heuristic neutral (score={score:.2f})"


# Registry for easy instantiation
# ═══════════════════════════════════════════════════════════════════════
# NEW AGENTS — Discovered via auto-research composition optimization
# These 6 agents improve market realism across kurtosis, vol clustering,
# autocorrelation, and skewness benchmarks. See Section 12 of RESEARCH.md.
# ═══════════════════════════════════════════════════════════════════════

class MarginLiquidatorAgent(BaseAgent):
    """
    Margin call liquidator — forced selling during drawdowns.
    Creates cascading sell pressure and fat left tails (the single
    biggest improvement to market realism in auto-research).

    When price drops below a threshold from its peak, this agent
    simulates forced liquidation — mechanically selling regardless
    of price, amplifying crashes. This is the primary source of
    excess kurtosis in real markets (Brunnermeier & Pedersen, 2009).
    """

    def __init__(self, agent_id: str, display_name: str = "Margin Liquidator",
                 color: str = "#dc2626", config: Dict = None):
        super().__init__(agent_id, "margin_liquidation", display_name, color, config)
        self.liquidation_threshold = config.get('liquidation_threshold', 0.04) if config else 0.04
        self.cascade_factor = config.get('cascade_factor', 3.0) if config else 3.0
        self.base_size = config.get('base_size', 60) if config else 60
        self._peak_price = 0.0
        self._rng = np.random.RandomState()

    def on_tick(self, ms: Dict) -> List[AgentOrder]:
        mid = ms['mid_price']
        if mid > self._peak_price:
            self._peak_price = mid

        drawdown = (self._peak_price - mid) / max(self._peak_price, 1)

        orders = []
        signal = "WATCHING"
        action = "Monitoring drawdown"

        if drawdown > self.liquidation_threshold:
            # Forced liquidation — size proportional to drawdown severity
            urgency = min(drawdown * self.cascade_factor, 1.0)
            size = int(self.base_size * urgency)
            if size > 0 and self._rng.random() < urgency:
                price = round(ms.get('best_bid', mid - 0.01) - 0.02, 2)
                orders.append(AgentOrder("SELL", price, size))
                signal = "LIQUIDATING"
                action = f"FORCED SELL {size} @ {price:.2f} (DD={drawdown:.1%})"

        elif drawdown < 0.01:
            self._peak_price = mid  # Reset after recovery

        self.state.strategy_signal = signal
        self.state.last_action = action
        self.state.model_readings = {'drawdown': round(drawdown, 4), 'peak': round(self._peak_price, 2)}
        return orders


class StatArbAgent(BaseAgent):
    """
    Statistical arbitrageur — trades convergence to fair value.
    Creates mean-reverting price dynamics (negative autocorrelation).

    Computes a 30-tick rolling fair value and trades deviations from it.
    In real markets, stat arb desks are the primary force that keeps
    prices efficient and mean-reverting at short horizons.
    """

    def __init__(self, agent_id: str, display_name: str = "Stat Arb",
                 color: str = "#8b5cf6", config: Dict = None):
        super().__init__(agent_id, "stat_arb", display_name, color, config)
        self.lookback = config.get('lookback', 30) if config else 30
        self.min_spread = config.get('min_spread', 0.004) if config else 0.004
        self.position_size = config.get('position_size', 40) if config else 40
        self.max_position = config.get('max_position', 200) if config else 200

    def on_tick(self, ms: Dict) -> List[AgentOrder]:
        mid = ms['mid_price']
        prices = ms.get('price_history', [])

        if len(prices) < self.lookback:
            return []

        fair_value = np.mean(prices[-self.lookback:])
        spread = (mid - fair_value) / max(fair_value, 1)

        orders = []
        inv = self.state.inventory

        if spread > self.min_spread and inv > -self.max_position:
            # Price above fair — sell to converge
            size = self.position_size
            price = round(ms.get('best_bid', mid - 0.01), 2)
            orders.append(AgentOrder("SELL", price, size))
            self.state.strategy_signal = "SHORT_CONVERGENCE"
            self.state.last_action = f"SELL {size} (spread={spread:.3%})"

        elif spread < -self.min_spread and inv < self.max_position:
            # Price below fair — buy to converge
            size = self.position_size
            price = round(ms.get('best_ask', mid + 0.01), 2)
            orders.append(AgentOrder("BUY", price, size))
            self.state.strategy_signal = "LONG_CONVERGENCE"
            self.state.last_action = f"BUY {size} (spread={spread:.3%})"

        else:
            self.state.strategy_signal = "NEUTRAL"
            self.state.last_action = f"Fair={fair_value:.2f} spread={spread:.3%}"

        self.state.model_readings = {'fair_value': round(fair_value, 2), 'spread': round(spread, 5)}
        return orders


class VolTargetingAgent(BaseAgent):
    """
    Volatility targeting fund — mechanically adjusts exposure to maintain
    constant portfolio volatility. Sells when vol rises, buys when vol falls.

    This is the primary source of volatility clustering (GARCH effect) in
    modern markets. When vol spikes, these funds sell en masse, which causes
    more vol, which triggers more selling — a self-reinforcing feedback loop.
    """

    def __init__(self, agent_id: str, display_name: str = "Vol Targeter",
                 color: str = "#0ea5e9", config: Dict = None):
        super().__init__(agent_id, "vol_target", display_name, color, config)
        self.target_vol = config.get('target_vol', 0.15) if config else 0.15  # 15% annualized
        self.rebalance_interval = config.get('rebalance_interval', 10) if config else 10
        self.base_size = config.get('base_size', 50) if config else 50
        self._exposure = 1.0

    def on_tick(self, ms: Dict) -> List[AgentOrder]:
        mid = ms['mid_price']
        prices = ms.get('price_history', [])
        tick = ms.get('tick', 0)

        if len(prices) < 25 or tick % self.rebalance_interval != 0:
            return []

        # Realized vol (annualized from recent returns)
        recent_returns = np.diff(np.log(prices[-20:]))
        realized_vol = float(np.std(recent_returns) * np.sqrt(252 * 390))

        if realized_vol < 0.001:
            return []

        # Target exposure = target_vol / realized_vol
        new_exposure = min(self.target_vol / realized_vol, 2.0)
        delta = new_exposure - self._exposure
        self._exposure = new_exposure

        orders = []
        if abs(delta) > 0.1:
            size = int(abs(delta) * self.base_size)
            if size > 0:
                if delta > 0:
                    price = round(ms.get('best_ask', mid + 0.01), 2)
                    orders.append(AgentOrder("BUY", price, size))
                    self.state.strategy_signal = "INCREASING_EXPOSURE"
                else:
                    price = round(ms.get('best_bid', mid - 0.01), 2)
                    orders.append(AgentOrder("SELL", price, size))
                    self.state.strategy_signal = "REDUCING_EXPOSURE"

                self.state.last_action = f"Rebal: exp={new_exposure:.2f} (vol={realized_vol:.0%})"
        else:
            self.state.strategy_signal = "ON_TARGET"
            self.state.last_action = f"Vol={realized_vol:.0%}, exp={self._exposure:.2f}"

        self.state.model_readings = {'realized_vol': round(realized_vol, 4), 'exposure': round(self._exposure, 3)}
        return orders


class InsuranceHedgerAgent(BaseAgent):
    """
    Portfolio insurance / tail hedger — buys protection in stress.
    Simulates put buying (sells delta) when volatility spikes.

    Creates downward pressure during vol spikes, improving skewness
    realism (real markets have negative skew from insurance demand).
    """

    def __init__(self, agent_id: str, display_name: str = "Insurance Hedger",
                 color: str = "#f97316", config: Dict = None):
        super().__init__(agent_id, "insurance", display_name, color, config)
        self.vol_trigger = config.get('vol_trigger', 0.20) if config else 0.20
        self.hedge_size = config.get('hedge_size', 40) if config else 40

    def on_tick(self, ms: Dict) -> List[AgentOrder]:
        mid = ms['mid_price']
        prices = ms.get('price_history', [])
        tick = ms.get('tick', 0)

        if len(prices) < 20 or tick % 5 != 0:
            return []

        recent_vol = float(np.std(np.diff(np.log(prices[-20:]))) * np.sqrt(252 * 390))

        orders = []
        if recent_vol > self.vol_trigger:
            urgency = min((recent_vol - self.vol_trigger) / 0.15, 1.0)
            size = int(self.hedge_size * urgency)
            if size > 0:
                price = round(ms.get('best_bid', mid - 0.01) - 0.01, 2)
                orders.append(AgentOrder("SELL", price, size))
                self.state.strategy_signal = "HEDGING"
                self.state.last_action = f"SELL {size} delta (vol={recent_vol:.0%})"
            return orders

        self.state.strategy_signal = "MONITORING"
        self.state.last_action = f"Vol={recent_vol:.0%} (trigger={self.vol_trigger:.0%})"
        return orders


class CTAAgent(BaseAgent):
    """
    CTA / Managed Futures — systematic trend follower with leverage.
    Uses moving average crossovers to follow trends at medium horizons.

    Creates positive autocorrelation at 20-50 tick horizons (amplifies
    trends that are already forming). In real markets, CTAs manage ~$350B
    and their systematic buying/selling extends trends beyond fundamentals.
    """

    def __init__(self, agent_id: str, display_name: str = "CTA",
                 color: str = "#14b8a6", config: Dict = None):
        super().__init__(agent_id, "cta", display_name, color, config)
        self.fast_ma = config.get('fast_ma', 20) if config else 20
        self.slow_ma = config.get('slow_ma', 50) if config else 50
        self.leverage = config.get('leverage', 2.0) if config else 2.0
        self.base_size = config.get('base_size', 30) if config else 30
        self.max_position = config.get('max_position', 200) if config else 200
        self._position_direction = 0  # -1, 0, +1

    def on_tick(self, ms: Dict) -> List[AgentOrder]:
        mid = ms['mid_price']
        prices = ms.get('price_history', [])
        tick = ms.get('tick', 0)

        if len(prices) < self.slow_ma + 5 or tick % 20 != 0:
            return []

        fast = np.mean(prices[-self.fast_ma:])
        slow = np.mean(prices[-self.slow_ma:])
        signal = (fast / slow - 1) * self.leverage * 10

        new_dir = 1 if signal > 0.5 else -1 if signal < -0.5 else 0
        orders = []

        if new_dir != self._position_direction:
            # Position change
            delta = new_dir - self._position_direction
            size = int(abs(delta) * self.base_size)
            if size > 0:
                if delta > 0:
                    price = round(ms.get('best_ask', mid + 0.01) + 0.01, 2)
                    orders.append(AgentOrder("BUY", price, size))
                else:
                    price = round(ms.get('best_bid', mid - 0.01) - 0.01, 2)
                    orders.append(AgentOrder("SELL", price, size))

                self._position_direction = new_dir
                self.state.strategy_signal = "LONG" if new_dir > 0 else "SHORT" if new_dir < 0 else "FLAT"
                self.state.last_action = f"{'BUY' if delta > 0 else 'SELL'} {size} (MA cross: {fast:.2f}/{slow:.2f})"

        self.state.model_readings = {'fast_ma': round(fast, 2), 'slow_ma': round(slow, 2), 'signal': round(signal, 3)}
        return orders


class LiquiditySniperAgent(BaseAgent):
    """
    Liquidity sniper — detects large passive orders and front-runs them.
    Creates adverse selection for market makers and passive funds.

    Monitors for price impact without proportional volume increase
    (signature of hidden large orders) and trades ahead of them.
    """

    def __init__(self, agent_id: str, display_name: str = "Liq Sniper",
                 color: str = "#eab308", config: Dict = None):
        super().__init__(agent_id, "sniper", display_name, color, config)
        self.impact_threshold = config.get('impact_threshold', 0.003) if config else 0.003
        self.position_size = config.get('position_size', 30) if config else 30
        self.max_position = config.get('max_position', 100) if config else 100
        self._rng = np.random.RandomState()

    def on_tick(self, ms: Dict) -> List[AgentOrder]:
        mid = ms['mid_price']
        prices = ms.get('price_history', [])

        if len(prices) < 3:
            return []

        # Detect unusual price impact
        move = abs(prices[-1] - prices[-2]) / max(prices[-2], 1)
        vol_expected = ms.get('realized_vol', 0.01) / np.sqrt(252 * 390)

        orders = []
        if move > max(vol_expected * 2, self.impact_threshold):
            # Large move detected — front-run the flow direction
            direction = 1 if prices[-1] > prices[-2] else -1
            inv = self.state.inventory

            if abs(inv) < self.max_position and self._rng.random() < 0.4:
                size = self.position_size
                if direction > 0:
                    price = round(ms.get('best_ask', mid + 0.01), 2)
                    orders.append(AgentOrder("BUY", price, size))
                else:
                    price = round(ms.get('best_bid', mid - 0.01), 2)
                    orders.append(AgentOrder("SELL", price, size))

                self.state.strategy_signal = "SNIPING"
                self.state.last_action = f"{'BUY' if direction > 0 else 'SELL'} {size} (impact={move:.3%})"
                return orders

        self.state.strategy_signal = "SCANNING"
        self.state.last_action = f"Move={move:.4%} (threshold={self.impact_threshold:.3%})"
        return orders


class TokenAnalystAgent(BaseAgent):
    """
    K-Means OHLC token-based regime predictor.

    Uses candle tokenization to predict 5-bar directional regime via
    transition probability matrices. Validated via 3 rounds of walk-forward
    auto-research across SPY/AAPL/NVDA/QQQ:
        - 5-bar regime: 57.7% HR (QQQ, p=0.01, n=511)
        - k=80 + 3-bar: 62.0% HR (QQQ, p=0.01, n=187)
        - Best as a selective filter — stays silent when uncertain

    Models: K-Means OHLC Tokenizer, Markov Transition Matrix
    """

    # Abstains in TOXIC_FLOW — transition probability matrices are trained
    # on normal regime candle patterns. Under toxic informed flow, price
    # action is dominated by single-direction aggression that breaks the
    # Markov assumption of regime-based transitions.
    ABSTAIN_REGIMES = {"TOXIC_FLOW"}

    def __init__(self, agent_id: str, display_name: str = "Token Analyst",
                 color: str = "#c084fc", config: Dict = None):
        super().__init__(agent_id, "token_analyst", display_name, color, config)
        self.position_size = config.get('position_size', 30) if config else 30
        self.max_position = config.get('max_position', 150) if config else 150
        self._tokenizer = None
        self._tokenizer_failed = False
        self._cooldown = 0
        self._analysis_interval = config.get('analysis_interval', 10) if config else 10
        self._cached_direction = 0.0
        self._cached_confidence = 0.0
        self._cached_quality = "SILENT"
        self._tick_count = 0

    def should_abstain(self, market_state: Dict) -> bool:
        from .memory import AgentMemory
        regime = AgentMemory.classify_regime(market_state)
        return regime in self.ABSTAIN_REGIMES

    def _ensure_tokenizer(self):
        """Lazy-load the candle tokenizer."""
        if self._tokenizer is not None or self._tokenizer_failed:
            return
        try:
            from src.models.token_chart import CandleTokenizer
            self._tokenizer = CandleTokenizer.load_or_fit()
        except Exception:
            self._tokenizer_failed = True

    def on_tick(self, ms: Dict) -> List[AgentOrder]:
        self._tick_count += 1
        mid = ms['mid_price']
        orders = []

        if self._cooldown > 0:
            self._cooldown -= 1

        # Run token analysis periodically
        if self._tick_count % self._analysis_interval == 0:
            self._run_analysis(ms)

        inv = self.state.inventory

        # Only trade when signal quality is MEDIUM or HIGH
        if self._cached_quality in ("MEDIUM", "HIGH") and self._cooldown <= 0:
            conf = self._cached_confidence
            size = int(self.position_size * conf)
            size = max(10, min(size, 80))

            if self._cached_direction > 0.2 and inv < self.max_position:
                price = round(ms.get('best_ask', mid + 0.01) + 0.01, 2)
                orders.append(AgentOrder("BUY", price, size))
                self._cooldown = self._analysis_interval

            elif self._cached_direction < -0.2 and inv > -self.max_position:
                price = round(ms.get('best_bid', mid - 0.01) - 0.01, 2)
                orders.append(AgentOrder("SELL", price, size))
                self._cooldown = self._analysis_interval

        # Unwind when signal is silent or neutral
        if self._cached_quality == "SILENT" and abs(inv) > 20:
            unwind_size = min(abs(inv), self.position_size)
            if inv > 0:
                orders.append(AgentOrder("SELL", round(ms.get('best_bid', mid - 0.01), 2), unwind_size))
            else:
                orders.append(AgentOrder("BUY", round(ms.get('best_ask', mid + 0.01), 2), unwind_size))

        # Update state for consensus
        if self._cached_direction > 0.2:
            self.state.strategy_signal = "BUY"
        elif self._cached_direction < -0.2:
            self.state.strategy_signal = "SELL"
        else:
            self.state.strategy_signal = "HOLD"

        self.state.last_action = f"{self.state.strategy_signal} [{self._cached_quality}] (conf={self._cached_confidence:.2f})"
        self.state.model_readings = {
            'token_direction': round(self._cached_direction, 3),
            'token_confidence': round(self._cached_confidence, 3),
            'signal_quality': self._cached_quality,
        }
        return orders

    def _run_analysis(self, ms: Dict):
        """Run token analysis on recent price history."""
        self._ensure_tokenizer()
        if self._tokenizer is None:
            return

        prices = ms.get('price_history', [])
        if len(prices) < 30:
            return

        try:
            from src.models.token_chart import analyze_bars
            # Build synthetic OHLCV from price history
            # In the arena, we only have mid prices — approximate OHLCV
            bars = []
            for i in range(1, len(prices)):
                o = prices[i - 1]
                c = prices[i]
                h = max(o, c) * 1.001  # approximate
                l = min(o, c) * 0.999
                v = ms.get('volume_history', [1e6] * len(prices))[i] if 'volume_history' in ms else 1e6
                bars.append({"open": o, "high": h, "low": l, "close": c, "volume": v})

            result = analyze_bars(bars, self._tokenizer)
            if result is None:
                return

            # Map token analysis to direction/confidence
            t = result.transition
            if result.signal_quality in ("MEDIUM", "HIGH"):
                if t.dominant_direction == "BULLISH":
                    self._cached_direction = t.bullish_prob - 0.5
                elif t.dominant_direction == "BEARISH":
                    self._cached_direction = -(t.bearish_prob - 0.5)
                else:
                    self._cached_direction = 0.0
                self._cached_confidence = t.confidence
            else:
                self._cached_direction = 0.0
                self._cached_confidence = 0.0

            self._cached_quality = result.signal_quality

        except Exception:
            pass  # Graceful degradation


AGENT_TYPES = {
    'market_maker': MarketMakerAgent,
    'momentum': MomentumAgent,
    'mean_reversion': MeanReversionAgent,
    'informed': InformedTraderAgent,
    'institutional': InstitutionalAgent,
    'options_dealer': OptionsDealerAgent,
    'noise': NoiseTraderAgent,
    'hft_scalper': HFTScalperAgent,
    'sentiment': SentimentAgent,
    # New agents discovered via auto-research (Section 12)
    'margin_liquidation': MarginLiquidatorAgent,
    'stat_arb': StatArbAgent,
    'vol_target': VolTargetingAgent,
    'insurance': InsuranceHedgerAgent,
    'cta': CTAAgent,
    'sniper': LiquiditySniperAgent,
    # Token-based regime prediction (Section 13 — K-Means OHLC tokenization)
    'token_analyst': TokenAnalystAgent,
}

AGENT_DESCRIPTIONS = {
    'market_maker': {
        'name': 'Market Maker',
        'description': 'Avellaneda-Stoikov two-sided quoter with VPIN circuit breaker',
        'models': ['A-S', 'VPIN', 'Microprice', 'Book Imbalance'],
        'color': '#00d4ff',
    },
    'momentum': {
        'name': 'Momentum Trader',
        'description': 'Trend follower using multi-timeframe ROC and order flow',
        'models': ['Momentum', 'Order Flow', 'VWAP'],
        'color': '#ff6b35',
    },
    'mean_reversion': {
        'name': 'Mean Reversion',
        'description': 'Contrarian trading z-score extremes',
        'models': ['Mean Reversion', 'Z-Score'],
        'color': '#a855f7',
    },
    'informed': {
        'name': 'Informed Trader',
        'description': 'Aggressive directional trader with private information',
        'models': ['Kyle Lambda', 'Dark Pool'],
        'color': '#ef4444',
    },
    'institutional': {
        'name': 'Institution',
        'description': 'Large order executor using Almgren-Chriss optimal schedule',
        'models': ['Almgren-Chriss', 'VWAP', 'Dark Pool'],
        'color': '#f59e0b',
    },
    'options_dealer': {
        'name': 'Options Dealer',
        'description': 'Gamma hedger — dampens in positive GEX, amplifies in negative',
        'models': ['GEX', 'IV Analysis', 'Put/Call Ratio'],
        'color': '#06b6d4',
    },
    'noise': {
        'name': 'Noise Trader',
        'description': 'Random liquidity provider — the "dumb money"',
        'models': ['Relative Volume'],
        'color': '#6b7280',
    },
    'hft_scalper': {
        'name': 'HFT Scalper',
        'description': 'Sub-penny edge hunter using microprice and book imbalance',
        'models': ['Hawkes', 'Microprice', 'Book Imbalance'],
        'color': '#22c55e',
    },
    'sentiment': {
        'name': 'AI Sentiment',
        'description': 'LLM-powered sentiment analyst — reasons about market state',
        'models': ['LLM Sentiment', 'Momentum', 'VPIN'],
        'color': '#ec4899',
    },
    # New agents — discovered via auto-research composition optimization
    'margin_liquidation': {
        'name': 'Margin Liquidator',
        'description': 'Forced selling during drawdowns — creates crash cascades and fat tails',
        'models': ['Drawdown Detection', 'Cascade Dynamics'],
        'color': '#dc2626',
    },
    'stat_arb': {
        'name': 'Stat Arb',
        'description': 'Trades convergence to fair value — creates mean-reverting dynamics',
        'models': ['Fair Value', 'Spread Trading'],
        'color': '#8b5cf6',
    },
    'vol_target': {
        'name': 'Vol Targeter',
        'description': 'Maintains constant vol exposure — creates vol clustering (GARCH effect)',
        'models': ['Realized Vol', 'Exposure Management'],
        'color': '#0ea5e9',
    },
    'insurance': {
        'name': 'Insurance Hedger',
        'description': 'Buys protection in stress — sells delta when vol spikes',
        'models': ['Vol Trigger', 'Delta Hedging'],
        'color': '#f97316',
    },
    'cta': {
        'name': 'CTA',
        'description': 'Systematic trend follower — MA crossover with leverage',
        'models': ['Moving Average Crossover', 'Trend Following'],
        'color': '#14b8a6',
    },
    'sniper': {
        'name': 'Liquidity Sniper',
        'description': 'Detects and front-runs large passive orders',
        'models': ['Impact Detection', 'Flow Analysis'],
        'color': '#eab308',
    },
    'token_analyst': {
        'name': 'Token Analyst',
        'description': 'K-Means OHLC tokenization — predicts 5-bar regime from candle patterns',
        'models': ['K-Means OHLC Tokenizer', 'Markov Transition Matrix'],
        'color': '#c084fc',
    },
}
