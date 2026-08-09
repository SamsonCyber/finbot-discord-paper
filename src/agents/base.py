"""
Base Agent — Abstract interface for all agent types.

Each agent receives market state per tick and decides what orders to submit.
Agents are backed by quant models + optional LLM reasoning layer.

Lifecycle per tick:
  1. Quant models compute signals (fast, deterministic)
  2. Every N ticks, LLM reasons about what to do (slow, emergent)
  3. LLM decision overrides or modifies the quant signal
  4. Agent submits orders
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any


@dataclass
class AgentOrder:
    """An order an agent wants to submit."""
    side: str           # "BUY" or "SELL"
    price: float        # limit price
    size: float
    is_market: bool = False


@dataclass
class AgentState:
    """Tracked state for each agent."""
    agent_id: str
    agent_type: str
    display_name: str
    color: str                          # hex color for UI
    inventory: float = 0.0
    cash: float = 0.0
    pnl: float = 0.0
    total_traded: float = 0.0
    n_trades: int = 0
    active_orders: int = 0
    strategy_signal: str = "NEUTRAL"    # what the agent's models say
    last_action: str = "IDLE"           # last action description
    model_readings: Dict[str, Any] = field(default_factory=dict)


class BaseAgent(ABC):
    """
    Abstract base for all market agents.

    Lifecycle per tick:
      1. Arena calls agent.on_tick(market_state)
      2. Agent uses its quant models to analyze state
      3. Agent returns list of orders to submit
      4. Arena submits orders to matching engine
      5. Arena calls agent.on_fill() for any executions
    """

    def __init__(self, agent_id: str, agent_type: str, display_name: str,
                 color: str, config: Dict = None):
        self.agent_id = agent_id
        self.agent_type = agent_type
        self.display_name = display_name
        self.color = color
        self.config = config or {}

        self.memory = None  # Optional AgentMemory, set by Arena

        # LLM reasoning config
        self._reasoning_interval = config.get('reasoning_interval', 15) if config else 15
        self._tick_count = 0
        self._last_decision = None  # Cached AgentDecision from LLM
        self._reasoning_enabled = True  # Can be disabled per-agent

        self.state = AgentState(
            agent_id=agent_id,
            agent_type=agent_type,
            display_name=display_name,
            color=color,
        )

    def should_abstain(self, market_state: Dict) -> bool:
        """
        Voluntary abstention — agent declares it cannot contribute
        meaningful signal in the current market regime.

        Based on Dochkina (2026): agents that voluntarily abstain from
        tasks outside their competence improve collective accuracy by
        reducing noise in the consensus. Replaces the weaker approach
        of downweighting via regime affinity multipliers.

        Override in subclasses to implement regime-aware abstention.
        Default: never abstain (backwards compatible).
        """
        return False

    @abstractmethod
    def on_tick(self, market_state: Dict) -> List[AgentOrder]:
        """
        Called every tick with current market state.

        Args:
            market_state: dict with keys:
                - mid_price, best_bid, best_ask, spread
                - book_snapshot (BookSnapshot)
                - recent_trades (list of recent fills)
                - tick_num, time_remaining
                - price_history (list of recent prices)

        Returns:
            List of orders to submit this tick
        """
        pass

    def on_fill(self, price: float, size: float, side: str):
        """Called when one of our orders is filled."""
        if side == "BUY":
            self.state.inventory += size
            self.state.cash -= price * size
        else:
            self.state.inventory -= size
            self.state.cash += price * size

        self.state.total_traded += price * size
        self.state.n_trades += 1

    def mark_to_market(self, mid_price: float):
        """Update P&L."""
        self.state.pnl = self.state.cash + self.state.inventory * mid_price

    def reset(self):
        """Reset for new session."""
        self.state.inventory = 0.0
        self.state.cash = 0.0
        self.state.pnl = 0.0
        self.state.total_traded = 0.0
        self.state.n_trades = 0
        self.state.active_orders = 0
        self.state.strategy_signal = "NEUTRAL"
        self.state.last_action = "IDLE"
        self.state.model_readings = {}

    def maybe_reason(self, market_state: Dict) -> Optional[Any]:
        """
        Call LLM reasoning every N ticks. Returns cached decision between calls.
        Returns None if LLM is unavailable (agents should fall back to quant logic).

        H19 dynamic activation (Dochkina 2026): skip LLM calls when the
        agent has abstained from consensus. The quant logic still runs
        (position management, exits), but the expensive LLM reasoning is
        suppressed in regimes where the agent has declared incompetence.
        """
        self._tick_count += 1

        if not self._reasoning_enabled:
            return self._last_decision

        # Skip LLM reasoning when abstaining — quant-only mode
        if self.should_abstain(market_state):
            return self._last_decision

        if self._tick_count % self._reasoning_interval == 0:
            try:
                from .reasoning import reason
                mem_summary = self.memory.summary() if self.memory else None
                decision = reason(
                    agent_type=self.agent_type,
                    market_state=market_state,
                    current_inventory=self.state.inventory,
                    current_pnl=self.state.pnl,
                    memory_summary=mem_summary,
                )
                if decision:
                    self._last_decision = decision
            except Exception:
                pass

        return self._last_decision

    def apply_reasoning(self, orders: List['AgentOrder'], market_state: Dict,
                       signal: str = "", action: str = "") -> tuple:
        """
        Apply LLM reasoning as post-processing on quant-computed orders.
        Returns (modified_orders, signal, action).

        This is the standard integration point — agents compute orders
        with their quant models, then call this to let the LLM modify
        the decision based on personality and market context.
        """
        decision = self.maybe_reason(market_state)
        if not decision:
            return orders, signal, action

        mid = market_state.get('mid_price', 100)
        inv = self.state.inventory

        # LLM can override to HOLD (cancel orders)
        if decision.action == "HOLD" and orders:
            return [], f"{signal} [LLM:HOLD]", f"LLM: {decision.reasoning}"

        # LLM can override to PULL (market makers)
        if decision.action == "PULL":
            return [], "PULLING [LLM]", f"LLM: {decision.reasoning}"

        # LLM can initiate a trade when quant didn't
        if decision.action in ("BUY", "SELL") and not orders and decision.confidence > 0.5:
            from .base import AgentOrder
            base_size = getattr(self, 'position_size', getattr(self, 'base_size', 20))
            size = max(5, int(base_size * decision.size_modifier * decision.confidence))
            max_pos = getattr(self, 'max_position', getattr(self, 'max_inventory', 200))

            if decision.action == "BUY" and inv < max_pos:
                price = round(market_state.get('best_ask', mid + 0.01) + 0.01, 2)
                return [AgentOrder("BUY", price, size)], "BUY [LLM]", f"LLM: {decision.reasoning}"
            elif decision.action == "SELL" and inv > -max_pos:
                price = round(market_state.get('best_bid', mid - 0.01) - 0.01, 2)
                return [AgentOrder("SELL", price, size)], "SELL [LLM]", f"LLM: {decision.reasoning}"

        # LLM modifies existing order sizes
        if orders and decision.size_modifier != 1.0:
            orders = [AgentOrder(o.side, o.price, max(5, int(o.size * decision.size_modifier)), o.is_market) for o in orders]

        # Append LLM reasoning to action string
        if decision.reasoning:
            action = f"LLM: {decision.reasoning}"

        return orders, signal, action

    def to_dict(self) -> Dict:
        """Serialize state for frontend."""
        d = {
            'agent_id': self.state.agent_id,
            'agent_type': self.state.agent_type,
            'display_name': self.state.display_name,
            'color': self.state.color,
            'inventory': round(self.state.inventory, 2),
            'cash': round(self.state.cash, 2),
            'pnl': round(self.state.pnl, 2),
            'total_traded': round(self.state.total_traded, 2),
            'n_trades': self.state.n_trades,
            'active_orders': self.state.active_orders,
            'strategy_signal': self.state.strategy_signal,
            'last_action': self.state.last_action,
            'model_readings': self.state.model_readings,
        }
        # Add LLM reasoning info if available
        if self._last_decision:
            d['reasoning'] = self._last_decision.reasoning
            d['personality_note'] = self._last_decision.personality_note
            d['llm_action'] = self._last_decision.action
            d['llm_confidence'] = round(self._last_decision.confidence, 2)
        return d
