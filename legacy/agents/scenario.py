"""
Scenario Injection — Inject market events into the simulation.

Scenarios are predefined market events that get injected into the
price process and agent behavior to create interesting dynamics:

1. Flash Crash      — sudden 5% drop, recovery
2. News Spike       — gap up with momentum surge
3. Short Squeeze    — cascading buy pressure
4. Liquidity Crisis — all MMs pull quotes, spread blows out
5. Dark Pool Print  — massive hidden order crosses
6. Volatility Storm — regime shift to high vol
7. VPIN Bomb        — toxic flow event
8. Mean Reversion Trap — fake breakout that snaps back
"""

import numpy as np
from dataclasses import dataclass
from typing import List, Optional, Callable, TYPE_CHECKING

if TYPE_CHECKING:
    from .llm_client import LLMClient
    from .knowledge_graph import MarketGraph


@dataclass
class ScenarioEvent:
    """An active scenario affecting the market."""
    name: str
    description: str
    ticks_remaining: int
    total_ticks: int
    intensity: float            # 0-1 severity
    price_impact: float         # cumulative price shift
    vol_multiplier: float       # volatility multiplier
    flow_bias: float            # -1 (all sells) to +1 (all buys)
    spread_multiplier: float    # spread widening factor
    active: bool = True

    @property
    def progress(self) -> float:
        return 1 - (self.ticks_remaining / max(self.total_ticks, 1))

    def to_dict(self) -> dict:
        return {
            'name': self.name,
            'description': self.description,
            'ticks_remaining': self.ticks_remaining,
            'total_ticks': self.total_ticks,
            'progress': round(self.progress, 3),
            'intensity': round(self.intensity, 3),
            'price_impact': round(self.price_impact, 5),
            'vol_multiplier': round(self.vol_multiplier, 3),
            'flow_bias': round(self.flow_bias, 3),
            'spread_multiplier': round(self.spread_multiplier, 3),
            'active': self.active,
        }


class ScenarioEngine:
    """
    Manages scenario injection and their effects on market state.
    Multiple scenarios can be active simultaneously.
    """

    def __init__(self):
        self.active_scenarios: List[ScenarioEvent] = []
        self.history: List[dict] = []  # completed scenarios
        self._rng = np.random.RandomState()

    def inject(self, scenario_type: str, intensity: float = 0.7) -> ScenarioEvent:
        """
        Inject a scenario into the simulation.

        Args:
            scenario_type: one of the predefined scenario types
            intensity: 0-1 severity multiplier

        Returns:
            The created ScenarioEvent
        """
        builders = {
            'flash_crash': self._build_flash_crash,
            'news_spike': self._build_news_spike,
            'short_squeeze': self._build_short_squeeze,
            'liquidity_crisis': self._build_liquidity_crisis,
            'dark_pool_print': self._build_dark_pool_print,
            'vol_storm': self._build_vol_storm,
            'vpin_bomb': self._build_vpin_bomb,
            'mean_rev_trap': self._build_mean_rev_trap,
        }

        builder = builders.get(scenario_type)
        if not builder:
            raise ValueError(f"Unknown scenario: {scenario_type}. Available: {list(builders.keys())}")

        event = builder(intensity)
        self.active_scenarios.append(event)
        return event

    def tick(self) -> dict:
        """
        Advance all active scenarios by one tick.

        Returns:
            dict with aggregate effects: {price_impact, vol_multiplier, flow_bias, spread_multiplier}
        """
        total_price_impact = 0.0
        total_vol_mult = 1.0
        total_flow_bias = 0.0
        total_spread_mult = 1.0

        still_active = []
        for event in self.active_scenarios:
            if event.ticks_remaining <= 0:
                event.active = False
                self.history.append(event.to_dict())
                continue

            event.ticks_remaining -= 1

            # Phase-based effects (ramp up → peak → decay)
            progress = event.progress
            if progress < 0.2:
                phase = progress / 0.2  # ramp up
            elif progress < 0.5:
                phase = 1.0  # peak
            else:
                phase = max(0, 1.0 - (progress - 0.5) / 0.5)  # decay

            total_price_impact += event.price_impact * phase
            total_vol_mult *= 1.0 + (event.vol_multiplier - 1.0) * phase
            total_flow_bias += event.flow_bias * phase
            total_spread_mult *= 1.0 + (event.spread_multiplier - 1.0) * phase

            still_active.append(event)

        self.active_scenarios = still_active

        return {
            'price_impact': total_price_impact,
            'vol_multiplier': total_vol_mult,
            'flow_bias': max(-1, min(1, total_flow_bias)),
            'spread_multiplier': total_spread_mult,
        }

    def inject_from_text(self, description: str,
                        llm_client: 'LLMClient',
                        knowledge_graph: 'MarketGraph' = None) -> ScenarioEvent:
        """
        Inject a scenario from a natural language description.
        Uses LLM to translate text into scenario parameters.
        Falls back to a generic moderate event if LLM fails.
        """
        # Sanitize input — block prompt injection, off-topic, code injection
        from src.input_guard import sanitize_input, frame_user_input
        sanitized, is_safe, reason = sanitize_input(description, context="scenario")
        if not is_safe:
            raise ValueError(f"Input rejected: {reason}")
        description = sanitized

        system_prompt = (
            "You translate market event descriptions into simulation parameters. "
            "Output ONLY valid JSON with exactly these keys:\n"
            '{"name": "short event name (3-5 words)",'
            ' "ticks_remaining": 10-100 (duration),'
            ' "intensity": 0.1-1.0,'
            ' "price_impact": -0.001 to 0.001 (per-tick price pressure, negative=bearish),'
            ' "vol_multiplier": 1.0-5.0 (volatility scaling),'
            ' "flow_bias": -1.0 to 1.0 (negative=sells, positive=buys),'
            ' "spread_multiplier": 1.0-8.0 (spread widening),'
            ' "description": "one sentence description"}'
        )

        result = llm_client.chat_json(
            system_prompt, frame_user_input(description),
            temperature=0.3, max_tokens=300,
            default=None,
        )

        if result and 'name' in result:
            # Clamp values to safe ranges
            event = ScenarioEvent(
                name=str(result.get('name', 'Custom Event'))[:50],
                description=str(result.get('description', description))[:200],
                ticks_remaining=max(10, min(100, int(result.get('ticks_remaining', 40)))),
                total_ticks=max(10, min(100, int(result.get('ticks_remaining', 40)))),
                intensity=max(0.1, min(1.0, float(result.get('intensity', 0.5)))),
                price_impact=max(-0.001, min(0.001, float(result.get('price_impact', 0)))),
                vol_multiplier=max(1.0, min(5.0, float(result.get('vol_multiplier', 1.5)))),
                flow_bias=max(-1.0, min(1.0, float(result.get('flow_bias', 0)))),
                spread_multiplier=max(1.0, min(8.0, float(result.get('spread_multiplier', 1.5)))),
            )
        else:
            # Fallback: generic moderate event
            event = ScenarioEvent(
                name="Custom Event",
                description=description[:200],
                ticks_remaining=40,
                total_ticks=40,
                intensity=0.5,
                price_impact=-0.0002,
                vol_multiplier=1.8,
                flow_bias=-0.2,
                spread_multiplier=1.5,
            )

        self.active_scenarios.append(event)

        # Knowledge graph cascade: create secondary delayed effects
        if knowledge_graph:
            self._apply_cascade(description, knowledge_graph)

        return event

    def _apply_cascade(self, description: str,
                      graph: 'MarketGraph'):
        """
        Use the knowledge graph to find related nodes and create
        secondary scenario events from cascade effects.
        """
        # Try to identify relevant nodes from the description
        keywords = [
            ("rate", "FED_RATES"), ("fed", "FED_RATES"), ("interest", "FED_RATES"),
            ("inflation", "INFLATION"), ("cpi", "INFLATION"),
            ("oil", "OIL"), ("crude", "OIL"), ("energy", "ENERGY"),
            ("tariff", "TARIFFS"), ("trade war", "TARIFFS"),
            ("war", "GEOPOLITICAL"), ("conflict", "GEOPOLITICAL"),
            ("geopolitical", "GEOPOLITICAL"), ("tension", "GEOPOLITICAL"),
            ("recession", "RECESSION"), ("downturn", "RECESSION"),
            ("tech", "TECH"), ("semiconductor", "SEMIS"), ("chip", "SEMIS"),
            ("china", "CHINA"), ("bank", "FINANCE"), ("financial", "FINANCE"),
            ("dollar", "USD"), ("vix", "VIX"), ("volatility", "VIX"),
            ("earnings", "EARNINGS"), ("gold", "GOLD"),
        ]

        desc_lower = description.lower()
        matched_node = None
        for keyword, node_id in keywords:
            if keyword in desc_lower:
                matched_node = node_id
                break

        if not matched_node:
            return

        # Get cascade effects
        effects = graph.get_cascade_effects(matched_node, shock=-0.5)

        # Create secondary events for top 2 cascade effects
        for effect in effects[:2]:
            if abs(effect.impact) < 0.05:
                continue

            secondary = ScenarioEvent(
                name=f"Cascade: {effect.target_name}",
                description=f"Secondary effect via {' → '.join(effect.path)}",
                ticks_remaining=30 + effect.delay,
                total_ticks=30 + effect.delay,
                intensity=abs(effect.impact),
                price_impact=effect.impact * 0.0003,
                vol_multiplier=1.0 + abs(effect.impact) * 1.5,
                flow_bias=max(-1, min(1, effect.impact * 1.5)),
                spread_multiplier=1.0 + abs(effect.impact) * 2.0,
            )
            self.active_scenarios.append(secondary)

    def get_active(self) -> List[dict]:
        return [e.to_dict() for e in self.active_scenarios]

    # ─── Scenario Builders ───

    def _build_flash_crash(self, intensity: float) -> ScenarioEvent:
        return ScenarioEvent(
            name="Flash Crash",
            description="Sudden price collapse with cascading sell orders",
            ticks_remaining=int(40 * intensity),
            total_ticks=int(40 * intensity),
            intensity=intensity,
            price_impact=-0.0008 * intensity,  # per-tick downward pressure
            vol_multiplier=3.0 * intensity,
            flow_bias=-0.8 * intensity,
            spread_multiplier=4.0 * intensity,
        )

    def _build_news_spike(self, intensity: float) -> ScenarioEvent:
        direction = 1 if self._rng.random() > 0.5 else -1
        return ScenarioEvent(
            name="News Spike" + (" (Bullish)" if direction > 0 else " (Bearish)"),
            description="Major news release causing gap and momentum",
            ticks_remaining=int(60 * intensity),
            total_ticks=int(60 * intensity),
            intensity=intensity,
            price_impact=0.0005 * intensity * direction,
            vol_multiplier=2.5 * intensity,
            flow_bias=0.6 * intensity * direction,
            spread_multiplier=2.0 * intensity,
        )

    def _build_short_squeeze(self, intensity: float) -> ScenarioEvent:
        return ScenarioEvent(
            name="Short Squeeze",
            description="Cascading short covering driving price up",
            ticks_remaining=int(80 * intensity),
            total_ticks=int(80 * intensity),
            intensity=intensity,
            price_impact=0.0006 * intensity,
            vol_multiplier=2.0 * intensity,
            flow_bias=0.9 * intensity,
            spread_multiplier=1.5,
        )

    def _build_liquidity_crisis(self, intensity: float) -> ScenarioEvent:
        return ScenarioEvent(
            name="Liquidity Crisis",
            description="Market makers pulling quotes, spread explosion",
            ticks_remaining=int(30 * intensity),
            total_ticks=int(30 * intensity),
            intensity=intensity,
            price_impact=0.0,
            vol_multiplier=1.5,
            flow_bias=0.0,
            spread_multiplier=8.0 * intensity,
        )

    def _build_dark_pool_print(self, intensity: float) -> ScenarioEvent:
        direction = 1 if self._rng.random() > 0.5 else -1
        return ScenarioEvent(
            name="Dark Pool Print" + (" (Buy)" if direction > 0 else " (Sell)"),
            description="Massive institutional block trade crosses dark pool",
            ticks_remaining=int(15 * intensity),
            total_ticks=int(15 * intensity),
            intensity=intensity,
            price_impact=0.0003 * intensity * direction,
            vol_multiplier=1.3,
            flow_bias=0.5 * intensity * direction,
            spread_multiplier=1.2,
        )

    def _build_vol_storm(self, intensity: float) -> ScenarioEvent:
        return ScenarioEvent(
            name="Volatility Storm",
            description="Regime shift to extreme volatility",
            ticks_remaining=int(100 * intensity),
            total_ticks=int(100 * intensity),
            intensity=intensity,
            price_impact=0.0,
            vol_multiplier=4.0 * intensity,
            flow_bias=0.0,
            spread_multiplier=3.0 * intensity,
        )

    def _build_vpin_bomb(self, intensity: float) -> ScenarioEvent:
        return ScenarioEvent(
            name="VPIN Bomb",
            description="Toxic flow event — informed traders flooding the market",
            ticks_remaining=int(25 * intensity),
            total_ticks=int(25 * intensity),
            intensity=intensity,
            price_impact=-0.0004 * intensity,
            vol_multiplier=2.0,
            flow_bias=-0.95 * intensity,  # extremely one-sided
            spread_multiplier=3.0 * intensity,
        )

    def _build_mean_rev_trap(self, intensity: float) -> ScenarioEvent:
        direction = 1 if self._rng.random() > 0.5 else -1
        return ScenarioEvent(
            name="Mean Reversion Trap" + (" (Bull)" if direction > 0 else " (Bear)"),
            description="Fake breakout that snaps back — traps trend followers",
            ticks_remaining=int(50 * intensity),
            total_ticks=int(50 * intensity),
            intensity=intensity,
            price_impact=0.0004 * intensity * direction,  # initial push
            vol_multiplier=1.8,
            flow_bias=0.3 * intensity * direction,
            spread_multiplier=1.5,
        )


SCENARIO_CATALOG = {
    'flash_crash': {
        'name': 'Flash Crash',
        'description': 'Sudden 3-5% price collapse with cascading sells',
        'icon': '⚡',
        'danger': 'high',
    },
    'news_spike': {
        'name': 'News Spike',
        'description': 'Major news release causing price gap',
        'icon': '📰',
        'danger': 'medium',
    },
    'short_squeeze': {
        'name': 'Short Squeeze',
        'description': 'Cascading short covering driving price up',
        'icon': '🚀',
        'danger': 'high',
    },
    'liquidity_crisis': {
        'name': 'Liquidity Crisis',
        'description': 'All MMs pull quotes — spread explodes',
        'icon': '🏜️',
        'danger': 'high',
    },
    'dark_pool_print': {
        'name': 'Dark Pool Print',
        'description': 'Massive institutional block crosses off-exchange',
        'icon': '🌑',
        'danger': 'medium',
    },
    'vol_storm': {
        'name': 'Volatility Storm',
        'description': 'Regime shift to extreme volatility',
        'icon': '🌪️',
        'danger': 'high',
    },
    'vpin_bomb': {
        'name': 'VPIN Bomb',
        'description': 'Toxic informed flow floods the order book',
        'icon': '💣',
        'danger': 'high',
    },
    'mean_rev_trap': {
        'name': 'Mean Rev Trap',
        'description': 'Fake breakout that reverses — traps followers',
        'icon': '🪤',
        'danger': 'medium',
    },
}
