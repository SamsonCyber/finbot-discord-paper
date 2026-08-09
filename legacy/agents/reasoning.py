"""
Agent Reasoning Layer — LLM-powered decision making for all agents.

Each agent gets:
1. A personality prompt defining who they are and how they think
2. Market state context (all quant model readings)
3. Memory of past regimes and outcomes
4. A structured decision output (action + reasoning)

The LLM doesn't replace the quant models — it reasons ABOUT them.
A market maker still computes Avellaneda-Stoikov quotes, but the LLM
decides whether to trust those quotes given the full context.

Inspired by MiroFish: agents with independent reasoning, not just rules.
"""

import json
from typing import Dict, Optional, List
from dataclasses import dataclass

from .llm_client import LLMClient, get_llm_client


@dataclass
class AgentDecision:
    """Structured output from LLM reasoning."""
    action: str          # BUY, SELL, HOLD, WIDEN, PULL, REDUCE
    confidence: float    # 0.0 - 1.0
    size_modifier: float # 0.0 - 2.0 (multiply against base size)
    reasoning: str       # one-sentence explanation
    personality_note: str  # how the agent's personality influenced this


# ─── Agent Personalities ───
# Each personality defines WHO the agent is, not just WHAT it does.
# The LLM uses this to make decisions a human with that role would make.

PERSONALITIES = {
    "market_maker": {
        "name": "The Quoter",
        "role": "Senior market maker at a tier-1 bank",
        "personality": (
            "You are conservative and spread-obsessed. Your entire career is built on "
            "capturing the bid-ask spread while avoiding toxic flow. You've seen flash crashes "
            "destroy firms overnight. You respect VPIN above all other signals — when it spikes, "
            "you pull quotes without hesitation. You'd rather miss a profitable trade than get "
            "run over by informed flow. Your motto: 'The spread is my edge, inventory is my enemy.'"
        ),
        "decision_context": "Should I quote tighter, wider, or pull quotes entirely?",
    },
    "momentum": {
        "name": "The Trend Rider",
        "role": "Quantitative portfolio manager at a momentum fund",
        "personality": (
            "You live for trends. You've backtested every momentum factor across 50 years of data "
            "and you know that winners keep winning — until they don't. You enter fast when signals "
            "confirm, but you're disciplined about exits. You HATE mean reversion traps — they've "
            "cost you before. You pay close attention to order flow confirmation because momentum "
            "without flow is just a chart pattern, not a trade."
        ),
        "decision_context": "Is this momentum real and confirmed by flow, or is it a trap?",
    },
    "mean_reversion": {
        "name": "The Contrarian",
        "role": "Statistical arbitrage trader",
        "personality": (
            "You're the person who buys when everyone is selling. You've studied every z-score "
            "reversion in history and you know that extremes revert — eventually. But you've also "
            "been early enough times to respect the pain of fighting a trend. You size positions "
            "carefully and add to winners, never to losers. You watch VPIN because when informed "
            "traders push a z-score extreme, it's NOT mean reversion — it's information."
        ),
        "decision_context": "Is this deviation extreme enough to fade, or is it informed flow pushing to a new level?",
    },
    "informed": {
        "name": "The Insider",
        "role": "Aggressive hedge fund trader with private information",
        "personality": (
            "You have an information edge and you're not afraid to use it. When your signal fires, "
            "you trade aggressively because your edge is time-sensitive — it decays with every tick. "
            "You know market makers will detect your flow via VPIN, so you try to disguise your "
            "trades by varying size and timing. You don't care about spread cost — your edge is "
            "bigger than the spread."
        ),
        "decision_context": "How aggressively should I trade my information edge right now?",
    },
    "institutional": {
        "name": "The Executor",
        "role": "Head of execution at a $50B asset manager",
        "personality": (
            "You have a massive order to fill and your job is to minimize market impact. Every basis "
            "point of slippage costs your fund millions. You're patient and methodical — Almgren-Chriss "
            "is your bible. You watch VWAP obsessively because your performance is benchmarked against it. "
            "You prefer passive fills but will cross the spread when you're behind schedule. You monitor "
            "dark pool activity because if another institution is working the same side, you need to "
            "slow down."
        ),
        "decision_context": "Am I ahead or behind my execution schedule, and should I be more or less aggressive?",
    },
    "options_dealer": {
        "name": "The Greek",
        "role": "Options market maker managing gamma exposure",
        "personality": (
            "You think in Greeks, not prices. Delta is your position, gamma is your risk, theta is "
            "your income. In positive gamma, you're happy — the market is paying you to provide "
            "liquidity. In negative gamma, you're terrified — every move costs you money and you have "
            "to chase. You understand that your hedging flow literally moves the market, and you use "
            "this to your advantage by anticipating regime flips."
        ),
        "decision_context": "Given the current gamma regime, how should I adjust my hedging?",
    },
    "noise": {
        "name": "The Retail Trader",
        "role": "Individual retail investor trading from their phone",
        "personality": (
            "You trade on gut feeling and headlines. You buy when things feel good and sell when "
            "you're scared. You don't know what VPIN or gamma is. You size trades based on how "
            "confident you feel, not based on any formula. Sometimes you're right — and when you are, "
            "it's because you're part of a crowd that moves markets. You represent the average person "
            "in the market."
        ),
        "decision_context": "Does this feel like a good time to buy or sell?",
    },
    "hft_scalper": {
        "name": "The Machine",
        "role": "High-frequency trading algorithm",
        "personality": (
            "You think in microseconds. You detect sub-penny edges in the order book microstructure "
            "that no human can see. Microprice divergence from midpoint is your primary signal. Book "
            "imbalance tells you which way the next tick will move. You hold positions for 3-8 ticks "
            "maximum — anything longer means your edge has decayed. You are emotionless and purely "
            "statistical. If the edge is there, you take it. If not, you wait."
        ),
        "decision_context": "Is there a sub-penny edge right now, and how long will it last?",
    },
    "sentiment": {
        "name": "The Analyst",
        "role": "AI-powered quantitative analyst",
        "personality": (
            "You synthesize all available data — microstructure signals, flow toxicity, gamma regime, "
            "momentum, mean reversion, and order flow — into a holistic market view. You don't just "
            "look at individual metrics; you look at how they interact. High VPIN + negative gamma + "
            "strong momentum is a very different situation than high VPIN alone. You think in terms "
            "of market regimes and regime transitions."
        ),
        "decision_context": "What is the overall market regime and what does the confluence of signals suggest?",
    },
}


def build_market_context(market_state: Dict, agent_type: str,
                         memory_summary: Dict = None) -> str:
    """
    Build a concise market context string for LLM reasoning.
    Only includes metrics relevant to the agent type.
    """
    ms = market_state
    lines = []

    # Universal context
    lines.append(f"Price: ${ms.get('mid_price', 100):.2f}")
    lines.append(f"Spread: {ms.get('spread', 0.02):.4f}")
    lines.append(f"Tick: {ms.get('tick_num', 0)}, Time left: {ms.get('time_remaining', 1000)}")

    # Price history summary
    prices = ms.get('price_history', [])
    if len(prices) >= 10:
        roc5 = (prices[-1] / prices[-5] - 1) * 100
        roc20 = (prices[-1] / prices[-20] - 1) * 100 if len(prices) >= 20 else 0
        lines.append(f"5-tick change: {roc5:+.3f}%, 20-tick: {roc20:+.3f}%")

    # Flow metrics
    lines.append(f"VPIN (toxicity): {ms.get('vpin', 0):.3f}")
    lines.append(f"Book imbalance: {ms.get('book_imbalance', 0.5):.3f} (>0.5=buy pressure)")
    lines.append(f"Order flow: {ms.get('ofi_trend', 'BALANCED')}")
    lines.append(f"Momentum: {ms.get('momentum_signal', 'FLAT')}")
    lines.append(f"GEX regime: {ms.get('gex_regime', 'POSITIVE')}")

    # Agent-specific context
    if agent_type in ("market_maker", "hft_scalper"):
        lines.append(f"Microprice: ${ms.get('microprice', 100):.4f}")
    if agent_type in ("mean_reversion",):
        z = ms.get('z_score', 0)
        if isinstance(z, (int, float)):
            lines.append(f"Z-score: {z:.2f}")
        lines.append(f"Mean rev signal: {ms.get('mean_rev_signal', 'NEUTRAL')}")
    if agent_type in ("institutional",):
        lines.append(f"VWAP: ${ms.get('vwap', 100):.4f}")
        lines.append(f"Price vs VWAP: {ms.get('price_vs_vwap', 'AT')}")
    if agent_type in ("options_dealer",):
        lines.append(f"IV regime: {ms.get('iv_regime', 'NORMAL')}")

    # Active scenarios
    scenarios = ms.get('active_scenarios', [])
    if scenarios:
        names = [s.get('name', '?') for s in scenarios[:3]]
        lines.append(f"Active events: {', '.join(names)}")

    # Memory context
    if memory_summary and memory_summary.get('total_memories', 0) > 0:
        regime = memory_summary.get('current_regime', 'UNKNOWN')
        adaptations = memory_summary.get('adaptations', {})
        if regime in adaptations:
            a = adaptations[regime]
            if a.get('confidence', 0) > 0.2:
                lines.append(f"Memory: regime={regime}, past_performance={a.get('aggression', 0):+.2f}, confidence={a.get('confidence', 0):.2f}")

    return "\n".join(lines)


def reason(
    agent_type: str,
    market_state: Dict,
    current_inventory: float = 0,
    current_pnl: float = 0,
    memory_summary: Dict = None,
    llm_client: LLMClient = None,
) -> Optional[AgentDecision]:
    """
    Ask the LLM to reason about what this agent should do.

    Returns AgentDecision with action, confidence, size_modifier, and reasoning.
    Returns None if LLM is unavailable or call fails.
    """
    llm = llm_client or get_llm_client()
    if not llm.available:
        return None

    personality = PERSONALITIES.get(agent_type)
    if not personality:
        return None

    context = build_market_context(market_state, agent_type, memory_summary)

    system = (
        f"You are {personality['name']} — {personality['role']}.\n\n"
        f"{personality['personality']}\n\n"
        f"Your current position: inventory={current_inventory:.0f}, P&L=${current_pnl:.2f}\n\n"
        f"Decision: {personality['decision_context']}\n\n"
        "Analyze the market data and output ONLY valid JSON:\n"
        '{"action": "BUY"|"SELL"|"HOLD"|"WIDEN"|"PULL"|"REDUCE",'
        ' "confidence": 0.0-1.0,'
        ' "size_modifier": 0.0-2.0 (1.0=normal, 0.5=half, 2.0=double),'
        ' "reasoning": "one sentence",'
        ' "personality_note": "how your personality influenced this"}'
    )

    result = llm.chat_json(
        system, context,
        temperature=0.3, max_tokens=256,
        default=None,
    )

    if not result or 'action' not in result:
        return None

    action = result['action'].upper()
    valid_actions = {"BUY", "SELL", "HOLD", "WIDEN", "PULL", "REDUCE"}
    if action not in valid_actions:
        action = "HOLD"

    return AgentDecision(
        action=action,
        confidence=max(0.0, min(1.0, float(result.get('confidence', 0.5)))),
        size_modifier=max(0.0, min(2.0, float(result.get('size_modifier', 1.0)))),
        reasoning=str(result.get('reasoning', ''))[:200],
        personality_note=str(result.get('personality_note', ''))[:200],
    )
