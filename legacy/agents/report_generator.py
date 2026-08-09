"""
Report Generator — Post-Simulation Narrative Analysis

After a simulation completes, generates a structured report explaining
what happened, which agents dominated, key regime shifts, and
actionable insights. Uses LLM when available, falls back to
template-based reports.

Inspired by MiroFish's ReportAgent with dedicated analysis tools.
"""

import time
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional

from .llm_client import LLMClient, get_llm_client


@dataclass
class ReportSection:
    """A section of the simulation report."""
    title: str
    content: str


@dataclass
class SimulationReport:
    """Complete post-simulation analysis report."""
    generated_at: str
    summary: str
    sections: List[ReportSection]
    agent_rankings: List[Dict]
    key_events: List[Dict]
    raw_metrics: Dict[str, Any]
    generation_method: str  # "llm" or "template"


class ReportGenerator:
    """
    Generates structured reports from completed simulation data.
    LLM-enhanced when API key is available, template-based fallback.
    """

    def __init__(self, llm_client: LLMClient = None):
        self.llm = llm_client or get_llm_client()

    def generate(self, arena_state, scenario_history: List[Dict] = None,
                 memory_summaries: Dict[str, Dict] = None) -> SimulationReport:
        """
        Generate a full report from completed arena state.

        Args:
            arena_state: The final ArenaState (or its to_json() dict)
            scenario_history: List of completed scenarios
            memory_summaries: Agent memory summaries (if memory enabled)
        """
        # Normalize state to dict
        if hasattr(arena_state, 'to_json'):
            state = arena_state.to_json()
        else:
            state = arena_state

        summary_data = self._extract_summary_data(state, scenario_history or [])

        # Try LLM generation first
        if self.llm.available:
            report = self._generate_llm_report(summary_data, memory_summaries)
            if report:
                return report

        # Fallback to template
        return self._generate_template_report(summary_data, memory_summaries)

    def _extract_summary_data(self, state: Dict,
                             scenario_history: List[Dict]) -> Dict:
        """Extract key data points from the simulation state."""
        agents = state.get('agents', [])
        prices = state.get('price_history', [])

        # Agent rankings by PnL
        sorted_agents = sorted(agents, key=lambda a: a.get('pnl', 0), reverse=True)

        # Price statistics
        price_start = prices[0] if prices else 100.0
        price_end = prices[-1] if prices else 100.0
        price_min = min(prices) if prices else 100.0
        price_max = max(prices) if prices else 100.0
        price_return = (price_end / price_start - 1) * 100 if price_start else 0

        # Volatility estimate
        if len(prices) > 20:
            import numpy as np
            returns = np.diff(np.log(np.maximum(prices, 1e-10)))
            realized_vol = np.std(returns) * np.sqrt(len(returns)) * 100
        else:
            realized_vol = 0.0

        return {
            "duration_ticks": state.get('tick', 0),
            "price_start": round(price_start, 4),
            "price_end": round(price_end, 4),
            "price_return_pct": round(price_return, 2),
            "price_range": [round(price_min, 4), round(price_max, 4)],
            "realized_vol_pct": round(realized_vol, 2),
            "total_volume": state.get('total_volume', 0),
            "total_trades": state.get('total_trades', 0),
            "final_vpin": state.get('vpin', 0),
            "final_z_score": state.get('z_score', 0),
            "final_signal_score": state.get('signal_score', 5),
            "final_signal_direction": state.get('signal_direction', 'NEUTRAL'),
            "gex_regime": state.get('gex_regime', 'POSITIVE'),
            "scenarios_triggered": scenario_history,
            "agents": [
                {
                    "name": a.get('display_name', a.get('agent_id', '?')),
                    "type": a.get('agent_type', '?'),
                    "pnl": round(a.get('pnl', 0), 2),
                    "trades": a.get('n_trades', 0),
                    "final_inventory": a.get('inventory', 0),
                    "signal": a.get('strategy_signal', 'NEUTRAL'),
                }
                for a in sorted_agents
            ],
        }

    def _generate_llm_report(self, data: Dict,
                             memory_summaries: Dict = None) -> Optional[SimulationReport]:
        """Generate report using LLM."""
        import json

        system_prompt = """You are a quantitative analyst writing a post-simulation report for a market microstructure simulation.

Write a structured analysis with these sections:
1. Executive Summary (2-3 sentences capturing the key narrative)
2. Market Dynamics (price action, volatility regime, key levels)
3. Agent Performance (who won/lost and why — connect to strategy types)
4. Key Events & Regime Shifts (scenarios, VPIN spikes, flow regime changes)
5. Risk Observations (what was dangerous, what worked as protection)
6. Actionable Insights (what a real trader should learn from this simulation)

Use precise numbers from the data. Be concise but insightful.
Output as JSON with keys: summary, sections (array of {title, content}), key_events (array of {tick, event, impact}).
"""

        user_data = json.dumps(data, indent=2)
        if memory_summaries:
            user_data += f"\n\nAgent Memory Adaptation Data:\n{json.dumps(memory_summaries, indent=2)}"

        result = self.llm.chat_json(
            system_prompt, user_data,
            temperature=0.4, max_tokens=2048,
            default=None,
        )

        if not result:
            return None

        sections = [
            ReportSection(title=s.get('title', ''), content=s.get('content', ''))
            for s in result.get('sections', [])
        ]

        return SimulationReport(
            generated_at=time.strftime("%Y-%m-%d %H:%M:%S"),
            summary=result.get('summary', ''),
            sections=sections,
            agent_rankings=data['agents'],
            key_events=result.get('key_events', []),
            raw_metrics=data,
            generation_method="llm",
        )

    def _generate_template_report(self, data: Dict,
                                  memory_summaries: Dict = None) -> SimulationReport:
        """Generate a template-based report without LLM."""
        agents = data['agents']
        winner = agents[0] if agents else {"name": "N/A", "pnl": 0, "type": "?"}
        loser = agents[-1] if agents else {"name": "N/A", "pnl": 0, "type": "?"}

        summary = (
            f"Simulation ran {data['duration_ticks']} ticks. "
            f"Price moved {data['price_return_pct']:+.2f}% "
            f"(${data['price_start']:.2f} → ${data['price_end']:.2f}). "
            f"{winner['name']} ({winner['type']}) led with ${winner['pnl']:.2f} P&L."
        )

        sections = [
            ReportSection(
                title="Market Dynamics",
                content=(
                    f"Price range: ${data['price_range'][0]:.2f} — ${data['price_range'][1]:.2f} "
                    f"({data['price_return_pct']:+.2f}% return).\n"
                    f"Realized volatility: {data['realized_vol_pct']:.1f}%.\n"
                    f"Total volume: {data['total_volume']:,.0f} across {data['total_trades']:,} trades.\n"
                    f"Final VPIN: {data['final_vpin']:.3f}. "
                    f"Final signal: {data['final_signal_direction']} ({data['final_signal_score']:.1f}/10).\n"
                    f"GEX regime: {data['gex_regime']}."
                ),
            ),
            ReportSection(
                title="Agent Performance",
                content="\n".join(
                    f"{'→' if i == 0 else ' '} {a['name']} ({a['type']}): "
                    f"${a['pnl']:+.2f} P&L, {a['trades']} trades, "
                    f"inv={a['final_inventory']:.0f}, signal={a['signal']}"
                    for i, a in enumerate(agents)
                ),
            ),
        ]

        # Scenarios section
        scenarios = data.get('scenarios_triggered', [])
        if scenarios:
            sections.append(ReportSection(
                title="Scenarios Triggered",
                content="\n".join(
                    f"- {s.get('name', '?')}: intensity={s.get('intensity', 0):.1f}, "
                    f"flow_bias={s.get('flow_bias', 0):+.2f}"
                    for s in scenarios
                ),
            ))

        # Risk section
        risk_notes = []
        if data['final_vpin'] > 0.5:
            risk_notes.append(f"Elevated flow toxicity (VPIN={data['final_vpin']:.3f}) at session end.")
        if abs(data['final_z_score']) > 1.5:
            risk_notes.append(f"Price deviating from mean (z={data['final_z_score']:.2f}) — potential reversion ahead.")
        if data['realized_vol_pct'] > 30:
            risk_notes.append(f"High realized volatility ({data['realized_vol_pct']:.1f}%) — wider spreads recommended.")
        if loser['pnl'] < -50:
            risk_notes.append(f"Worst performer {loser['name']} lost ${abs(loser['pnl']):.2f} — strategy may need parameter adjustment.")
        if not risk_notes:
            risk_notes.append("No significant risk signals at session end.")

        sections.append(ReportSection(
            title="Risk Observations",
            content="\n".join(f"- {r}" for r in risk_notes),
        ))

        # Memory adaptations
        if memory_summaries:
            adapt_lines = []
            for agent_id, mem in memory_summaries.items():
                adaptations = mem.get('adaptations', {})
                for regime, factors in adaptations.items():
                    if factors.get('confidence', 0) > 0.3:
                        adapt_lines.append(
                            f"- {agent_id} in {regime}: "
                            f"size_mult={factors['size_mult']:.2f}, "
                            f"aggression={factors['aggression']:+.2f}"
                        )
            if adapt_lines:
                sections.append(ReportSection(
                    title="Agent Adaptations (from Memory)",
                    content="\n".join(adapt_lines),
                ))

        key_events = [
            {"tick": s.get('total_ticks', 0), "event": s.get('name', '?'),
             "impact": s.get('intensity', 0)}
            for s in scenarios
        ]

        return SimulationReport(
            generated_at=time.strftime("%Y-%m-%d %H:%M:%S"),
            summary=summary,
            sections=sections,
            agent_rankings=agents,
            key_events=key_events,
            raw_metrics=data,
            generation_method="template",
        )

    @staticmethod
    def report_to_dict(report: SimulationReport) -> Dict:
        """Serialize a report for API response."""
        return {
            "generated_at": report.generated_at,
            "summary": report.summary,
            "sections": [
                {"title": s.title, "content": s.content}
                for s in report.sections
            ],
            "agent_rankings": report.agent_rankings,
            "key_events": report.key_events,
            "generation_method": report.generation_method,
        }
