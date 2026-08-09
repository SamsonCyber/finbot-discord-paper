"""
Knowledge Graph — Multi-Asset Correlation & Relationship Graph

Models market relationships between sectors, assets, and macro factors.
When a scenario event hits one node, the graph propagates cascading
effects through connected nodes with appropriate decay and delay.

Inspired by MiroFish's GraphRAG knowledge construction, adapted for
financial market microstructure.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from collections import deque


@dataclass
class GraphNode:
    """A node in the market knowledge graph."""
    id: str
    name: str
    node_type: str  # sector, asset, macro, event, supply_chain
    metadata: Dict = field(default_factory=dict)


@dataclass
class GraphEdge:
    """A directed relationship between two nodes."""
    source: str
    target: str
    relationship: str  # correlates, inverse_correlates, supplies, depends_on, hedges
    weight: float      # -1.0 to 1.0 (strength and direction)
    lag_ticks: int = 0  # delay before effect propagates


@dataclass
class CascadeEffect:
    """A propagated effect from a shock through the graph."""
    target: str
    target_name: str
    impact: float       # scaled impact at this node
    delay: int          # total delay in ticks
    path: List[str]     # nodes traversed to reach this effect
    relationship_chain: List[str]  # edge types traversed


class MarketGraph:
    """
    Financial knowledge graph with cascade propagation.
    Pre-built with standard market relationships.
    """

    DECAY_PER_HOP = 0.65  # impact decays 35% per hop
    MAX_DEPTH = 3          # max propagation depth

    def __init__(self):
        self.nodes: Dict[str, GraphNode] = {}
        self.edges: List[GraphEdge] = []
        self._adjacency: Dict[str, List[GraphEdge]] = {}

    def add_node(self, node_id: str, name: str, node_type: str,
                 metadata: Dict = None) -> GraphNode:
        node = GraphNode(node_id, name, node_type, metadata or {})
        self.nodes[node_id] = node
        if node_id not in self._adjacency:
            self._adjacency[node_id] = []
        return node

    def add_edge(self, source: str, target: str, relationship: str,
                 weight: float, lag_ticks: int = 0) -> GraphEdge:
        edge = GraphEdge(source, target, relationship, weight, lag_ticks)
        self.edges.append(edge)
        self._adjacency.setdefault(source, []).append(edge)
        return edge

    def get_cascade_effects(self, event_node: str, shock: float,
                           max_depth: int = None) -> List[CascadeEffect]:
        """
        Propagate a shock through the graph using BFS.
        Returns all affected nodes with their scaled impact and delay.
        """
        if event_node not in self.nodes:
            return []

        max_depth = max_depth or self.MAX_DEPTH
        effects: List[CascadeEffect] = []
        visited = {event_node}

        # BFS queue: (node_id, current_impact, total_delay, path, rel_chain, depth)
        queue = deque()
        for edge in self._adjacency.get(event_node, []):
            impact = shock * edge.weight * self.DECAY_PER_HOP
            queue.append((
                edge.target, impact, edge.lag_ticks,
                [event_node, edge.target], [edge.relationship], 1
            ))

        while queue:
            node_id, impact, delay, path, rel_chain, depth = queue.popleft()

            if node_id in visited:
                continue
            visited.add(node_id)

            if abs(impact) < 0.01:  # below threshold, stop
                continue

            node = self.nodes.get(node_id)
            if node:
                effects.append(CascadeEffect(
                    target=node_id,
                    target_name=node.name,
                    impact=round(impact, 4),
                    delay=delay,
                    path=path,
                    relationship_chain=rel_chain,
                ))

            # Continue propagation if within depth
            if depth < max_depth:
                for edge in self._adjacency.get(node_id, []):
                    if edge.target not in visited:
                        next_impact = impact * edge.weight * self.DECAY_PER_HOP
                        queue.append((
                            edge.target, next_impact,
                            delay + edge.lag_ticks,
                            path + [edge.target],
                            rel_chain + [edge.relationship],
                            depth + 1,
                        ))

        # Sort by absolute impact descending
        effects.sort(key=lambda e: abs(e.impact), reverse=True)
        return effects

    def get_edge_weight(self, source: str, target: str) -> Optional[float]:
        """Look up the weight of a specific edge. Returns None if not found."""
        for edge in self._adjacency.get(source, []):
            if edge.target == target:
                return edge.weight
        return None

    def get_edge(self, source: str, target: str) -> Optional[GraphEdge]:
        """Look up a specific edge. Returns None if not found."""
        for edge in self._adjacency.get(source, []):
            if edge.target == target:
                return edge
        return None

    def query_related(self, node_id: str,
                     relationship: str = None) -> List[GraphEdge]:
        """Get all edges from a node, optionally filtered by relationship."""
        edges = self._adjacency.get(node_id, [])
        if relationship:
            edges = [e for e in edges if e.relationship == relationship]
        return edges

    def find_node_by_keyword(self, keyword: str) -> Optional[str]:
        """Find a node whose name or ID contains the keyword (case-insensitive)."""
        keyword_lower = keyword.lower()
        for node_id, node in self.nodes.items():
            if keyword_lower in node_id.lower() or keyword_lower in node.name.lower():
                return node_id
        return None

    def to_dict(self) -> Dict:
        """Serialize the full graph for API/frontend."""
        return {
            "nodes": [
                {
                    "id": n.id,
                    "name": n.name,
                    "type": n.node_type,
                    "metadata": n.metadata,
                }
                for n in self.nodes.values()
            ],
            "edges": [
                {
                    "source": e.source,
                    "target": e.target,
                    "relationship": e.relationship,
                    "weight": round(e.weight, 3),
                    "lag_ticks": e.lag_ticks,
                }
                for e in self.edges
            ],
        }

    def build_default_graph(self):
        """
        Build the default market knowledge graph with standard
        financial relationships. Covers sectors, macro factors,
        and key supply chain linkages.
        """
        # ─── Sectors ───
        self.add_node("TECH", "Technology", "sector",
                      {"tickers": ["AAPL", "MSFT", "NVDA", "GOOGL"]})
        self.add_node("FINANCE", "Financials", "sector",
                      {"tickers": ["JPM", "GS", "BAC", "MS"]})
        self.add_node("ENERGY", "Energy", "sector",
                      {"tickers": ["XOM", "CVX", "COP", "SLB"]})
        self.add_node("HEALTHCARE", "Healthcare", "sector",
                      {"tickers": ["JNJ", "UNH", "PFE", "ABBV"]})
        self.add_node("CONSUMER", "Consumer Discretionary", "sector",
                      {"tickers": ["AMZN", "TSLA", "HD", "NKE"]})
        self.add_node("INDUSTRIAL", "Industrials", "sector",
                      {"tickers": ["CAT", "BA", "HON", "UPS"]})
        self.add_node("REALESTATE", "Real Estate", "sector",
                      {"tickers": ["AMT", "PLD", "SPG", "O"]})
        self.add_node("UTILITIES", "Utilities", "sector",
                      {"tickers": ["NEE", "DUK", "SO", "D"]})
        self.add_node("SEMIS", "Semiconductors", "supply_chain",
                      {"tickers": ["NVDA", "AMD", "INTC", "TSM"]})

        # ─── Macro Factors ───
        self.add_node("FED_RATES", "Federal Funds Rate", "macro")
        self.add_node("INFLATION", "Inflation (CPI)", "macro")
        self.add_node("USD", "US Dollar (DXY)", "macro")
        self.add_node("TREASURY_10Y", "10-Year Treasury Yield", "macro")
        self.add_node("VIX", "CBOE Volatility Index", "macro")
        self.add_node("OIL", "Crude Oil (WTI)", "macro")
        self.add_node("GOLD", "Gold", "macro")
        self.add_node("CHINA", "China Economy / Trade", "macro")

        # ─── Event Nodes ───
        self.add_node("TARIFFS", "Trade Tariffs", "event")
        self.add_node("EARNINGS", "Earnings Season", "event")
        self.add_node("GEOPOLITICAL", "Geopolitical Tension", "event")
        self.add_node("RECESSION", "Recession Risk", "event")

        # ═══════════════════════════════════
        # ─── EDGES: Macro → Sectors ───
        # ═══════════════════════════════════

        # Interest rates
        self.add_edge("FED_RATES", "TECH", "inverse_correlation", -0.65, lag_ticks=3)
        self.add_edge("FED_RATES", "REALESTATE", "inverse_correlation", -0.7, lag_ticks=5)
        self.add_edge("FED_RATES", "UTILITIES", "inverse_correlation", -0.5, lag_ticks=3)
        self.add_edge("FED_RATES", "FINANCE", "positive_correlation", 0.6, lag_ticks=2)
        self.add_edge("FED_RATES", "CONSUMER", "inverse_correlation", -0.4, lag_ticks=5)
        self.add_edge("FED_RATES", "TREASURY_10Y", "positive_correlation", 0.85, lag_ticks=1)

        # Inflation
        self.add_edge("INFLATION", "FED_RATES", "drives", 0.7, lag_ticks=10)
        self.add_edge("INFLATION", "GOLD", "positive_correlation", 0.6, lag_ticks=3)
        self.add_edge("INFLATION", "CONSUMER", "inverse_correlation", -0.5, lag_ticks=5)
        self.add_edge("INFLATION", "ENERGY", "positive_correlation", 0.4, lag_ticks=2)

        # US Dollar
        self.add_edge("USD", "ENERGY", "inverse_correlation", -0.5, lag_ticks=2)
        self.add_edge("USD", "GOLD", "inverse_correlation", -0.7, lag_ticks=1)
        self.add_edge("USD", "TECH", "inverse_correlation", -0.3, lag_ticks=3)

        # Oil
        self.add_edge("OIL", "ENERGY", "positive_correlation", 0.85, lag_ticks=1)
        self.add_edge("OIL", "INDUSTRIAL", "inverse_correlation", -0.3, lag_ticks=5)
        self.add_edge("OIL", "CONSUMER", "inverse_correlation", -0.25, lag_ticks=8)
        self.add_edge("OIL", "INFLATION", "drives", 0.4, lag_ticks=15)

        # VIX (volatility)
        self.add_edge("VIX", "TECH", "inverse_correlation", -0.6, lag_ticks=0)
        self.add_edge("VIX", "FINANCE", "inverse_correlation", -0.5, lag_ticks=0)
        self.add_edge("VIX", "CONSUMER", "inverse_correlation", -0.4, lag_ticks=0)
        self.add_edge("VIX", "GOLD", "positive_correlation", 0.4, lag_ticks=2)
        self.add_edge("VIX", "UTILITIES", "positive_correlation", 0.2, lag_ticks=2)

        # ─── Supply Chain ───
        self.add_edge("SEMIS", "TECH", "supplies", 0.75, lag_ticks=5)
        self.add_edge("CHINA", "SEMIS", "supplies", 0.6, lag_ticks=8)
        self.add_edge("CHINA", "CONSUMER", "supplies", 0.5, lag_ticks=10)
        self.add_edge("CHINA", "INDUSTRIAL", "correlation", 0.4, lag_ticks=8)

        # ─── Events → Macro/Sectors ───
        self.add_edge("TARIFFS", "CHINA", "disrupts", -0.7, lag_ticks=3)
        self.add_edge("TARIFFS", "CONSUMER", "inverse_correlation", -0.5, lag_ticks=5)
        self.add_edge("TARIFFS", "INDUSTRIAL", "inverse_correlation", -0.4, lag_ticks=5)
        self.add_edge("TARIFFS", "INFLATION", "drives", 0.3, lag_ticks=15)

        self.add_edge("GEOPOLITICAL", "VIX", "drives", 0.7, lag_ticks=1)
        self.add_edge("GEOPOLITICAL", "OIL", "drives", 0.5, lag_ticks=2)
        self.add_edge("GEOPOLITICAL", "GOLD", "drives", 0.6, lag_ticks=1)
        self.add_edge("GEOPOLITICAL", "ENERGY", "positive_correlation", 0.4, lag_ticks=3)

        self.add_edge("RECESSION", "VIX", "drives", 0.8, lag_ticks=1)
        self.add_edge("RECESSION", "FINANCE", "inverse_correlation", -0.7, lag_ticks=3)
        self.add_edge("RECESSION", "CONSUMER", "inverse_correlation", -0.6, lag_ticks=5)
        self.add_edge("RECESSION", "REALESTATE", "inverse_correlation", -0.6, lag_ticks=5)
        self.add_edge("RECESSION", "FED_RATES", "drives", -0.5, lag_ticks=10)

        self.add_edge("EARNINGS", "TECH", "correlation", 0.5, lag_ticks=1)
        self.add_edge("EARNINGS", "FINANCE", "correlation", 0.5, lag_ticks=1)
        self.add_edge("EARNINGS", "VIX", "inverse_correlation", -0.3, lag_ticks=2)

        # ─── Cross-Sector ───
        self.add_edge("TECH", "SEMIS", "depends_on", 0.7, lag_ticks=3)
        self.add_edge("FINANCE", "REALESTATE", "correlation", 0.5, lag_ticks=5)
        self.add_edge("ENERGY", "INDUSTRIAL", "correlation", 0.4, lag_ticks=3)
        self.add_edge("HEALTHCARE", "CONSUMER", "inverse_correlation", -0.15, lag_ticks=0)

        # ─── Commodities ───
        self.add_node("SILVER", "Silver", "commodity")
        self.add_node("PLATINUM", "Platinum", "commodity")
        self.add_node("COPPER", "Copper", "commodity")
        self.add_node("NATGAS", "Natural Gas", "commodity")
        self.add_node("BRENT", "Brent Crude", "commodity")
        self.add_node("CORN", "Corn", "commodity")
        self.add_node("WHEAT", "Wheat", "commodity")
        self.add_node("SOYBEANS", "Soybeans", "commodity")
        self.add_node("COFFEE", "Coffee", "commodity")
        self.add_node("LUMBER", "Lumber", "commodity")
        self.add_node("DEFENSE", "Defense Sector", "sector",
                      {"tickers": ["LMT", "RTX", "NOC", "GD"]})

        # Commodity relationships
        self.add_edge("GOLD", "SILVER", "correlation", 0.85, lag_ticks=0)
        self.add_edge("GOLD", "PLATINUM", "correlation", 0.6, lag_ticks=1)
        self.add_edge("USD", "SILVER", "inverse_correlation", -0.6, lag_ticks=1)
        self.add_edge("USD", "GOLD", "inverse_correlation", -0.7, lag_ticks=1)
        self.add_edge("OIL", "BRENT", "correlation", 0.95, lag_ticks=0)
        self.add_edge("OIL", "NATGAS", "correlation", 0.4, lag_ticks=2)
        self.add_edge("COPPER", "INDUSTRIAL", "correlation", 0.6, lag_ticks=3)
        self.add_edge("COPPER", "CHINA", "correlation", 0.5, lag_ticks=5)
        self.add_edge("LUMBER", "REALESTATE", "correlation", 0.5, lag_ticks=5)
        self.add_edge("CORN", "INFLATION", "drives", 0.2, lag_ticks=15)
        self.add_edge("WHEAT", "INFLATION", "drives", 0.2, lag_ticks=15)
        self.add_edge("GEOPOLITICAL", "WHEAT", "drives", 0.4, lag_ticks=3)
        self.add_edge("GEOPOLITICAL", "DEFENSE", "positive_correlation", 0.6, lag_ticks=2)
        self.add_edge("GEOPOLITICAL", "OIL", "drives", 0.5, lag_ticks=2)

        # Futures → index linkages
        self.add_node("SP500", "S&P 500 Futures", "futures")
        self.add_node("NASDAQ", "Nasdaq Futures", "futures")
        self.add_node("BITCOIN", "Bitcoin", "futures")

        self.add_edge("VIX", "SP500", "inverse_correlation", -0.8, lag_ticks=0)
        self.add_edge("VIX", "NASDAQ", "inverse_correlation", -0.85, lag_ticks=0)
        self.add_edge("FED_RATES", "SP500", "inverse_correlation", -0.4, lag_ticks=5)
        self.add_edge("USD", "BITCOIN", "inverse_correlation", -0.4, lag_ticks=2)
        self.add_edge("GOLD", "BITCOIN", "correlation", 0.3, lag_ticks=3)

    def translate_cascade_to_scenario_params(
        self, effects: List[CascadeEffect]
    ) -> Dict[str, float]:
        """
        Translate cascade effects into simulation scenario parameters.
        Aggregates all effects into price_impact, vol_multiplier, etc.
        """
        if not effects:
            return {
                "price_impact": 0.0,
                "vol_multiplier": 1.0,
                "flow_bias": 0.0,
                "spread_multiplier": 1.0,
            }

        total_impact = sum(e.impact for e in effects)
        avg_abs_impact = sum(abs(e.impact) for e in effects) / len(effects)

        return {
            "price_impact": max(-0.001, min(0.001, total_impact * 0.001)),
            "vol_multiplier": 1.0 + min(3.0, avg_abs_impact * 5.0),
            "flow_bias": max(-1.0, min(1.0, total_impact * 2.0)),
            "spread_multiplier": 1.0 + min(5.0, avg_abs_impact * 3.0),
        }


def build_market_graph() -> MarketGraph:
    """Create and return a fully initialized market knowledge graph."""
    graph = MarketGraph()
    graph.build_default_graph()
    return graph
