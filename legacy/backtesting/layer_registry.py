"""
Layer Registry — Defines the 6 research layers for full-stack optimization.

Each layer specifies:
- Parameter space (what can be tuned)
- Dependencies (which layers must re-validate when this one changes)
- Hypothesis generator (creates testable modifications)
- Evaluation function (how to score results)

Layers:
1. Signal       — weights, horizons, filters (existing hypothesis engine)
2. Consensus    — extremization alpha, regime affinity, Brier window
3. Agent Config — gamma, kappa, position sizing per agent type
4. Risk         — VPIN thresholds, position limits
5. Regime       — classification boundaries, affinity multipliers
6. Knowledge Graph — edge weights, decay per hop, lag ticks

Dependency graph:
    Signal → Consensus → Agent Config → Risk
               ↑                          │
               └──── Regime ◄─────────────┘
                       ↑
                Knowledge Graph
"""

from dataclasses import dataclass, field
from typing import Dict, List, Set, Optional, Any
from enum import Enum


class LayerName(str, Enum):
    SIGNAL = "signal"
    CONSENSUS = "consensus"
    AGENT_CONFIG = "agent_config"
    RISK = "risk"
    REGIME = "regime"
    KNOWLEDGE_GRAPH = "knowledge_graph"


@dataclass
class LayerResult:
    """Result from running one layer's hypothesis engine."""
    layer: str
    hypotheses_tested: int = 0
    hypotheses_accepted: int = 0
    best_config: Dict[str, Any] = field(default_factory=dict)
    baseline_metric: float = 0.0
    improved_metric: float = 0.0
    delta: float = 0.0
    details: Dict[str, Any] = field(default_factory=dict)
    converged: bool = False
    error: Optional[str] = None


@dataclass
class LayerSpec:
    """Specification for a single research layer."""
    name: LayerName
    description: str
    # Layers that must re-run when this layer changes
    invalidates: List[LayerName] = field(default_factory=list)
    # Layers that must complete before this one can run
    depends_on: List[LayerName] = field(default_factory=list)
    # Execution priority (lower = runs first when multiple are dirty)
    priority: int = 0


# ── Layer definitions ────────────────────────────────────────────────

LAYER_SPECS: Dict[LayerName, LayerSpec] = {
    LayerName.SIGNAL: LayerSpec(
        name=LayerName.SIGNAL,
        description="Signal weights, horizons, filters — existing hypothesis engine",
        invalidates=[LayerName.CONSENSUS, LayerName.REGIME],
        depends_on=[],
        priority=0,
    ),
    LayerName.CONSENSUS: LayerSpec(
        name=LayerName.CONSENSUS,
        description="Extremization alpha, regime affinity multipliers, Brier window, noise exclusion",
        invalidates=[LayerName.AGENT_CONFIG],
        depends_on=[LayerName.SIGNAL],
        priority=1,
    ),
    LayerName.AGENT_CONFIG: LayerSpec(
        name=LayerName.AGENT_CONFIG,
        description="Per-agent-type params: gamma, kappa, position sizing, max inventory",
        invalidates=[LayerName.RISK],
        depends_on=[LayerName.CONSENSUS],
        priority=2,
    ),
    LayerName.RISK: LayerSpec(
        name=LayerName.RISK,
        description="VPIN thresholds, position limits, regime classification boundaries",
        invalidates=[LayerName.REGIME],
        depends_on=[LayerName.AGENT_CONFIG],
        priority=3,
    ),
    LayerName.REGIME: LayerSpec(
        name=LayerName.REGIME,
        description="Regime classification thresholds, affinity multiplier values",
        invalidates=[LayerName.CONSENSUS],
        depends_on=[LayerName.SIGNAL, LayerName.RISK],
        priority=4,
    ),
    LayerName.KNOWLEDGE_GRAPH: LayerSpec(
        name=LayerName.KNOWLEDGE_GRAPH,
        description="Edge weights, decay per hop, lag ticks in knowledge graph",
        invalidates=[LayerName.REGIME],
        depends_on=[],
        priority=5,
    ),
}


def get_dirty_cascade(changed_layer: LayerName) -> Set[LayerName]:
    """Given a layer that changed, return all downstream layers that need re-validation."""
    dirty = set()
    queue = list(LAYER_SPECS[changed_layer].invalidates)
    while queue:
        layer = queue.pop(0)
        if layer not in dirty:
            dirty.add(layer)
            queue.extend(LAYER_SPECS[layer].invalidates)
    return dirty


def get_execution_order(dirty_layers: Set[LayerName]) -> List[LayerName]:
    """Return dirty layers sorted by dependency order (topological sort by priority)."""
    return sorted(dirty_layers, key=lambda l: LAYER_SPECS[l].priority)


def all_layers_in_order() -> List[LayerName]:
    """Return all layers in execution order."""
    return sorted(LAYER_SPECS.keys(), key=lambda l: LAYER_SPECS[l].priority)
