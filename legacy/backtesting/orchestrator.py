"""
Multi-Layer Research Orchestrator -- Epoch-based full-stack optimization.

Coordinates research across all 6 layers of the algo stack:
1. Signal weights/filters (existing hypothesis engine)
2. Consensus parameters
3. Agent configurations
4. Risk thresholds
5. Regime classification
6. Knowledge graph topology

Architecture:
- An EPOCH is one pass through all dirty layers
- When a layer accepts a hypothesis, downstream layers are marked dirty
- After each epoch, cross-layer validation ensures system-level health
- If system metrics degrade, the epoch's changes are rolled back
- System converges when 3 consecutive epochs show < 0.01 Sharpe improvement

The meta-agent sits on top, scoring layer effectiveness and adjusting
which layers get more exploration budget.
"""

import logging
import os

log = logging.getLogger(__name__)

# Audit HIGH #5: flag accidental prod import of heavy research modules.
if __name__ != "__main__" and os.environ.get("FINBOT_RESEARCH", "0") != "1":
    log.warning(
        "Backtesting research module loaded without FINBOT_RESEARCH=1 (%s). "
        "Prefer a separate process for research runs.",
        __name__,
    )


import json
import time
import traceback
import numpy as np
from copy import deepcopy
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Set, Any, Optional

from .layer_registry import (
    LayerName, LayerSpec, LayerResult, LAYER_SPECS,
    get_dirty_cascade, get_execution_order, all_layers_in_order,
)
from .cross_validator import (
    run_full_stack_validation, compare_validations,
    ValidationResult, SystemMetrics,
)


# -- Paths ---------------------------------------------------------

STATE_DIR = Path("data/experiments/fullstack")
STATE_PATH = STATE_DIR / "orchestrator_state.json"
EPOCH_DIR = STATE_DIR / "epochs"


# -- Constants -----------------------------------------------------

MAX_EPOCHS = 20               # safety cap
SYSTEM_CONVERGENCE_THRESHOLD = 0.01   # Sharpe delta
SYSTEM_CONVERGENCE_ROUNDS = 3         # consecutive flat epochs
INTER_LAYER_DELAY = 5         # seconds between layers


# -- State management ----------------------------------------------

@dataclass
class LayerState:
    """Tracked state for a single layer."""
    name: str
    dirty: bool = True                  # needs re-evaluation
    last_run_epoch: int = 0
    convergence_streak: int = 0
    converged: bool = False
    best_config: Dict[str, Any] = field(default_factory=dict)
    history: List[Dict] = field(default_factory=list)
    total_accepted: int = 0


@dataclass
class OrchestratorState:
    """Full orchestrator state -- persisted to disk."""
    current_epoch: int = 0
    system_convergence_streak: int = 0
    system_converged: bool = False
    baseline_sharpe: float = 0.0
    best_system_sharpe: float = 0.0
    layers: Dict[str, Dict] = field(default_factory=dict)
    epoch_history: List[Dict] = field(default_factory=list)
    validation_history: List[Dict] = field(default_factory=list)


def load_orchestrator_state() -> OrchestratorState:
    """Load orchestrator state from disk."""
    if not STATE_PATH.exists():
        return OrchestratorState()
    try:
        data = json.loads(STATE_PATH.read_text())
        return OrchestratorState(
            current_epoch=data.get("current_epoch", 0),
            system_convergence_streak=data.get("system_convergence_streak", 0),
            system_converged=data.get("system_converged", False),
            baseline_sharpe=data.get("baseline_sharpe", 0.0),
            best_system_sharpe=data.get("best_system_sharpe", 0.0),
            layers=data.get("layers", {}),
            epoch_history=data.get("epoch_history", []),
            validation_history=data.get("validation_history", []),
        )
    except (json.JSONDecodeError, KeyError):
        return OrchestratorState()


def save_orchestrator_state(state: OrchestratorState):
    """Persist orchestrator state to disk."""
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    EPOCH_DIR.mkdir(parents=True, exist_ok=True)
    data = asdict(state)
    data["last_updated"] = datetime.now().isoformat()
    STATE_PATH.write_text(json.dumps(data, indent=2, default=str))


def get_layer_state(state: OrchestratorState, layer: LayerName) -> Dict:
    """Get or create layer state."""
    if layer.value not in state.layers:
        state.layers[layer.value] = asdict(LayerState(name=layer.value))
    return state.layers[layer.value]


# -- Layer runners -------------------------------------------------

def run_layer(
    layer: LayerName,
    symbols: List[str],
    start: str,
    end: str,
    resolution: str,
    current_config: Optional[Dict] = None,
) -> LayerResult:
    """
    Run a single layer's hypothesis engine.
    Dispatches to the appropriate layer-specific module.
    """
    if layer == LayerName.SIGNAL:
        return _run_signal_layer(symbols, start, end)
    elif layer == LayerName.CONSENSUS:
        from .consensus_hypotheses import run_consensus_hypotheses
        return run_consensus_hypotheses(symbols, start, end, resolution, current_config)
    elif layer == LayerName.AGENT_CONFIG:
        from .agent_hypotheses import run_agent_hypotheses
        return run_agent_hypotheses(symbols, start, end, resolution, current_config)
    elif layer == LayerName.RISK:
        from .risk_hypotheses import run_risk_hypotheses
        return run_risk_hypotheses(symbols, start, end, resolution, current_config)
    elif layer == LayerName.REGIME:
        from .regime_hypotheses import run_regime_hypotheses
        return run_regime_hypotheses(symbols, start, end, resolution, current_config)
    elif layer == LayerName.KNOWLEDGE_GRAPH:
        from .graph_hypotheses import run_graph_hypotheses
        return run_graph_hypotheses(symbols, start, end, "1d", current_config)
    else:
        return LayerResult(layer=layer.value, error=f"Unknown layer: {layer}")


def _run_signal_layer(
    symbols: List[str],
    start: str,
    end: str,
) -> LayerResult:
    """
    Run the existing hypothesis engine for the signal layer.
    Wraps the existing HypothesisEngine into the LayerResult format.
    """
    from .hypothesis_engine import HypothesisEngine

    total_tested = 0
    total_accepted = 0
    all_winners = []
    baseline_hrs = []
    improved_hrs = []

    for sym in symbols:
        try:
            engine = HypothesisEngine(sym, start, end)
            report = engine.run_all()
            total_tested += report.total_hypotheses
            total_accepted += report.accepted_count

            # Collect winners
            for r in report.results:
                if isinstance(r, dict) and r.get('bh_significant') and r.get('delta_hr', 0) > 0:
                    all_winners.append({
                        "symbol": sym,
                        "id": r['hypothesis_id'],
                        "name": r['hypothesis_name'],
                        "delta_hr": float(r['delta_hr']),
                    })

            if report.results:
                first = report.results[0]
                if isinstance(first, dict):
                    baseline_hrs.append(first.get('baseline_hr', 0.5))
                    improved_hrs.append(first.get('baseline_hr', 0.5) + report.improvement_hr)
        except Exception as e:
            log.error(f"    Signal layer {sym} error: {e}")

    baseline = float(np.mean(baseline_hrs)) if baseline_hrs else 0.5
    improved = float(np.mean(improved_hrs)) if improved_hrs else baseline

    return LayerResult(
        layer=LayerName.SIGNAL.value,
        hypotheses_tested=total_tested,
        hypotheses_accepted=total_accepted,
        best_config={},  # signal layer writes to optimized_weights.py directly
        baseline_metric=baseline,
        improved_metric=improved,
        delta=improved - baseline,
        details={"winners": all_winners},
        converged=total_accepted == 0,
    )


# -- Main orchestrator ---------------------------------------------

class Orchestrator:
    """
    Multi-layer research orchestrator.

    Runs epochs (passes through dirty layers), tracks convergence,
    and uses cross-layer validation to catch regressions.
    """

    def __init__(
        self,
        symbols: List[str],
        start: str = "2024-06-01",
        end: str = "2026-03-20",
        resolution: str = "1h",
    ):
        self.symbols = symbols
        self.start = start
        self.end = end
        self.resolution = resolution
        self.state = load_orchestrator_state()

        # Initialize layer states if fresh
        for layer in all_layers_in_order():
            get_layer_state(self.state, layer)

    def run(self, max_epochs: int = MAX_EPOCHS) -> OrchestratorState:
        """
        Run the full-stack optimization loop.

        Each epoch:
        1. Identify dirty layers
        2. Run each dirty layer in dependency order
        3. Mark downstream layers dirty if changes accepted
        4. Cross-validate the full system
        5. Commit or rollback based on system metrics
        6. Check system-level convergence
        """
        if self.state.system_converged:
            log.info("System already converged. Delete state to reset.")
            return self.state

        start_epoch = self.state.current_epoch

        # Run baseline validation if this is epoch 0
        if self.state.current_epoch == 0:
            log.info("\n" + "=" * 70)
            log.info("ESTABLISHING BASELINE")
            log.info("=" * 70)
            baseline = run_full_stack_validation(
                self.symbols, self.start, self.end, self.resolution, epoch=0,
            )
            self.state.baseline_sharpe = baseline.current.system_sharpe
            self.state.best_system_sharpe = baseline.current.system_sharpe
            self.state.validation_history.append(asdict(baseline))
            save_orchestrator_state(self.state)
            log.info(f"  Baseline system Sharpe: {self.state.baseline_sharpe:.4f}")

        while self.state.current_epoch < start_epoch + max_epochs:
            self.state.current_epoch += 1
            epoch = self.state.current_epoch
            epoch_start = time.time()

            log.info(f"\n{'#' * 70}")
            log.info(f"# EPOCH {epoch} -- {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            log.info(f"{'#' * 70}")

            # Snapshot configs before this epoch (for rollback)
            pre_epoch_configs = {
                layer.value: deepcopy(get_layer_state(self.state, layer).get("best_config", {}))
                for layer in all_layers_in_order()
            }

            epoch_results = {
                "epoch": epoch,
                "started_at": datetime.now().isoformat(),
                "layers": {},
            }

            # Identify dirty layers
            dirty = set()
            for layer in all_layers_in_order():
                ls = get_layer_state(self.state, layer)
                if ls.get("dirty", True) and not ls.get("converged", False):
                    dirty.add(layer)

            if not dirty:
                # All layers converged -- mark all dirty to do one more pass
                log.info("  All layers converged. Running final validation pass...")
                for layer in all_layers_in_order():
                    ls = get_layer_state(self.state, layer)
                    ls["dirty"] = True
                    ls["converged"] = False
                dirty = set(all_layers_in_order())

            execution_order = get_execution_order(dirty)
            log.info(f"  Dirty layers: {[l.value for l in execution_order]}")

            any_accepted = False

            # Run each dirty layer
            for layer in execution_order:
                ls = get_layer_state(self.state, layer)
                log.info(f"\n  {'-' * 50}")
                log.info(f"  Layer: {layer.value} ({LAYER_SPECS[layer].description})")
                log.info(f"  {'-' * 50}")

                try:
                    result = run_layer(
                        layer, self.symbols, self.start, self.end,
                        self.resolution,
                        current_config=ls.get("best_config") or None,
                    )

                    # Update layer state
                    ls["last_run_epoch"] = epoch
                    ls["dirty"] = False

                    if result.error:
                        log.error(f"    ERROR: {result.error}")
                        epoch_results["layers"][layer.value] = {"error": result.error}
                        continue

                    epoch_results["layers"][layer.value] = {
                        "tested": result.hypotheses_tested,
                        "accepted": result.hypotheses_accepted,
                        "delta": result.delta,
                        "converged": result.converged,
                    }

                    if result.hypotheses_accepted > 0:
                        any_accepted = True
                        ls["best_config"] = result.best_config
                        ls["total_accepted"] = ls.get("total_accepted", 0) + result.hypotheses_accepted
                        ls["convergence_streak"] = 0
                        ls["converged"] = False

                        # Mark downstream layers dirty
                        cascade = get_dirty_cascade(layer)
                        for downstream in cascade:
                            ds = get_layer_state(self.state, downstream)
                            ds["dirty"] = True
                            ds["converged"] = False
                        if cascade:
                            log.info(f"    Cascade: {[l.value for l in cascade]} marked dirty")
                    else:
                        ls["convergence_streak"] = ls.get("convergence_streak", 0) + 1
                        if ls["convergence_streak"] >= 3:
                            ls["converged"] = True
                            log.info(f"    Layer converged after 3 flat epochs")

                    # Record in layer history
                    ls.setdefault("history", []).append({
                        "epoch": epoch,
                        "tested": result.hypotheses_tested,
                        "accepted": result.hypotheses_accepted,
                        "delta": result.delta,
                        "timestamp": datetime.now().isoformat(),
                    })

                except Exception as e:
                    log.error(f"    EXCEPTION: {e}")
                    traceback.print_exc()
                    epoch_results["layers"][layer.value] = {"error": str(e)}

                time.sleep(INTER_LAYER_DELAY)

            # Cross-layer validation
            log.info(f"\n  {'=' * 50}")
            log.info(f"  CROSS-LAYER VALIDATION (Epoch {epoch})")
            log.info(f"  {'=' * 50}")

            try:
                validation = run_full_stack_validation(
                    self.symbols, self.start, self.end, self.resolution,
                    epoch=epoch,
                )

                # Compare against baseline
                if self.state.validation_history:
                    prev = ValidationResult(
                        timestamp="",
                        epoch=epoch - 1,
                        baseline=SystemMetrics(),
                        current=SystemMetrics(
                            system_sharpe=self.state.best_system_sharpe,
                            signal_hr=0.5,
                            max_drawdown=0.0,
                        ),
                    )
                    validation = compare_validations(prev, validation)

                    if validation.passed:
                        # Commit epoch
                        self.state.best_system_sharpe = max(
                            self.state.best_system_sharpe,
                            validation.current.system_sharpe,
                        )
                        log.info(f"  EPOCH {epoch} COMMITTED")
                    else:
                        # Rollback
                        log.info(f"  EPOCH {epoch} ROLLED BACK: {validation.reason}")
                        for layer in all_layers_in_order():
                            ls = get_layer_state(self.state, layer)
                            if layer.value in pre_epoch_configs:
                                ls["best_config"] = pre_epoch_configs[layer.value]

                self.state.validation_history.append(asdict(validation))

                # System-level convergence check
                current_sharpe = validation.current.system_sharpe
                sharpe_delta = abs(current_sharpe - self.state.best_system_sharpe)

                if sharpe_delta < SYSTEM_CONVERGENCE_THRESHOLD and not any_accepted:
                    self.state.system_convergence_streak += 1
                else:
                    self.state.system_convergence_streak = 0

                if self.state.system_convergence_streak >= SYSTEM_CONVERGENCE_ROUNDS:
                    self.state.system_converged = True

            except Exception as e:
                log.error(f"  Validation error: {e}")
                traceback.print_exc()

            # Save epoch
            epoch_elapsed = time.time() - epoch_start
            epoch_results["duration_s"] = round(epoch_elapsed, 1)
            epoch_results["completed_at"] = datetime.now().isoformat()
            self.state.epoch_history.append(epoch_results)

            # Save to disk
            save_orchestrator_state(self.state)

            # Save epoch detail file
            epoch_path = EPOCH_DIR / f"epoch_{epoch}_{int(time.time())}.json"
            epoch_path.write_text(json.dumps(epoch_results, indent=2, default=str))

            # Print summary
            log.info(f"\n{'#' * 70}")
            log.info(f"# EPOCH {epoch} COMPLETE -- {epoch_elapsed:.0f}s")
            log.info(f"# System Sharpe: {self.state.best_system_sharpe:.4f}")
            log.info(f"# Convergence streak: {self.state.system_convergence_streak}/{SYSTEM_CONVERGENCE_ROUNDS}")
            layers_done = sum(1 for l in all_layers_in_order()
                             if get_layer_state(self.state, l).get("converged", False))
            log.info(f"# Layers converged: {layers_done}/{len(LAYER_SPECS)}")
            log.info(f"{'#' * 70}")

            if self.state.system_converged:
                log.info(f"\n{'*' * 70}")
                log.info(f"* SYSTEM CONVERGED after epoch {epoch}")
                log.info(f"* Best system Sharpe: {self.state.best_system_sharpe:.4f}")
                log.info(f"* Total hypotheses accepted across all layers:")
                for layer in all_layers_in_order():
                    ls = get_layer_state(self.state, layer)
                    log.info(f"*   {layer.value}: {ls.get('total_accepted', 0)} accepted")
                log.info(f"{'*' * 70}")
                break

            # Brief delay between epochs
            time.sleep(10)

        save_orchestrator_state(self.state)
        return self.state

    def summary(self) -> str:
        """Human-readable summary of orchestrator state."""
        lines = [
            f"Full-Stack Orchestrator Status",
            f"  Epoch: {self.state.current_epoch}",
            f"  System Sharpe: {self.state.best_system_sharpe:.4f}",
            f"  Convergence: {self.state.system_convergence_streak}/{SYSTEM_CONVERGENCE_ROUNDS}",
            f"  Converged: {self.state.system_converged}",
            "",
            "  Layer Status:",
        ]
        for layer in all_layers_in_order():
            ls = get_layer_state(self.state, layer)
            status = "CONVERGED" if ls.get("converged") else "DIRTY" if ls.get("dirty", True) else "CLEAN"
            accepted = ls.get("total_accepted", 0)
            streak = ls.get("convergence_streak", 0)
            lines.append(f"    {layer.value:20s} [{status:10s}] accepted={accepted} streak={streak}/3")

        return "\n".join(lines)
