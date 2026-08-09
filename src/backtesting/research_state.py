"""
Research State — Round-over-round state tracker for overnight research.

Persists between rounds and across restarts:
- Accepted hypotheses per symbol (stacked into baseline)
- Best weights per symbol (from calibration)
- Validation history (HR, IC per round per symbol)
- Agent params (arena backtest config)
- Convergence tracking (delta between rounds)

The state file lives at data/experiments/overnight/research_state.json.
"""

import json
import time
from pathlib import Path
from typing import Dict, List, Optional
from dataclasses import dataclass, field, asdict
from datetime import datetime
from copy import deepcopy


STATE_PATH = Path("data/experiments/overnight/research_state.json")


@dataclass
class SymbolState:
    """Per-symbol state tracked across rounds."""
    symbol: str
    accepted_hypotheses: List[str] = field(default_factory=list)
    best_weights: Dict[str, float] = field(default_factory=dict)
    best_hr: float = 0.5
    best_ic: float = 0.0
    calibration_weights: Dict[str, float] = field(default_factory=dict)
    validation_history: List[Dict] = field(default_factory=list)
    arena_history: List[Dict] = field(default_factory=list)


@dataclass
class ResearchState:
    """Full research state across all symbols and rounds."""
    last_round: int = 0
    last_updated: str = ""
    symbols: Dict[str, dict] = field(default_factory=dict)
    convergence_streak: int = 0  # consecutive rounds with delta < threshold
    converged: bool = False
    convergence_history: List[Dict] = field(default_factory=list)


# ── Convergence parameters ──────────────────────────────────

CONVERGENCE_THRESHOLD = 0.001  # max HR delta to count as "converged"
CONVERGENCE_ROUNDS = 3         # how many consecutive flat rounds = stop


def load_state() -> ResearchState:
    """Load research state from disk, or return empty state."""
    if not STATE_PATH.exists():
        return ResearchState()
    try:
        data = json.loads(STATE_PATH.read_text())
        return ResearchState(
            last_round=data.get("last_round", 0),
            last_updated=data.get("last_updated", ""),
            symbols=data.get("symbols", {}),
            convergence_streak=data.get("convergence_streak", 0),
            converged=data.get("converged", False),
            convergence_history=data.get("convergence_history", []),
        )
    except (json.JSONDecodeError, KeyError):
        return ResearchState()


def save_state(state: ResearchState):
    """Persist research state to disk."""
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    state.last_updated = datetime.now().isoformat()
    data = {
        "last_round": state.last_round,
        "last_updated": state.last_updated,
        "symbols": state.symbols,
        "convergence_streak": state.convergence_streak,
        "converged": state.converged,
        "convergence_history": state.convergence_history,
    }
    STATE_PATH.write_text(json.dumps(data, indent=2, default=str))


def get_symbol_state(state: ResearchState, symbol: str) -> dict:
    """Get state for a symbol, creating default if missing."""
    if symbol not in state.symbols:
        state.symbols[symbol] = asdict(SymbolState(symbol=symbol))
    return state.symbols[symbol]


def update_hypothesis_winners(
    state: ResearchState,
    symbol: str,
    winners: List[Dict],
):
    """
    Merge newly accepted hypotheses into the symbol's accepted set.
    Deduplicates by hypothesis name.
    """
    sym_state = get_symbol_state(state, symbol)
    existing = set(sym_state["accepted_hypotheses"])
    for w in winners:
        name = w.get("name") or w.get("hypothesis_name", "")
        if name and name not in existing:
            existing.add(name)
    sym_state["accepted_hypotheses"] = sorted(existing)


def update_calibration(
    state: ResearchState,
    symbol: str,
    weights: Dict[str, float],
    ic: float,
    hr: float,
):
    """Update calibration weights for a symbol."""
    sym_state = get_symbol_state(state, symbol)
    sym_state["calibration_weights"] = weights
    # Only update "best" if this round actually improved
    if hr > sym_state.get("best_hr", 0.5) or ic > sym_state.get("best_ic", 0.0):
        sym_state["best_weights"] = weights
        sym_state["best_hr"] = hr
        sym_state["best_ic"] = ic


def update_validation(
    state: ResearchState,
    symbol: str,
    round_num: int,
    val_results: Dict,
):
    """Append a validation snapshot for this round."""
    sym_state = get_symbol_state(state, symbol)
    sym_state["validation_history"].append({
        "round": round_num,
        "timestamp": datetime.now().isoformat(),
        "results": val_results,
    })


def update_arena(
    state: ResearchState,
    symbol: str,
    round_num: int,
    arena_results: Dict,
):
    """Append an arena backtest snapshot for this round."""
    sym_state = get_symbol_state(state, symbol)
    sym_state["arena_history"].append({
        "round": round_num,
        "timestamp": datetime.now().isoformat(),
        "results": arena_results,
    })


def check_convergence(state: ResearchState, round_results: Dict) -> bool:
    """
    Check if the research loop has converged.

    Convergence = the average validation HR delta across all symbols
    is < CONVERGENCE_THRESHOLD for CONVERGENCE_ROUNDS consecutive rounds.

    Returns True if converged (should stop), False otherwise.
    """
    deltas = []
    for sym, sym_data in state.symbols.items():
        history = sym_data.get("validation_history", [])
        if len(history) < 2:
            continue
        # Compare last two rounds' best HR
        prev = history[-2].get("results", {})
        curr = history[-1].get("results", {})
        prev_hrs = [v.get("hr", 0.5) for v in prev.values() if isinstance(v, dict) and "hr" in v]
        curr_hrs = [v.get("hr", 0.5) for v in curr.values() if isinstance(v, dict) and "hr" in v]
        if prev_hrs and curr_hrs:
            delta = abs(max(curr_hrs) - max(prev_hrs))
            deltas.append(delta)

    if not deltas:
        return False

    avg_delta = sum(deltas) / len(deltas)
    converged_this_round = avg_delta < CONVERGENCE_THRESHOLD

    state.convergence_history.append({
        "round": state.last_round,
        "avg_delta": avg_delta,
        "converged": converged_this_round,
        "timestamp": datetime.now().isoformat(),
    })

    if converged_this_round:
        state.convergence_streak += 1
    else:
        state.convergence_streak = 0

    if state.convergence_streak >= CONVERGENCE_ROUNDS:
        state.converged = True
        return True

    return False


def get_accepted_hypotheses(state: ResearchState, symbol: str) -> List[str]:
    """Get list of accepted hypothesis names for a symbol."""
    sym_state = get_symbol_state(state, symbol)
    return sym_state.get("accepted_hypotheses", [])


def get_best_weights(state: ResearchState, symbol: str) -> Dict[str, float]:
    """Get the best-performing weights for a symbol from prior rounds."""
    sym_state = get_symbol_state(state, symbol)
    return sym_state.get("best_weights", {})


# ── Multi-layer state extensions ──────────────────────────────────
# These support the full-stack orchestrator (orchestrator.py) without
# breaking the existing overnight_research.py single-layer loop.

FULLSTACK_STATE_PATH = Path("data/experiments/fullstack/layer_configs.json")


def load_layer_configs() -> Dict[str, Dict]:
    """Load persisted best configs per layer (from full-stack optimization)."""
    if not FULLSTACK_STATE_PATH.exists():
        return {}
    try:
        return json.loads(FULLSTACK_STATE_PATH.read_text())
    except (json.JSONDecodeError, KeyError):
        return {}


def save_layer_configs(configs: Dict[str, Dict]):
    """Persist best configs per layer."""
    FULLSTACK_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "last_updated": datetime.now().isoformat(),
        "layers": configs,
    }
    FULLSTACK_STATE_PATH.write_text(json.dumps(data, indent=2, default=str))


def get_layer_config(layer_name: str) -> Dict:
    """Get persisted config for a specific layer."""
    configs = load_layer_configs()
    return configs.get("layers", {}).get(layer_name, {})
