"""
Agent Parameter Optimizer — Bayesian Optimization of Trading Strategy Parameters

Uses scipy's differential evolution (global optimizer) to find optimal parameters
for each agent type by running arena simulations and measuring composite fitness.

Two-phase approach:
1. Exploration: Broad parameter sweep to map the fitness landscape
2. Exploitation: Fine-tune around the best regions found

Fitness function:
    score = 0.4 * normalized_pnl + 0.3 * sharpe + 0.2 * toxic_survival + 0.1 * (1 - max_dd_ratio)

References:
    - Bergstra et al. (2011). Algorithms for Hyper-Parameter Optimization. NeurIPS.
    - Storn & Price (1997). Differential Evolution. Journal of Global Optimization.
    - The PSK project's ablation methodology applied to trading agent parameters.

Usage:
    from src.agents.optimizer import optimize_agent, run_optimization_suite
    results = run_optimization_suite(n_evals=100, n_ticks=500)
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Optional, Callable

import numpy as np
from scipy.optimize import differential_evolution

log = logging.getLogger("agent-optimizer")

RESULTS_DIR = Path(__file__).parent.parent.parent / "data" / "optimization"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ═══════════════════════════════════════════════════════════════════════
# Parameter Space Definitions
# ═══════════════════════════════════════════════════════════════════════

PARAM_SPACES = {
    "market_maker": {
        "gamma":              (0.01, 1.0),    # Risk aversion
        "kappa":              (0.1, 5.0),      # Order arrival rate
        "vpin_pull":          (0.45, 0.85),    # VPIN threshold to pull quotes
        "vpin_widen":         (0.20, 0.55),    # VPIN threshold to widen spread
        "imbalance_skew":     (0.005, 0.05),   # Book imbalance sensitivity
        "base_size":          (10, 80),         # Order size
        "max_inventory":      (50, 300),        # Position limit
    },
    "momentum": {
        "threshold":          (0.001, 0.01),   # Momentum entry threshold
        "roc5_weight":        (0.1, 0.8),      # 5-tick ROC weight
        "roc10_weight":       (0.1, 0.5),      # 10-tick ROC weight
        "cooldown":           (2, 15),          # Ticks between trades
        "position_size":      (10, 80),         # Trade size
        "max_position":       (50, 300),        # Position limit
    },
    "mean_reversion": {
        "z_entry":            (1.0, 3.5),      # Z-score to enter
        "z_exit":             (0.0, 1.0),       # Z-score to exit
        "lookback":           (10, 60),         # Mean calculation window
        "position_size":      (10, 80),
        "max_position":       (50, 300),
    },
    "informed_trader": {
        "edge":               (0.001, 0.02),   # Information edge magnitude
        "aggression":         (0.3, 1.0),       # How aggressively to trade
        "burst_size":         (20, 150),        # Order size during bursts
        "burst_interval":     (10, 60),         # Ticks between bursts
    },
    "hft_scalper": {
        "microprice_edge":    (0.001, 0.01),   # Min microprice deviation to trade
        "max_holding":        (2, 15),          # Max ticks to hold position
        "size":               (20, 100),
        "take_profit_bps":    (1, 10),          # Take profit in basis points
    },
}

# Default parameter values (current hardcoded values)
DEFAULT_PARAMS = {
    "market_maker": {
        "gamma": 0.1, "kappa": 1.5, "vpin_pull": 0.65, "vpin_widen": 0.40,
        "imbalance_skew": 0.02, "base_size": 50, "max_inventory": 200,
    },
    "momentum": {
        "threshold": 0.003, "roc5_weight": 0.5, "roc10_weight": 0.3,
        "cooldown": 5, "position_size": 30, "max_position": 150,
    },
    "mean_reversion": {
        "z_entry": 2.0, "z_exit": 0.5, "lookback": 20,
        "position_size": 30, "max_position": 150,
    },
    "informed_trader": {
        "edge": 0.005, "aggression": 0.7, "burst_size": 50, "burst_interval": 30,
    },
    "hft_scalper": {
        "microprice_edge": 0.003, "max_holding": 5, "size": 50, "take_profit_bps": 3,
    },
}


# ═══════════════════════════════════════════════════════════════════════
# Simulation Runner
# ═══════════════════════════════════════════════════════════════════════

def _simulate_agent(agent_type: str, params: dict, n_ticks: int = 500,
                    n_runs: int = 5, seed_base: int = 0) -> dict:
    """Run multiple arena simulations with given parameters and return fitness metrics.

    Runs n_runs independent simulations and averages results for robustness.
    """
    rng = np.random.default_rng(seed_base)

    all_pnls = []
    all_toxic_pnls = []
    all_max_drawdowns = []
    all_returns = []

    for run in range(n_runs):
        seed = seed_base + run * 1000
        sim_rng = np.random.default_rng(seed)

        # Simple market simulation (GBM + regime switches)
        price = 100.0
        pnl = 0.0
        max_pnl = 0.0
        max_drawdown = 0.0
        inventory = 0
        tick_pnls = []
        toxic_pnls = []

        # Regime sequence
        regimes = ["NORMAL", "NORMAL", "NORMAL", "TRENDING_UP", "TRENDING_DOWN",
                   "TOXIC_FLOW", "HIGH_VOLUME", "EXTREME_DEVIATION"]
        current_regime = "NORMAL"

        # Price history for momentum/MR agents (need lookback)
        price_history = [price]

        # Autocorrelated noise for realistic momentum dynamics
        # AR(1) process: e_t = phi * e_{t-1} + eps_t
        # phi > 0 creates short-term momentum (trends persist)
        # Mean reversion in price: price pulled toward a slow-moving mean
        ar_noise = 0.0
        mean_price = price  # Slow-moving mean for mean reversion

        for tick in range(n_ticks):
            # Regime transition (sticky — avg 8 ticks per regime)
            if sim_rng.random() < 0.12:
                current_regime = sim_rng.choice(regimes)

            # Regime-dependent parameters
            vol = {"NORMAL": 0.01, "TRENDING_UP": 0.012, "TRENDING_DOWN": 0.012,
                   "TOXIC_FLOW": 0.025, "HIGH_VOLUME": 0.018,
                   "EXTREME_DEVIATION": 0.03}[current_regime]
            drift = {"NORMAL": 0, "TRENDING_UP": 0.0015, "TRENDING_DOWN": -0.0015,
                     "TOXIC_FLOW": -0.002, "HIGH_VOLUME": 0,
                     "EXTREME_DEVIATION": 0}[current_regime]

            # AR(1) autocorrelated noise — creates real momentum in trending regimes
            # phi controls trend persistence: 0 = no momentum, 0.5 = moderate, 0.8 = strong
            phi = {"NORMAL": 0.1, "TRENDING_UP": 0.6, "TRENDING_DOWN": 0.6,
                   "TOXIC_FLOW": 0.3, "HIGH_VOLUME": 0.2,
                   "EXTREME_DEVIATION": -0.3}[current_regime]  # Negative = mean-reverting
            innovation = sim_rng.standard_normal()
            ar_noise = phi * ar_noise + innovation

            # Mean reversion component — price reverts to slow mean
            # Stronger in EXTREME_DEVIATION, absent in TRENDING
            mr_strength = {"NORMAL": 0.005, "TRENDING_UP": 0.0, "TRENDING_DOWN": 0.0,
                           "TOXIC_FLOW": 0.002, "HIGH_VOLUME": 0.003,
                           "EXTREME_DEVIATION": 0.015}[current_regime]
            mean_revert = mr_strength * (mean_price - price) / max(price, 1)

            # Update slow-moving mean (EMA with decay)
            mean_price = 0.995 * mean_price + 0.005 * price

            price *= np.exp(drift + mean_revert + vol * ar_noise)
            price = max(price, 1.0)
            price_history.append(price)

            # VPIN proxy
            vpin = 0.7 + 0.1 * sim_rng.random() if current_regime == "TOXIC_FLOW" else 0.2 + 0.3 * sim_rng.random()

            # Agent decision — now with price history for momentum/MR
            tick_pnl = _agent_decision(
                agent_type, params, price, vpin, current_regime,
                inventory, tick, sim_rng, price_history=price_history
            )

            pnl += tick_pnl
            max_pnl = max(max_pnl, pnl)
            drawdown = max_pnl - pnl
            max_drawdown = max(max_drawdown, drawdown)
            tick_pnls.append(tick_pnl)

            if current_regime == "TOXIC_FLOW":
                toxic_pnls.append(tick_pnl)

            # Update inventory (simplified)
            if tick_pnl > 0:
                inventory = max(inventory - 1, 0)
            elif tick_pnl < 0:
                inventory = min(inventory + 1, int(params.get("max_inventory", params.get("max_position", 200))))

        all_pnls.append(pnl)
        all_toxic_pnls.append(sum(toxic_pnls) if toxic_pnls else 0)
        all_max_drawdowns.append(max_drawdown)
        if tick_pnls:
            all_returns.append(np.array(tick_pnls))

    # Aggregate across runs
    mean_pnl = np.mean(all_pnls)
    mean_toxic = np.mean(all_toxic_pnls) if all_toxic_pnls else 0
    mean_dd = np.mean(all_max_drawdowns)

    # Sharpe from tick returns
    if all_returns:
        combined = np.concatenate(all_returns)
        sharpe = np.mean(combined) / max(np.std(combined), 1e-8) * np.sqrt(252 * 390)
    else:
        sharpe = 0

    return {
        "mean_pnl": float(mean_pnl),
        "sharpe": float(sharpe),
        "toxic_pnl": float(mean_toxic),
        "max_drawdown": float(mean_dd),
        "n_runs": n_runs,
    }


def _agent_decision(agent_type: str, params: dict, price: float, vpin: float,
                    regime: str, inventory: int, tick: int, rng,
                    price_history: list = None) -> float:
    """Simplified agent decision model parameterized by the optimization variables.

    Returns tick P&L based on agent type, parameters, and market conditions.
    Now uses actual price history for momentum and mean reversion calculations,
    making the reduced-form model consistent with real agent dynamics.
    """
    if price_history is None:
        price_history = [price]
    if agent_type == "market_maker":
        gamma = params["gamma"]
        vpin_pull = params["vpin_pull"]
        vpin_widen = params["vpin_widen"]
        skew_factor = params["imbalance_skew"]
        size = params["base_size"]

        if vpin > vpin_pull:
            return 0.0  # Pulled quotes — avoided loss
        elif vpin > vpin_widen:
            # Wider spread = less volume but less adverse selection
            spread_pnl = gamma * 0.5 * rng.exponential(0.5)
            adverse = -vpin * size * 0.001 * rng.random()
            return spread_pnl + adverse * 0.5  # Reduced loss from wider spread
        else:
            # Normal market making
            spread_pnl = gamma * rng.exponential(1.0) * size * 0.001
            inventory_cost = -abs(inventory) * 0.0001 * gamma
            noise = rng.normal(0, size * 0.0005)
            return spread_pnl + inventory_cost + noise

    elif agent_type == "momentum":
        threshold = params["threshold"]
        roc5_w = params["roc5_weight"]
        roc10_w = params["roc10_weight"]
        roc20_w = max(0, 1.0 - roc5_w - roc10_w)
        cooldown = int(params["cooldown"])
        size = params["position_size"]

        # REAL momentum from actual price history (not synthetic signal)
        ph = price_history
        if len(ph) < 21:
            return 0.0

        roc_5 = (ph[-1] / ph[-5] - 1) if len(ph) >= 5 else 0
        roc_10 = (ph[-1] / ph[-10] - 1) if len(ph) >= 10 else 0
        roc_20 = (ph[-1] / ph[-20] - 1) if len(ph) >= 20 else 0
        composite = roc_5 * roc5_w + roc_10 * roc10_w + roc_20 * roc20_w

        if abs(composite) > threshold and tick % max(cooldown, 1) == 0:
            direction = 1 if composite > 0 else -1
            # P&L = direction * actual next-tick return * size
            # Use actual 1-tick forward (already computed in price_history)
            # Approximate with half-spread cost
            expected_move = composite * 0.3  # Fraction of momentum that persists
            slippage = 0.0005  # Half-spread cost
            pnl = direction * size * (expected_move - slippage)
            return pnl
        return 0.0

    elif agent_type == "mean_reversion":
        z_entry = params["z_entry"]
        z_exit = params["z_exit"]
        lookback = int(params.get("lookback", 20))
        size = params["position_size"]

        # REAL z-score from actual price history
        ph = price_history
        if len(ph) < lookback + 5:
            return 0.0

        window = ph[-lookback:]
        mean = np.mean(window)
        std = np.std(window)
        if std < 1e-8:
            return 0.0
        z = (ph[-1] - mean) / std

        if abs(z) > z_entry:
            direction = -1 if z > 0 else 1  # Contrarian
            # P&L based on actual reversion toward mean
            distance_to_mean = (mean - ph[-1]) / ph[-1]
            # Capture a fraction of the reversion
            expected_revert = distance_to_mean * 0.15  # Capture 15% of the gap
            slippage = 0.0005
            pnl = direction * size * (abs(expected_revert) - slippage) * (1 if direction * distance_to_mean > 0 else -1)
            return pnl
        return 0.0

    elif agent_type == "informed_trader":
        edge = params["edge"]
        aggression = params["aggression"]
        burst_size = int(params["burst_size"])
        burst_interval = int(params["burst_interval"])

        if tick % max(burst_interval, 1) == 0:
            # Has information — trade aggressively
            correct = rng.random() < (0.65 + edge * 10)
            pnl = burst_size * 0.001 * aggression * (1.5 if correct else -1.0)
            return pnl
        return 0.0

    elif agent_type == "hft_scalper":
        mp_edge = params["microprice_edge"]
        max_hold = int(params["max_holding"])
        size = int(params["size"])

        signal = rng.normal(0, 0.005)
        if abs(signal) > mp_edge:
            filled = rng.random() < 0.7
            if filled:
                profit = abs(signal) * size * 0.5
                adverse = rng.random() < 0.3
                return profit if not adverse else -profit * 0.6
        return 0.0

    return 0.0


# ═══════════════════════════════════════════════════════════════════════
# Fitness Function
# ═══════════════════════════════════════════════════════════════════════

def _fitness(params_array: np.ndarray, agent_type: str, param_names: list,
             n_ticks: int, n_runs: int, seed_base: int) -> float:
    """Fitness function for the optimizer (minimize negative fitness).

    Composite: 0.4 * PnL + 0.3 * Sharpe + 0.2 * toxic_survival + 0.1 * drawdown
    Returns NEGATIVE fitness (scipy minimizes).
    """
    params = {name: float(val) for name, val in zip(param_names, params_array)}

    # Ensure constraints (e.g., vpin_widen < vpin_pull)
    if agent_type == "market_maker":
        if params.get("vpin_widen", 0) >= params.get("vpin_pull", 1):
            return 1000.0  # Penalty

    if agent_type == "momentum":
        # roc weights must leave room for roc20
        if params.get("roc5_weight", 0) + params.get("roc10_weight", 0) > 0.95:
            return 1000.0

    results = _simulate_agent(agent_type, params, n_ticks=n_ticks,
                               n_runs=n_runs, seed_base=seed_base)

    # Normalize components
    pnl_score = results["mean_pnl"] / 100.0  # Scale to ~[-5, 5]
    sharpe_score = results["sharpe"] / 5.0     # Scale to ~[-2, 2]
    toxic_score = -results["toxic_pnl"] / 50.0  # Less toxic loss = higher score
    dd_score = 1.0 - min(results["max_drawdown"] / 200.0, 1.0)  # Lower DD = higher

    fitness = 0.4 * pnl_score + 0.3 * sharpe_score + 0.2 * toxic_score + 0.1 * dd_score
    return -fitness  # Negate for minimization


# ═══════════════════════════════════════════════════════════════════════
# Optimizer
# ═══════════════════════════════════════════════════════════════════════

@dataclass
class OptimizationResult:
    agent_type: str
    default_params: dict
    optimized_params: dict
    default_fitness: dict
    optimized_fitness: dict
    improvement_pct: float
    n_evaluations: int
    convergence: bool
    elapsed_seconds: float


def optimize_agent(
    agent_type: str,
    n_evals: int = 100,
    n_ticks: int = 500,
    n_runs: int = 5,
    seed: int = 42,
) -> OptimizationResult:
    """Optimize parameters for one agent type using differential evolution.

    Differential evolution is chosen over Bayesian optimization because:
    1. No gradient needed (our fitness is a simulation, not differentiable)
    2. Global optimizer (avoids local minima)
    3. Handles mixed continuous/integer parameters
    4. Well-suited for noisy fitness functions (simulation variance)
    """
    if agent_type not in PARAM_SPACES:
        raise ValueError(f"Unknown agent type: {agent_type}")

    space = PARAM_SPACES[agent_type]
    defaults = DEFAULT_PARAMS[agent_type]
    param_names = list(space.keys())
    bounds = [space[name] for name in param_names]

    start = time.time()

    # Baseline: evaluate default parameters
    default_results = _simulate_agent(agent_type, defaults, n_ticks=n_ticks,
                                       n_runs=n_runs * 2, seed_base=seed)

    # Optimize
    log.info("Optimizing %s (%d params, %d evals)...", agent_type, len(param_names), n_evals)

    result = differential_evolution(
        _fitness,
        bounds=bounds,
        args=(agent_type, param_names, n_ticks, n_runs, seed),
        maxiter=n_evals,
        popsize=15,
        tol=1e-4,
        seed=seed,
        disp=False,
        workers=1,  # Single-threaded for reproducibility
    )

    # Extract optimized parameters
    opt_params = {name: round(float(val), 5) for name, val in zip(param_names, result.x)}

    # Evaluate optimized parameters (more runs for reliable comparison)
    opt_results = _simulate_agent(agent_type, opt_params, n_ticks=n_ticks,
                                   n_runs=n_runs * 2, seed_base=seed + 99999)

    # Improvement
    default_pnl = default_results["mean_pnl"]
    opt_pnl = opt_results["mean_pnl"]
    if default_pnl != 0:
        improvement = (opt_pnl - default_pnl) / abs(default_pnl) * 100
    else:
        improvement = 100 if opt_pnl > 0 else 0

    elapsed = time.time() - start

    return OptimizationResult(
        agent_type=agent_type,
        default_params=defaults,
        optimized_params=opt_params,
        default_fitness=default_results,
        optimized_fitness=opt_results,
        improvement_pct=round(improvement, 1),
        n_evaluations=result.nfev,
        convergence=result.success,
        elapsed_seconds=round(elapsed, 1),
    )


def run_optimization_suite(
    agent_types: list[str] | None = None,
    n_evals: int = 80,
    n_ticks: int = 500,
    n_runs: int = 5,
) -> list[OptimizationResult]:
    """Optimize all agent types and save results."""
    if agent_types is None:
        agent_types = list(PARAM_SPACES.keys())

    results = []
    for agent_type in agent_types:
        print(f"\nOptimizing {agent_type}...")
        r = optimize_agent(agent_type, n_evals=n_evals, n_ticks=n_ticks, n_runs=n_runs)
        results.append(r)
        print(f"  Default P&L: {r.default_fitness['mean_pnl']:.2f} | Optimized: {r.optimized_fitness['mean_pnl']:.2f} | Improvement: {r.improvement_pct:+.1f}%")
        print(f"  Default Sharpe: {r.default_fitness['sharpe']:.2f} | Optimized: {r.optimized_fitness['sharpe']:.2f}")
        print(f"  Evaluations: {r.n_evaluations} | Time: {r.elapsed_seconds:.1f}s | Converged: {r.convergence}")

    # Save results
    output = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "results": [asdict(r) for r in results],
    }
    output_path = RESULTS_DIR / f"optimization_{time.strftime('%Y%m%d_%H%M%S')}.json"
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to {output_path}")

    return results
