"""
Agent Config Hypothesis Engine — Tests agent parameter modifications.

Tunes per-agent-type parameters via arena backtesting:
- MarketMaker: gamma, kappa, max_inventory, base_size
- Momentum: position_size, max_position
- MeanReversion: z-score thresholds
- Informed: aggressiveness
- HFT: microprice sensitivity

Each hypothesis modifies agent configs, replays an arena backtest,
and measures per-agent and system-level Sharpe ratios.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional
from copy import deepcopy

from .layer_registry import LayerResult, LayerName


# ── Default agent configs ─────────────────────────────────────────

DEFAULT_AGENT_CONFIGS = {
    "market_maker": {
        "gamma": 0.05,
        "kappa": 1.5,
        "max_inventory": 250,
        "base_size": 50,
    },
    "momentum": {
        "position_size": 100,
        "max_position": 150,
    },
    "mean_reversion": {
        "position_size": 100,
        "max_position": 200,
    },
    "informed": {
        "position_size": 200,
        "max_position": 300,
    },
    "hft_scalper": {
        "position_size": 30,
        "max_position": 50,
    },
    "institutional": {
        "target_shares": 5000,
        "urgency": 0.5,
    },
}


@dataclass
class AgentHypothesis:
    """A single agent config modification to test."""
    id: str
    name: str
    description: str
    agent_type: str
    param_changes: Dict[str, Any]


def generate_agent_hypotheses() -> List[AgentHypothesis]:
    """Generate agent config hypotheses to test."""
    hypotheses = []
    idx = 0

    # ── MarketMaker: gamma (risk aversion) ────────────────────
    for gamma in [0.01, 0.02, 0.03, 0.08, 0.10, 0.15]:
        hypotheses.append(AgentHypothesis(
            id=f"AGT{idx}", name=f"MM gamma={gamma}",
            description=f"MarketMaker risk aversion {gamma} (default 0.05)",
            agent_type="market_maker",
            param_changes={"gamma": gamma},
        ))
        idx += 1

    # ── MarketMaker: kappa (execution intensity) ──────────────
    for kappa in [0.5, 1.0, 2.0, 3.0]:
        hypotheses.append(AgentHypothesis(
            id=f"AGT{idx}", name=f"MM kappa={kappa}",
            description=f"MarketMaker execution intensity {kappa} (default 1.5)",
            agent_type="market_maker",
            param_changes={"kappa": kappa},
        ))
        idx += 1

    # ── MarketMaker: max inventory ────────────────────────────
    for inv in [100, 150, 350, 500]:
        hypotheses.append(AgentHypothesis(
            id=f"AGT{idx}", name=f"MM max_inv={inv}",
            description=f"MarketMaker max inventory {inv} (default 250)",
            agent_type="market_maker",
            param_changes={"max_inventory": inv},
        ))
        idx += 1

    # ── MarketMaker: base size ────────────────────────────────
    for size in [25, 75, 100]:
        hypotheses.append(AgentHypothesis(
            id=f"AGT{idx}", name=f"MM base_size={size}",
            description=f"MarketMaker base order size {size} (default 50)",
            agent_type="market_maker",
            param_changes={"base_size": size},
        ))
        idx += 1

    # ── Momentum: position sizing ─────────────────────────────
    for size in [50, 75, 150, 200]:
        hypotheses.append(AgentHypothesis(
            id=f"AGT{idx}", name=f"Mom size={size}",
            description=f"Momentum position size {size} (default 100)",
            agent_type="momentum",
            param_changes={"position_size": size},
        ))
        idx += 1

    # ── Momentum: max position ────────────────────────────────
    for maxp in [100, 200, 300]:
        hypotheses.append(AgentHypothesis(
            id=f"AGT{idx}", name=f"Mom max_pos={maxp}",
            description=f"Momentum max position {maxp} (default 150)",
            agent_type="momentum",
            param_changes={"max_position": maxp},
        ))
        idx += 1

    # ── MeanReversion: position sizing ────────────────────────
    for size in [50, 150, 250]:
        hypotheses.append(AgentHypothesis(
            id=f"AGT{idx}", name=f"MR size={size}",
            description=f"MeanReversion position size {size} (default 100)",
            agent_type="mean_reversion",
            param_changes={"position_size": size},
        ))
        idx += 1

    # ── HFT: position sizing ─────────────────────────────────
    for size in [15, 50, 75]:
        hypotheses.append(AgentHypothesis(
            id=f"AGT{idx}", name=f"HFT size={size}",
            description=f"HFT position size {size} (default 30)",
            agent_type="hft_scalper",
            param_changes={"position_size": size},
        ))
        idx += 1

    # ── Institutional: urgency ────────────────────────────────
    for urg in [0.2, 0.3, 0.7, 0.9]:
        hypotheses.append(AgentHypothesis(
            id=f"AGT{idx}", name=f"Inst urgency={urg}",
            description=f"Institutional urgency {urg} (default 0.5)",
            agent_type="institutional",
            param_changes={"urgency": urg},
        ))
        idx += 1

    return hypotheses


def run_agent_hypotheses(
    symbols: List[str],
    start: str = "2025-06-01",
    end: str = "2026-03-20",
    resolution: str = "1h",
    current_configs: Optional[Dict] = None,
) -> LayerResult:
    """
    Test agent config hypotheses via arena backtesting.

    For each hypothesis, modify the target agent type's config,
    run arena backtest, measure system Sharpe and per-agent PnL.
    """
    from .arena_backtest import ArenaBacktest

    if current_configs is None:
        current_configs = deepcopy(DEFAULT_AGENT_CONFIGS)

    hypotheses = generate_agent_hypotheses()
    print(f"  [AgentConfigLayer] Testing {len(hypotheses)} hypotheses on {symbols}")

    # Baseline
    baseline_metrics = {}
    for sym in symbols[:2]:
        try:
            bt = ArenaBacktest(sym, start, end, resolution=resolution)
            result = bt.run()
            if result.agents:
                sharpes = [a.sharpe for a in result.agents if not np.isnan(a.sharpe)]
                pnls = [a.final_pnl for a in result.agents]
                baseline_metrics[sym] = {
                    "system_sharpe": float(np.mean(sharpes)) if sharpes else 0.0,
                    "total_pnl": float(sum(pnls)),
                    "max_drawdown": float(min(a.max_drawdown for a in result.agents)),
                }
        except Exception as e:
            print(f"    Baseline {sym} error: {e}")

    if not baseline_metrics:
        return LayerResult(layer=LayerName.AGENT_CONFIG.value, error="No baseline data")

    baseline_sharpe = np.mean([m["system_sharpe"] for m in baseline_metrics.values()])
    print(f"    Baseline system Sharpe: {baseline_sharpe:.4f}")

    accepted = []
    best_delta = 0.0
    best_configs = current_configs

    for hyp in hypotheses:
        hyp_sharpes = []
        # Build modified agent configs for this hypothesis
        modified_configs = {hyp.agent_type: dict(hyp.param_changes)}
        for sym in symbols[:2]:
            try:
                bt = ArenaBacktest(
                    sym, start, end, resolution=resolution,
                    agent_configs=modified_configs,
                )
                result = bt.run()
                if result.agents:
                    sharpes = [a.sharpe for a in result.agents if not np.isnan(a.sharpe)]
                    if sharpes:
                        hyp_sharpes.append(float(np.mean(sharpes)))
            except Exception:
                continue

        if not hyp_sharpes:
            continue

        hyp_avg = np.mean(hyp_sharpes)
        delta = hyp_avg - baseline_sharpe

        # Threshold: require >5% relative improvement or >0.05 absolute,
        # whichever is larger.  The old 0.01 threshold accepted noise.
        min_delta = max(0.05, abs(baseline_sharpe) * 0.05) if baseline_sharpe != 0 else 0.05
        if delta > min_delta:
            accepted.append({
                "id": hyp.id,
                "name": hyp.name,
                "agent_type": hyp.agent_type,
                "delta_sharpe": float(delta),
                "param_changes": hyp.param_changes,
            })
            print(f"    ACCEPT: {hyp.name} d={delta:+.4f}")

            if delta > best_delta:
                best_delta = delta
                merged = deepcopy(current_configs)
                if hyp.agent_type in merged:
                    merged[hyp.agent_type].update(hyp.param_changes)
                else:
                    merged[hyp.agent_type] = hyp.param_changes
                best_configs = merged

    print(f"  [AgentConfigLayer] Accepted {len(accepted)}/{len(hypotheses)}")

    return LayerResult(
        layer=LayerName.AGENT_CONFIG.value,
        hypotheses_tested=len(hypotheses),
        hypotheses_accepted=len(accepted),
        best_config=best_configs,
        baseline_metric=float(baseline_sharpe),
        improved_metric=float(baseline_sharpe + best_delta),
        delta=float(best_delta),
        details={"accepted": accepted},
        converged=len(accepted) == 0,
    )
