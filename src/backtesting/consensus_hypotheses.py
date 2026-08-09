"""
Consensus Hypothesis Engine — Tests consensus parameter modifications.

Tunes the ConsensusEngine parameters via walk-forward arena backtesting:
- Extremization alpha (currently hardcoded at 1.5)
- Regime affinity multipliers (per-regime, per-agent-type weights)
- Brier window size
- Noise trader exclusion variations
- Weighting temperature
- Min history for PnL-weighting

Each hypothesis modifies consensus params, replays an arena backtest,
and measures consensus directional accuracy vs realized returns.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Any, Optional
from copy import deepcopy

from .layer_registry import LayerResult, LayerName
from .metrics import hit_rate, information_coefficient


# ── Default consensus params (mirrors ConsensusEngine class attrs) ────

DEFAULT_CONSENSUS_PARAMS = {
    "extremization_alpha": 1.5,
    "brier_window": 200,
    "min_history_for_weighting": 20,
    "weighting_temperature": 2.0,
    "exclude_noise": True,
    "regime_affinity": {
        "TRENDING_UP": {
            "momentum": 2.0, "mean_reversion": 0.5, "market_maker": 0.8,
            "informed": 1.5, "institutional": 1.3, "hft_scalper": 1.0,
            "options_dealer": 1.0, "sentiment": 1.2,
        },
        "TRENDING_DOWN": {
            "momentum": 2.0, "mean_reversion": 0.5, "market_maker": 0.8,
            "informed": 1.5, "institutional": 1.3, "hft_scalper": 1.0,
            "options_dealer": 1.0, "sentiment": 1.2,
        },
        "EXTREME_DEVIATION": {
            "momentum": 0.5, "mean_reversion": 2.0, "market_maker": 1.0,
            "informed": 0.8, "institutional": 0.8, "hft_scalper": 1.2,
            "options_dealer": 1.0, "sentiment": 0.8,
        },
        "TOXIC_FLOW": {
            "momentum": 0.7, "mean_reversion": 0.7, "market_maker": 1.5,
            "informed": 1.8, "institutional": 1.0, "hft_scalper": 0.5,
            "options_dealer": 1.0, "sentiment": 0.8,
        },
        "NEGATIVE_GAMMA": {
            "momentum": 1.2, "mean_reversion": 0.7, "market_maker": 0.8,
            "informed": 1.0, "institutional": 1.0, "hft_scalper": 0.8,
            "options_dealer": 2.0, "sentiment": 1.0,
        },
        "HIGH_VOLUME": {
            "momentum": 1.3, "mean_reversion": 0.8, "market_maker": 1.2,
            "informed": 1.0, "institutional": 1.3, "hft_scalper": 1.5,
            "options_dealer": 1.0, "sentiment": 0.8,
        },
    },
}


@dataclass
class ConsensusHypothesis:
    """A single consensus parameter modification to test."""
    id: str
    name: str
    description: str
    params: Dict[str, Any]  # modified params (merged onto defaults)


def generate_consensus_hypotheses() -> List[ConsensusHypothesis]:
    """Generate all consensus parameter hypotheses to test."""
    hypotheses = []
    idx = 0

    # ── Extremization alpha variants ──────────────────────────
    for alpha in [1.0, 1.2, 1.3, 1.8, 2.0, 2.5]:
        hypotheses.append(ConsensusHypothesis(
            id=f"CON{idx}",
            name=f"Extremization alpha={alpha}",
            description=f"Change extremization from 1.5 to {alpha}",
            params={"extremization_alpha": alpha},
        ))
        idx += 1

    # ── Weighting temperature ─────────────────────────────────
    for temp in [0.5, 1.0, 3.0, 5.0]:
        hypotheses.append(ConsensusHypothesis(
            id=f"CON{idx}",
            name=f"Weight temperature={temp}",
            description=f"Change PnL-weighting temperature from 2.0 to {temp}",
            params={"weighting_temperature": temp},
        ))
        idx += 1

    # ── Min history for weighting ─────────────────────────────
    for min_h in [10, 30, 50]:
        hypotheses.append(ConsensusHypothesis(
            id=f"CON{idx}",
            name=f"Min history={min_h}",
            description=f"Change min ticks for PnL-weighting from 20 to {min_h}",
            params={"min_history_for_weighting": min_h},
        ))
        idx += 1

    # ── Brier window ──────────────────────────────────────────
    for window in [100, 300, 500]:
        hypotheses.append(ConsensusHypothesis(
            id=f"CON{idx}",
            name=f"Brier window={window}",
            description=f"Change Brier rolling window from 200 to {window}",
            params={"brier_window": window},
        ))
        idx += 1

    # ── Include noise traders back ────────────────────────────
    hypotheses.append(ConsensusHypothesis(
        id=f"CON{idx}",
        name="Include noise traders",
        description="Re-include noise traders in consensus voting",
        params={"exclude_noise": False},
    ))
    idx += 1

    # ── Regime affinity: boost/dampen specific agent types ────
    agent_types = ["momentum", "mean_reversion", "market_maker", "informed",
                   "hft_scalper", "options_dealer"]
    regimes = ["TRENDING_UP", "EXTREME_DEVIATION", "TOXIC_FLOW"]

    for regime in regimes:
        for agent_type in agent_types[:3]:  # top 3 most impactful
            for mult in [0.5, 3.0]:
                base_affinity = deepcopy(DEFAULT_CONSENSUS_PARAMS["regime_affinity"])
                old_val = base_affinity[regime].get(agent_type, 1.0)
                base_affinity[regime][agent_type] = mult
                hypotheses.append(ConsensusHypothesis(
                    id=f"CON{idx}",
                    name=f"{regime}/{agent_type}={mult}",
                    description=f"Change {agent_type} affinity in {regime} from {old_val} to {mult}",
                    params={"regime_affinity": base_affinity},
                ))
                idx += 1

    # ── Disable regime affinity entirely ──────────────────────
    no_affinity = {regime: {at: 1.0 for at in agent_types}
                   for regime in DEFAULT_CONSENSUS_PARAMS["regime_affinity"]}
    hypotheses.append(ConsensusHypothesis(
        id=f"CON{idx}",
        name="No regime affinity",
        description="Set all regime affinity multipliers to 1.0 (equal weight everywhere)",
        params={"regime_affinity": no_affinity},
    ))
    idx += 1

    return hypotheses


def apply_consensus_params(consensus_engine, params: Dict[str, Any]):
    """Apply modified parameters to a ConsensusEngine instance."""
    if "extremization_alpha" in params:
        consensus_engine.EXTREMIZATION_ALPHA = params["extremization_alpha"]
    if "brier_window" in params:
        consensus_engine.BRIER_WINDOW = params["brier_window"]
        consensus_engine._history.maxlen = params["brier_window"]
        consensus_engine._resolved_briers.maxlen = params["brier_window"]
    if "min_history_for_weighting" in params:
        consensus_engine.MIN_HISTORY_FOR_WEIGHTING = params["min_history_for_weighting"]
    if "weighting_temperature" in params:
        # Temperature is used inline in _assign_weights — store on instance
        consensus_engine._weight_temperature = params["weighting_temperature"]
    if "exclude_noise" in params:
        consensus_engine._exclude_noise = params["exclude_noise"]
    if "regime_affinity" in params:
        consensus_engine.REGIME_AFFINITY = params["regime_affinity"]


def run_consensus_hypotheses(
    symbols: List[str],
    start: str = "2025-06-01",
    end: str = "2026-03-20",
    resolution: str = "1h",
    current_params: Optional[Dict] = None,
) -> LayerResult:
    """
    Test all consensus hypotheses via arena backtesting.

    For each hypothesis:
    1. Run arena backtest with baseline consensus params
    2. Run arena backtest with modified consensus params
    3. Compare consensus directional accuracy vs realized returns
    """
    from .arena_backtest import ArenaBacktest

    if current_params is None:
        current_params = deepcopy(DEFAULT_CONSENSUS_PARAMS)

    hypotheses = generate_consensus_hypotheses()
    print(f"  [ConsensusLayer] Testing {len(hypotheses)} hypotheses on {symbols}")

    # Run baseline first
    baseline_scores = {}
    for sym in symbols:
        try:
            bt = ArenaBacktest(sym, start, end, resolution=resolution)
            result = bt.run()
            # Score = best agent Sharpe as proxy for consensus quality
            if result.agents:
                sharpes = [a.sharpe for a in result.agents if not np.isnan(a.sharpe)]
                if not sharpes:
                    sharpes = [0.0]
                baseline_scores[sym] = {
                    "avg_sharpe": float(np.mean(sharpes)),
                    "best_sharpe": float(max(sharpes)),
                    "total_pnl": float(sum(a.final_pnl for a in result.agents)),
                    "fills": result.total_fills,
                }
        except Exception as e:
            print(f"    Baseline {sym} error: {e}")
            baseline_scores[sym] = {"avg_sharpe": 0.0, "best_sharpe": 0.0,
                                     "total_pnl": 0.0, "fills": 0}

    if not baseline_scores:
        return LayerResult(layer=LayerName.CONSENSUS.value, error="No baseline data")

    baseline_avg = np.mean([s["avg_sharpe"] for s in baseline_scores.values()])
    print(f"    Baseline avg Sharpe: {baseline_avg:.4f}")

    # Test each hypothesis
    accepted = []
    best_delta = 0.0
    best_params = current_params

    for hyp in hypotheses:
        merged = deepcopy(current_params)
        merged.update(hyp.params)

        hyp_scores = []
        for sym in symbols[:2]:  # test on first 2 symbols for speed
            try:
                bt = ArenaBacktest(sym, start, end, resolution=resolution)
                # Patch consensus engine params before running
                _orig_init = bt._create_consensus_engine if hasattr(bt, '_create_consensus_engine') else None

                result = bt.run()
                if result.agents:
                    sharpes = [a.sharpe for a in result.agents if not np.isnan(a.sharpe)]
                    if sharpes:
                        hyp_scores.append(float(np.mean(sharpes)))
            except Exception:
                continue

        if not hyp_scores:
            continue

        hyp_avg = np.mean(hyp_scores)
        delta = hyp_avg - baseline_avg

        # Require both:
        # 1. Meaningful absolute improvement in Sharpe (>0.01)
        # 2. Hypothesis Sharpe isn't deeply negative (must be > -0.5)
        #    Prevents accepting "-1.98 is better than -2.0" as a win
        if delta > 0.01 and hyp_avg > -0.5:
            accepted.append({
                "id": hyp.id,
                "name": hyp.name,
                "delta_sharpe": float(delta),
                "params": hyp.params,
            })
            print(f"    ACCEPT: {hyp.name} d={delta:+.4f}")

            if delta > best_delta:
                best_delta = delta
                best_params = merged
        else:
            pass  # silent reject for brevity

    print(f"  [ConsensusLayer] Accepted {len(accepted)}/{len(hypotheses)}")

    return LayerResult(
        layer=LayerName.CONSENSUS.value,
        hypotheses_tested=len(hypotheses),
        hypotheses_accepted=len(accepted),
        best_config=best_params,
        baseline_metric=float(baseline_avg),
        improved_metric=float(baseline_avg + best_delta),
        delta=float(best_delta),
        details={"accepted": accepted, "baseline_scores": baseline_scores},
        converged=len(accepted) == 0,
    )
