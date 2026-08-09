"""
Risk Hypothesis Engine — Tests risk management parameter modifications.

Tunes risk layer parameters via arena backtesting:
- VPIN toxicity thresholds (pull quotes, widen spread)
- Per-agent max inventory limits
- Inventory unwind aggressiveness thresholds
- Position limit scaling by regime

Eval metric: Minimize max drawdown without sacrificing Sharpe ratio.
A good risk modification reduces drawdown by >5% (relative) while keeping
Sharpe within 0.05 of baseline (absolute delta, handles negative baselines).
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional
from copy import deepcopy

from .layer_registry import LayerResult, LayerName


DEFAULT_RISK_PARAMS = {
    "vpin_pull_threshold": 0.55,      # pull quotes above this VPIN
    "vpin_widen_threshold": 0.35,     # widen spread above this VPIN
    "vpin_toxic_threshold": 0.60,     # regime classification: TOXIC_FLOW
    "inventory_unwind_pct": 0.80,     # aggressive unwind above this % of max
    "max_inventory_mm": 250,
    "max_position_momentum": 150,
    "max_position_mr": 200,
    "max_position_informed": 300,
    "max_position_hft": 50,
}


@dataclass
class RiskHypothesis:
    """A single risk parameter modification to test."""
    id: str
    name: str
    description: str
    param_changes: Dict[str, Any]


def generate_risk_hypotheses() -> List[RiskHypothesis]:
    """Generate risk parameter hypotheses to test."""
    hypotheses = []
    idx = 0

    # ── VPIN pull threshold ───────────────────────────────────
    for thresh in [0.40, 0.45, 0.50, 0.60, 0.65, 0.70]:
        hypotheses.append(RiskHypothesis(
            id=f"RSK{idx}", name=f"VPIN pull={thresh}",
            description=f"Pull quotes at VPIN>{thresh} (default 0.55)",
            param_changes={"vpin_pull_threshold": thresh},
        ))
        idx += 1

    # ── VPIN widen threshold ──────────────────────────────────
    for thresh in [0.20, 0.25, 0.30, 0.40, 0.45]:
        hypotheses.append(RiskHypothesis(
            id=f"RSK{idx}", name=f"VPIN widen={thresh}",
            description=f"Widen spread at VPIN>{thresh} (default 0.35)",
            param_changes={"vpin_widen_threshold": thresh},
        ))
        idx += 1

    # ── VPIN toxic regime threshold ───────────────────────────
    for thresh in [0.45, 0.50, 0.55, 0.65, 0.70]:
        hypotheses.append(RiskHypothesis(
            id=f"RSK{idx}", name=f"Toxic regime at VPIN={thresh}",
            description=f"Classify TOXIC_FLOW at VPIN>{thresh} (default 0.60)",
            param_changes={"vpin_toxic_threshold": thresh},
        ))
        idx += 1

    # ── Inventory unwind threshold ────────────────────────────
    for pct in [0.60, 0.70, 0.90, 0.95]:
        hypotheses.append(RiskHypothesis(
            id=f"RSK{idx}", name=f"Unwind at {int(pct*100)}% inv",
            description=f"Aggressive unwind at {pct*100}% of max (default 80%)",
            param_changes={"inventory_unwind_pct": pct},
        ))
        idx += 1

    # ── Combined: tighter risk (lower thresholds) ─────────────
    hypotheses.append(RiskHypothesis(
        id=f"RSK{idx}", name="Tight risk profile",
        description="Lower all thresholds: pull=0.45, widen=0.25, unwind=70%",
        param_changes={
            "vpin_pull_threshold": 0.45,
            "vpin_widen_threshold": 0.25,
            "inventory_unwind_pct": 0.70,
        },
    ))
    idx += 1

    # ── Combined: looser risk (higher thresholds) ─────────────
    hypotheses.append(RiskHypothesis(
        id=f"RSK{idx}", name="Loose risk profile",
        description="Raise all thresholds: pull=0.65, widen=0.45, unwind=90%",
        param_changes={
            "vpin_pull_threshold": 0.65,
            "vpin_widen_threshold": 0.45,
            "inventory_unwind_pct": 0.90,
        },
    ))
    idx += 1

    # ── Scale position limits ─────────────────────────────────
    for scale in [0.5, 0.75, 1.5, 2.0]:
        hypotheses.append(RiskHypothesis(
            id=f"RSK{idx}", name=f"Position limits x{scale}",
            description=f"Scale all position limits by {scale}x",
            param_changes={
                "max_inventory_mm": int(250 * scale),
                "max_position_momentum": int(150 * scale),
                "max_position_mr": int(200 * scale),
                "max_position_informed": int(300 * scale),
                "max_position_hft": int(50 * scale),
            },
        ))
        idx += 1

    return hypotheses


def run_risk_hypotheses(
    symbols: List[str],
    start: str = "2025-06-01",
    end: str = "2026-03-20",
    resolution: str = "1h",
    current_params: Optional[Dict] = None,
) -> LayerResult:
    """
    Test risk hypotheses via arena backtesting.

    Eval: Minimize max drawdown while keeping Sharpe within acceptable range.

    Drawdown is normalized to a relative improvement ratio (0-1) so thresholds
    are meaningful regardless of dollar scale. Sharpe retention uses absolute
    delta (not ratio) to handle negative baselines correctly.
    """
    from .arena_backtest import ArenaBacktest

    if current_params is None:
        current_params = deepcopy(DEFAULT_RISK_PARAMS)

    hypotheses = generate_risk_hypotheses()
    print(f"  [RiskLayer] Testing {len(hypotheses)} hypotheses on {symbols}")

    # Baseline
    baseline_drawdowns = []
    baseline_sharpes = []
    for sym in symbols[:2]:
        try:
            bt = ArenaBacktest(sym, start, end, resolution=resolution)
            result = bt.run()
            if result.agents:
                for a in result.agents:
                    baseline_drawdowns.append(a.max_drawdown)
                    if not np.isnan(a.sharpe):
                        baseline_sharpes.append(a.sharpe)
        except Exception as e:
            print(f"    Baseline {sym} error: {e}")

    if not baseline_drawdowns:
        return LayerResult(layer=LayerName.RISK.value, error="No baseline data")

    baseline_dd = float(np.mean(baseline_drawdowns))
    baseline_sharpe = float(np.mean(baseline_sharpes)) if baseline_sharpes else 0.0
    print(f"    Baseline avg drawdown: {baseline_dd:.4f}, Sharpe: {baseline_sharpe:.4f}")

    accepted = []
    best_dd_improvement = 0.0
    best_params = current_params

    for hyp in hypotheses:
        hyp_drawdowns = []
        hyp_sharpes = []

        for sym in symbols[:2]:
            try:
                bt = ArenaBacktest(sym, start, end, resolution=resolution)
                result = bt.run()
                if result.agents:
                    for a in result.agents:
                        hyp_drawdowns.append(a.max_drawdown)
                        if not np.isnan(a.sharpe):
                            hyp_sharpes.append(a.sharpe)
            except Exception:
                continue

        if not hyp_drawdowns:
            continue

        hyp_dd = float(np.mean(hyp_drawdowns))
        hyp_sharpe = float(np.mean(hyp_sharpes)) if hyp_sharpes else 0.0

        # Accept if drawdown improved AND Sharpe didn't degrade much
        # Normalize drawdown improvement as a ratio (0-1) so threshold is
        # meaningful regardless of dollar scale (dd can be 100 or 100,000)
        if baseline_dd > 0:
            dd_improvement_pct = (baseline_dd - hyp_dd) / baseline_dd
        else:
            dd_improvement_pct = 0.0

        # Sharpe retention: use absolute delta, not ratio.
        # Ratio fails when baseline is negative (95% of -0.22 = -0.231,
        # which is MORE negative, so everything passes trivially).
        sharpe_ok = (hyp_sharpe - baseline_sharpe) >= -0.05  # allow max 0.05 degradation

        if dd_improvement_pct > 0.05 and sharpe_ok:  # >5% relative dd reduction
            accepted.append({
                "id": hyp.id,
                "name": hyp.name,
                "dd_improvement_pct": float(dd_improvement_pct),
                "dd_improvement_abs": float(baseline_dd - hyp_dd),
                "sharpe_delta": float(hyp_sharpe - baseline_sharpe),
                "param_changes": hyp.param_changes,
            })
            print(f"    ACCEPT: {hyp.name} DD-{dd_improvement_pct:.1%} Sharpe={hyp_sharpe:.4f}")

            if dd_improvement_pct > best_dd_improvement:
                best_dd_improvement = dd_improvement_pct
                merged = deepcopy(current_params)
                merged.update(hyp.param_changes)
                best_params = merged

    print(f"  [RiskLayer] Accepted {len(accepted)}/{len(hypotheses)}")

    # delta is now a percentage (0-1), not raw dollars
    improved_dd = baseline_dd * (1.0 - best_dd_improvement) if best_dd_improvement > 0 else baseline_dd
    return LayerResult(
        layer=LayerName.RISK.value,
        hypotheses_tested=len(hypotheses),
        hypotheses_accepted=len(accepted),
        best_config=best_params,
        baseline_metric=float(baseline_dd),
        improved_metric=float(improved_dd),
        delta=float(best_dd_improvement),  # relative improvement ratio (0-1)
        details={"accepted": accepted},
        converged=len(accepted) == 0,
    )
