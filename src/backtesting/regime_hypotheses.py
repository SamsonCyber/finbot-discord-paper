"""
Regime Hypothesis Engine — Tests regime classification modifications.

The regime classification in AgentMemory.classify_regime() uses fixed
thresholds. This engine tests whether different boundaries improve
regime prediction accuracy and downstream signal quality.

Tunable parameters:
- VPIN toxic threshold (>0.6 = TOXIC_FLOW)
- Relative volume threshold (>2.5 = HIGH_VOLUME)
- Z-score extreme threshold (>2.0 = EXTREME_DEVIATION)
- Momentum regime mapping (which momentum signals = TRENDING_UP/DOWN)

Eval metric: Regime-conditioned signal accuracy — does the regime
classification actually help predict which signals will be accurate?
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional
from copy import deepcopy

from .layer_registry import LayerResult, LayerName


DEFAULT_REGIME_PARAMS = {
    "vpin_toxic": 0.60,             # TOXIC_FLOW threshold
    "relative_vol_high": 2.5,       # HIGH_VOLUME threshold
    "zscore_extreme": 2.0,          # EXTREME_DEVIATION threshold
    "momentum_trending": ["STRONG_UP", "UP", "STRONG_DOWN", "DOWN"],
    # Regime affinity multipliers for consensus weighting
    "affinity_scale": 1.0,          # global scale on all affinity multipliers
}


@dataclass
class RegimeHypothesis:
    """A single regime parameter modification to test."""
    id: str
    name: str
    description: str
    param_changes: Dict[str, Any]


def generate_regime_hypotheses() -> List[RegimeHypothesis]:
    """Generate regime classification hypotheses to test."""
    hypotheses = []
    idx = 0

    # ── VPIN toxic threshold ──────────────────────────────────
    for thresh in [0.45, 0.50, 0.55, 0.65, 0.70, 0.75]:
        hypotheses.append(RegimeHypothesis(
            id=f"REG{idx}", name=f"Toxic VPIN={thresh}",
            description=f"TOXIC_FLOW at VPIN>{thresh} (default 0.60)",
            param_changes={"vpin_toxic": thresh},
        ))
        idx += 1

    # ── Relative volume high threshold ────────────────────────
    for thresh in [1.5, 2.0, 3.0, 3.5, 4.0]:
        hypotheses.append(RegimeHypothesis(
            id=f"REG{idx}", name=f"High vol={thresh}x",
            description=f"HIGH_VOLUME at rel_vol>{thresh} (default 2.5)",
            param_changes={"relative_vol_high": thresh},
        ))
        idx += 1

    # ── Z-score extreme threshold ─────────────────────────────
    for thresh in [1.0, 1.5, 2.5, 3.0]:
        hypotheses.append(RegimeHypothesis(
            id=f"REG{idx}", name=f"Extreme z={thresh}",
            description=f"EXTREME_DEVIATION at |z|>{thresh} (default 2.0)",
            param_changes={"zscore_extreme": thresh},
        ))
        idx += 1

    # ── Affinity scale ────────────────────────────────────────
    for scale in [0.5, 0.75, 1.25, 1.5, 2.0]:
        hypotheses.append(RegimeHypothesis(
            id=f"REG{idx}", name=f"Affinity scale={scale}",
            description=f"Scale all regime affinity multipliers by {scale}x (amplify/dampen regime effects)",
            param_changes={"affinity_scale": scale},
        ))
        idx += 1

    # ── Stricter trending (only STRONG_UP/DOWN) ───────────────
    hypotheses.append(RegimeHypothesis(
        id=f"REG{idx}", name="Strict trending",
        description="Only classify TRENDING for STRONG_UP/DOWN momentum (not UP/DOWN)",
        param_changes={"momentum_trending": ["STRONG_UP", "STRONG_DOWN"]},
    ))
    idx += 1

    # ── Combined: sensitive regime detection ──────────────────
    hypotheses.append(RegimeHypothesis(
        id=f"REG{idx}", name="Sensitive regimes",
        description="Lower all thresholds: more time in non-NORMAL regimes",
        param_changes={
            "vpin_toxic": 0.50,
            "relative_vol_high": 2.0,
            "zscore_extreme": 1.5,
        },
    ))
    idx += 1

    # ── Combined: conservative regime detection ───────────────
    hypotheses.append(RegimeHypothesis(
        id=f"REG{idx}", name="Conservative regimes",
        description="Raise all thresholds: more time in NORMAL regime",
        param_changes={
            "vpin_toxic": 0.70,
            "relative_vol_high": 3.5,
            "zscore_extreme": 2.5,
        },
    ))
    idx += 1

    return hypotheses


def _classify_regime_custom(market_state: Dict, params: Dict) -> str:
    """Custom regime classifier with tunable thresholds."""
    vpin = market_state.get('vpin', 0.0)
    momentum = market_state.get('momentum_signal', 'FLAT')
    gex = market_state.get('gex_regime', 'POSITIVE')
    relative_vol = market_state.get('relative_volume', 1.0)

    if vpin > params.get("vpin_toxic", 0.60):
        return "TOXIC_FLOW"
    if relative_vol > params.get("relative_vol_high", 2.5):
        return "HIGH_VOLUME"
    if gex == "NEGATIVE":
        return "NEGATIVE_GAMMA"

    z_score = market_state.get('z_score', 0.0)
    if isinstance(z_score, (int, float)):
        if abs(z_score) > params.get("zscore_extreme", 2.0):
            return "EXTREME_DEVIATION"

    trending_signals = params.get("momentum_trending",
                                   ["STRONG_UP", "UP", "STRONG_DOWN", "DOWN"])
    if momentum in ("STRONG_UP", "UP") and momentum in trending_signals:
        return "TRENDING_UP"
    if momentum in ("STRONG_DOWN", "DOWN") and momentum in trending_signals:
        return "TRENDING_DOWN"

    return "NORMAL"


def run_regime_hypotheses(
    symbols: List[str],
    start: str = "2025-06-01",
    end: str = "2026-03-20",
    resolution: str = "1h",
    current_params: Optional[Dict] = None,
) -> LayerResult:
    """
    Test regime hypotheses by measuring regime-conditioned signal accuracy.

    For each regime config, classify regimes across historical data,
    then measure how well signal predictions perform within each regime.
    Better regime classification = signals are more accurate when the
    regime says they should be.
    """
    from .data_fetcher import fetch_bars, compute_signals_from_bars
    from .metrics import hit_rate, information_coefficient

    if current_params is None:
        current_params = deepcopy(DEFAULT_REGIME_PARAMS)

    hypotheses = generate_regime_hypotheses()
    print(f"  [RegimeLayer] Testing {len(hypotheses)} hypotheses on {symbols}")

    # Load data once
    all_data = {}
    for sym in symbols[:2]:
        try:
            bars = fetch_bars(sym, start, end, resolution)
            if bars and len(bars) > 100:
                composites, prices, returns_1bar, per_signal = compute_signals_from_bars(bars)
                # Build fake market states for regime classification
                market_states = []
                for i in range(len(prices)):
                    ms = {
                        'vpin': float(per_signal.get('vpin', np.zeros(len(prices)))[i]),
                        'momentum_signal': 'UP' if per_signal.get('momentum', np.zeros(len(prices)))[i] > 0.3 else
                                          'DOWN' if per_signal.get('momentum', np.zeros(len(prices)))[i] < -0.3 else 'FLAT',
                        'gex_regime': 'POSITIVE',
                        'relative_volume': float(per_signal.get('relative_volume', np.ones(len(prices)))[i]),
                        'z_score': float(per_signal.get('mean_reversion', np.zeros(len(prices)))[i]) * 3.0,
                    }
                    market_states.append(ms)
                all_data[sym] = {
                    'composites': composites,
                    'prices': prices,
                    'returns': returns_1bar,
                    'per_signal': per_signal,
                    'market_states': market_states,
                }
        except Exception as e:
            print(f"    Data load {sym} error: {e}")

    if not all_data:
        return LayerResult(layer=LayerName.REGIME.value, error="No data loaded")

    # Baseline: regime-conditioned HR
    def eval_regime_config(params: Dict) -> float:
        """Evaluate regime config by measuring regime-conditioned signal accuracy."""
        total_hr_boost = 0.0
        n_regimes = 0

        for sym, data in all_data.items():
            composites = data['composites']
            returns = data['returns']
            market_states = data['market_states']
            n = min(len(composites), len(returns))

            # Classify each tick
            regimes = [_classify_regime_custom(ms, params) for ms in market_states[:n]]

            # Overall HR
            signals = (composites[:n] - 5.0) / 5.0
            overall_hr = hit_rate(signals, returns[:n])

            # Per-regime HR — does knowing the regime help?
            for regime in set(regimes):
                mask = np.array([r == regime for r in regimes])
                if mask.sum() < 20:
                    continue
                regime_hr = hit_rate(signals[mask], returns[:n][mask])
                # Boost = how much better than overall
                total_hr_boost += abs(regime_hr - overall_hr)
                n_regimes += 1

        return total_hr_boost / max(n_regimes, 1)

    baseline_score = eval_regime_config(current_params)
    print(f"    Baseline regime differentiation: {baseline_score:.4f}")

    accepted = []
    best_delta = 0.0
    best_params = current_params

    for hyp in hypotheses:
        merged = deepcopy(current_params)
        merged.update(hyp.param_changes)

        try:
            score = eval_regime_config(merged)
            delta = score - baseline_score

            if delta > 0.002:  # meaningful improvement in regime differentiation
                accepted.append({
                    "id": hyp.id,
                    "name": hyp.name,
                    "delta_differentiation": float(delta),
                    "param_changes": hyp.param_changes,
                })
                print(f"    ACCEPT: {hyp.name} d={delta:+.4f}")

                if delta > best_delta:
                    best_delta = delta
                    best_params = merged
        except Exception:
            continue

    print(f"  [RegimeLayer] Accepted {len(accepted)}/{len(hypotheses)}")

    return LayerResult(
        layer=LayerName.REGIME.value,
        hypotheses_tested=len(hypotheses),
        hypotheses_accepted=len(accepted),
        best_config=best_params,
        baseline_metric=float(baseline_score),
        improved_metric=float(baseline_score + best_delta),
        delta=float(best_delta),
        details={"accepted": accepted},
        converged=len(accepted) == 0,
    )
