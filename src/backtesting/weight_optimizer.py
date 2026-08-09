"""
Weight Optimizer — Adjusts signal weights based on measured predictive power.

Methods:
1. IC-based weighting: weight proportional to information coefficient
2. Shrinkage toward uniform: prevents overfitting to noise
3. Automatic signal selection: zero-weight signals with negative IC

References:
- Winkler & Makridakis (1983): inverse-error weighting
- Ledoit & Wolf (2004): shrinkage estimation
"""

import numpy as np
from typing import Dict, List, Tuple


def ic_weights(signal_ics: Dict[str, float],
               shrinkage: float = 0.5) -> Dict[str, float]:
    """
    Compute signal weights proportional to information coefficient.

    Signals with IC <= 0 get zero weight.
    Shrinkage blends toward uniform weights to prevent overfitting.

    Args:
        signal_ics: {signal_name: IC_value}
        shrinkage: 0.0 = pure IC weights, 1.0 = uniform weights

    Returns:
        {signal_name: weight} summing to 1.0
    """
    names = list(signal_ics.keys())
    n = len(names)
    if n == 0:
        return {}

    # IC-based weights: only use signals with positive IC.
    # Negative IC means the signal is anti-predictive at this resolution.
    # Using abs() would give anti-predictive signals HIGH weight while
    # preserving their wrong direction — the worst possible outcome.
    # Zero them out so only genuinely predictive signals contribute.
    ic_vals = {k: max(v, 0) for k, v in signal_ics.items()}
    total_ic = sum(ic_vals.values())

    if total_ic < 1e-8:
        # No positive IC — fall back to uniform
        return {k: 1.0 / n for k in names}

    ic_w = {k: v / total_ic for k, v in ic_vals.items()}

    # Uniform weights
    uniform = {k: 1.0 / n for k in names}

    # Shrinkage blend
    blended = {
        k: shrinkage * uniform[k] + (1 - shrinkage) * ic_w[k]
        for k in names
    }

    # Re-normalize
    total = sum(blended.values())
    return {k: v / total for k, v in blended.items()}


def adaptive_shrinkage(n_observations: int, n_signals: int) -> float:
    """
    Compute shrinkage factor based on data available.
    More data = less shrinkage (more trust in measured IC).
    Less data = more shrinkage (stay close to uniform).
    """
    # Rule of thumb: need ~100 observations per signal for reliable IC
    data_ratio = n_observations / max(n_signals * 100, 1)
    # Sigmoid-ish mapping: [0, inf) -> [0.8, 0.1]
    shrinkage = 0.8 - 0.7 * min(1.0, data_ratio)
    return max(0.1, shrinkage)


def compute_improvement(old_sharpe: float, new_sharpe: float) -> float:
    """Compute percentage improvement in Sharpe ratio."""
    if abs(old_sharpe) < 0.01:
        return new_sharpe * 100  # from zero
    return (new_sharpe - old_sharpe) / abs(old_sharpe) * 100
