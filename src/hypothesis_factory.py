"""
Hypothesis Factory — Dynamic generation of novel trading hypotheses.

Three generators that produce hypotheses in the same format as
ExperimentEngine._generate_experiments(): list of (name, description, callable).

1. Parametric Explorer — varies parameters of known-good experiment templates
2. Signal Arithmetic — creates derived signals (ratios, diffs, lags, conditionals)
3. Combo Stacker — multi-signal subsets and filter combinations

Budget enforcement: returns at most `budget` hypotheses using a policy-driven
exploit/explore/random split (defaults to 10/10/10 if no policy exists).

All hypotheses are lightweight closures over numpy arrays — no model calls,
no API hits, no file I/O during execution. Each runs in 1-5 seconds.
"""

import json
import random
import numpy as np
# Intentional: metrics only (no exec / agent0 research).
from typing import Dict, List, Tuple, Callable, Optional

try:
    from .backtesting.metrics import compute_signal_metrics
except ImportError:
    from src.backtesting.metrics import compute_signal_metrics

try:
    from .hypothesis_policy import load_policy
except ImportError:
    try:
        from src.hypothesis_policy import load_policy
    except ImportError:
        load_policy = None


# ─── Signal names (auto-detected from data, these are fallbacks) ──────

BASE_SIGNALS = [
    'Mean Reversion', 'Order Flow', 'VWAP', 'Book Imbalance',
    'Momentum', 'Microprice', 'VPIN', 'Hawkes',
    'IV Analysis', 'Put/Call Ratio', 'GEX', 'Relative Volume',
]

# Top signals by typical IC (used to prioritize combo generation)
TOP_SIGNALS = ['Mean Reversion', 'Order Flow', 'VWAP', 'Book Imbalance',
               'Momentum', 'Microprice', 'VPIN', 'Hawkes']


def _detect_signals(signal_data: list) -> List[str]:
    """Auto-detect available signal names from the data."""
    if not signal_data:
        return BASE_SIGNALS
    first = signal_data[0]
    if isinstance(first, dict) and 'signals' in first:
        return list(first['signals'].keys())
    return BASE_SIGNALS


def _extract_signal(signal_data: list, name: str, n: int) -> np.ndarray:
    """Extract a named signal as numpy array from signal_data[:n]."""
    return np.array([
        sd.get('signals', {}).get(name, 0)
        for sd in signal_data[:n]
    ], dtype=np.float64)


def _extract_composite(signal_data: list, n: int) -> np.ndarray:
    """Extract composite signal as numpy array."""
    return np.array([sd['composite'] for sd in signal_data[:n]], dtype=np.float64)


def _compute_returns(prices: np.ndarray, horizon: int) -> np.ndarray:
    """Forward returns at given horizon."""
    n = len(prices)
    return np.array([
        (prices[i + horizon] - prices[i]) / prices[i]
        for i in range(n - horizon)
    ], dtype=np.float64)


def _safe_metrics(name: str, signal: np.ndarray, returns: np.ndarray,
                  mask: Optional[np.ndarray] = None) -> dict:
    """Compute metrics with optional boolean mask, returning safe defaults on failure."""
    try:
        if mask is not None:
            if mask.sum() < 50:
                return {'hr': 0.5, 'ic': 0.0, 'sharpe': 0.0, 'n': 0}
            sig = signal[mask]
            ret = returns[mask]
            n_total = len(signal)
            m = compute_signal_metrics(name, sig, ret)
            return {'hr': m.hit_rate, 'ic': m.ic, 'sharpe': m.sharpe,
                    'n': int(mask.sum()), 'selection_pct': float(mask.sum()) / n_total}
        else:
            m = compute_signal_metrics(name, signal, returns)
            return {'hr': m.hit_rate, 'ic': m.ic, 'sharpe': m.sharpe, 'n': len(returns)}
    except Exception:
        return {'hr': 0.5, 'ic': 0.0, 'sharpe': 0.0, 'n': 0}


# ─── Generator A: Parametric Explorer ─────────────────────────────────

def generate_parametric(signal_data: list,
                       priors: Optional[Dict] = None) -> List[Tuple[str, str, Callable]]:
    """
    Vary parameters of proven experiment templates.
    Explores horizons, volatility thresholds, and signal strength cutoffs
    that the hardcoded experiments don't cover.

    If priors is provided (from policy), sorts candidates by prior weight
    so higher-weighted parameters appear first and get budget priority.
    """
    experiments = []
    horizon_weights = priors.get("horizons", {}) if priors else {}
    vol_weights = priors.get("vol", {}) if priors else {}
    strength_weights = priors.get("strength", {}) if priors else {}

    # Horizons not in the hardcoded set (which has 10, 20, 50)
    # Sort by prior weight (highest first) so budget favors proven horizons
    horizons = [5, 15, 30, 40]
    if horizon_weights:
        horizons.sort(key=lambda h: horizon_weights.get(str(h), 1.0), reverse=True)

    for h in horizons:
        name = f"factory:horizon_{h}t"
        desc = f"Test {h}-tick prediction horizon"

        def make_horizon_test(horizon):
            def test(prices, sd):
                n = len(prices)
                if n <= horizon:
                    return {'hr': 0.5, 'ic': 0.0, 'sharpe': 0.0, 'n': 0}
                returns = _compute_returns(prices, horizon)
                composite = _extract_composite(sd, n - horizon)
                return _safe_metrics(f'h{horizon}', composite, returns)
            return test

        experiments.append((name, desc, make_horizon_test(h)))

    # Volatility percentile thresholds (hardcoded uses 50th = median)
    for pct, label in [(25, 'p25'), (75, 'p75')]:
        for direction in ['below', 'above']:
            name = f"factory:vol_{direction}_{label}"
            desc = f"Only predict when rolling vol is {direction} {pct}th percentile"

            def make_vol_test(percentile, above):
                def test(prices, sd):
                    h = 20
                    n = len(prices)
                    if n <= h + 20:
                        return {'hr': 0.5, 'ic': 0.0, 'sharpe': 0.0, 'n': 0}
                    returns = _compute_returns(prices, h)
                    composite = _extract_composite(sd, n - h)
                    log_ret = np.diff(np.log(np.maximum(prices, 1e-10)))
                    rolling_vol = np.array([
                        np.std(log_ret[max(0, i-20):i]) for i in range(1, len(log_ret)+1)
                    ])
                    threshold = np.percentile(rolling_vol, percentile)
                    if above:
                        mask = rolling_vol[:n-h] >= threshold
                    else:
                        mask = rolling_vol[:n-h] < threshold
                    return _safe_metrics(f'vol_{percentile}', composite, returns, mask)
                return test

            experiments.append((name, desc, make_vol_test(pct, direction == 'above')))

    # Signal strength thresholds (hardcoded uses 0.3)
    for threshold in [0.15, 0.2, 0.4, 0.5]:
        name = f"factory:strong_signal_{threshold}"
        desc = f"Only trade when |composite| > {threshold}"

        def make_strength_test(thresh):
            def test(prices, sd):
                h = 20
                n = len(prices)
                if n <= h:
                    return {'hr': 0.5, 'ic': 0.0, 'sharpe': 0.0, 'n': 0}
                returns = _compute_returns(prices, h)
                composite = _extract_composite(sd, n - h)
                mask = np.abs(composite) > thresh
                return _safe_metrics(f'strong_{thresh}', composite, returns, mask)
            return test

        experiments.append((name, desc, make_strength_test(threshold)))

    # Horizon + vol combos (2 horizons × 2 vol directions)
    for h in [15, 30]:
        for above_median in [True, False]:
            vol_label = "high" if above_median else "low"
            name = f"factory:{h}t_{vol_label}_vol"
            desc = f"{h}-tick horizon in {vol_label} volatility"

            def make_hv_test(horizon, above):
                def test(prices, sd):
                    n = len(prices)
                    if n <= horizon + 20:
                        return {'hr': 0.5, 'ic': 0.0, 'sharpe': 0.0, 'n': 0}
                    returns = _compute_returns(prices, horizon)
                    composite = _extract_composite(sd, n - horizon)
                    log_ret = np.diff(np.log(np.maximum(prices, 1e-10)))
                    rolling_vol = np.array([
                        np.std(log_ret[max(0, i-20):i]) for i in range(1, len(log_ret)+1)
                    ])
                    median_vol = np.median(rolling_vol)
                    if above:
                        mask = rolling_vol[:n-horizon] >= median_vol
                    else:
                        mask = rolling_vol[:n-horizon] < median_vol
                    return _safe_metrics(f'{horizon}t_{vol_label}', composite, returns, mask)
                return test

            experiments.append((name, desc, make_hv_test(h, above_median)))

    return experiments


# ─── Generator B: Signal Arithmetic ───────────────────────────────────

def generate_arithmetic(signal_data: list,
                       pair_weights: Optional[Dict] = None) -> List[Tuple[str, str, Callable]]:
    """
    Create derived signals by combining base signals with arithmetic operators.
    These are genuinely novel — they don't exist in the 14 base models.

    If pair_weights is provided (from policy), pairs are sorted by historical
    acceptance rate so higher-performing combinations get budget priority.
    """
    signals = _detect_signals(signal_data)
    experiments = []

    # Meaningful signal pairs for ratios and differences
    pairs = []
    for i, s1 in enumerate(signals):
        for s2 in signals[i+1:]:
            pairs.append((s1, s2))

    # Limit to top 8 signals to keep combos manageable
    top = [s for s in TOP_SIGNALS if s in signals][:8]
    priority_pairs = [(a, b) for a in top for b in top if a < b]

    # Sort by pair weights if available (policy-driven ordering)
    if pair_weights:
        def _pair_score(ab):
            key = "+".join(sorted([ab[0].lower().replace(" ", "_"),
                                   ab[1].lower().replace(" ", "_")]))
            return pair_weights.get(key, 1.0)
        priority_pairs.sort(key=_pair_score, reverse=True)

    # ── Ratio signals (A / B normalized) ──
    for s1, s2 in priority_pairs[:6]:
        name = f"factory:ratio_{s1[:4]}_{s2[:4]}"
        desc = f"Ratio signal: {s1} / {s2} (normalized)"

        def make_ratio_test(sig1, sig2):
            def test(prices, sd):
                h = 20
                n = len(prices)
                if n <= h:
                    return {'hr': 0.5, 'ic': 0.0, 'sharpe': 0.0, 'n': 0}
                returns = _compute_returns(prices, h)
                a = _extract_signal(sd, sig1, n - h)
                b = _extract_signal(sd, sig2, n - h)
                # Safe division — use difference where denominator near zero
                denom = np.where(np.abs(b) > 0.01, b, 1.0)
                derived = a / denom
                # Clip extremes
                derived = np.clip(derived, -5, 5)
                return _safe_metrics(f'ratio_{sig1[:3]}_{sig2[:3]}', derived, returns)
            return test

        experiments.append((name, desc, make_ratio_test(s1, s2)))

    # ── Difference signals (A - B = disagreement indicator) ──
    for s1, s2 in priority_pairs[:6]:
        name = f"factory:diff_{s1[:4]}_{s2[:4]}"
        desc = f"Disagreement signal: {s1} - {s2}"

        def make_diff_test(sig1, sig2):
            def test(prices, sd):
                h = 20
                n = len(prices)
                if n <= h:
                    return {'hr': 0.5, 'ic': 0.0, 'sharpe': 0.0, 'n': 0}
                returns = _compute_returns(prices, h)
                a = _extract_signal(sd, sig1, n - h)
                b = _extract_signal(sd, sig2, n - h)
                derived = a - b
                return _safe_metrics(f'diff_{sig1[:3]}_{sig2[:3]}', derived, returns)
            return test

        experiments.append((name, desc, make_diff_test(s1, s2)))

    # ── Lagged signals (5-period lookback on top 3) ──
    for sig_name in top[:3]:
        for lag in [5, 10]:
            name = f"factory:lag{lag}_{sig_name[:6]}"
            desc = f"Lagged signal: {sig_name} from {lag} periods ago"

            def make_lag_test(sname, l):
                def test(prices, sd):
                    h = 20
                    n = len(prices)
                    if n <= h + l:
                        return {'hr': 0.5, 'ic': 0.0, 'sharpe': 0.0, 'n': 0}
                    returns = _compute_returns(prices, h)
                    sig = _extract_signal(sd, sname, n - h)
                    # Shift signal back by lag
                    lagged = np.zeros_like(sig)
                    lagged[l:] = sig[:-l]
                    lagged[:l] = sig[0]  # pad with first value
                    return _safe_metrics(f'lag{l}_{sname[:3]}', lagged, returns)
                return test

            experiments.append((name, desc, make_lag_test(sig_name, lag)))

    # ── Conditional signals (A only when B exceeds threshold) ──
    # "Order flow when VPIN is high" = informed flow during toxic periods
    conditional_pairs = [
        ('Order Flow', 'VPIN', 0.3, 'Informed flow during toxic periods'),
        ('Mean Reversion', 'Relative Volume', 0.3, 'Mean reversion on high activity'),
        ('Momentum', 'Book Imbalance', 0.2, 'Momentum with book support'),
        ('VWAP', 'Order Flow', 0.2, 'VWAP signal confirmed by order flow'),
    ]
    for sig_a, sig_b, thresh, rationale in conditional_pairs:
        if sig_a not in signals or sig_b not in signals:
            continue
        name = f"factory:cond_{sig_a[:4]}_when_{sig_b[:4]}"
        desc = f"Conditional: {sig_a} only when |{sig_b}| > {thresh} ({rationale})"

        def make_cond_test(sa, sb, t):
            def test(prices, sd):
                h = 20
                n = len(prices)
                if n <= h:
                    return {'hr': 0.5, 'ic': 0.0, 'sharpe': 0.0, 'n': 0}
                returns = _compute_returns(prices, h)
                a = _extract_signal(sd, sa, n - h)
                b = _extract_signal(sd, sb, n - h)
                mask = np.abs(b) > t
                return _safe_metrics(f'cond_{sa[:3]}_{sb[:3]}', a, returns, mask)
            return test

        experiments.append((name, desc, make_cond_test(sig_a, sig_b, thresh)))

    # ── Agreement filters (both A and B same direction) ──
    for s1, s2 in priority_pairs[:4]:
        name = f"factory:agree_{s1[:4]}_{s2[:4]}"
        desc = f"Only when {s1} and {s2} agree on direction"

        def make_agree_test(sig1, sig2):
            def test(prices, sd):
                h = 20
                n = len(prices)
                if n <= h:
                    return {'hr': 0.5, 'ic': 0.0, 'sharpe': 0.0, 'n': 0}
                returns = _compute_returns(prices, h)
                composite = _extract_composite(sd, n - h)
                a = _extract_signal(sd, sig1, n - h)
                b = _extract_signal(sd, sig2, n - h)
                mask = np.sign(a) == np.sign(b)
                return _safe_metrics(f'agree_{sig1[:3]}_{sig2[:3]}', composite, returns, mask)
            return test

        experiments.append((name, desc, make_agree_test(s1, s2)))

    return experiments


# ─── Generator C: Combo Stacker ───────────────────────────────────────

def generate_combos(signal_data: list) -> List[Tuple[str, str, Callable]]:
    """
    Multi-signal subsets: test 3-signal combinations from top 8 signals.
    Equal-weight within each combo (weight optimization is separate).
    """
    signals = _detect_signals(signal_data)
    top = [s for s in TOP_SIGNALS if s in signals][:8]
    experiments = []

    # 3-signal combos from top 8 = C(8,3) = 56, sample 20 to stay within budget
    from itertools import combinations
    all_combos = list(combinations(top, 3))
    selected = random.sample(all_combos, min(20, len(all_combos)))

    for combo in selected:
        short = "+".join(s[:3] for s in combo)
        name = f"factory:combo_{short}"
        desc = f"Equal-weight combo: {', '.join(combo)}"

        def make_combo_test(signal_names):
            def test(prices, sd):
                h = 20
                n = len(prices)
                if n <= h:
                    return {'hr': 0.5, 'ic': 0.0, 'sharpe': 0.0, 'n': 0}
                returns = _compute_returns(prices, h)
                # Equal-weight average of the signals
                arrays = [_extract_signal(sd, s, n - h) for s in signal_names]
                combined = sum(arrays) / len(arrays)
                return _safe_metrics(f'combo_{len(signal_names)}', combined, returns)
            return test

        experiments.append((name, desc, make_combo_test(combo)))

    return experiments


# ─── Budget Enforcement + Portfolio Selection ─────────────────────────

def get_hypotheses(ticker: str, signal_data: list,
                   budget: int = 30) -> List[Tuple[str, str, Callable]]:
    """
    Generate up to `budget` hypotheses for a ticker.

    Budget split is policy-driven (learned from prior run results):
    - Exploit: high-confidence (best community acceptance rate)
    - Explore: untested on this ticker
    - Random: diversity sampling

    If no policy exists, falls back to uniform 10/10/10 split.
    Returns list of (name, description, callable) ready for ExperimentEngine.
    """
    # Load learned policy (or defaults)
    policy = None
    priors = None
    pair_w = None
    if load_policy is not None:
        try:
            policy = load_policy()
            if policy.runs_ingested > 0:
                priors = {
                    "horizons": policy.horizon_weights,
                    "vol": policy.vol_weights,
                    "strength": policy.strength_weights,
                }
                pair_w = {
                    k: v.get("accepted", 0) / max(v.get("tested", 1), 1)
                    for k, v in policy.signal_pair_scores.items()
                }
        except Exception:
            policy = None

    # Generate all candidates (policy-informed ordering)
    all_hyps = []
    all_hyps.extend(generate_parametric(signal_data, priors=priors))
    all_hyps.extend(generate_arithmetic(signal_data, pair_weights=pair_w))
    all_hyps.extend(generate_combos(signal_data))

    if not all_hyps:
        return []

    # Apply blacklist
    if policy and policy.blacklist:
        pre_count = len(all_hyps)
        all_hyps = [(n, d, f) for n, d, f in all_hyps
                    if not policy.is_blacklisted(n)]
        blacklisted = pre_count - len(all_hyps)
        if blacklisted > 0:
            pass  # silently filtered

    # Load community stats for ranking
    try:
        from src.community import get_community_hypotheses
        community = get_community_hypotheses(ticker.upper(), limit=500)
        community_map = {c['hypothesis']: c for c in community}
    except Exception:
        community_map = {}

    # Dynamic budget split from policy (or default 1/3 each)
    if policy and policy.runs_ingested > 0:
        exploit_n, explore_n, rand_n = policy.budget_split(budget)
    else:
        third = budget // 3
        exploit_n = third
        explore_n = third
        rand_n = budget - exploit_n - explore_n

    # Bucket 1: EXPLOIT — highest community acceptance rate
    scored = []
    for name, desc, fn in all_hyps:
        stats = community_map.get(name)
        if stats and stats['times_tested'] >= 2:
            scored.append((stats['acceptance_rate'], name, desc, fn))

    scored.sort(reverse=True)
    exploit = [(n, d, f) for _, n, d, f in scored[:exploit_n]]
    exploit_unused = exploit_n - len(exploit)

    # Bucket 2: EXPLORE — never tested on this ticker (gets exploit's unused slots)
    used_names = {n for n, _, _ in exploit}
    untested = []
    for name, desc, fn in all_hyps:
        if name in used_names:
            continue
        stats = community_map.get(name)
        if stats is None or not stats.get('tested_on_this_ticker', False):
            untested.append((name, desc, fn))

    explore_actual = explore_n + exploit_unused
    explore = untested[:explore_actual]
    for n, _, _ in explore:
        used_names.add(n)

    # Bucket 3: RANDOM — from whatever's left (gets all remaining budget)
    remaining = [(n, d, f) for n, d, f in all_hyps
                 if n not in used_names]
    rand_count = budget - len(exploit) - len(explore)
    diversity = random.sample(remaining, min(rand_count, len(remaining)))

    result = exploit + explore + diversity
    return result[:budget]
