"""
Vectorized walk-forward kernel for production signal generation.

Replaces the Python for-loops in production_signals.generate_signal_for_symbol
with NumPy array operations. Same math, 10-50x faster on the training window
evaluation (the hot path that runs ~500 iterations per symbol × 50 symbols).

Usage:
    from wf_kernel import rank_signals, evaluate_training_window

These functions are drop-in replacements for the inner loops at lines 358-487
of production_signals.py. The outer logic (gate checks, signal generation)
stays in Python because it runs once per symbol, not per-bar.
"""

from __future__ import annotations
import numpy as np


def rank_signals(
    sigs: dict[str, np.ndarray],
    fwd_ret: np.ndarray,
    tr_s: int,
    train_end: int,
    warmup: int = 100,
) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    """Vectorized signal hit-rate computation.

    Replaces the loop at production_signals.py:361-380.
    Computes overall HR, long HR, and short HR for each signal name
    using array masking instead of per-bar iteration.

    Returns (sig_hrs, sig_long_hrs, sig_short_hrs) dicts.
    """
    start = tr_s + warmup
    sig_hrs = {}
    sig_long_hrs = {}
    sig_short_hrs = {}

    fwd = fwd_ret[start:train_end]

    for sn, arr in sigs.items():
        sv = arr[start:train_end]

        # Mask: both signal and return are nonzero
        active = (np.abs(sv) > 1e-6) & (np.abs(fwd) > 1e-8)
        total = int(active.sum())

        if total < 10:
            sig_hrs[sn] = 0.5
            sig_long_hrs[sn] = 0.5
            sig_short_hrs[sn] = 0.5
            continue

        correct = int(((sv[active] * fwd[active]) > 0).sum())
        sig_hrs[sn] = correct / total

        # Long: signal > 0
        long_mask = active & (sv > 0)
        lt = int(long_mask.sum())
        if lt >= 5:
            lc = int((fwd[long_mask] > 0).sum())
            sig_long_hrs[sn] = lc / lt
        else:
            sig_long_hrs[sn] = 0.5

        # Short: signal < 0
        short_mask = active & (sv < 0)
        st = int(short_mask.sum())
        if st >= 5:
            sc = int((fwd[short_mask] < 0).sum())
            sig_short_hrs[sn] = sc / st
        else:
            sig_short_hrs[sn] = 0.5

    return sig_hrs, sig_long_hrs, sig_short_hrs


def compute_vix_quintile_filter(
    vix_arr: np.ndarray,
    sigs: dict[str, np.ndarray],
    fwd_ret: np.ndarray,
    sel_names: list[str],
    sel_weights: np.ndarray,
    tr_s: int,
    tr_e: int,
    train_end: int,
    warmup: int = 100,
) -> tuple[set[int], list[float]]:
    """Vectorized VIX quintile filtering.

    Replaces the loop at production_signals.py:400-423.
    Computes which VIX quintiles produce profitable signals.

    Returns (good_vix_q set, vix_quintiles list).
    """
    start = tr_s + warmup
    train_vix = vix_arr[tr_s:tr_e]
    tv = train_vix[train_vix > 0]

    if len(tv) <= 5:
        return set(range(5)), [0, 0, 0, 0]

    vix_quintiles = list(np.percentile(tv, [20, 40, 60, 80]))
    thresholds = np.array(vix_quintiles)

    # Build signal matrix: (n_bars, n_signals)
    n_sigs = len(sel_names)
    sig_mat = np.column_stack([np.sign(sigs[sn][start:train_end]) for sn in sel_names])
    wv = sig_mat @ sel_weights  # weighted vote per bar
    fwd = fwd_ret[start:train_end]
    vix_slice = vix_arr[start:train_end]

    # Assign each bar to a quintile (vectorized)
    # qi[j] = number of thresholds that vix_slice[j] exceeds
    qi = (vix_slice[:, None] > thresholds[None, :]).sum(axis=1)

    # Active mask: abs(wv) > 0.01 and abs(fwd) > 1e-8
    active = (np.abs(wv) > 0.01) & (np.abs(fwd) > 1e-8)

    good_vix_q = set()
    for q in range(5):
        q_mask = active & (qi == q)
        qt = int(q_mask.sum())
        if qt >= 5:
            qc = int(((wv[q_mask] * fwd[q_mask]) > 0).sum())
            if qc / qt >= 0.52:
                good_vix_q.add(q)

    return good_vix_q, vix_quintiles


def evaluate_training_window(
    sigs: dict[str, np.ndarray],
    fwd_ret: np.ndarray,
    vix_arr: np.ndarray,
    log_ret: np.ndarray,
    prices: np.ndarray,
    sel_names: list[str],
    sel_weights: np.ndarray,
    good_vix_q: set[int],
    vix_quintiles: list[float],
    conv_threshold: float,
    allowed_dir: int,
    min_agree: int,
    tr_s: int,
    train_end: int,
    warmup: int = 100,
) -> tuple[int, int]:
    """Vectorized training window accuracy evaluation.

    Replaces the loop at production_signals.py:434-487.
    Applies all gates (VIX, agreement, conviction, direction, autocorrelation,
    trend confirmation) and counts correct/total predictions.

    Returns (train_correct, train_total).
    """
    start = tr_s + warmup
    n_bars = train_end - start
    if n_bars <= 0:
        return 0, 0

    # Build signal direction matrix
    sig_mat = np.column_stack([np.sign(sigs[sn][start:train_end]) for sn in sel_names])
    wv = sig_mat @ sel_weights
    direction = np.sign(wv)
    bullish = (sig_mat > 0).sum(axis=1)
    bearish = (sig_mat < 0).sum(axis=1)
    agreement = np.maximum(bullish, bearish)
    nonzero_count = (np.abs(sig_mat) > 0.5).sum(axis=1)

    fwd = fwd_ret[start:train_end]
    vix_slice = vix_arr[start:train_end]

    # Gate 1: Min agreement
    mask = nonzero_count >= min_agree
    mask &= agreement >= min_agree

    # Gate 2: Conviction
    mask &= np.abs(wv) >= conv_threshold

    # Gate 3: Direction filter
    if allowed_dir == 1:
        mask &= direction >= 0
    elif allowed_dir == -1:
        mask &= direction <= 0

    # Gate 4: VIX quintile filter
    if len(good_vix_q) < 5:
        thresholds = np.array(vix_quintiles)
        qi = (vix_slice[:, None] > thresholds[None, :]).sum(axis=1)
        vix_ok = np.zeros(n_bars, dtype=bool)
        for q in good_vix_q:
            vix_ok |= (qi == q)
        mask &= vix_ok

    # Gate 5: Autocorrelation (requires bar index >= 51 in original coords)
    abs_indices = np.arange(start, train_end)
    ac_eligible = abs_indices >= 51
    for j in range(n_bars):
        if not mask[j] or not ac_eligible[j]:
            continue
        idx = abs_indices[j]
        rets = log_ret[idx - 50:idx]
        if len(rets) > 2 and np.std(rets) > 1e-8:
            ac = np.corrcoef(rets[:-1], rets[1:])[0, 1]
            if np.isnan(ac) or abs(ac) < 0.05:
                mask[j] = False

    # Gate 6: Trend confirmation (requires bar index >= 20)
    trend_eligible = abs_indices >= 20
    for j in range(n_bars):
        if not mask[j] or not trend_eligible[j]:
            continue
        idx = abs_indices[j]
        r5 = (prices[idx] - prices[idx - 5]) / prices[idx - 5]
        r10 = (prices[idx] - prices[idx - 10]) / prices[idx - 10]
        r20 = (prices[idx] - prices[idx - 20]) / prices[idx - 20]
        d = direction[j]
        if d > 0 and not (r5 > 0 or r10 > 0 or r20 > 0):
            mask[j] = False
        elif d < 0 and not (r5 < 0 or r10 < 0 or r20 < 0):
            mask[j] = False

    # Count hits
    valid = mask & (np.abs(fwd) > 1e-8)
    train_total = int(valid.sum())
    if train_total == 0:
        return 0, 0
    train_correct = int(((direction[valid] * fwd[valid]) > 0).sum())

    return train_correct, train_total


def compute_conviction_threshold(
    sigs: dict[str, np.ndarray],
    sel_names: list[str],
    sel_weights: np.ndarray,
    tr_s: int,
    train_end: int,
    warmup: int = 100,
) -> float:
    """Vectorized conviction threshold computation.

    Replaces the loop at production_signals.py:425-432.
    Returns the 60th percentile of weighted vote magnitudes.
    """
    start = tr_s + warmup
    sig_mat = np.column_stack([np.sign(sigs[sn][start:train_end]) for sn in sel_names])
    wv = np.abs(sig_mat @ sel_weights)
    active = wv > 0.01
    if active.sum() == 0:
        return 0.0
    return float(np.percentile(wv[active], 60))
