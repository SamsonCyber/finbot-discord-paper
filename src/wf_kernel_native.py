"""
Native C walk-forward kernel via ctypes.

Loads wf_kernel_c.dll (Windows) or wf_kernel_c.so (Linux) and provides
Python-friendly wrappers. Falls back to wf_kernel.py (NumPy) if the
shared library isn't compiled.

Compile with:
    gcc -O3 -shared -o src/wf_kernel_c.dll src/wf_kernel_c.c -lm
"""

from __future__ import annotations
import ctypes
import os
import sys
import numpy as np
from pathlib import Path

# Locate the shared library
_HERE = Path(__file__).resolve().parent
_LIB_NAME = 'wf_kernel_c.dll' if sys.platform == 'win32' else 'wf_kernel_c.so'
_LIB_PATH = _HERE / _LIB_NAME
_lib = None

if _LIB_PATH.exists():
    try:
        _lib = ctypes.CDLL(str(_LIB_PATH))

        # rank_signals
        _lib.rank_signals.argtypes = [
            ctypes.c_void_p,  # sig_matrix
            ctypes.c_void_p,  # fwd_ret
            ctypes.c_int,     # start
            ctypes.c_int,     # train_end
            ctypes.c_int,     # n_sigs
            ctypes.c_int,     # n_bars
            ctypes.c_void_p,  # out_hr
            ctypes.c_void_p,  # out_long_hr
            ctypes.c_void_p,  # out_short_hr
        ]
        _lib.rank_signals.restype = None

        # compute_weighted_votes
        _lib.compute_weighted_votes.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        _lib.compute_weighted_votes.restype = None

        # evaluate_training_window
        _lib.evaluate_training_window.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ]
        _lib.evaluate_training_window.restype = None

        # compute_conviction_threshold
        _lib.compute_conviction_threshold.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_int),
        ]
        _lib.compute_conviction_threshold.restype = ctypes.c_double

    except OSError:
        _lib = None


def _ptr(arr):
    """Get ctypes pointer from a contiguous numpy array."""
    return arr.ctypes.data_as(ctypes.c_void_p)


def _ptr_int(arr):
    """Get ctypes pointer from a contiguous int32 numpy array."""
    return arr.ctypes.data_as(ctypes.c_void_p)


def is_available() -> bool:
    """Check if the native kernel is loaded."""
    return _lib is not None


def rank_signals(
    sigs: dict[str, np.ndarray],
    fwd_ret: np.ndarray,
    tr_s: int,
    train_end: int,
    warmup: int = 100,
) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    """Rank signals using the C kernel."""
    if _lib is None:
        from src.wf_kernel import rank_signals as _fallback
        return _fallback(sigs, fwd_ret, tr_s, train_end, warmup)

    start = tr_s + warmup
    sig_names = list(sigs.keys())
    n_sigs = len(sig_names)
    n_bars = len(fwd_ret)

    # Build row-major signal matrix (n_bars × n_sigs)
    sig_matrix = np.column_stack(
        [sigs[sn] for sn in sig_names]
    ).astype(np.float64, copy=False)
    if not sig_matrix.flags['C_CONTIGUOUS']:
        sig_matrix = np.ascontiguousarray(sig_matrix)

    fwd = np.ascontiguousarray(fwd_ret, dtype=np.float64)
    out_hr = np.zeros(n_sigs, dtype=np.float64)
    out_lhr = np.zeros(n_sigs, dtype=np.float64)
    out_shr = np.zeros(n_sigs, dtype=np.float64)

    _lib.rank_signals(
        _ptr(sig_matrix), _ptr(fwd),
        start, train_end, n_sigs, n_bars,
        _ptr(out_hr), _ptr(out_lhr), _ptr(out_shr),
    )

    return (
        {sn: float(out_hr[i]) for i, sn in enumerate(sig_names)},
        {sn: float(out_lhr[i]) for i, sn in enumerate(sig_names)},
        {sn: float(out_shr[i]) for i, sn in enumerate(sig_names)},
    )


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
    """Full gated training evaluation using the C kernel."""
    if _lib is None:
        from src.wf_kernel import evaluate_training_window as _fallback
        return _fallback(
            sigs, fwd_ret, vix_arr, log_ret, prices,
            sel_names, sel_weights, good_vix_q, vix_quintiles,
            conv_threshold, allowed_dir, min_agree, tr_s, train_end, warmup)

    start = tr_s + warmup
    n_sigs = len(sel_names)
    n_bars = len(fwd_ret)

    # Build signal matrix
    sig_matrix = np.column_stack(
        [sigs[sn] for sn in sel_names]
    ).astype(np.float64, copy=False)
    if not sig_matrix.flags['C_CONTIGUOUS']:
        sig_matrix = np.ascontiguousarray(sig_matrix)

    weights = np.ascontiguousarray(sel_weights, dtype=np.float64)
    fwd = np.ascontiguousarray(fwd_ret, dtype=np.float64)
    vix = np.ascontiguousarray(vix_arr, dtype=np.float64)
    lr = np.ascontiguousarray(log_ret, dtype=np.float64)
    px = np.ascontiguousarray(prices, dtype=np.float64)

    # Precompute weighted votes via C
    wv = np.zeros(n_bars, dtype=np.float64)
    d = np.zeros(n_bars, dtype=np.float64)
    bull = np.zeros(n_bars, dtype=np.int32)
    bear = np.zeros(n_bars, dtype=np.int32)
    nz = np.zeros(n_bars, dtype=np.int32)

    _lib.compute_weighted_votes(
        _ptr(sig_matrix), _ptr(weights),
        start, train_end, n_sigs, n_bars,
        _ptr(wv), _ptr(d), _ptr_int(bull), _ptr_int(bear), _ptr_int(nz),
    )

    # VIX quintiles
    vq = np.array(vix_quintiles[:4] + [0.0] * max(0, 4 - len(vix_quintiles)),
                   dtype=np.float64)
    gvq = np.array([1 if q in good_vix_q else 0 for q in range(5)],
                    dtype=np.int32)
    n_good = len(good_vix_q)

    out_correct = ctypes.c_int(0)
    out_total = ctypes.c_int(0)

    _lib.evaluate_training_window(
        _ptr(wv), _ptr(d), _ptr_int(bull), _ptr_int(bear), _ptr_int(nz),
        _ptr(fwd), _ptr(vix), _ptr(lr), _ptr(px),
        _ptr(vq), _ptr_int(gvq),
        n_good, conv_threshold, allowed_dir, min_agree,
        start, train_end, n_bars,
        ctypes.byref(out_correct), ctypes.byref(out_total),
    )

    return out_correct.value, out_total.value


def compute_conviction_threshold(
    sigs: dict[str, np.ndarray],
    sel_names: list[str],
    sel_weights: np.ndarray,
    tr_s: int,
    train_end: int,
    warmup: int = 100,
) -> float:
    """Compute conviction threshold using the C kernel."""
    if _lib is None:
        from src.wf_kernel import compute_conviction_threshold as _fallback
        return _fallback(sigs, sel_names, sel_weights, tr_s, train_end, warmup)

    start = tr_s + warmup
    n_sigs = len(sel_names)
    n_bars = train_end  # need at least this many

    # Build signal matrix and compute weighted votes
    sig_matrix = np.column_stack(
        [sigs[sn] for sn in sel_names]
    ).astype(np.float64, copy=False)
    if not sig_matrix.flags['C_CONTIGUOUS']:
        sig_matrix = np.ascontiguousarray(sig_matrix)

    weights = np.ascontiguousarray(sel_weights, dtype=np.float64)
    wv = np.zeros(n_bars, dtype=np.float64)
    d = np.zeros(n_bars, dtype=np.float64)
    bull = np.zeros(n_bars, dtype=np.int32)
    bear = np.zeros(n_bars, dtype=np.int32)
    nz = np.zeros(n_bars, dtype=np.int32)

    _lib.compute_weighted_votes(
        _ptr(sig_matrix), _ptr(weights),
        start, train_end, n_sigs, n_bars,
        _ptr(wv), _ptr(d), _ptr_int(bull), _ptr_int(bear), _ptr_int(nz),
    )

    scratch = np.zeros(train_end - start, dtype=np.float64)
    out_count = ctypes.c_int(0)
    result = _lib.compute_conviction_threshold(
        _ptr(wv), start, train_end,
        _ptr(scratch), ctypes.byref(out_count),
    )
    return float(result)
