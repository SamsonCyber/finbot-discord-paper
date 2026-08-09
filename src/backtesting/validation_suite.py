"""
Validation Suite — Selection Bias Tests & Projection Engine Coverage

Two independent validation tests:

1. VWAP+MR Selection Bias Test
   Tests whether the observed IC boost when VWAP and Mean Reversion agree
   (+0.163) is genuine alpha or an artifact of selecting low-volatility,
   mean-reverting subsamples where any signal looks good.

   Method: volatility-quantile-matched bootstrap control. If a random
   subsample with the same vol distribution produces similar IC, the
   "agreement" signal is just regime selection, not information.

2. Projection Engine Coverage Test
   Calibrates the Heston+Jump MC projection engine on a training window,
   then measures whether the stated confidence bands (50%, 95%, 99%)
   actually contain the realized prices at the correct rates.

   A well-calibrated engine has coverage_X ≈ X for all X. Systematic
   under-coverage means the bands are too tight (overconfident);
   over-coverage means they're too wide (wasting capital on hedging).

References:
    - Lo & MacKinlay (1990): "Data-Snooping Biases in Tests of Financial
      Asset Pricing Models" — the canonical work on selection bias in finance
    - Christoffersen (1998): "Evaluating Interval Forecasts" — proper
      coverage testing for probabilistic forecasts
"""

from __future__ import annotations

import os
import json
import logging
import asyncio
import numpy as np
from pathlib import Path
from typing import Dict, Optional
from datetime import datetime, timedelta
from scipy import stats

from .metrics import information_coefficient

log = logging.getLogger("validation-suite")


# ═══════════════════════════════════════════════════════════════════════════
# 1. VWAP + Mean Reversion Selection Bias Test
# ═══════════════════════════════════════════════════════════════════════════

def vwap_mr_selection_bias_test(
    signals_dict: Dict[str, np.ndarray],
    returns: np.ndarray,
    volatilities: np.ndarray,
    n_bootstrap: int = 1000,
) -> Dict:
    """
    Test whether the VWAP+MR agreement IC of +0.163 is due to selection bias.

    The concern: when VWAP and MR agree, it may be because the market is in a
    calm, mean-reverting regime where *any* signal has higher IC — not because
    the agreement itself carries information. If a random subsample matched on
    the same volatility distribution produces comparable IC, then the agreement
    filter is just picking easy regimes, not adding genuine information.

    Args:
        signals_dict: dict with keys 'vwap', 'mean_reversion', 'composite'
                      containing np.arrays of signal values
        returns: np.array of forward returns (same length as signals)
        volatilities: np.array of rolling volatility at each tick
        n_bootstrap: number of bootstrap iterations for the control

    Returns dict:
        - agreement_ic: IC when VWAP and MR agree (the claimed +0.163)
        - regime_matched_ic: mean IC of volatility-matched random subsamples
        - bias_estimate: agreement_ic - regime_matched_ic
        - p_value: fraction of bootstrap controls with IC >= agreement_ic
        - is_biased: True if bias > 0.03 (meaningful selection effect)
        - n_agreement: number of ticks where VWAP+MR agree on direction
        - n_total: total ticks in the dataset
    """
    vwap = signals_dict['vwap']
    mr = signals_dict['mean_reversion']
    composite = signals_dict['composite']

    n_total = len(returns)

    # ── Step 1: Find agreement ticks ─────────────────────────────────
    # Agreement = both signals have the same sign (both bullish or both bearish)
    # Exclude ticks where either signal is near-zero (no opinion)
    vwap_sign = np.sign(vwap)
    mr_sign = np.sign(mr)
    agreement_mask = (vwap_sign == mr_sign) & (np.abs(vwap) > 0.01) & (np.abs(mr) > 0.01)
    n_agreement = int(agreement_mask.sum())

    if n_agreement < 30:
        return {
            'agreement_ic': 0.0,
            'regime_matched_ic': 0.0,
            'bias_estimate': 0.0,
            'p_value': 1.0,
            'is_biased': False,
            'n_agreement': n_agreement,
            'n_total': n_total,
            'error': 'Too few agreement ticks for reliable test',
        }

    # ── Step 2: Compute agreement IC ─────────────────────────────────
    agreement_ic = information_coefficient(
        composite[agreement_mask], returns[agreement_mask]
    )

    # ── Step 3: Volatility-quantile-matched control ──────────────────
    # Bin all ticks into volatility quantiles, then sample from each
    # quantile in the same proportion as the agreement subsample.
    # This ensures the control has the same vol distribution.

    n_quantiles = 10
    vol_quantile_edges = np.percentile(
        volatilities, np.linspace(0, 100, n_quantiles + 1)
    )
    # Assign each tick to a volatility quantile
    tick_quantiles = np.digitize(volatilities, vol_quantile_edges[1:-1])

    # Count how many agreement ticks fall in each quantile
    agreement_quantile_counts = np.bincount(
        tick_quantiles[agreement_mask],
        minlength=n_quantiles,
    )

    # For each quantile, get the indices of ALL ticks in that quantile
    quantile_indices = {}
    for q in range(n_quantiles):
        q_mask = tick_quantiles == q
        quantile_indices[q] = np.where(q_mask)[0]

    # ── Step 4: Bootstrap control IC ─────────────────────────────────
    rng = np.random.default_rng(42)
    control_ics = []

    for _ in range(n_bootstrap):
        # Sample from each quantile to match the agreement distribution
        sampled_indices = []
        for q in range(n_quantiles):
            n_needed = int(agreement_quantile_counts[q])
            available = quantile_indices.get(q, np.array([], dtype=int))
            if n_needed > 0 and len(available) > 0:
                idx = rng.choice(available, size=min(n_needed, len(available)), replace=True)
                sampled_indices.append(idx)

        if not sampled_indices:
            control_ics.append(0.0)
            continue

        control_idx = np.concatenate(sampled_indices)
        if len(control_idx) < 20:
            control_ics.append(0.0)
            continue

        ic = information_coefficient(
            composite[control_idx], returns[control_idx]
        )
        control_ics.append(ic)

    control_ics = np.array(control_ics)
    regime_matched_ic = float(np.mean(control_ics))
    bias_estimate = agreement_ic - regime_matched_ic

    # p-value: fraction of bootstrap controls that reach the agreement IC
    p_value = float(np.mean(control_ics >= agreement_ic))

    return {
        'agreement_ic': round(agreement_ic, 4),
        'regime_matched_ic': round(regime_matched_ic, 4),
        'bias_estimate': round(bias_estimate, 4),
        'p_value': round(p_value, 4),
        'is_biased': bias_estimate < 0.03,  # True if agreement IC is NOT much better than control
        'n_agreement': n_agreement,
        'n_total': n_total,
        'agreement_fraction': round(n_agreement / n_total, 3),
        'control_ic_std': round(float(np.std(control_ics)), 4),
        'control_ic_p95': round(float(np.percentile(control_ics, 95)), 4),
        'interpretation': _interpret_bias_result(agreement_ic, regime_matched_ic, bias_estimate, p_value),
    }


def _interpret_bias_result(
    agreement_ic: float, regime_matched_ic: float,
    bias: float, p_value: float,
) -> str:
    """Human-readable interpretation of the bias test."""
    if p_value > 0.05:
        return (
            f"NOT significant (p={p_value:.3f}). The agreement IC of {agreement_ic:.3f} "
            f"is within the range of volatility-matched random subsamples "
            f"(control mean={regime_matched_ic:.3f}). The VWAP+MR agreement "
            f"effect is likely explained by regime selection, not genuine "
            f"signal interaction."
        )
    if bias < 0.03:
        return (
            f"Marginal (p={p_value:.3f}, bias={bias:.3f}). Statistically significant "
            f"but the IC improvement over regime-matched control is small. "
            f"Most of the agreement IC ({agreement_ic:.3f}) comes from regime "
            f"selection (control={regime_matched_ic:.3f}), with only {bias:.3f} "
            f"attributable to signal interaction."
        )
    return (
        f"GENUINE signal (p={p_value:.3f}, bias={bias:.3f}). The agreement IC of "
        f"{agreement_ic:.3f} significantly exceeds the regime-matched control "
        f"({regime_matched_ic:.3f}). After accounting for volatility regime "
        f"selection, VWAP+MR agreement still adds {bias:.3f} IC — this is "
        f"real predictive information."
    )


# ═══════════════════════════════════════════════════════════════════════════
# 2. Projection Engine Coverage Test
# ═══════════════════════════════════════════════════════════════════════════

def projection_coverage_test(
    symbol: str = 'AAPL',
    cal_start: str = '2026-02-01',
    cal_end: str = '2026-02-28',
    test_start: str = '2026-03-01',
    test_end: str = '2026-03-20',
) -> Dict:
    """
    Calibrate projection engine on cal_period, test coverage on test_period.

    Fetches daily closes via yfinance, calibrates Heston parameters on the
    calibration window using method of moments (same approach as
    src.models.projection_engine), then for each test day runs MC projections
    from the previous close and checks whether the actual close falls within
    the projected percentile bands.

    A well-calibrated model has:
        - ~50% of observations within the 25th-75th percentile band
        - ~95% within the 2.5th-97.5th band
        - ~99% within the 0.5th-99.5th band

    Returns dict:
        - coverage_50: fraction of test prices within 50% cone
        - coverage_95: fraction within 95% cone
        - coverage_99: fraction within 99% cone
        - expected_coverage: [0.50, 0.95, 0.99]
        - miscalibration: abs(actual - expected) for each level
        - n_test_points: number of test observations
        - interpretation: str describing calibration quality
    """
    # Fetch data
    cal_closes = _fetch_daily_closes(symbol, cal_start, cal_end)
    test_closes = _fetch_daily_closes(symbol, test_start, test_end)

    if cal_closes is None or len(cal_closes) < 20:
        return {'error': f'Insufficient calibration data for {symbol} ({cal_start} to {cal_end})'}
    if test_closes is None or len(test_closes) < 5:
        return {'error': f'Insufficient test data for {symbol} ({test_start} to {test_end})'}

    # Calibrate on calibration window
    cal_returns = np.diff(np.log(cal_closes))
    heston_params = _calibrate_heston_for_coverage(cal_returns)
    jump_params = _calibrate_jumps_for_coverage(cal_returns)
    drift = float(np.mean(cal_returns))

    # For each test day, project 1-day ahead from previous close
    n_test = len(test_closes) - 1  # need pairs (prev_close, actual_close)
    within_50 = 0
    within_95 = 0
    within_99 = 0
    details = []

    for i in range(n_test):
        prev_close = test_closes[i]
        actual_close = test_closes[i + 1]

        # Run MC projection: 1-day horizon
        bands = _project_one_day(
            S0=prev_close,
            mu=drift,
            heston=heston_params,
            jumps=jump_params,
            num_paths=10000,
        )

        # Check coverage at each level
        in_50 = bands['p25'] <= actual_close <= bands['p75']
        in_95 = bands['p025'] <= actual_close <= bands['p975']
        in_99 = bands['p005'] <= actual_close <= bands['p995']

        within_50 += int(in_50)
        within_95 += int(in_95)
        within_99 += int(in_99)

        details.append({
            'date_idx': i + 1,
            'prev_close': round(prev_close, 2),
            'actual_close': round(actual_close, 2),
            'p025': round(bands['p025'], 2),
            'p25': round(bands['p25'], 2),
            'p50': round(bands['p50'], 2),
            'p75': round(bands['p75'], 2),
            'p975': round(bands['p975'], 2),
            'in_50': in_50,
            'in_95': in_95,
            'in_99': in_99,
        })

    coverage_50 = within_50 / n_test if n_test > 0 else 0.0
    coverage_95 = within_95 / n_test if n_test > 0 else 0.0
    coverage_99 = within_99 / n_test if n_test > 0 else 0.0

    expected = [0.50, 0.95, 0.99]
    actual = [coverage_50, coverage_95, coverage_99]
    miscalibration = [abs(a - e) for a, e in zip(actual, expected)]

    return {
        'symbol': symbol,
        'calibration_period': f'{cal_start} to {cal_end}',
        'test_period': f'{test_start} to {test_end}',
        'coverage_50': round(coverage_50, 3),
        'coverage_95': round(coverage_95, 3),
        'coverage_99': round(coverage_99, 3),
        'expected_coverage': expected,
        'miscalibration': [round(m, 3) for m in miscalibration],
        'n_test_points': n_test,
        'n_calibration_points': len(cal_closes),
        'heston_params': {k: round(v, 6) if isinstance(v, float) else v
                          for k, v in heston_params.items()},
        'jump_params': {k: round(v, 6) for k, v in jump_params.items()},
        'details': details,
        'interpretation': _interpret_coverage(coverage_50, coverage_95, coverage_99, n_test),
    }


# ─── Internal helpers ─────────────────────────────────────────────────────

def _fetch_daily_closes(symbol: str, start: str, end: str) -> Optional[np.ndarray]:
    """Fetch daily closing prices via yfinance (matches projection_engine pattern)."""
    try:
        import yfinance as yf
        stock = yf.Ticker(symbol)
        hist = stock.history(start=start, end=end)
        if hist.empty or len(hist) < 2:
            return None
        return hist['Close'].values.astype(float)
    except Exception as e:
        log.error("Failed to fetch %s %s-%s: %s", symbol, start, end, e)
        return None


def _calibrate_heston_for_coverage(returns: np.ndarray) -> Dict:
    """
    Calibrate Heston parameters from log returns via method of moments.

    Mirrors the approach in src.models.projection_engine._calibrate_heston
    but operates on a standalone returns array without needing implied vol
    or regime detection (those are calibration-window features).
    """
    hist_vol = float(np.std(returns) * np.sqrt(252))
    v0 = hist_vol ** 2

    # Rolling realized variance
    window = min(30, len(returns) // 4)
    window = max(window, 5)
    n_windows = len(returns) // window

    if n_windows < 3:
        return {
            'kappa': 1.5, 'theta': v0, 'sigma': 0.3,
            'rho': -0.65, 'v0': v0, 'feller_satisfied': True,
        }

    realized_vars = np.array([
        np.var(returns[i * window:(i + 1) * window]) * 252
        for i in range(n_windows)
    ])

    theta = float(np.mean(realized_vars))
    dt_window = window / 252

    # AR(1) for kappa
    if n_windows > 2:
        y = realized_vars[1:]
        x = realized_vars[:-1]
        cov = np.mean((x - np.mean(x)) * (y - np.mean(y)))
        var = np.var(x)
        phi = cov / var if var > 1e-12 else 0.5
        phi = np.clip(phi, -0.99, 0.99)
        kappa = max((1 - phi) / dt_window, 0.01)
        kappa = min(kappa, 10.0)
    else:
        kappa = 1.5

    # Vol-of-vol
    if n_windows > 2:
        innovations = np.diff(realized_vars) - kappa * (theta - realized_vars[:-1]) * dt_window
        sigma = float(np.std(innovations) / max(np.sqrt(np.mean(realized_vars)), 0.001))
        sigma = np.clip(sigma, 0.05, 2.0)
    else:
        sigma = 0.3

    # Leverage correlation
    daily_var_proxy = returns ** 2 * 252
    if len(daily_var_proxy) > 40:
        rho = float(np.corrcoef(
            returns[:-20],
            np.convolve(daily_var_proxy, np.ones(20) / 20, mode='valid')[:len(returns) - 20]
        )[0, 1])
        rho = np.clip(rho, -0.95, 0.0)
        if np.isnan(rho):
            rho = -0.65
    else:
        rho = -0.65

    feller = 2 * kappa * theta > sigma ** 2

    return {
        'kappa': float(kappa),
        'theta': float(theta),
        'sigma': float(sigma),
        'rho': float(rho),
        'v0': float(v0),
        'feller_satisfied': bool(feller),
    }


def _calibrate_jumps_for_coverage(returns: np.ndarray) -> Dict:
    """Calibrate Merton jump parameters (mirrors projection_engine._calibrate_jumps)."""
    std = np.std(returns)
    mean = np.mean(returns)
    threshold = 3.0 * std
    jump_mask = np.abs(returns - mean) > threshold
    jump_returns = returns[jump_mask]
    years = len(returns) / 252

    if len(jump_returns) < 2:
        return {'lambda': 0.1, 'mu_J': -0.03, 'sigma_J': 0.05, 'k': -0.0296}

    lam = float(len(jump_returns) / max(years, 0.25))
    lam = np.clip(lam, 0.05, 10.0)
    mu_J = float(np.mean(jump_returns))
    sigma_J = float(max(np.std(jump_returns), 0.01))
    k = float(np.exp(mu_J + 0.5 * sigma_J ** 2) - 1)

    return {'lambda': float(lam), 'mu_J': float(mu_J), 'sigma_J': float(sigma_J), 'k': float(k)}


def _project_one_day(
    S0: float,
    mu: float,
    heston: Dict,
    jumps: Dict,
    num_paths: int = 10000,
) -> Dict:
    """
    Run Heston-QE MC for a 1-day projection and return percentile bands.

    Uses the same QE discretization as projection_engine._run_heston_qe_mc
    but returns only the band edges needed for coverage testing.
    """
    dt = 1.0 / 252
    kappa = heston['kappa']
    theta = heston['theta']
    sigma = heston['sigma']
    rho = heston['rho']
    v0 = heston['v0']

    lam = jumps['lambda']
    mu_J = jumps['mu_J']
    sigma_J = jumps['sigma_J']
    k = jumps['k']

    rng = np.random.default_rng()
    PSI_CRIT = 1.5

    # For 1-day projection, single step
    v = np.full(num_paths, v0)

    # QE variance step
    exp_kdt = np.exp(-kappa * dt)
    m = theta + (v - theta) * exp_kdt
    s2 = (v * sigma ** 2 * exp_kdt * (1 - exp_kdt) / max(kappa, 0.001)
          + theta * sigma ** 2 * (1 - exp_kdt) ** 2 / max(2 * kappa, 0.001))
    s2 = np.maximum(s2, 1e-12)

    psi = s2 / np.maximum(m ** 2, 1e-12)
    v_new = np.empty(num_paths)
    U = rng.uniform(0, 1, num_paths)

    # Quadratic scheme
    mask_q = psi <= PSI_CRIT
    if np.any(mask_q):
        b2 = 2.0 / np.maximum(psi[mask_q], 1e-8) - 1.0 + np.sqrt(
            np.maximum(2.0 / np.maximum(psi[mask_q], 1e-8) * (2.0 / np.maximum(psi[mask_q], 1e-8) - 1.0), 0)
        )
        b = np.sqrt(np.maximum(b2, 0))
        a = m[mask_q] / (1.0 + b2)
        Zv = stats.norm.ppf(np.clip(U[mask_q], 1e-8, 1 - 1e-8))
        v_new[mask_q] = a * (b + Zv) ** 2

    # Exponential scheme
    mask_e = ~mask_q
    if np.any(mask_e):
        p = (psi[mask_e] - 1) / (psi[mask_e] + 1)
        p = np.clip(p, 0, 0.999)
        beta = (1.0 - p) / np.maximum(m[mask_e], 1e-12)
        v_new[mask_e] = np.where(
            U[mask_e] <= p,
            0.0,
            np.log(np.maximum((1 - p) / np.maximum(1 - U[mask_e], 1e-12), 1e-12)) / np.maximum(beta, 1e-12)
        )

    v_new = np.maximum(v_new, 0.0)

    # Price step
    Z_indep = rng.standard_normal(num_paths)
    Zv_full = np.zeros(num_paths)
    if np.any(mask_q):
        Zv_full[mask_q] = stats.norm.ppf(np.clip(U[mask_q], 1e-8, 1 - 1e-8))

    W_S = rho * Zv_full + np.sqrt(max(1 - rho ** 2, 0)) * Z_indep
    drift = (mu - 0.5 * v - lam * k) * dt
    diffusion = np.sqrt(np.maximum(v, 0)) * np.sqrt(dt) * W_S

    # Jumps
    N_jumps = rng.poisson(lam * dt, num_paths)
    jump_component = np.zeros(num_paths)
    has_jump = N_jumps > 0
    if np.any(has_jump):
        jump_component[has_jump] = (
            mu_J * N_jumps[has_jump]
            + sigma_J * np.sqrt(N_jumps[has_jump].astype(float)) * rng.standard_normal(np.sum(has_jump))
        )

    log_S = np.log(S0) + drift + diffusion + jump_component
    S_final = np.exp(log_S)

    return {
        'p005': float(np.percentile(S_final, 0.5)),
        'p025': float(np.percentile(S_final, 2.5)),
        'p25': float(np.percentile(S_final, 25)),
        'p50': float(np.percentile(S_final, 50)),
        'p75': float(np.percentile(S_final, 75)),
        'p975': float(np.percentile(S_final, 97.5)),
        'p995': float(np.percentile(S_final, 99.5)),
    }


def _interpret_coverage(
    cov_50: float, cov_95: float, cov_99: float, n: int,
) -> str:
    """Human-readable interpretation of coverage test results."""
    if n < 10:
        return (
            f"Only {n} test points — insufficient for reliable coverage assessment. "
            f"Need at least 20 days for meaningful results."
        )

    issues = []

    # 50% band
    if cov_50 < 0.35:
        issues.append(f"50% band severe under-coverage ({cov_50:.0%} vs 50% expected) — bands too narrow")
    elif cov_50 < 0.42:
        issues.append(f"50% band under-coverage ({cov_50:.0%} vs 50%) — slightly overconfident")
    elif cov_50 > 0.65:
        issues.append(f"50% band over-coverage ({cov_50:.0%} vs 50%) — bands too wide")

    # 95% band
    if cov_95 < 0.85:
        issues.append(f"95% band under-coverage ({cov_95:.0%} vs 95%) — tail risk underestimated")
    elif cov_95 < 0.90:
        issues.append(f"95% band mild under-coverage ({cov_95:.0%} vs 95%)")

    # 99% band
    if cov_99 < 0.93:
        issues.append(f"99% band under-coverage ({cov_99:.0%} vs 99%) — extreme tail risk underestimated")

    if not issues:
        return (
            f"Well-calibrated. Coverage rates (50%={cov_50:.0%}, 95%={cov_95:.0%}, "
            f"99%={cov_99:.0%}) are within acceptable tolerance of expected values "
            f"given {n} test points."
        )

    return "Calibration issues detected: " + "; ".join(issues) + "."


# ═══════════════════════════════════════════════════════════════════════════
# Convenience runners
# ═══════════════════════════════════════════════════════════════════════════

def run_bias_test_from_backtest(backtest_data_path: str, n_bootstrap: int = 1000) -> Dict:
    """
    Run VWAP+MR selection bias test from saved backtest signal recordings.

    Args:
        backtest_data_path: path to a JSON file with signal arrays
                            (keys: 'vwap', 'mean_reversion', 'composite',
                             'returns', 'volatilities')
        n_bootstrap: number of bootstrap iterations

    Returns: bias test result dict
    """
    with open(backtest_data_path, 'r') as f:
        data = json.load(f)

    signals_dict = {
        'vwap': np.array(data['vwap']),
        'mean_reversion': np.array(data['mean_reversion']),
        'composite': np.array(data['composite']),
    }
    returns = np.array(data['returns'])
    volatilities = np.array(data['volatilities'])

    return vwap_mr_selection_bias_test(signals_dict, returns, volatilities, n_bootstrap)


def run_projection_coverage(
    symbol: str = 'AAPL',
    cal_start: str = '2026-02-01',
    cal_end: str = '2026-02-28',
    test_start: str = '2026-03-01',
    test_end: str = '2026-03-20',
) -> Dict:
    """Convenience wrapper for projection_coverage_test."""
    return projection_coverage_test(symbol, cal_start, cal_end, test_start, test_end)


if __name__ == '__main__':
    import sys

    print("=" * 70)
    print("VALIDATION SUITE")
    print("=" * 70)

    # ── Demo: VWAP+MR bias test with synthetic data ──────────────────
    print("\n--- VWAP+MR Selection Bias Test (synthetic demo) ---")
    rng = np.random.default_rng(42)
    n = 5000

    # Simulate: in low-vol regimes, signals are slightly predictive
    volatilities = np.abs(rng.standard_normal(n)) * 0.02 + 0.01
    returns = rng.standard_normal(n) * volatilities

    # VWAP and MR signals: weakly correlated with returns, stronger in low-vol
    noise = rng.standard_normal(n)
    vwap_sig = 0.05 * returns / volatilities + 0.95 * noise
    mr_sig = 0.04 * returns / volatilities + 0.96 * rng.standard_normal(n)
    composite = (vwap_sig + mr_sig) / 2

    signals = {'vwap': vwap_sig, 'mean_reversion': mr_sig, 'composite': composite}
    result = vwap_mr_selection_bias_test(signals, returns, volatilities, n_bootstrap=500)

    for k, v in result.items():
        if k != 'interpretation':
            print(f"  {k}: {v}")
    print(f"\n  Interpretation: {result['interpretation']}")

    # ── Projection coverage test ─────────────────────────────────────
    if '--projection' in sys.argv:
        print("\n--- Projection Engine Coverage Test ---")
        symbol = sys.argv[sys.argv.index('--projection') + 1] if len(sys.argv) > sys.argv.index('--projection') + 1 else 'AAPL'
        result = projection_coverage_test(symbol=symbol)
        for k, v in result.items():
            if k not in ('details', 'interpretation'):
                print(f"  {k}: {v}")
        print(f"\n  Interpretation: {result.get('interpretation', 'N/A')}")

    print("\nDone.")
