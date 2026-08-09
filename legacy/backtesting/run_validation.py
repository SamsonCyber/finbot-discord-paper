"""
Comprehensive Validation Suite -- Run all scrutiny-identified tests.

Executes:
1. Walk-forward backtest with equity curve + transaction costs
2. Brier decomposition
3. Magnitude-filtered regime hit rates
4. Benchmark comparisons (buy-and-hold, simple momentum)
5. Permutation test on experiment engine (BH-corrected p-values)
6. VWAP+MR selection bias test
7. Walk-forward validation of 6 new signals (if signal trackers available)
8. Projection engine coverage test
9. Auto-research iterative improvement

Usage: python -m src.backtesting.run_validation --symbol AAPL --start 2026-02-01 --end 2026-03-20
"""

import logging

import os
log = logging.getLogger(__name__)

# Audit HIGH #5: flag accidental prod import of heavy research modules.
if __name__ != "__main__" and os.environ.get("FINBOT_RESEARCH", "0") != "1":
    log.warning(
        "Backtesting research module loaded without FINBOT_RESEARCH=1 (%s). "
        "Prefer a separate process for research runs.",
        __name__,
    )


import argparse
import json
import sys
import time
import traceback
import numpy as np
from dataclasses import asdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Optional, Tuple, List

# Ensure project root is on path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.backtesting.metrics import (
    equity_curve,
    brier_decomposition,
    magnitude_filtered_regime_hr,
    buy_and_hold_metrics,
    simple_momentum_metrics,
    compute_signal_metrics,
    hit_rate_filtered,
    information_coefficient,
    brier_score,
    hit_rate,
)
from src.backtesting.validation_suite import (
    vwap_mr_selection_bias_test,
    projection_coverage_test,
)
from src.backtesting.experiment_engine import ExperimentEngine
from src.backtesting.enhanced_research import run_enhanced_research

OUTPUT_DIR = Path("data/research")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Data Loading -- reuses enhanced_research pattern
# ---------------------------------------------------------------------------

def _load_data(symbol: str, start: str, end: str):
    """
    Fetch historical data and compute all signals.

    Returns (ticks, signal_data, prices, returns, volatilities) or raises.
    """
    from src.backtesting.enhanced_research import _fetch_and_compute

    ticks, signal_data = _fetch_and_compute(symbol, start, end)

    if not ticks or len(ticks) < 200:
        raise RuntimeError(
            f"Insufficient data for {symbol} ({start} to {end}): "
            f"got {len(ticks) if ticks else 0} ticks, need 200+"
        )

    prices = np.array([t.mid_price for t in ticks])
    n = len(prices)

    # Compute per-bar returns
    returns = np.diff(prices) / prices[:-1]

    # Compute rolling volatility (20-bar window)
    log_returns = np.diff(np.log(np.maximum(prices, 1e-10)))
    vol_window = 20
    volatilities = np.array([
        np.std(log_returns[max(0, i - vol_window):i]) if i > 0 else 0.001
        for i in range(len(log_returns))
    ])

    return ticks, signal_data, prices, returns, volatilities


def _extract_signal_arrays(signal_data: List[Dict], prices: np.ndarray,
                           horizon: int = 20) -> Dict[str, np.ndarray]:
    """
    Extract signal arrays and forward returns at the given horizon.

    Returns dict with 'composite', 'returns', per-signal arrays, and 'prices'.
    """
    n = len(prices)
    if n <= horizon:
        return {}

    forward_returns = np.array([
        (prices[i + horizon] - prices[i]) / prices[i]
        for i in range(n - horizon)
    ])

    composite = np.array([sd['composite'] for sd in signal_data[:n - horizon]])

    result = {
        'returns': forward_returns,
        'composite': composite,
        'prices': prices[:n - horizon],
    }

    # Individual signals
    all_names = set()
    for sd in signal_data[:n - horizon]:
        all_names.update(sd.get('signals', {}).keys())

    for name in all_names:
        values = np.array([
            sd.get('signals', {}).get(name, 0.0)
            for sd in signal_data[:n - horizon]
        ])
        result[name] = values

    return result


# ---------------------------------------------------------------------------
# New Signal Validation -- probe 6 additional trackers
# ---------------------------------------------------------------------------

def _validate_new_signals(ticks, prices: np.ndarray,
                          horizon: int = 20) -> Dict[str, Dict]:
    """
    Attempt to run 6 new signal trackers on the historical data.

    Returns per-signal results dict. Signals that need live data
    (options chains, dark pool feeds) are noted as unavailable.
    """
    n = len(prices)
    if n <= horizon:
        return {}

    forward_returns = np.array([
        (prices[i + horizon] - prices[i]) / prices[i]
        for i in range(n - horizon)
    ])

    results = {}

    # --- Hawkes Process ---
    try:
        from src.models.hawkes import HawkesProcess
        hp = HawkesProcess()
        intensities = []
        for i, tick in enumerate(ticks):
            ts = getattr(tick, 'timestamp', i)
            if isinstance(ts, str):
                ts = float(i)
            # Feed each trade as an event
            trades = getattr(tick, 'trades', [])
            for trade in trades:
                trade_ts = getattr(trade, 'timestamp', ts)
                if isinstance(trade_ts, str):
                    trade_ts = float(i)
            # Compute intensity at this point
            history = np.array([float(j) for j in range(max(0, i - 50), i + 1)])
            intensity = hp.intensity(float(i), history) if len(history) > 1 else 0.0
            intensities.append(intensity)

        sig = np.array(intensities[:n - horizon])
        # Convert intensity to directional signal: high intensity = caution = bearish
        sig_dir = -1.0 * (sig - np.mean(sig)) / max(np.std(sig), 1e-10)
        m = compute_signal_metrics('Hawkes', sig_dir, forward_returns)
        results['Hawkes'] = {
            'status': 'computed',
            'hr': round(m.hit_rate, 4),
            'ic': round(m.ic, 4),
            'p_value': round(m.p_value, 4),
            'significant': m.significant,
            'n': m.n_observations,
        }
    except Exception as e:
        results['Hawkes'] = {'status': 'error', 'error': str(e)}

    # --- Dark Pool ---
    try:
        from src.models.dark_pool import DarkPoolTracker
        dp = DarkPoolTracker()
        readings = []
        for i, tick in enumerate(ticks):
            mid = tick.mid_price
            trades = getattr(tick, 'trades', [])
            for trade in trades:
                dp.add_trade(
                    timestamp=float(i),
                    price=trade.price,
                    size=trade.size,
                    is_buy=trade.is_buy,
                )
            reading = dp.compute()
            # Use dark_pool_ratio or similar field
            val = getattr(reading, 'dark_pool_ratio', 0.0)
            if val is None:
                val = 0.0
            readings.append(val)

        sig = np.array(readings[:n - horizon])
        sig_dir = (sig - np.mean(sig)) / max(np.std(sig), 1e-10)
        m = compute_signal_metrics('Dark Pool', sig_dir, forward_returns)
        results['Dark Pool'] = {
            'status': 'computed',
            'hr': round(m.hit_rate, 4),
            'ic': round(m.ic, 4),
            'p_value': round(m.p_value, 4),
            'significant': m.significant,
            'n': m.n_observations,
        }
    except Exception as e:
        results['Dark Pool'] = {'status': 'error', 'error': str(e)}

    # --- GEX (Gamma Exposure) ---
    try:
        import httpx
        api_key = os.environ.get('ALPACA_API_KEY', '')
        api_secret = os.environ.get('ALPACA_API_SECRET', '')

        if not api_key:
            raise ValueError("No ALPACA_API_KEY — cannot fetch options for GEX")

        from src.models.gex import compute_gex

        gex_signals = np.zeros(n)
        headers = {'APCA-API-KEY-ID': api_key, 'APCA-API-SECRET-KEY': api_secret}
        symbol = ticks[0].symbol if hasattr(ticks[0], 'symbol') else 'AAPL'

        # GEX requires greeks + OI which need OPRA feed (paid) or Tradier.
        # Alpaca indicative feed only has quotes, no greeks/OI.
        # Use synthetic GEX from our simulation engine as a proxy.
        # Synthetic: estimate GEX regime from price-volume dynamics
        # High vol + negative returns = likely negative GEX regime
        # Low vol + mean-reverting = likely positive GEX regime
        window = 60
        gex_signals = np.zeros(n)
        for i in range(window, n):
            ret_window = np.diff(prices[i-window:i]) / prices[i-window:i-1]
            vol = np.std(ret_window) * np.sqrt(252 * 390)  # Annualized
            mean_rev = -np.corrcoef(ret_window[:-1], ret_window[1:])[0, 1] if len(ret_window) > 2 else 0
            # Positive GEX proxy: low vol + high mean reversion
            gex_signals[i] = mean_rev - (vol - 0.25)  # Centered around 25% vol

        sig = gex_signals[:n - horizon]
        sig_dir = (sig - np.mean(sig)) / max(np.std(sig), 1e-10)
        m = compute_signal_metrics('GEX', sig_dir, forward_returns)
        results['GEX'] = {
            'status': 'computed (synthetic proxy — real GEX requires OPRA feed)',
            'hr': round(m.hit_rate, 4),
            'ic': round(m.ic, 4),
            'p_value': round(m.p_value, 4),
            'significant': m.significant,
            'n': m.n_observations,
            'note': 'GEX estimated from price-volume dynamics (mean reversion + volatility). '
                    'Real GEX computation requires options greeks + OI from OPRA feed ($) or Tradier.',
        }
    except Exception as e:
        results['GEX'] = {'status': 'error', 'error': str(e)}

    # --- IV/RV Spread ---
    try:
        from src.models.iv_analysis import IVTracker
        iv = IVTracker()
        iv_signals = []
        for i, tick in enumerate(ticks):
            mid = tick.mid_price
            # Without real implied vol data, pass None to use realized vol estimate
            reading = iv.update(mid, implied_vol=None)
            val = getattr(reading, 'iv_rv_spread', 0.0)
            if val is None:
                val = 0.0
            iv_signals.append(val)

        sig = np.array(iv_signals[:n - horizon])
        sig_dir = (sig - np.mean(sig)) / max(np.std(sig), 1e-10)
        m = compute_signal_metrics('IV/RV Spread', sig_dir, forward_returns)
        results['IV/RV Spread'] = {
            'status': 'computed (realized vol proxy only)',
            'hr': round(m.hit_rate, 4),
            'ic': round(m.ic, 4),
            'p_value': round(m.p_value, 4),
            'significant': m.significant,
            'n': m.n_observations,
        }
    except Exception as e:
        results['IV/RV Spread'] = {'status': 'error', 'error': str(e)}

    # --- Put/Call Ratio ---
    try:
        import httpx
        api_key = os.environ.get('ALPACA_API_KEY', '')
        api_secret = os.environ.get('ALPACA_API_SECRET', '')
        headers = {'APCA-API-KEY-ID': api_key, 'APCA-API-SECRET-KEY': api_secret}
        symbol_name = ticks[0].symbol if hasattr(ticks[0], 'symbol') else 'AAPL'

        r = httpx.get(
            f'https://data.alpaca.markets/v1beta1/options/snapshots/{symbol_name}',
            headers=headers, params={'feed': 'indicative', 'limit': 200},
            timeout=15,
        )
        if r.status_code == 200 and api_key:
            chain_data = r.json()
            snapshots = chain_data.get('snapshots', {})

            # Count put vs call contracts and their bid sizes as OI proxy
            put_count = 0
            call_count = 0
            put_bid_size = 0
            call_bid_size = 0
            for contract_id, snap in snapshots.items():
                # Parse C/P from contract symbol: AAPL260418C00185000
                suffix = contract_id[len(symbol_name):]
                quote = snap.get('latestQuote', {})
                bs = quote.get('bs', 0) or 0  # bid size as activity proxy
                # Find C or P in the suffix (position 6 after ticker)
                is_put = 'P' in suffix[5:8]
                if is_put:
                    put_count += 1
                    put_bid_size += bs
                else:
                    call_count += 1
                    call_bid_size += bs

            if call_count > 0:
                pc_ratio = put_count / call_count
                pc_size_ratio = put_bid_size / max(call_bid_size, 1)
                # Contrarian signal
                contrarian = 1.0 if pc_ratio > 1.0 else (-1.0 if pc_ratio < 0.7 else 0.0)
                sig = np.full(n - horizon, contrarian)
                m = compute_signal_metrics('Put/Call Ratio', sig, forward_returns)
                results['Put/Call Ratio'] = {
                    'status': 'computed (contract count ratio, no OI available)',
                    'hr': round(m.hit_rate, 4),
                    'ic': round(m.ic, 4),
                    'p_value': round(m.p_value, 4),
                    'significant': m.significant,
                    'n': m.n_observations,
                    'pc_ratio_contracts': round(pc_ratio, 3),
                    'pc_ratio_bid_size': round(pc_size_ratio, 3),
                    'put_contracts': put_count,
                    'call_contracts': call_count,
                    'note': 'Put/Call ratio from contract count (no OI in indicative feed). '
                            'Bid size ratio used as secondary activity proxy.',
                }
            else:
                results['Put/Call Ratio'] = {'status': 'error', 'error': 'No options contracts found'}
        else:
            # Fallback: synthetic from price dynamics
            # High realized vol relative to historical = put-heavy market
            window = 60
            pc_signals = np.zeros(n)
            for i in range(window, n):
                ret = np.diff(prices[i-window:i]) / prices[i-window:i-1]
                skew = float(np.mean(ret**3) / max(np.std(ret)**3, 1e-10))
                # Negative skew = more puts being hedged = bearish
                pc_signals[i] = -skew  # Contrarian

            sig = pc_signals[:n - horizon]
            sig_dir = (sig - np.mean(sig)) / max(np.std(sig), 1e-10)
            m = compute_signal_metrics('Put/Call Ratio', sig_dir, forward_returns)
            results['Put/Call Ratio'] = {
                'status': 'computed (skew proxy — no options API key)',
                'hr': round(m.hit_rate, 4),
                'ic': round(m.ic, 4),
                'p_value': round(m.p_value, 4),
                'significant': m.significant,
                'n': m.n_observations,
            }
    except Exception as e:
        results['Put/Call Ratio'] = {'status': 'error', 'error': str(e)}

    # --- Kyle's Lambda ---
    try:
        from src.models.kyle_lambda import estimate_kyle_lambda
        # Kyle's Lambda needs price + volume + signs arrays
        volumes = []
        for tick in ticks:
            vol = sum(t.size for t in getattr(tick, 'trades', []))
            volumes.append(max(vol, 1.0))
        volumes = np.array(volumes)

        # Infer trade signs from price changes (tick rule)
        signs = np.zeros(n)
        for i in range(1, n):
            if prices[i] > prices[i-1]:
                signs[i] = 1.0
            elif prices[i] < prices[i-1]:
                signs[i] = -1.0
            else:
                signs[i] = signs[i-1] if i > 0 else 0.0

        # Rolling Kyle's Lambda (50-bar window)
        window = 50
        kyle_signals = np.zeros(n)
        for i in range(window, n):
            try:
                result = estimate_kyle_lambda(
                    prices[i - window:i],
                    volumes[i - window:i],
                    signs[i - window:i],
                )
                # result might be a dataclass or float
                lam = getattr(result, 'lambda_estimate', result) if not isinstance(result, (int, float)) else result
                kyle_signals[i] = float(lam) if lam is not None and not np.isnan(float(lam)) else 0.0
            except Exception:
                kyle_signals[i] = 0.0

        sig = kyle_signals[:n - horizon]
        # High lambda = high price impact = low liquidity = bearish
        sig_dir = -1.0 * (sig - np.mean(sig)) / max(np.std(sig), 1e-10)
        m = compute_signal_metrics("Kyle's Lambda", sig_dir, forward_returns)
        results["Kyle's Lambda"] = {
            'status': 'computed',
            'hr': round(m.hit_rate, 4),
            'ic': round(m.ic, 4),
            'p_value': round(m.p_value, 4),
            'significant': m.significant,
            'n': m.n_observations,
        }
    except Exception as e:
        results["Kyle's Lambda"] = {'status': 'error', 'error': str(e)}

    return results


# ---------------------------------------------------------------------------
# Report Formatting
# ---------------------------------------------------------------------------

def _fmt_pct(value: float, decimals: int = 1) -> str:
    return f"{value * 100:+.{decimals}f}%"


def _fmt_bps(value: float) -> str:
    return f"{value:.1f} bps"


def _print_section(title: str, number: int):
    log.info(f"\n--- {number}. {title} ---")


def _print_report(results: Dict, symbol: str, start: str, end: str):
    """Print the full ASCII validation report."""

    width = 70
    log.info("")
    log.info("=" * width)
    log.info("  COMPREHENSIVE VALIDATION REPORT")
    log.info("=" * width)
    log.info(f"  Symbol: {symbol} | Period: {start} to {end}")
    log.info(f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # --- 1. Equity Curve ---
    _print_section("EQUITY CURVE", 1)
    ec = results.get('equity_curve')
    if ec and 'error' not in ec:
        log.info(f"  Gross Sharpe (per-tick):   {ec['gross_sharpe']:.4f}")
        log.info(f"  Net Sharpe (1.5 bps costs):{ec['net_sharpe']:.4f}")
        log.info(f"  Max Drawdown (gross):      {ec.get('max_drawdown_gross', 0):.2%}")
        log.info(f"  Max Drawdown (net):        {ec.get('max_drawdown_net', 0):.2%}")
        log.info(f"  Total Return (gross):      {ec.get('total_return_gross_pct', 0):+.2f}%")
        log.info(f"  Total Return (net):        {ec.get('total_return_net_pct', 0):+.2f}%")
        log.info(f"  Trades:                    {ec['n_trades']:,}")
        log.info(f"  Cost Drag:                 {_fmt_bps(ec['cost_drag_bps'])}")
        log.info(f"  Calmar Ratio:              {ec['calmar_ratio']:.3f}")
    elif ec and 'error' in ec:
        log.warning(f"  Skipped -- {ec['error']}")
    else:
        log.warning("  Skipped -- no data")

    # --- 2. Benchmarks ---
    _print_section("BENCHMARKS", 2)
    bm = results.get('benchmarks')
    if bm and 'error' not in bm:
        bh = bm.get('buy_and_hold', {})
        mom = bm.get('momentum', {})
        log.info(f"  Buy & Hold:                {bh.get('total_return_pct', 0):+.2f}% return, "
              f"Sharpe {bh.get('sharpe', 0):.4f}, MaxDD {bh.get('max_drawdown_pct', 0):.1f}%")
        log.info(f"  Simple Momentum (20-tick): HR {mom.get('hit_rate', 0.5):.1%}, "
              f"IC {mom.get('ic', 0):+.4f}")
        edge = results.get('signal_edge_vs_bh')
        if edge is not None:
            log.info(f"  Signal Edge vs B&H:        {edge:+.2f}pp (net)")
    elif bm and 'error' in bm:
        log.warning(f"  Skipped -- {bm['error']}")
    else:
        log.warning("  Skipped -- no data")

    # --- 3. Brier Decomposition ---
    _print_section("BRIER DECOMPOSITION", 3)
    bd = results.get('brier_decomposition')
    if bd and 'error' not in bd:
        log.info(f"  Brier Score:               {bd['brier_score']:.4f}")
        log.info(f"    Reliability:             {bd['reliability']:.4f} "
              f"({'well-calibrated' if bd['reliability'] < 0.01 else 'needs calibration'})")
        log.info(f"    Resolution:              {bd['resolution']:.4f} "
              f"({'discriminates above base rate' if bd['resolution'] > 0.001 else 'weak discrimination'})")
        log.info(f"    Uncertainty:             {bd['uncertainty']:.4f} (binary outcome baseline)")
        sig_text = "significant" if bd.get('significant_vs_coinflip') else "NOT significant"
        log.info(f"  Significance vs 0.25:      {sig_text} (p={bd.get('p_value_vs_coinflip', 1.0):.4f})")
    elif bd and 'error' in bd:
        log.warning(f"  Skipped -- {bd['error']}")
    else:
        log.warning("  Skipped -- no data")

    # --- 4. Regime Analysis ---
    _print_section("REGIME ANALYSIS (Magnitude-Filtered)", 4)
    ra = results.get('regime_analysis')
    if ra and 'error' not in ra:
        uf = ra.get('unfiltered', {})
        fi = ra.get('filtered', {})
        log.info(f"  Low-Vol HR (unfiltered):   {uf.get('low_vol_hr', 0.5):.1%}")
        log.info(f"  Low-Vol HR (filtered):     {fi.get('low_vol_hr', 0.5):.1%}")
        log.info(f"  High-Vol HR (unfiltered):  {uf.get('high_vol_hr', 0.5):.1%}")
        log.info(f"  High-Vol HR (filtered):    {fi.get('high_vol_hr', 0.5):.1%}")
        diff_uf = uf.get('low_vol_hr', 0.5) - uf.get('high_vol_hr', 0.5)
        diff_fi = fi.get('low_vol_hr', 0.5) - fi.get('high_vol_hr', 0.5)
        confound = abs(diff_uf - diff_fi)
        log.info(f"  Filtered Difference:       {diff_fi * 100:.1f}pp "
              f"(was {diff_uf * 100:.1f}pp unfiltered)")
        log.info(f"  Confound explains:         {confound * 100:.1f}pp of the "
              f"{abs(diff_uf) * 100:.1f}pp difference")
    elif ra and 'error' in ra:
        log.warning(f"  Skipped -- {ra['error']}")
    else:
        log.warning("  Skipped -- no data")

    # --- 5. Experiment Engine ---
    _print_section("EXPERIMENT ENGINE (Permutation-Corrected)", 5)
    ee = results.get('experiment_engine')
    if ee and 'error' not in ee:
        exps = ee.get('experiments', [])
        for exp in exps:
            status = "ACCEPT" if exp['accepted'] else "REJECT"
            log.info(f"  [{status}] {exp['hypothesis']}: "
                  f"HR {exp['delta_hr']:+.1%} IC {exp['delta_ic']:+.4f}")
        log.info(f"  ---")
        log.info(f"  Accepted:           {ee.get('n_accepted', 0)} of {len(exps)}")
        log.info(f"  Permutation p-val:  {ee.get('permutation_p_value', 1.0):.4f}")
        log.info(f"  Initial: HR={ee.get('initial_hr', 0.5):.1%} IC={ee.get('initial_ic', 0):+.4f}")
        log.info(f"  Final:   HR={ee.get('final_hr', 0.5):.1%} IC={ee.get('final_ic', 0):+.4f}")
    elif ee and 'error' in ee:
        log.warning(f"  Skipped -- {ee['error']}")
    else:
        log.warning("  Skipped -- no data")

    # --- 6. VWAP+MR Selection Bias ---
    _print_section("VWAP+MR SELECTION BIAS", 6)
    sb = results.get('selection_bias')
    if sb and 'error' not in sb:
        log.info(f"  Agreement IC:              {sb.get('agreement_ic', 0):+.4f}")
        log.info(f"  Regime-matched control IC: {sb.get('regime_matched_ic', 0):+.4f}")
        log.info(f"  Bias estimate:             {sb.get('bias_estimate', 0):+.4f}")
        log.info(f"  p-value:                   {sb.get('p_value', 1.0):.4f}")
        log.info(f"  Agreement ticks:           {sb.get('n_agreement', 0)} / {sb.get('n_total', 0)}")
        interp = sb.get('interpretation', '')
        if interp:
            # Wrap long interpretation
            words = interp.split()
            lines = []
            line = "  Verdict: "
            for w in words:
                if len(line) + len(w) > width:
                    lines.append(line)
                    line = "           "
                line += w + " "
            lines.append(line)
            log.info("\n".join(lines))
    elif sb and 'error' in sb:
        log.warning(f"  Skipped -- {sb['error']}")
    else:
        log.warning("  Skipped -- no data")

    # --- 7. New Signal Validation ---
    _print_section("NEW SIGNAL VALIDATION", 7)
    ns = results.get('new_signals')
    if ns and 'error' not in ns:
        for name, info in ns.items():
            status = info.get('status', 'unknown')
            if status == 'computed' or status.startswith('computed'):
                sig_flag = "*" if info.get('significant', False) else " "
                log.info(f"  {sig_flag} {name:20s}  HR={info['hr']:.1%}  "
                      f"IC={info['ic']:+.4f}  p={info.get('p_value', 1.0):.4f}  "
                      f"n={info.get('n', 0):,}")
                if 'proxy' in status or 'only' in status:
                    log.info(f"    ({status})")
            elif status == 'requires_live_data':
                log.info(f"    {name:20s}  {info.get('note', 'Requires live data')}")
            else:
                log.error(f"    {name:20s}  Error: {info.get('error', 'unknown')[:60]}")
        log.info(f"  (* = statistically significant at p<0.05)")
    elif ns and 'error' in ns:
        log.warning(f"  Skipped -- {ns['error']}")
    else:
        log.warning("  Skipped -- no data")

    # --- 8. Projection Coverage ---
    _print_section("PROJECTION COVERAGE", 8)
    pc = results.get('projection_coverage')
    if pc and 'error' not in pc:
        def _cov_label(actual, expected):
            diff = abs(actual - expected)
            if diff < 0.05:
                return "GOOD"
            elif actual < expected:
                return "NARROW"
            else:
                return "WIDE"

        c50 = pc.get('coverage_50', 0)
        c95 = pc.get('coverage_95', 0)
        c99 = pc.get('coverage_99', 0)
        log.info(f"  50% cone coverage:  {c50:.1%} (expected 50%) -- {_cov_label(c50, 0.50)}")
        log.info(f"  95% cone coverage:  {c95:.1%} (expected 95%) -- {_cov_label(c95, 0.95)}")
        log.info(f"  99% cone coverage:  {c99:.1%} (expected 99%) -- {_cov_label(c99, 0.99)}")
        log.info(f"  Test points:        {pc.get('n_test_points', 0)}")
        interp = pc.get('interpretation', '')
        if interp:
            log.info(f"  Assessment:         {interp[:60]}")
    elif pc and 'error' in pc:
        log.warning(f"  Skipped -- {pc['error']}")
    else:
        log.warning("  Skipped")

    # --- 9. Enhanced Research ---
    _print_section("ENHANCED RESEARCH (Auto-Improvement)", 9)
    er = results.get('enhanced_research')
    if er and 'error' not in er:
        log.info(f"  Best Horizon:       {er.get('single_best_horizon', 20)} ticks")
        log.info(f"  Single-H HR:        {er.get('single_horizon_hr', 0.5):.1%}")
        log.info(f"  Ensemble HR:        {er.get('ensemble_hr', 0.5):.1%}")
        log.info(f"  Ensemble IC:        {er.get('ensemble_ic', 0):+.4f}")
        improvement = er.get('improvement_over_single', 0)
        log.info(f"  Ensemble Edge:      {improvement:+.2f}pp over single horizon")
        log.info(f"  Personality:        {er.get('stock_personality', 'unknown')}")
        log.info(f"  Regime Matters:     {'YES' if er.get('regime_matters') else 'NO'}")
    elif er and 'error' in er:
        log.warning(f"  Skipped -- {er['error']}")
    else:
        log.warning("  Skipped -- no data")

    # --- Summary ---
    log.info("")
    log.info("=" * width)
    log.info("  SUMMARY")
    log.info("=" * width)
    n_sections = 0
    n_passed = 0
    n_skipped = 0
    for key in ['equity_curve', 'benchmarks', 'brier_decomposition',
                'regime_analysis', 'experiment_engine', 'selection_bias',
                'new_signals', 'projection_coverage', 'enhanced_research']:
        section = results.get(key)
        if section is None:
            n_skipped += 1
        elif isinstance(section, dict) and 'error' in section:
            n_skipped += 1
        else:
            n_passed += 1
        n_sections += 1
    log.warning(f"  Sections completed: {n_passed}/{n_sections} "
          f"({n_skipped} skipped)")
    log.info("")


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------

def run_validation(symbol: str, start: str, end: str,
                   skip_projection: bool = False,
                   skip_experiments: bool = False) -> Dict:
    """Run all validation tests and return results dict."""

    results = {}
    horizon = 20

    # -- Load data ---------------------------------------------------------
    log.info(f"\nLoading data for {symbol} ({start} to {end})...")
    try:
        ticks, signal_data, prices, returns_1bar, volatilities = _load_data(
            symbol, start, end
        )
        n = len(prices)
        log.info(f"  Loaded {n:,} ticks")
    except Exception as e:
        log.warning(f"  FAILED to load data: {e}")
        results['data_load_error'] = str(e)
        # Return with all sections marked as errors
        for key in ['equity_curve', 'benchmarks', 'brier_decomposition',
                    'regime_analysis', 'experiment_engine', 'selection_bias',
                    'new_signals', 'projection_coverage', 'enhanced_research']:
            results[key] = {'error': f'No data: {e}'}
        return results

    # Extract signal arrays at the prediction horizon
    arrays = _extract_signal_arrays(signal_data, prices, horizon)
    fwd_returns = arrays.get('returns', np.array([]))
    composite = arrays.get('composite', np.array([]))

    if len(fwd_returns) < 50:
        log.warning(f"  WARNING: Only {len(fwd_returns)} observations at horizon {horizon}")

    # -- 1. Equity Curve -------------------------------------------------
    log.info("\n[1/9] Computing equity curve...")
    try:
        ec = equity_curve(composite, fwd_returns, cost_bps=1.5)
        results['equity_curve'] = {
            'gross_sharpe': round(ec['gross_sharpe'], 4),
            'net_sharpe': round(ec['net_sharpe'], 4),
            'max_drawdown_gross': round(ec['max_drawdown_gross'], 4),
            'max_drawdown_net': round(ec['max_drawdown_net'], 4),
            'total_return_gross_pct': round(ec['total_return_gross_pct'], 2),
            'total_return_net_pct': round(ec['total_return_net_pct'], 2),
            'ann_return_gross_pct': round(ec['ann_return_gross_pct'], 2),
            'ann_return_net_pct': round(ec['ann_return_net_pct'], 2),
            'n_trades': ec['n_trades'],
            'cost_drag_bps': round(ec['cost_drag_bps'], 1),
            'calmar_ratio': round(ec['calmar_ratio'], 3),
        }
        log.info(f"  Gross Sharpe: {ec['gross_sharpe']:.4f}  "
              f"Net Sharpe: {ec['net_sharpe']:.4f}  "
              f"Trades: {ec['n_trades']:,}")
    except Exception as e:
        results['equity_curve'] = {'error': str(e)}
        log.error(f"  Error: {e}")

    # -- 2. Benchmarks ----------------------------------------------------
    log.info("\n[2/9] Computing benchmarks...")
    try:
        bh = buy_and_hold_metrics(fwd_returns)
        mom = simple_momentum_metrics(prices, returns_1bar, horizon=20)
        results['benchmarks'] = {
            'buy_and_hold': {k: round(v, 4) for k, v in bh.items()},
            'momentum': {k: round(v, 4) for k, v in mom.items()},
        }
        # Signal edge vs buy-and-hold (net)
        net_return = results.get('equity_curve', {}).get('total_return_net_pct', 0)
        bh_return = bh.get('total_return_pct', 0)
        results['signal_edge_vs_bh'] = round(net_return - bh_return, 2)
        log.info(f"  B&H return: {bh['total_return_pct']:+.2f}%  "
              f"Momentum HR: {mom['hit_rate']:.1%}")
    except Exception as e:
        results['benchmarks'] = {'error': str(e)}
        log.error(f"  Error: {e}")

    # -- 3. Brier Decomposition -------------------------------------------
    log.info("\n[3/9] Computing Brier decomposition...")
    try:
        # Map composite signal to probability
        sig_prob = (np.clip(composite, -1, 1) + 1) / 2
        outcomes = (fwd_returns > 0).astype(float)

        bd = brier_decomposition(sig_prob, outcomes)

        # Test significance vs coin-flip (0.25)
        from scipy import stats as scipy_stats
        # One-sample t-test: is mean((pred - outcome)^2) significantly < 0.25?
        squared_errors = (sig_prob - outcomes) ** 2
        t_stat, p_val = scipy_stats.ttest_1samp(squared_errors, 0.25)
        # One-sided: we want Brier < 0.25
        p_one_sided = p_val / 2 if t_stat < 0 else 1.0 - p_val / 2

        bd['significant_vs_coinflip'] = p_one_sided < 0.05
        bd['p_value_vs_coinflip'] = round(float(p_one_sided), 4)
        results['brier_decomposition'] = {
            k: round(v, 4) if isinstance(v, float) else v
            for k, v in bd.items()
        }
        log.info(f"  Brier: {bd['brier_score']:.4f}  "
              f"Reliability: {bd['reliability']:.4f}  "
              f"Resolution: {bd['resolution']:.4f}")
    except Exception as e:
        results['brier_decomposition'] = {'error': str(e)}
        log.error(f"  Error: {e}")

    # -- 4. Regime Analysis (Magnitude-Filtered) -------------------------
    log.info("\n[4/9] Computing regime analysis...")
    try:
        # Need volatilities aligned with the signal arrays
        vol_aligned = volatilities[:len(composite)]
        if len(vol_aligned) < len(composite):
            # Pad with last value
            vol_aligned = np.concatenate([
                vol_aligned,
                np.full(len(composite) - len(vol_aligned), vol_aligned[-1] if len(vol_aligned) > 0 else 0.001)
            ])

        # Unfiltered (for comparison)
        uf = magnitude_filtered_regime_hr(composite, fwd_returns, vol_aligned,
                                          min_return_magnitude=0.0)
        # Filtered (meaningful moves only)
        fi = magnitude_filtered_regime_hr(composite, fwd_returns, vol_aligned,
                                          min_return_magnitude=0.0001)
        results['regime_analysis'] = {
            'unfiltered': {k: round(v, 4) if isinstance(v, float) else v
                          for k, v in uf.items()},
            'filtered': {k: round(v, 4) if isinstance(v, float) else v
                        for k, v in fi.items()},
        }
        log.info(f"  Low-vol HR: {fi['low_vol_hr']:.1%}  "
              f"High-vol HR: {fi['high_vol_hr']:.1%}  "
              f"Diff: {fi['filtered_difference'] * 100:.1f}pp")
    except Exception as e:
        results['regime_analysis'] = {'error': str(e)}
        log.error(f"  Error: {e}")

    # -- 5. Experiment Engine (Permutation-Corrected) --------------------
    if not skip_experiments:
        log.info("\n[5/9] Running experiment engine with permutation test...")
        try:
            engine = ExperimentEngine(symbol, start, end)
            log = engine.run_all()

            results['experiment_engine'] = {
                'experiments': [
                    {
                        'hypothesis': exp['hypothesis'],
                        'delta_hr': round(exp['delta_hr'], 4),
                        'delta_ic': round(exp['delta_ic'], 4),
                        'accepted': exp['accepted'],
                        'reason': exp['reason'],
                    }
                    for exp in log.experiments
                ],
                'n_accepted': len(log.accepted_changes),
                'n_total': len(log.experiments),
                'initial_hr': round(log.initial_hr, 4),
                'final_hr': round(log.final_hr, 4),
                'initial_ic': round(log.initial_ic, 4),
                'final_ic': round(log.final_ic, 4),
                'permutation_p_value': round(log.permutation_p_value, 4) if log.permutation_p_value else 1.0,
                'total_improvement_hr': round(log.total_improvement_hr, 4),
                'total_improvement_ic': round(log.total_improvement_ic, 4),
            }
            log.info(f"  {len(log.accepted_changes)} accepted, "
                  f"permutation p={log.permutation_p_value:.4f}")
        except Exception as e:
            results['experiment_engine'] = {'error': str(e)}
            log.error(f"  Error: {e}")
    else:
        log.warning("\n[5/9] Experiment engine -- SKIPPED (--skip-experiments)")
        results['experiment_engine'] = {'error': 'Skipped by user'}

    # -- 6. VWAP+MR Selection Bias ----------------------------------------
    log.info("\n[6/9] Running VWAP+MR selection bias test...")
    try:
        vwap_sig = arrays.get('VWAP', np.zeros(len(composite)))
        mr_sig = arrays.get('Mean Reversion', np.zeros(len(composite)))
        vol_aligned = volatilities[:len(composite)]
        if len(vol_aligned) < len(composite):
            vol_aligned = np.concatenate([
                vol_aligned,
                np.full(len(composite) - len(vol_aligned),
                        vol_aligned[-1] if len(vol_aligned) > 0 else 0.001)
            ])

        signals_dict = {
            'vwap': vwap_sig,
            'mean_reversion': mr_sig,
            'composite': composite,
        }

        sb = vwap_mr_selection_bias_test(signals_dict, fwd_returns, vol_aligned,
                                         n_bootstrap=1000)
        results['selection_bias'] = {
            k: v for k, v in sb.items()
        }
        log.info(f"  Agreement IC: {sb.get('agreement_ic', 0):+.4f}  "
              f"Control IC: {sb.get('regime_matched_ic', 0):+.4f}  "
              f"Bias: {sb.get('bias_estimate', 0):+.4f}")
    except Exception as e:
        results['selection_bias'] = {'error': str(e)}
        log.error(f"  Error: {e}")

    # -- 7. New Signal Validation -----------------------------------------
    log.info("\n[7/9] Validating new signals...")
    try:
        ns = _validate_new_signals(ticks, prices, horizon)
        results['new_signals'] = ns
        computed = sum(1 for v in ns.values()
                      if v.get('status', '').startswith('computed'))
        live_only = sum(1 for v in ns.values()
                       if v.get('status') == 'requires_live_data')
        errors = sum(1 for v in ns.values()
                    if v.get('status') == 'error')
        log.warning(f"  Computed: {computed}  Live-data-only: {live_only}  Errors: {errors}")
    except Exception as e:
        results['new_signals'] = {'error': str(e)}
        log.error(f"  Error: {e}")

    # -- 8. Projection Coverage -------------------------------------------
    if not skip_projection:
        log.info("\n[8/9] Running projection coverage test...")
        try:
            # Split the date range: first 60% for calibration, last 40% for test
            start_dt = datetime.strptime(start, "%Y-%m-%d")
            end_dt = datetime.strptime(end, "%Y-%m-%d")
            total_days = (end_dt - start_dt).days
            cal_days = int(total_days * 0.6)
            cal_end_dt = start_dt + timedelta(days=cal_days)

            pc = projection_coverage_test(
                symbol=symbol,
                cal_start=start,
                cal_end=cal_end_dt.strftime("%Y-%m-%d"),
                test_start=cal_end_dt.strftime("%Y-%m-%d"),
                test_end=end,
            )
            # Strip the detailed per-day data for the JSON (too large)
            pc_summary = {k: v for k, v in pc.items() if k != 'details'}
            results['projection_coverage'] = pc_summary
            if 'error' not in pc:
                log.info(f"  50% coverage: {pc.get('coverage_50', 0):.1%}  "
                      f"95% coverage: {pc.get('coverage_95', 0):.1%}  "
                      f"99% coverage: {pc.get('coverage_99', 0):.1%}")
            else:
                log.error(f"  Error: {pc['error']}")
        except Exception as e:
            results['projection_coverage'] = {'error': str(e)}
            log.error(f"  Error: {e}")
    else:
        log.warning("\n[8/9] Projection coverage -- SKIPPED (--skip-projection)")
        results['projection_coverage'] = {'error': 'Skipped (requires yfinance)'}

    # -- 9. Enhanced Research ---------------------------------------------
    log.info("\n[9/9] Running enhanced research (auto-improvement)...")
    try:
        er = run_enhanced_research(symbol, start, end)
        results['enhanced_research'] = {
            'single_best_horizon': er.single_best_horizon,
            'single_horizon_hr': round(er.single_horizon_hr, 4),
            'single_horizon_ic': round(er.single_horizon_ic, 6),
            'ensemble_hr': round(er.ensemble_hr, 4),
            'ensemble_ic': round(er.ensemble_ic, 6),
            'improvement_over_single': round(er.improvement_over_single, 2),
            'high_vol_hr': round(er.high_vol_hr, 4),
            'low_vol_hr': round(er.low_vol_hr, 4),
            'regime_matters': er.regime_matters,
            'stock_personality': er.stock_personality,
            'per_signal_ic': er.per_signal_ic,
            'optimal_weights': er.optimal_weights,
        }
        log.info(f"  Ensemble HR: {er.ensemble_hr:.1%}  "
              f"IC: {er.ensemble_ic:+.4f}  "
              f"Personality: {er.stock_personality}")
    except Exception as e:
        results['enhanced_research'] = {'error': str(e)}
        log.error(f"  Error: {e}")

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Comprehensive Validation Suite for market signal backtesting"
    )
    parser.add_argument("--symbol", default="AAPL",
                        help="Stock symbol (default: AAPL)")
    parser.add_argument("--start", default=None,
                        help="Start date YYYY-MM-DD (default: 60 days ago)")
    parser.add_argument("--end", default=None,
                        help="End date YYYY-MM-DD (default: today)")
    parser.add_argument("--skip-projection", action="store_true",
                        help="Skip projection coverage test (needs yfinance)")
    parser.add_argument("--skip-experiments", action="store_true",
                        help="Skip experiment engine (slow permutation test)")

    args = parser.parse_args()

    symbol = args.symbol.upper()
    start = args.start or (datetime.now() - timedelta(days=60)).strftime("%Y-%m-%d")
    end = args.end or datetime.now().strftime("%Y-%m-%d")

    t0 = time.time()

    results = run_validation(
        symbol=symbol,
        start=start,
        end=end,
        skip_projection=args.skip_projection,
        skip_experiments=args.skip_experiments,
    )

    elapsed = time.time() - t0

    # Print full report
    _print_report(results, symbol, start, end)
    log.info(f"  Elapsed: {elapsed:.1f}s")

    # Save JSON
    results['_meta'] = {
        'symbol': symbol,
        'start': start,
        'end': end,
        'elapsed_seconds': round(elapsed, 1),
        'generated_at': datetime.now().isoformat(),
    }

    # Make results JSON-serializable (strip numpy arrays)
    def _sanitize(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.float64, np.float32)):
            return float(obj)
        if isinstance(obj, (np.int64, np.int32)):
            return int(obj)
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, dict):
            return {k: _sanitize(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_sanitize(v) for v in obj]
        return obj

    clean_results = _sanitize(results)

    from src.input_guard import safe_ticker
    outfile = OUTPUT_DIR / f"validation_report_{safe_ticker(symbol)}.json"
    with open(outfile, 'w') as f:
        json.dump(clean_results, f, indent=2)
    log.info(f"\n  Report saved to: {outfile}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
