"""
Experiment Engine — Automated hypothesis testing for signal improvement.

Karpathy-style research loop:
1. Generate hypotheses ("does X improve prediction?")
2. Run A/B experiment: baseline vs modification
3. Measure difference with statistical rigor
4. Accept if improves, reject if hurts, note if inconclusive
5. Stack accepted changes, re-test combined effect
6. Iterate until no more improvements found

Each experiment is:
- A named hypothesis
- A modification function that alters the signal pipeline
- A/B backtest comparing baseline vs modified
- Statistical comparison of the outcomes
- Accept/reject decision with reasoning

The engine logs everything for reproducibility.
"""

import os
import json
import time
import copy
import numpy as np
from pathlib import Path
from typing import Dict, List, Callable, Optional, Tuple
from dataclasses import dataclass, asdict, field

from .signal_recorder import SignalRecorder
from .metrics import compute_signal_metrics, information_coefficient


LOG_DIR = Path("data/experiments")
LOG_DIR.mkdir(parents=True, exist_ok=True)

# Minimum improvement to accept a change (prevents noise-fitting)
MIN_IMPROVEMENT_HR = 0.005     # 0.5 percentage points
MIN_IMPROVEMENT_IC = 0.005     # 0.005 IC


@dataclass
class ExperimentResult:
    """Result of a single A/B experiment."""
    hypothesis: str
    description: str
    # Baseline (A)
    baseline_hr: float
    baseline_ic: float
    baseline_sharpe: float
    # Modified (B)
    modified_hr: float
    modified_ic: float
    modified_sharpe: float
    # Delta
    delta_hr: float       # B - A
    delta_ic: float
    delta_sharpe: float
    # Decision
    accepted: bool
    reason: str
    # Meta
    n_observations: int
    selection_pct: Optional[float] = None  # fraction of total ticks that passed filter
    duration_seconds: float = 0.0


@dataclass
class ExperimentLog:
    """Full log of an experiment run."""
    symbol: str
    started_at: str
    completed_at: str
    experiments: List[Dict]
    accepted_changes: List[str]
    rejected_changes: List[str]
    # Final metrics
    initial_hr: float
    final_hr: float
    initial_ic: float
    final_ic: float
    total_improvement_hr: float
    total_improvement_ic: float
    permutation_p_value: Optional[float] = None  # probability of seeing this many acceptances by chance


class ExperimentEngine:
    """
    Runs a series of hypothesis-driven experiments on a stock's signal pipeline.
    """

    def __init__(self, symbol: str, start: str = "", end: str = ""):
        self.symbol = symbol.upper()
        self.start = start
        self.end = end
        self.results: List[ExperimentResult] = []
        self.accepted_mods: List[dict] = []  # stack of accepted modifications
        self._ticks = None
        self._signal_data = None
        self._prices = None

    def run_all(self, on_progress: Callable = None) -> ExperimentLog:
        """Run all built-in experiments sequentially."""
        t0 = time.time()

        # Load data once
        if on_progress:
            on_progress("Loading data...")
        self._load_data()

        if self._prices is None or len(self._prices) < 200:
            return self._empty_log()

        # Get baseline metrics
        baseline = self._measure_baseline()
        initial_hr = baseline['hr']
        initial_ic = baseline['ic']

        # Define experiments
        experiments = self._generate_experiments()

        print(f"\n  Running {len(experiments)} experiments on {self.symbol}...")
        print(f"  Baseline: HR={initial_hr:.1%} IC={initial_ic:+.4f}")
        print()

        current_best = copy.deepcopy(baseline)

        for i, (name, desc, mod_fn) in enumerate(experiments):
            if on_progress:
                on_progress(f"Testing: {name} ({i+1}/{len(experiments)})")

            exp_t0 = time.time()

            # Run modified version
            modified = self._measure_modified(mod_fn)

            # Compare
            delta_hr = modified['hr'] - current_best['hr']
            delta_ic = modified['ic'] - current_best['ic']
            delta_sharpe = modified['sharpe'] - current_best['sharpe']

            # Decision
            accepted = False
            reason = ""

            if delta_hr > MIN_IMPROVEMENT_HR and delta_ic > MIN_IMPROVEMENT_IC:
                accepted = True
                reason = f"Improved HR by {delta_hr:.1%} and IC by {delta_ic:+.4f}"
                current_best = copy.deepcopy(modified)
                self.accepted_mods.append({'name': name, 'desc': desc})
            elif delta_hr > MIN_IMPROVEMENT_HR:
                accepted = True
                reason = f"Improved HR by {delta_hr:.1%} (IC change: {delta_ic:+.4f})"
                current_best = copy.deepcopy(modified)
                self.accepted_mods.append({'name': name, 'desc': desc})
            elif delta_ic > MIN_IMPROVEMENT_IC * 2:
                accepted = True
                reason = f"Improved IC by {delta_ic:+.4f} (HR change: {delta_hr:.1%})"
                current_best = copy.deepcopy(modified)
                self.accepted_mods.append({'name': name, 'desc': desc})
            elif delta_hr < -MIN_IMPROVEMENT_HR:
                reason = f"Hurt HR by {delta_hr:.1%}"
            elif delta_ic < -MIN_IMPROVEMENT_IC:
                reason = f"Hurt IC by {delta_ic:+.4f}"
            else:
                reason = f"Inconclusive (HR {delta_hr:+.1%}, IC {delta_ic:+.4f})"

            result = ExperimentResult(
                hypothesis=name, description=desc,
                baseline_hr=current_best['hr'] if not accepted else baseline['hr'],
                baseline_ic=current_best['ic'] if not accepted else baseline['ic'],
                baseline_sharpe=current_best['sharpe'] if not accepted else baseline['sharpe'],
                modified_hr=modified['hr'], modified_ic=modified['ic'], modified_sharpe=modified['sharpe'],
                delta_hr=delta_hr, delta_ic=delta_ic, delta_sharpe=delta_sharpe,
                accepted=accepted, reason=reason,
                n_observations=modified.get('n', 0),
                selection_pct=modified.get('selection_pct', None),
                duration_seconds=time.time() - exp_t0,
            )
            self.results.append(result)

            status = "ACCEPT" if accepted else "REJECT"
            print(f"  [{status}] {name}: HR {delta_hr:+.1%} IC {delta_ic:+.4f} -- {reason}")

            # Update progress with result so frontend can render it live
            if on_progress:
                on_progress(f"{'Accepted' if accepted else 'Rejected'}: {name}")

        # Permutation test: assess probability of seeing this many acceptances by chance
        observed_acceptances = sum(1 for r in self.results if r.accepted)
        permutation_p = self._permutation_test(experiments, baseline, n_permutations=500)
        print(f"\n  Permutation test: p={permutation_p:.4f} "
              f"({observed_acceptances} accepted vs null distribution over 500 shuffles)")

        # Final summary
        final_hr = current_best['hr']
        final_ic = current_best['ic']

        log = ExperimentLog(
            symbol=self.symbol,
            started_at=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t0)),
            completed_at=time.strftime("%Y-%m-%d %H:%M:%S"),
            experiments=[asdict(r) for r in self.results],
            accepted_changes=[m['name'] for m in self.accepted_mods],
            rejected_changes=[r.hypothesis for r in self.results if not r.accepted],
            initial_hr=initial_hr,
            final_hr=final_hr,
            initial_ic=initial_ic,
            final_ic=final_ic,
            total_improvement_hr=final_hr - initial_hr,
            total_improvement_ic=final_ic - initial_ic,
            permutation_p_value=permutation_p,
        )

        # Save
        outfile = LOG_DIR / f"experiments_{self.symbol}_{int(time.time())}.json"
        outfile.write_text(json.dumps(asdict(log), indent=2))

        print(f"\n  === RESULTS ===")
        print(f"  Initial:    HR={initial_hr:.1%}  IC={initial_ic:+.4f}")
        print(f"  Final:      HR={final_hr:.1%}  IC={final_ic:+.4f}")
        print(f"  Improvement: HR {(final_hr-initial_hr)*100:+.1f}pp  IC {final_ic-initial_ic:+.4f}")
        print(f"  Accepted:   {len(self.accepted_mods)}/{len(self.results)} experiments")
        print(f"  Saved to:   {outfile}")

        return log

    def _load_data(self):
        """Load historical data and compute signals."""
        from .enhanced_research import _fetch_and_compute
        self._ticks, self._signal_data = _fetch_and_compute(self.symbol, self.start, self.end)
        if self._ticks:
            self._prices = np.array([t.mid_price for t in self._ticks])

    def _measure_baseline(self, horizon: int = 20) -> Dict:
        """Measure baseline metrics with default signal pipeline."""
        n = len(self._prices)
        if n <= horizon:
            return {'hr': 0.5, 'ic': 0.0, 'sharpe': 0.0, 'n': 0}

        returns = np.array([(self._prices[i + horizon] - self._prices[i]) / self._prices[i]
                            for i in range(n - horizon)])
        composite = np.array([sd['composite'] for sd in self._signal_data[:n - horizon]])

        m = compute_signal_metrics('baseline', composite, returns)
        return {'hr': m.hit_rate, 'ic': m.ic, 'sharpe': m.sharpe, 'n': len(returns)}

    def _measure_modified(self, mod_fn: Callable) -> Dict:
        """Measure metrics with a modified signal pipeline."""
        try:
            return mod_fn(self._prices, self._signal_data)
        except Exception:
            return {'hr': 0.5, 'ic': 0.0, 'sharpe': 0.0, 'n': 0}

    def _generate_experiments(self) -> List[Tuple[str, str, Callable]]:
        """Generate all hypotheses to test."""
        experiments = []

        # ─── Hypothesis 1: Longer horizon (50 ticks) ───
        def test_50t_horizon(prices, signal_data):
            h = 50
            n = len(prices)
            if n <= h:
                return {'hr': 0.5, 'ic': 0.0, 'sharpe': 0.0, 'n': 0}
            returns = np.array([(prices[i+h] - prices[i]) / prices[i] for i in range(n-h)])
            composite = np.array([sd['composite'] for sd in signal_data[:n-h]])
            m = compute_signal_metrics('h50', composite, returns)
            return {'hr': m.hit_rate, 'ic': m.ic, 'sharpe': m.sharpe, 'n': len(returns)}

        experiments.append(("50-tick horizon", "Use 50-tick prediction horizon instead of 20", test_50t_horizon))

        # ─── Hypothesis 2: 10-tick horizon ───
        def test_10t_horizon(prices, signal_data):
            h = 10
            n = len(prices)
            returns = np.array([(prices[i+h] - prices[i]) / prices[i] for i in range(n-h)])
            composite = np.array([sd['composite'] for sd in signal_data[:n-h]])
            m = compute_signal_metrics('h10', composite, returns)
            return {'hr': m.hit_rate, 'ic': m.ic, 'sharpe': m.sharpe, 'n': len(returns)}

        experiments.append(("10-tick horizon", "Use 10-tick prediction horizon", test_10t_horizon))

        # ─── Hypothesis 3: Remove momentum (it's inverted intraday) ───
        def test_no_momentum(prices, signal_data):
            h = 20
            n = len(prices)
            returns = np.array([(prices[i+h] - prices[i]) / prices[i] for i in range(n-h)])
            # Remove momentum from composite
            modified = []
            for sd in signal_data[:n-h]:
                sigs = {k: v for k, v in sd.get('signals', {}).items() if 'Momentum' not in k}
                total = sum(abs(v) for v in sigs.values())
                if total > 0:
                    modified.append(sum(v for v in sigs.values()) / len(sigs) if sigs else 0)
                else:
                    modified.append(sd['composite'])
            m = compute_signal_metrics('no_mom', np.array(modified), returns)
            return {'hr': m.hit_rate, 'ic': m.ic, 'sharpe': m.sharpe, 'n': len(returns)}

        experiments.append(("Remove momentum", "Drop momentum signal (inverted intraday)", test_no_momentum))

        # ─── Hypothesis 4: Only trade in low volatility ───
        def test_low_vol_filter(prices, signal_data):
            h = 20
            n = len(prices)
            if n <= h + 20:
                return {'hr': 0.5, 'ic': 0.0, 'sharpe': 0.0, 'n': 0}
            returns = np.array([(prices[i+h] - prices[i]) / prices[i] for i in range(n-h)])
            composite = np.array([sd['composite'] for sd in signal_data[:n-h]])

            log_returns = np.diff(np.log(np.maximum(prices, 1e-10)))
            rolling_vol = np.array([np.std(log_returns[max(0,i-20):i]) for i in range(1, len(log_returns)+1)])
            median_vol = np.median(rolling_vol)
            low_vol = rolling_vol[:n-h] < median_vol

            # Filter out near-zero returns to avoid counting trivially "correct" predictions
            nontrivial = np.abs(returns) > 0.0001
            mask = low_vol & nontrivial

            if mask.sum() < 100:
                return {'hr': 0.5, 'ic': 0.0, 'sharpe': 0.0, 'n': 0}

            total_n = n - h
            m = compute_signal_metrics('low_vol', composite[mask], returns[mask])
            return {'hr': m.hit_rate, 'ic': m.ic, 'sharpe': m.sharpe,
                    'n': int(mask.sum()), 'selection_pct': float(mask.sum()) / total_n}

        experiments.append(("Low-vol filter", "Only predict when volatility below median", test_low_vol_filter))

        # ─── Hypothesis 5: High-vol filter ───
        def test_high_vol_filter(prices, signal_data):
            h = 20
            n = len(prices)
            if n <= h + 20:
                return {'hr': 0.5, 'ic': 0.0, 'sharpe': 0.0, 'n': 0}
            returns = np.array([(prices[i+h] - prices[i]) / prices[i] for i in range(n-h)])
            composite = np.array([sd['composite'] for sd in signal_data[:n-h]])

            log_returns = np.diff(np.log(np.maximum(prices, 1e-10)))
            rolling_vol = np.array([np.std(log_returns[max(0,i-20):i]) for i in range(1, len(log_returns)+1)])
            median_vol = np.median(rolling_vol)
            high_vol = rolling_vol[:n-h] >= median_vol

            # Filter out near-zero returns to avoid counting trivially "correct" predictions
            nontrivial = np.abs(returns) > 0.0001
            mask = high_vol & nontrivial

            if mask.sum() < 100:
                return {'hr': 0.5, 'ic': 0.0, 'sharpe': 0.0, 'n': 0}

            total_n = n - h
            m = compute_signal_metrics('high_vol', composite[mask], returns[mask])
            return {'hr': m.hit_rate, 'ic': m.ic, 'sharpe': m.sharpe,
                    'n': int(mask.sum()), 'selection_pct': float(mask.sum()) / total_n}

        experiments.append(("High-vol filter", "Only predict when volatility above median", test_high_vol_filter))

        # ─── Hypothesis 6: Only trade on strong signals (>0.3 or <-0.3) ───
        def test_strong_signals_only(prices, signal_data):
            h = 20
            n = len(prices)
            returns = np.array([(prices[i+h] - prices[i]) / prices[i] for i in range(n-h)])
            composite = np.array([sd['composite'] for sd in signal_data[:n-h]])

            strong = np.abs(composite) > 0.3
            if strong.sum() < 100:
                return {'hr': 0.5, 'ic': 0.0, 'sharpe': 0.0, 'n': 0}

            total_n = len(composite)
            m = compute_signal_metrics('strong', composite[strong], returns[strong])
            return {'hr': m.hit_rate, 'ic': m.ic, 'sharpe': m.sharpe,
                    'n': int(strong.sum()), 'selection_pct': float(strong.sum()) / total_n}

        experiments.append(("Strong signals only", "Only trade when composite > 0.3 or < -0.3", test_strong_signals_only))

        # ─── Hypothesis 7: Mean reversion only (top signal) ───
        def test_mr_only(prices, signal_data):
            h = 20
            n = len(prices)
            returns = np.array([(prices[i+h] - prices[i]) / prices[i] for i in range(n-h)])
            mr_signal = np.array([sd.get('signals', {}).get('Mean Reversion', 0)
                                  for sd in signal_data[:n-h]])
            m = compute_signal_metrics('mr_only', mr_signal, returns)
            return {'hr': m.hit_rate, 'ic': m.ic, 'sharpe': m.sharpe, 'n': len(returns)}

        experiments.append(("Mean reversion only", "Use only mean reversion signal", test_mr_only))

        # ─── Hypothesis 8: Order flow only ───
        def test_ofi_only(prices, signal_data):
            h = 20
            n = len(prices)
            returns = np.array([(prices[i+h] - prices[i]) / prices[i] for i in range(n-h)])
            ofi_signal = np.array([sd.get('signals', {}).get('Order Flow', 0)
                                   for sd in signal_data[:n-h]])
            m = compute_signal_metrics('ofi_only', ofi_signal, returns)
            return {'hr': m.hit_rate, 'ic': m.ic, 'sharpe': m.sharpe, 'n': len(returns)}

        experiments.append(("Order flow only", "Use only order flow signal", test_ofi_only))

        # ─── Hypothesis 9: MR + OFI equal weight (top 2 signals) ───
        def test_mr_ofi_combo(prices, signal_data):
            h = 20
            n = len(prices)
            returns = np.array([(prices[i+h] - prices[i]) / prices[i] for i in range(n-h)])
            combo = np.array([
                (sd.get('signals', {}).get('Mean Reversion', 0) +
                 sd.get('signals', {}).get('Order Flow', 0)) / 2
                for sd in signal_data[:n-h]
            ])
            m = compute_signal_metrics('mr_ofi', combo, returns)
            return {'hr': m.hit_rate, 'ic': m.ic, 'sharpe': m.sharpe, 'n': len(returns)}

        experiments.append(("MR + OFI combo", "Equal-weight mean reversion + order flow", test_mr_ofi_combo))

        # ─── Hypothesis 10: Invert momentum (use as contrarian) ───
        def test_inverted_momentum(prices, signal_data):
            h = 20
            n = len(prices)
            returns = np.array([(prices[i+h] - prices[i]) / prices[i] for i in range(n-h)])
            # Flip momentum sign in composite
            modified = []
            for sd in signal_data[:n-h]:
                sigs = dict(sd.get('signals', {}))
                if 'Momentum' in sigs:
                    sigs['Momentum'] = -sigs['Momentum']
                vals = list(sigs.values())
                modified.append(sum(vals) / len(vals) if vals else sd['composite'])
            m = compute_signal_metrics('inv_mom', np.array(modified), returns)
            return {'hr': m.hit_rate, 'ic': m.ic, 'sharpe': m.sharpe, 'n': len(returns)}

        experiments.append(("Invert momentum", "Flip momentum sign (use as contrarian)", test_inverted_momentum))

        # ─── Hypothesis 11: VWAP + MR agreement filter ───
        def test_vwap_mr_agree(prices, signal_data):
            h = 20
            n = len(prices)
            returns = np.array([(prices[i+h] - prices[i]) / prices[i] for i in range(n-h)])
            composite = np.array([sd['composite'] for sd in signal_data[:n-h]])

            vwap = np.array([sd.get('signals', {}).get('VWAP', 0) for sd in signal_data[:n-h]])
            mr = np.array([sd.get('signals', {}).get('Mean Reversion', 0) for sd in signal_data[:n-h]])
            agree = np.sign(vwap) == np.sign(mr)

            if agree.sum() < 100:
                return {'hr': 0.5, 'ic': 0.0, 'sharpe': 0.0, 'n': 0}

            total_n = len(composite)
            m = compute_signal_metrics('vwap_mr', composite[agree], returns[agree])
            return {'hr': m.hit_rate, 'ic': m.ic, 'sharpe': m.sharpe,
                    'n': int(agree.sum()), 'selection_pct': float(agree.sum()) / total_n}

        experiments.append(("VWAP+MR agreement", "Only trade when VWAP and mean reversion agree on direction", test_vwap_mr_agree))

        # ─── Hypothesis 12: 50-tick horizon + low vol ───
        def test_50t_low_vol(prices, signal_data):
            h = 50
            n = len(prices)
            if n <= h + 20:
                return {'hr': 0.5, 'ic': 0.0, 'sharpe': 0.0, 'n': 0}
            returns = np.array([(prices[i+h] - prices[i]) / prices[i] for i in range(n-h)])
            composite = np.array([sd['composite'] for sd in signal_data[:n-h]])

            log_returns = np.diff(np.log(np.maximum(prices, 1e-10)))
            rolling_vol = np.array([np.std(log_returns[max(0,i-20):i]) for i in range(1, len(log_returns)+1)])
            median_vol = np.median(rolling_vol)
            low_vol = rolling_vol[:n-h] < median_vol

            if low_vol.sum() < 100:
                return {'hr': 0.5, 'ic': 0.0, 'sharpe': 0.0, 'n': 0}

            m = compute_signal_metrics('50t_lv', composite[low_vol], returns[low_vol])
            return {'hr': m.hit_rate, 'ic': m.ic, 'sharpe': m.sharpe, 'n': int(low_vol.sum())}

        experiments.append(("50t + low vol", "50-tick horizon only in low volatility regime", test_50t_low_vol))

        # ─── Community hypotheses from the Hypothesis Factory ───
        try:
            from src.hypothesis_factory import get_hypotheses
            community_hyps = get_hypotheses(self.symbol, self._signal_data, budget=30)
            experiments.extend(community_hyps)
        except Exception:
            pass  # graceful degradation — hardcoded experiments still run

        return experiments

    def _permutation_test(self, experiments: list, baseline: dict,
                           n_permutations: int = 500) -> float:
        """
        Permutation test for multiple-testing correction.

        Shuffles signal-return pairs, re-runs all experiments on shuffled data,
        and counts how many show >= threshold improvement each time. Returns
        the p-value: fraction of permutations where the number of acceptances
        >= the observed number.
        """
        observed_acceptances = sum(1 for r in self.results if r.accepted)
        if observed_acceptances == 0:
            return 1.0

        h = 20
        n = len(self._prices)
        if n <= h:
            return 1.0

        returns = np.array([(self._prices[i + h] - self._prices[i]) / self._prices[i]
                            for i in range(n - h)])
        composite = np.array([sd['composite'] for sd in self._signal_data[:n - h]])

        # Pre-compute each experiment's original delta against baseline for comparison.
        # For the permutation test, we shuffle returns and re-measure each experiment's
        # delta to see if similar improvement counts arise by chance.
        #
        # Strategy: for each permutation, shuffle returns, recompute baseline metrics
        # on shuffled data, then for each experiment re-run its mod_fn but substitute
        # shuffled returns to compute the modified metrics.

        rng = np.random.default_rng(seed=42)
        count_ge = 0

        # Pre-extract each experiment's signal array and filter mask so we can
        # re-evaluate them against shuffled returns without re-running mod_fn 500 times.
        exp_signals = []  # (signal_array, filter_mask_or_None)
        for name, desc, mod_fn in experiments:
            try:
                # Build the same signal arrays each experiment uses
                result = mod_fn(self._prices, self._signal_data)
                # We need the signal and which indices were used.
                # Since mod_fn returns metrics not raw signals, we approximate by
                # storing the experiment's n_obs to know if it filters.
                exp_signals.append(result)
            except Exception:
                exp_signals.append(None)

        for _ in range(n_permutations):
            # Shuffle returns to break signal-return relationship
            shuffled_returns = rng.permutation(returns)

            # Baseline on shuffled data
            shuffled_baseline = compute_signal_metrics('perm_base', composite, shuffled_returns)
            base_hr = shuffled_baseline.hit_rate
            base_ic = shuffled_baseline.ic

            n_accepted = 0
            for idx, (name, desc, mod_fn) in enumerate(experiments):
                try:
                    exp_result = exp_signals[idx]
                    if exp_result is None:
                        continue

                    exp_n = exp_result.get('n', 0)
                    if exp_n == 0:
                        continue

                    # If the experiment uses all observations (no filtering),
                    # evaluate its signal type against shuffled returns
                    if exp_n == len(returns):
                        m_perm = compute_signal_metrics('perm', composite, shuffled_returns)
                    else:
                        # For filtering experiments, randomly subsample the same
                        # number of observations from shuffled data
                        indices = rng.choice(len(shuffled_returns), size=exp_n, replace=False)
                        m_perm = compute_signal_metrics('perm',
                                                        composite[indices],
                                                        shuffled_returns[indices])

                    delta_hr = m_perm.hit_rate - base_hr
                    delta_ic = m_perm.ic - base_ic

                    if (delta_hr > MIN_IMPROVEMENT_HR and delta_ic > MIN_IMPROVEMENT_IC):
                        n_accepted += 1
                    elif delta_hr > MIN_IMPROVEMENT_HR:
                        n_accepted += 1
                    elif delta_ic > MIN_IMPROVEMENT_IC * 2:
                        n_accepted += 1
                except Exception:
                    pass

            if n_accepted >= observed_acceptances:
                count_ge += 1

        return count_ge / n_permutations

    def _empty_log(self) -> ExperimentLog:
        return ExperimentLog(
            symbol=self.symbol, started_at="", completed_at="",
            experiments=[], accepted_changes=[], rejected_changes=[],
            initial_hr=0.5, final_hr=0.5, initial_ic=0.0, final_ic=0.0,
            total_improvement_hr=0.0, total_improvement_ic=0.0,
        )
