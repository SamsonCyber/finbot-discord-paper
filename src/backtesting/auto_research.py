"""
Auto-Research Loop — Iteratively improve signal weights.

The loop:
1. Run walk-forward backtest with current weights
2. Measure out-of-sample IC for each signal
3. Compute new weights (IC-based with shrinkage)
4. Re-run backtest with new weights
5. Compare: did the composite Sharpe improve?
6. If yes: keep new weights. If no: increase shrinkage.
7. Repeat until convergence or max iterations.

One command: python -m src.backtesting.auto_research --symbol AAPL
"""

import json
import time
import os
from pathlib import Path
from typing import Dict, List, Optional
from dataclasses import dataclass, field, asdict

from .walk_forward import WalkForwardBacktest, BacktestResult
from .weight_optimizer import ic_weights, adaptive_shrinkage, compute_improvement


@dataclass
class IterationResult:
    """Results from one optimization iteration."""
    iteration: int
    weights: Dict[str, float]
    composite_sharpe: float
    composite_hit_rate: float
    composite_brier: float
    composite_ic: float
    per_signal_ic: Dict[str, float]
    signals_zeroed: List[str]
    improvement_pct: float
    shrinkage: float
    duration_seconds: float


@dataclass
class ResearchResult:
    """Complete auto-research results."""
    symbol: str
    start_date: str
    end_date: str
    iterations: List[IterationResult]
    best_iteration: int
    best_weights: Dict[str, float]
    best_sharpe: float
    initial_sharpe: float
    total_improvement_pct: float
    converged: bool
    completed_at: str


class AutoResearchLoop:
    """
    Iteratively optimize signal weights using walk-forward backtesting.
    """

    OUTPUT_DIR = Path("data/research")

    def __init__(
        self,
        symbol: str = "AAPL",
        start_date: str = "",
        end_date: str = "",
        train_window_days: int = 20,
        test_window_days: int = 5,
        max_iterations: int = 10,
        convergence_threshold: float = 0.5,  # stop if improvement < 0.5%
        prediction_horizon: int = 20,
    ):
        from src.input_guard import safe_ticker
        self.symbol = safe_ticker(symbol)
        self.start_date = start_date
        self.end_date = end_date
        self.train_days = train_window_days
        self.test_days = test_window_days
        self.max_iterations = max_iterations
        self.convergence_threshold = convergence_threshold
        self.horizon = prediction_horizon

        self.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    def _checkpoint_path(self) -> Path:
        return self.OUTPUT_DIR / f"checkpoint_{self.symbol}.json"

    def _save_checkpoint(self, iterations, current_weights, best_sharpe,
                         best_weights, best_iteration, initial_sharpe, next_i):
        checkpoint = {
            "iterations": iterations,
            "current_weights": current_weights,
            "best_sharpe": best_sharpe,
            "best_weights": best_weights,
            "best_iteration": best_iteration,
            "initial_sharpe": initial_sharpe,
            "next_i": next_i,
        }
        with open(self._checkpoint_path(), 'w') as f:
            json.dump(checkpoint, f, indent=2)

    def _load_checkpoint(self):
        cp_path = self._checkpoint_path()
        if cp_path.exists():
            try:
                with open(cp_path, 'r') as f:
                    return json.load(f)
            except Exception:
                return None
        return None

    def _clear_checkpoint(self):
        cp_path = self._checkpoint_path()
        if cp_path.exists():
            cp_path.unlink()

    def run(self, on_progress=None) -> ResearchResult:
        """
        Execute the auto-research loop.

        Args:
            on_progress: callback(iteration, message)
        """
        iterations = []
        current_weights = None  # None = use defaults
        best_sharpe = -999.0
        best_weights = None
        best_iteration = 0
        initial_sharpe = None
        start_i = 0

        # Resume from checkpoint if available
        checkpoint = self._load_checkpoint()
        if checkpoint is not None:
            iterations = checkpoint["iterations"]
            current_weights = checkpoint["current_weights"]
            best_sharpe = checkpoint["best_sharpe"]
            best_weights = checkpoint["best_weights"]
            best_iteration = checkpoint["best_iteration"]
            initial_sharpe = checkpoint["initial_sharpe"]
            start_i = checkpoint["next_i"]
            if on_progress:
                on_progress(start_i, f"Resuming from checkpoint at iteration {start_i + 1}")

        for i in range(start_i, self.max_iterations):
            t0 = time.time()

            if on_progress:
                on_progress(i, f"Iteration {i+1}/{self.max_iterations}: running backtest...")

            # Run walk-forward backtest
            bt = WalkForwardBacktest(
                symbol=self.symbol,
                start_date=self.start_date,
                end_date=self.end_date,
                train_window_days=self.train_days,
                test_window_days=self.test_days,
                prediction_horizon=self.horizon,
                signal_weights=current_weights,
            )

            try:
                result = bt.run(on_progress=lambda w, t, msg: (
                    on_progress(i, f"Iter {i+1}, {msg}") if on_progress else None
                ))
            except Exception as e:
                if on_progress:
                    on_progress(i, f"Backtest failed: {e}")
                break

            # Extract metrics
            composite = result.signal_metrics.get('composite', {})
            composite_sharpe = composite.get('sharpe', 0.0)
            composite_hr = composite.get('hit_rate', 0.5)
            composite_brier = composite.get('brier_score', 0.25)
            composite_ic = composite.get('ic', 0.0)

            if initial_sharpe is None:
                initial_sharpe = composite_sharpe

            # Per-signal ICs
            per_signal_ic = {}
            for name, metrics in result.signal_metrics.items():
                if name != 'composite':
                    per_signal_ic[name] = metrics.get('ic', 0.0)

            # Compute improvement
            prev_sharpe = iterations[-1]['composite_sharpe'] if iterations else 0.0
            improvement = compute_improvement(prev_sharpe, composite_sharpe) if iterations else 0.0

            # Track best
            if composite_sharpe > best_sharpe:
                best_sharpe = composite_sharpe
                best_weights = current_weights.copy() if current_weights else None
                best_iteration = i

            # Signals that got zeroed (negative IC)
            zeroed = [k for k, v in per_signal_ic.items() if v <= 0]

            duration = time.time() - t0

            iter_result = IterationResult(
                iteration=i,
                weights=current_weights or {},
                composite_sharpe=composite_sharpe,
                composite_hit_rate=composite_hr,
                composite_brier=composite_brier,
                composite_ic=composite_ic,
                per_signal_ic=per_signal_ic,
                signals_zeroed=zeroed,
                improvement_pct=improvement,
                shrinkage=adaptive_shrinkage(
                    result.total_oos_ticks, len(per_signal_ic)
                ) if per_signal_ic else 0.5,
                duration_seconds=duration,
            )
            iterations.append(asdict(iter_result))

            # Save checkpoint after each iteration
            self._save_checkpoint(
                iterations, current_weights, best_sharpe,
                best_weights, best_iteration, initial_sharpe, i + 1,
            )

            # Print progress
            sig_str = f"{'*' if composite_sharpe == best_sharpe else ' '}"
            print(f"  {sig_str} Iter {i+1}: Sharpe={composite_sharpe:.3f}, "
                  f"HR={composite_hr:.1%}, IC={composite_ic:.4f}, "
                  f"Brier={composite_brier:.4f}, "
                  f"zeroed={len(zeroed)}/{len(per_signal_ic)}, "
                  f"{duration:.1f}s")

            # Check convergence
            if i > 0 and abs(improvement) < self.convergence_threshold:
                if on_progress:
                    on_progress(i, f"Converged (improvement {improvement:.2f}% < {self.convergence_threshold}%)")
                break

            # Compute new weights for next iteration
            if per_signal_ic:
                shrinkage = adaptive_shrinkage(result.total_oos_ticks, len(per_signal_ic))
                current_weights = ic_weights(per_signal_ic, shrinkage)

        # Final result
        total_improvement = compute_improvement(
            initial_sharpe or 0, best_sharpe
        ) if initial_sharpe is not None else 0.0

        research_result = ResearchResult(
            symbol=self.symbol,
            start_date=self.start_date,
            end_date=self.end_date,
            iterations=iterations,
            best_iteration=best_iteration,
            best_weights=best_weights or {},
            best_sharpe=best_sharpe,
            initial_sharpe=initial_sharpe or 0.0,
            total_improvement_pct=total_improvement,
            converged=len(iterations) < self.max_iterations,
            completed_at=time.strftime("%Y-%m-%d %H:%M:%S"),
        )

        # Save to disk
        output_file = self.OUTPUT_DIR / f"research_{self.symbol}_{int(time.time())}.json"
        with open(output_file, 'w') as f:
            json.dump(asdict(research_result), f, indent=2)
        print(f"\n  Results saved to {output_file}")

        # Clear checkpoint on successful completion
        self._clear_checkpoint()

        return research_result
