"""
Walk-Forward Backtesting — No lookahead, proper train/test splits.

The gold standard for validating financial signals:
1. Train on window [t, t+N] — learn which signals work
2. Test on window [t+N, t+N+M] — measure out-of-sample
3. Step forward, repeat
4. Aggregate out-of-sample results

References:
- White (2000): "A Reality Check for Data Snooping"
- Hansen (2005): "A Test for Superior Predictive Ability"
"""

import hashlib
import logging
import os
import json
import time
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta

log = logging.getLogger(__name__)

from .signal_recorder import SignalRecorder
from .metrics import compute_signal_metrics, SignalMetrics, random_baseline


@dataclass
class WindowResult:
    """Results from one train/test window."""
    window_id: int
    train_start: str
    train_end: str
    test_start: str
    test_end: str
    train_ticks: int
    test_ticks: int
    # Out-of-sample metrics (what matters)
    oos_metrics: Dict[str, Dict] = field(default_factory=dict)


@dataclass
class BacktestResult:
    """Complete walk-forward backtest results."""
    symbol: str
    start_date: str
    end_date: str
    n_windows: int
    total_oos_ticks: int
    prediction_horizon: int
    # Aggregated out-of-sample metrics
    signal_metrics: Dict[str, Dict] = field(default_factory=dict)
    # Per-window results
    windows: List[Dict] = field(default_factory=list)
    # Baseline comparison
    random_baseline: Dict = field(default_factory=dict)
    # Transaction cost analysis
    cost_analysis: Dict = field(default_factory=dict)
    # Data quality (cross-validation against yfinance)
    data_quality: Dict = field(default_factory=dict)
    # Timestamp
    completed_at: str = ""


class WalkForwardBacktest:
    """
    Walk-forward backtesting engine.

    Runs signals on historical data with rolling train/test splits.
    Measures which signals actually predict future returns.
    """

    # Cache directory for historical data
    CACHE_DIR = Path("data/historical_cache")
    CHECKPOINT_DIR = Path("data/backtest_checkpoints")

    def __init__(
        self,
        symbol: str = "AAPL",
        start_date: str = "",
        end_date: str = "",
        train_window_days: int = 20,
        test_window_days: int = 5,
        step_days: int = 5,
        prediction_horizon: int = 20,
        timeframe: str = "1Min",
        signal_weights: Dict[str, float] = None,
        run_id: str = "",
    ):
        self.symbol = symbol
        self.start_date = start_date or (datetime.now() - timedelta(days=90)).strftime("%Y-%m-%d")
        self.end_date = end_date or datetime.now().strftime("%Y-%m-%d")
        self.train_days = train_window_days
        self.test_days = test_window_days
        self.step_days = step_days
        self.horizon = prediction_horizon
        self.timeframe = timeframe
        self.signal_weights = signal_weights

        # Derive a stable run_id from parameters if not provided
        if run_id:
            self.run_id = run_id
        else:
            key = f"{self.symbol}_{self.start_date}_{self.end_date}_{self.train_days}_{self.test_days}_{self.step_days}_{self.horizon}"
            self.run_id = hashlib.sha256(key.encode()).hexdigest()[:12]

        self.CACHE_DIR.mkdir(parents=True, exist_ok=True)
        self.CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    # ── Checkpoint helpers ──────────────────────────────────────

    @property
    def _checkpoint_path(self) -> Path:
        return self.CHECKPOINT_DIR / f"{self.run_id}.json"

    def _load_checkpoint(self) -> Tuple[List, int]:
        """Load checkpoint if it exists. Returns (completed_window_results, next_index)."""
        cp = self._checkpoint_path
        if not cp.exists():
            return [], 0
        try:
            with open(cp, 'r') as f:
                data = json.load(f)
            if data.get('run_id') != self.run_id or data.get('symbol') != self.symbol:
                return [], 0
            completed = data.get('completed_windows', [])
            next_idx = data.get('next_window_index', 0)
            log.info("Resuming run %s from window %d/%d", self.run_id, next_idx, next_idx + 1)
            return completed, next_idx
        except Exception:
            return [], 0

    def _save_checkpoint(self, window_results: List[Dict], next_index: int):
        """Persist progress after each window."""
        data = {
            'run_id': self.run_id,
            'symbol': self.symbol,
            'completed_windows': window_results,
            'next_window_index': next_index,
        }
        try:
            with open(self._checkpoint_path, 'w') as f:
                json.dump(data, f)
        except Exception as e:
            log.warning("Checkpoint save failed: %s", e)

    def _delete_checkpoint(self):
        """Remove checkpoint after successful completion."""
        try:
            self._checkpoint_path.unlink(missing_ok=True)
        except Exception:
            pass

    # ── Main run ─────────────────────────────────────────────────

    def run(self, on_progress=None) -> BacktestResult:
        """
        Execute the walk-forward backtest.

        Args:
            on_progress: callback(window_id, total_windows, message)

        Returns:
            BacktestResult with all metrics
        """
        from src.engine import Engine
        from src.feeds.historical_feed import HistoricalFeed
        from src.models.signal_score import SignalScorer

        api_key = os.environ.get("ALPACA_API_KEY", "")
        api_secret = os.environ.get("ALPACA_API_SECRET", "")

        if not api_key:
            raise ValueError("ALPACA_API_KEY required for backtesting")

        # Generate window dates
        windows = self._generate_windows()
        if not windows:
            raise ValueError("No valid windows in date range")

        # Load checkpoint (resume interrupted runs)
        cached_results, start_index = self._load_checkpoint()

        all_oos_records = SignalRecorder()
        window_results = list(cached_results)

        for i, (train_start, train_end, test_start, test_end) in enumerate(windows):
            # Skip already-completed windows
            if i < start_index:
                continue

            if on_progress:
                on_progress(i, len(windows), f"Window {i+1}/{len(windows)}: {test_start} to {test_end}")

            # Create fresh engine and scorer for each window (no state leakage)
            scorer = SignalScorer()
            if self.signal_weights:
                scorer.set_weights(self.signal_weights)

            # === Train phase: warm up the trackers ===
            train_recorder = SignalRecorder()
            self._replay_window(
                api_key, api_secret, self.symbol,
                train_start, train_end, self.timeframe,
                scorer, train_recorder,
            )
            train_recorder.fill_forward_returns()

            # === Test phase: measure out-of-sample ===
            test_recorder = SignalRecorder()
            self._replay_window(
                api_key, api_secret, self.symbol,
                test_start, test_end, self.timeframe,
                scorer, test_recorder,  # scorer carries state from train
            )
            test_recorder.fill_forward_returns()

            # Compute OOS metrics
            horizon_key = f'ret_{self.horizon}'
            arrays = test_recorder.to_arrays(horizon_key)
            oos_metrics = {}

            if 'returns' in arrays and len(arrays['returns']) > 20:
                returns = arrays['returns']

                # Composite signal
                if 'composite' in arrays:
                    m = compute_signal_metrics('composite', arrays['composite'], returns)
                    oos_metrics['composite'] = asdict(m)

                # Individual signals
                for name, values in arrays.items():
                    if name in ('returns', 'composite'):
                        continue
                    m = compute_signal_metrics(name, values, returns)
                    oos_metrics[name] = asdict(m)

            # Append OOS records for aggregate analysis
            for r in test_recorder.records:
                all_oos_records.records.append(r)
                all_oos_records._prices.append(r.price)

            wr = WindowResult(
                window_id=i,
                train_start=train_start,
                train_end=train_end,
                test_start=test_start,
                test_end=test_end,
                train_ticks=train_recorder.n_records,
                test_ticks=test_recorder.n_records,
                oos_metrics=oos_metrics,
            )
            window_results.append(asdict(wr))

            # Checkpoint after each window
            self._save_checkpoint(window_results, i + 1)

        # Aggregate all OOS data
        all_oos_records.fill_forward_returns()
        horizon_key = f'ret_{self.horizon}'
        agg_arrays = all_oos_records.to_arrays(horizon_key)
        agg_metrics = {}

        if 'returns' in agg_arrays and len(agg_arrays['returns']) > 50:
            returns = agg_arrays['returns']

            if 'composite' in agg_arrays:
                m = compute_signal_metrics('composite', agg_arrays['composite'], returns)
                agg_metrics['composite'] = asdict(m)

            for name, values in agg_arrays.items():
                if name in ('returns', 'composite'):
                    continue
                m = compute_signal_metrics(name, values, returns)
                agg_metrics[name] = asdict(m)

        # Random baseline
        n_oos = len(agg_arrays.get('returns', []))
        baseline = random_baseline(max(n_oos, 100))

        # ── Transaction cost analysis ──
        # Wire the existing CostAnalysis into the backtest result so every
        # run answers: "does this signal survive real-world trading costs?"
        cost_result = {}
        try:
            from .transaction_costs import analyze_backtest_with_costs, estimate_costs_for_ticker
            returns_arr = agg_arrays.get('returns', np.array([]))
            composite_arr = agg_arrays.get('composite', np.array([]))
            prices_arr = np.array(all_oos_records._prices) if all_oos_records._prices else np.array([])

            if len(returns_arr) > 50 and len(composite_arr) > 50 and len(prices_arr) > 50:
                # Trim to same length
                min_len = min(len(returns_arr), len(composite_arr), len(prices_arr))
                r = returns_arr[:min_len]
                c = composite_arr[:min_len]
                p = prices_arr[:min_len]

                avg_price = float(np.mean(p)) if len(p) > 0 else 100.0
                cost_params = estimate_costs_for_ticker(self.symbol, price=avg_price)

                ca = analyze_backtest_with_costs(
                    gross_returns=r * 100,  # convert to %
                    signal_scores=c - 5.0,  # center around 0 (5.0 = neutral on 0-10 scale)
                    prices=p,
                    params=cost_params,
                )
                cost_result = asdict(ca)
                log.info(
                    "Cost analysis for %s: %s (net Sharpe %.2f, gross HR %.1f%% → net HR %.1f%%)",
                    self.symbol, ca.verdict, ca.net_sharpe,
                    ca.gross_hit_rate * 100, ca.net_hit_rate * 100,
                )
        except Exception as e:
            log.warning("Cost analysis failed for %s: %s", self.symbol, e)
            cost_result = {"error": str(e)}

        # ── Data quality cross-validation ──
        # Compare Alpaca data against yfinance to detect feed issues.
        data_quality = {}
        try:
            from .data_validator import fetch_and_validate
            vr = fetch_and_validate(
                self.symbol, self.start_date, self.end_date,
                resolution=self.timeframe.replace('Min', 'm').replace('Hour', 'h'),
            )
            data_quality = vr.to_dict()
            if not vr.healthy:
                log.warning(
                    "Data quality issues for %s: %d alerts",
                    self.symbol, len(vr.alerts),
                )
        except Exception as e:
            log.warning("Data validation failed for %s: %s", self.symbol, e)
            data_quality = {"error": str(e)}

        # Run completed — remove checkpoint
        self._delete_checkpoint()

        return BacktestResult(
            symbol=self.symbol,
            start_date=self.start_date,
            end_date=self.end_date,
            n_windows=len(windows),
            total_oos_ticks=n_oos,
            prediction_horizon=self.horizon,
            signal_metrics=agg_metrics,
            windows=window_results,  # already dicts from asdict()
            random_baseline=baseline,
            cost_analysis=cost_result,
            data_quality=data_quality,
            completed_at=datetime.now().isoformat(),
        )

    def _generate_windows(self) -> List[Tuple[str, str, str, str]]:
        """Generate (train_start, train_end, test_start, test_end) date tuples."""
        start = datetime.strptime(self.start_date, "%Y-%m-%d")
        end = datetime.strptime(self.end_date, "%Y-%m-%d")

        windows = []
        cursor = start

        while cursor + timedelta(days=self.train_days + self.test_days) <= end:
            train_start = cursor.strftime("%Y-%m-%d")
            train_end = (cursor + timedelta(days=self.train_days)).strftime("%Y-%m-%d")
            test_start = train_end
            test_end = (cursor + timedelta(days=self.train_days + self.test_days)).strftime("%Y-%m-%d")

            windows.append((train_start, train_end, test_start, test_end))
            cursor += timedelta(days=self.step_days)

        return windows

    def _replay_window(self, api_key: str, api_secret: str, symbol: str,
                       start: str, end: str, timeframe: str,
                       scorer, recorder: SignalRecorder):
        """
        Replay historical data through the engine for one date window.
        Records signals into the recorder.
        """
        from src.feeds.historical_feed import HistoricalFeed
        from src.models.vpin import VPINTracker
        from src.models.microprice import MicropriceTracker
        from src.models.book_imbalance import BookImbalanceTracker
        from src.models.order_flow import OrderFlowTracker
        from src.models.vwap import VWAPTracker
        from src.models.mean_reversion import MeanReversionTracker
        from src.models.momentum import MomentumTracker
        from src.models.relative_volume import RelativeVolumeTracker

        # Check cache before fetching from API
        from src.input_guard import safe_ticker
        cache_file = self.CACHE_DIR / f"{safe_ticker(symbol)}_{start}_{end}_{timeframe}.json"
        ticks = []

        if cache_file.exists():
            try:
                with open(cache_file, 'r') as f:
                    cached = json.load(f)
                from src.simulation.market_sim import MarketTick, Trade
                for item in cached:
                    trades = [Trade(**t) for t in item.get('trades', [])]
                    ticks.append(MarketTick(
                        timestamp=item['timestamp'],
                        mid_price=item['mid_price'],
                        trades=trades,
                        volatility=item.get('volatility', 0.0),
                    ))
            except Exception:
                ticks = []  # Cache corrupted, re-fetch

        if not ticks:
            try:
                feed = HistoricalFeed(
                    api_key=api_key,
                    api_secret=api_secret,
                    symbol=symbol,
                    start=start,
                    end=end,
                    timeframe=timeframe,
                )
                n = feed.load()
                while True:
                    tick = feed.next_tick()
                    if tick is None:
                        break
                    ticks.append(tick)

                # Save to cache
                try:
                    from dataclasses import asdict as _asdict
                    serializable = []
                    for tick in ticks:
                        item = {
                            'timestamp': tick.timestamp,
                            'mid_price': tick.mid_price,
                            'volatility': getattr(tick, 'volatility', 0.0),
                            'trades': [
                                {'timestamp': t.timestamp, 'price': t.price,
                                 'size': t.size, 'is_buy': t.is_buy}
                                for t in (tick.trades or [])
                            ],
                        }
                        serializable.append(item)
                    with open(cache_file, 'w') as f:
                        json.dump(serializable, f)
                except Exception:
                    pass  # Non-critical: cache write failure
            except Exception as e:
                print(f"  Warning: could not fetch {symbol} {start}-{end}: {e}")
                return

        if not ticks:
            return

        # Fresh trackers for this window
        vpin = VPINTracker(bucket_volume=300.0)
        microprice = MicropriceTracker()
        book_imb = BookImbalanceTracker()
        ofi = OrderFlowTracker()
        vwap_tracker = VWAPTracker()
        mr = MeanReversionTracker()
        mom = MomentumTracker()
        rv = RelativeVolumeTracker()

        prices = []

        for tick_num, tick in enumerate(ticks):
            mid = tick.mid_price if hasattr(tick, 'mid_price') else tick.get('mid_price', 100)
            prices.append(mid)

            # Feed trades to trackers
            trades = tick.trades if hasattr(tick, 'trades') else []
            for trade in trades:
                vol = trade.size
                is_buy = trade.is_buy if hasattr(trade, 'is_buy') else True
                vpin.add_trade(vol, is_buy)
                ofi.add_trade(vol, is_buy)
                vwap_tracker.add_trade(trade.price, vol)
                rv.add_volume(vol)

            # Compute metrics
            vpin_r = vpin.compute()
            ofi_r = ofi.compute()
            vwap_r = vwap_tracker.compute(mid)
            mr_r = mr.update(mid)
            mom_r = mom.update(mid)
            rv_r = rv.compute()
            bi_r = book_imb.update([50], [50])  # synthetic book for historical
            mp_r = microprice.update(mid - 0.01, mid + 0.01, 50, 50)

            metrics = {
                'vpin': vpin_r,
                'book_imbalance': bi_r,
                'order_flow': ofi_r,
                'microprice': mp_r,
                'momentum': mom_r,
                'mean_reversion': mr_r,
                'vwap': vwap_r,
                'relative_volume': rv_r,
            }

            # Compute composite signal
            signal = scorer.compute(metrics)

            # Record
            recorder.record(
                tick=tick_num,
                price=mid,
                signal_result=signal,
                metrics={
                    'vpin': vpin_r.vpin if hasattr(vpin_r, 'vpin') else 0,
                    'book_imbalance': bi_r.smoothed if hasattr(bi_r, 'smoothed') else 0.5,
                    'z_score': mr_r.composite_z if hasattr(mr_r, 'composite_z') else 0,
                },
                timestamp=time.time(),
            )


# ---------------------------------------------------------------------------
# Nested Walk-Forward CV — outer loop for weight optimization
# ---------------------------------------------------------------------------

@dataclass
class NestedCVResult:
    """Results from nested cross-validation."""
    symbol: str
    n_outer_folds: int
    n_inner_windows_per_fold: int
    outer_fold_results: List[Dict] = field(default_factory=list)
    # Aggregated: how well do optimized weights generalize?
    mean_oos_sharpe: float = 0.0
    std_oos_sharpe: float = 0.0
    mean_oos_hr: float = 0.0
    mean_oos_ic: float = 0.0
    # Comparison: optimized vs default weights
    default_oos_sharpe: float = 0.0
    optimization_lift: float = 0.0  # mean_oos_sharpe - default_oos_sharpe
    completed_at: str = ""


class NestedWalkForwardCV:
    """
    Nested walk-forward cross-validation for weight optimization.

    Prevents overfitting of signal weights to the walk-forward structure:

    Outer loop: K temporal folds (non-overlapping chunks of the date range)
      Inner loop: for each outer fold, run walk-forward optimization on
                  the remaining K-1 folds, then evaluate on the held-out fold.

    This ensures optimized weights are always tested on data that was never
    seen during optimization — not even indirectly through window structure.

    Reference: Varma & Simon (2006), "Bias in error estimation when using
    cross-validation for model selection"
    """

    def __init__(
        self,
        symbol: str = "AAPL",
        start_date: str = "",
        end_date: str = "",
        n_outer_folds: int = 4,
        train_window_days: int = 15,
        test_window_days: int = 5,
        prediction_horizon: int = 20,
        timeframe: str = "1Min",
    ):
        self.symbol = symbol
        self.start_date = start_date or (datetime.now() - timedelta(days=120)).strftime("%Y-%m-%d")
        self.end_date = end_date or datetime.now().strftime("%Y-%m-%d")
        self.n_outer_folds = n_outer_folds
        self.train_days = train_window_days
        self.test_days = test_window_days
        self.horizon = prediction_horizon
        self.timeframe = timeframe

    def run(self, on_progress=None) -> NestedCVResult:
        """Execute nested CV. Returns comparison of optimized vs default."""
        from src.models.signal_score import SignalScorer

        # Split date range into K non-overlapping outer folds
        start = datetime.strptime(self.start_date, "%Y-%m-%d")
        end = datetime.strptime(self.end_date, "%Y-%m-%d")
        total_days = (end - start).days
        fold_days = total_days // self.n_outer_folds

        if fold_days < self.train_days + self.test_days:
            raise ValueError(
                f"Date range too short for {self.n_outer_folds} folds. "
                f"Need {(self.train_days + self.test_days) * self.n_outer_folds}+ days."
            )

        folds = []
        for i in range(self.n_outer_folds):
            fold_start = start + timedelta(days=i * fold_days)
            fold_end = start + timedelta(days=(i + 1) * fold_days) if i < self.n_outer_folds - 1 else end
            folds.append((fold_start.strftime("%Y-%m-%d"), fold_end.strftime("%Y-%m-%d")))

        fold_results = []
        optimized_sharpes = []
        default_sharpes = []

        for outer_i in range(self.n_outer_folds):
            if on_progress:
                on_progress(outer_i, self.n_outer_folds,
                            f"Outer fold {outer_i + 1}/{self.n_outer_folds}: testing on {folds[outer_i][0]} to {folds[outer_i][1]}")

            test_fold = folds[outer_i]
            train_folds = [f for j, f in enumerate(folds) if j != outer_i]

            # --- Inner loop: optimize weights on train folds ---
            # Run walk-forward on each train fold, collect aggregate metrics
            inner_sharpes = {}
            for signal_name in SignalScorer.DEFAULT_WEIGHTS.keys():
                inner_sharpes[signal_name] = []

            for train_fold in train_folds:
                try:
                    bt = WalkForwardBacktest(
                        symbol=self.symbol,
                        start_date=train_fold[0],
                        end_date=train_fold[1],
                        train_window_days=self.train_days,
                        test_window_days=self.test_days,
                        step_days=self.test_days,
                        prediction_horizon=self.horizon,
                        timeframe=self.timeframe,
                    )
                    result = bt.run()

                    # Collect per-signal Sharpe from this inner fold
                    for sig_name, metrics in result.signal_metrics.items():
                        if sig_name in inner_sharpes:
                            inner_sharpes[sig_name].append(metrics.get('sharpe', 0))

                except Exception as e:
                    print(f"  Nested CV inner fold {train_fold} failed: {e}")
                    continue

            # Derive optimized weights from inner-fold performance
            # Weight = max(0, mean_sharpe) for each signal, then normalize
            optimized = {}
            for sig_name, sharpes in inner_sharpes.items():
                if sharpes:
                    optimized[sig_name] = max(0.0, float(np.mean(sharpes)))
                else:
                    optimized[sig_name] = 0.0

            total_w = sum(optimized.values())
            if total_w > 0:
                optimized = {k: v / total_w for k, v in optimized.items()}
            else:
                optimized = dict(SignalScorer.DEFAULT_WEIGHTS)

            # --- Outer evaluation: test optimized weights on held-out fold ---
            try:
                # With optimized weights
                bt_opt = WalkForwardBacktest(
                    symbol=self.symbol,
                    start_date=test_fold[0],
                    end_date=test_fold[1],
                    train_window_days=self.train_days,
                    test_window_days=self.test_days,
                    step_days=self.test_days,
                    prediction_horizon=self.horizon,
                    timeframe=self.timeframe,
                    signal_weights=optimized,
                )
                opt_result = bt_opt.run()
                opt_sharpe = opt_result.signal_metrics.get('composite', {}).get('sharpe', 0)
                opt_hr = opt_result.signal_metrics.get('composite', {}).get('hit_rate', 0.5)
                opt_ic = opt_result.signal_metrics.get('composite', {}).get('ic', 0)

                # With default weights (baseline)
                bt_def = WalkForwardBacktest(
                    symbol=self.symbol,
                    start_date=test_fold[0],
                    end_date=test_fold[1],
                    train_window_days=self.train_days,
                    test_window_days=self.test_days,
                    step_days=self.test_days,
                    prediction_horizon=self.horizon,
                    timeframe=self.timeframe,
                )
                def_result = bt_def.run()
                def_sharpe = def_result.signal_metrics.get('composite', {}).get('sharpe', 0)

                fold_results.append({
                    'fold': outer_i,
                    'test_range': f"{test_fold[0]} to {test_fold[1]}",
                    'optimized_sharpe': opt_sharpe,
                    'optimized_hr': opt_hr,
                    'optimized_ic': opt_ic,
                    'default_sharpe': def_sharpe,
                    'lift': opt_sharpe - def_sharpe,
                    'top_weights': sorted(optimized.items(), key=lambda x: x[1], reverse=True)[:5],
                })
                optimized_sharpes.append(opt_sharpe)
                default_sharpes.append(def_sharpe)

            except Exception as e:
                print(f"  Nested CV outer fold {outer_i} eval failed: {e}")
                continue

        # Aggregate
        mean_opt = float(np.mean(optimized_sharpes)) if optimized_sharpes else 0
        std_opt = float(np.std(optimized_sharpes)) if len(optimized_sharpes) > 1 else 0
        mean_def = float(np.mean(default_sharpes)) if default_sharpes else 0
        mean_hr = float(np.mean([f.get('optimized_hr', 0.5) for f in fold_results])) if fold_results else 0.5
        mean_ic = float(np.mean([f.get('optimized_ic', 0) for f in fold_results])) if fold_results else 0

        return NestedCVResult(
            symbol=self.symbol,
            n_outer_folds=self.n_outer_folds,
            n_inner_windows_per_fold=len(folds) - 1,
            outer_fold_results=fold_results,
            mean_oos_sharpe=round(mean_opt, 6),
            std_oos_sharpe=round(std_opt, 6),
            mean_oos_hr=round(mean_hr, 4),
            mean_oos_ic=round(mean_ic, 6),
            default_oos_sharpe=round(mean_def, 6),
            optimization_lift=round(mean_opt - mean_def, 6),
            completed_at=datetime.now().isoformat(),
        )
