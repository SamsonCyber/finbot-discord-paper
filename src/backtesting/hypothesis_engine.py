"""
Hypothesis Engine — Auto-generates and tests dozens of signal hypotheses.

Unlike the original 12-hypothesis engine, this system:
1. Generates hypotheses PROGRAMMATICALLY across multiple dimensions
2. Tests on 2-year hourly data (not just 7 weeks of minute data)
3. Uses walk-forward OOS validation (not single-window A/B)
4. Applies Benjamini-Hochberg FDR correction automatically
5. Tracks cumulative improvement with proper stacking
6. Discovers resolution-dependent signal behavior

Hypothesis Categories:
A. Signal Selection    — which signals to include/exclude
B. Signal Combination  — different weighting schemes
C. Regime Filters      — when to trade (vol, trend, event)
D. Resolution          — optimal prediction horizon
E. Algorithm Variants  — different scoring/combination methods
F. Event Conditioning  — adjust for known market events
G. Cross-Signal        — interaction effects between signal pairs

Usage:
    engine = HypothesisEngine('AAPL', '2024-06-01', '2026-03-20')
    results = engine.run_all()
"""

import logging

log = logging.getLogger(__name__)

import json
import time
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Callable, Optional, Tuple
from dataclasses import dataclass, asdict, field
from datetime import datetime, timedelta

from .data_fetcher import fetch_bars, compute_signals_from_bars
from .metrics import (
    hit_rate, information_coefficient, compute_signal_metrics,
    hit_rate_filtered,
)
from .weight_optimizer import ic_weights, adaptive_shrinkage
from .event_correlator import FOMC_DATES, MAJOR_EVENTS

# ── Constants ─────────────────────────────────────────────────

SIGNAL_NAMES = [
    'vpin', 'book_imbalance', 'order_flow', 'microprice',
    'momentum', 'mean_reversion', 'vwap', 'relative_volume',
    'low_vol', 'r_squared_trend', 'residual_momentum',
]

BARS_PER_DAY = 7   # ~7 hourly bars per trading day (9:30-16:00)
REPORT_DIR = Path("data/research")
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Minimum improvement thresholds
MIN_IMPROVEMENT_HR = 0.005   # 0.5 percentage points
MIN_IMPROVEMENT_IC = 0.005   # 0.005 IC

# Walk-forward parameters
TRAIN_DAYS = 60              # 60 trading days (~3 months) per train window
TEST_DAYS = 20               # 20 trading days (~1 month) per test window
STEP_DAYS = 20               # step forward by 1 month each fold

N_PERMUTATIONS = 100         # per-hypothesis permutation shuffles


# ── Data classes ──────────────────────────────────────────────


@dataclass
class Hypothesis:
    """A single testable hypothesis."""
    id: str               # e.g., "A3", "C2", "G5"
    category: str         # 'signal_selection', 'combination', 'regime', etc.
    name: str
    description: str
    apply_fn: Callable    # (composite, returns, per_signal, prices, timestamps) -> (mod_composite, mod_returns, mask)


@dataclass
class HypothesisResult:
    """Outcome of testing a single hypothesis."""
    hypothesis_id: str
    hypothesis_name: str
    category: str
    description: str
    baseline_hr: float
    baseline_ic: float
    modified_hr: float
    modified_ic: float
    delta_hr: float
    delta_ic: float
    p_value: float           # from permutation test
    bh_significant: bool     # survives Benjamini-Hochberg
    n_observations: int
    selection_pct: float     # what fraction of data was used
    accepted: bool
    reason: str


@dataclass
class EngineReport:
    """Full report from a hypothesis engine run."""
    symbol: str
    period: str
    horizon_bars: int
    total_hypotheses: int
    accepted_count: int
    bh_survivors: int
    results: List[Dict]
    best_config: Dict
    improvement_hr: float
    improvement_ic: float


# ── Hypothesis Engine ─────────────────────────────────────────


class HypothesisEngine:
    """
    Auto-generates and tests signal hypotheses on 2-year hourly data.

    Walk-forward methodology: for each hypothesis, slide a train/test
    window across the full dataset and average OOS metrics.
    """

    def __init__(self, symbol: str, start: str, end: str,
                 horizon_bars: int = 1):
        self.symbol = symbol.upper()
        self.start = start
        self.end = end
        self.horizon_bars = horizon_bars

        # Data arrays (populated by _load_data)
        self._prices: Optional[np.ndarray] = None
        self._composites: Optional[np.ndarray] = None
        self._returns_1bar: Optional[np.ndarray] = None
        self._per_signal: Optional[Dict[str, np.ndarray]] = None
        self._timestamps: Optional[List[str]] = None

        # Macro regime data (populated lazily by _load_macro_data)
        self._macro_data: Optional[Dict[str, pd.DataFrame]] = None

        # Generate hypotheses eagerly so len(engine.hypotheses) works
        self.hypotheses: List[Hypothesis] = self._generate_hypotheses()
        self.results: List[HypothesisResult] = []

    # ── Data loading ──────────────────────────────────────────

    def _load_data(self):
        """Fetch hourly bars and compute signals."""
        bars = fetch_bars(self.symbol, self.start, self.end, resolution='1h')
        if not bars:
            log.info(f"  [HypothesisEngine] No bars for {self.symbol}")
            return

        self._timestamps = [b.timestamp for b in bars]
        composites, prices, returns_1bar, per_signal = compute_signals_from_bars(bars)

        # CRITICAL: compute forward returns so signal[i] predicts future return.
        # Without forward shift, signal[i] correlates with the return that already
        # happened TO bar i (look-ahead bias), inflating IC from ~0.05 to ~0.30.
        h = self.horizon_bars
        if h == 1:
            # Original 1-bar shift: returns_fwd[i] = (price[i+1] - price[i]) / price[i]
            returns_fwd = np.zeros_like(returns_1bar)
            returns_fwd[:-1] = returns_1bar[1:]
            returns_fwd[-1] = 0.0
        else:
            # Multi-bar: actual price change over h bars
            # returns_fwd[i] = (price[i+h] - price[i]) / price[i]
            fwd = self._forward_returns(prices, h)
            returns_fwd = np.concatenate([fwd, np.zeros(h)])

        self._prices = prices
        self._composites = composites
        self._returns_1bar = returns_fwd
        self._per_signal = per_signal

        horizon_label = f"h={h}" if h > 1 else "1-bar"
        log.info(f"  [HypothesisEngine] Loaded {len(bars)} hourly bars "
              f"for {self.symbol} ({self.start} to {self.end}), "
              f"horizon={horizon_label}")

    def _load_macro_data(self) -> Dict[str, pd.DataFrame]:
        """
        Fetch daily macro data for regime filters (VIX, VIX3M, HYG, LQD, sector ETFs).
        Cached so multiple hypotheses share the same download.
        """
        if self._macro_data is not None:
            return self._macro_data

        self._macro_data = {}
        try:
            import yfinance as yf

            # VIX term structure data
            vix_data = yf.download(
                "^VIX ^VIX3M", start=self.start, end=self.end,
                interval="1d", progress=False, threads=True,
            )
            if not vix_data.empty:
                self._macro_data['vix_term'] = vix_data

            # Credit spread data (HYG = high yield, LQD = investment grade)
            credit_data = yf.download(
                "HYG LQD", start=self.start, end=self.end,
                interval="1d", progress=False, threads=True,
            )
            if not credit_data.empty:
                self._macro_data['credit'] = credit_data

            # Sector ETFs for breadth (9 SPDR sectors)
            sector_tickers = "XLK XLF XLE XLV XLI XLU XLRE XLY XLP"
            sector_data = yf.download(
                sector_tickers, start=self.start, end=self.end,
                interval="1d", progress=False, threads=True,
            )
            if not sector_data.empty:
                self._macro_data['sectors'] = sector_data

            log.info(f"  [HypothesisEngine] Loaded macro regime data "
                  f"({self.start} to {self.end})")

        except Exception as e:
            log.warning(f"  [HypothesisEngine] Failed to load macro data: {e}")

        return self._macro_data

    def _get_daily_vix_ratio(self) -> Dict[str, float]:
        """
        Return {date_str: VIX/VIX3M ratio} for each trading day.
        Cached after first call.
        """
        if hasattr(self, '_vix_ratio_cache'):
            return self._vix_ratio_cache
        macro = self._load_macro_data()
        vix_data = macro.get('vix_term')
        if vix_data is None or vix_data.empty:
            return {}

        ratios = {}
        try:
            vix_close = vix_data['Close']['^VIX'].dropna()
            vix3m_close = vix_data['Close']['^VIX3M'].dropna()
            # Align on shared dates
            common = vix_close.index.intersection(vix3m_close.index)
            for dt in common:
                v = float(vix_close.loc[dt])
                v3m = float(vix3m_close.loc[dt])
                if v3m > 0:
                    ratios[dt.strftime('%Y-%m-%d')] = v / v3m
        except Exception:
            pass
        self._vix_ratio_cache = ratios
        return ratios

    def _get_daily_credit_change(self) -> Dict[str, float]:
        """
        Return {date_str: 20-day % change in HYG/LQD ratio}.
        Positive = credit improving (risk-on).
        Cached after first call.
        """
        if hasattr(self, '_credit_cache'):
            return self._credit_cache
        macro = self._load_macro_data()
        credit_data = macro.get('credit')
        if credit_data is None or credit_data.empty:
            return {}

        changes = {}
        try:
            hyg = credit_data['Close']['HYG'].dropna()
            lqd = credit_data['Close']['LQD'].dropna()
            common = hyg.index.intersection(lqd.index)
            hyg = hyg.loc[common]
            lqd = lqd.loc[common]
            ratio = hyg / lqd
            pct_change_20d = ratio.pct_change(periods=20)
            for dt, val in pct_change_20d.items():
                if not np.isnan(val):
                    changes[dt.strftime('%Y-%m-%d')] = float(val)
        except Exception:
            pass
        self._credit_cache = changes
        return changes

    def _get_daily_breadth(self) -> Dict[str, float]:
        """
        Return {date_str: fraction of sectors above their 50-day SMA}.
        Cached after first call to avoid repeated pandas index operations
        that trigger numpy/pandas segfaults under heavy permutation testing.
        """
        if hasattr(self, '_breadth_cache'):
            return self._breadth_cache
        try:
            macro = self._load_macro_data()
            sector_data = macro.get('sectors')
            if sector_data is None:
                return {}
            if hasattr(sector_data, 'empty') and sector_data.empty:
                return {}
        except Exception:
            return {}

        breadth = {}
        sector_tickers = ['XLK', 'XLF', 'XLE', 'XLV', 'XLI', 'XLU', 'XLRE', 'XLY', 'XLP']
        try:
            closes = {}
            for ticker in sector_tickers:
                try:
                    closes[ticker] = sector_data['Close'][ticker].dropna()
                except (KeyError, TypeError):
                    continue

            if not closes:
                return {}

            # Get common dates
            all_dates = None
            for series in closes.values():
                if all_dates is None:
                    all_dates = set(series.index)
                else:
                    all_dates = all_dates.intersection(series.index)
            if not all_dates:
                return {}

            all_dates = sorted(all_dates)
            for dt in all_dates:
                above_count = 0
                total = 0
                for ticker, series in closes.items():
                    if dt not in series.index:
                        continue
                    # 50-day SMA
                    idx = series.index.get_loc(dt)
                    if idx < 50:
                        continue
                    sma50 = float(series.iloc[max(0, idx - 49):idx + 1].mean())
                    price = float(series.loc[dt])
                    total += 1
                    if price > sma50:
                        above_count += 1
                if total > 0:
                    breadth[dt.strftime('%Y-%m-%d')] = above_count / total
        except Exception:
            pass
        self._breadth_cache = breadth
        return breadth

    def _get_spy_trend(self) -> Dict[str, bool]:
        """Return {date_str: True if SPY above 50-day SMA, False otherwise}."""
        try:
            spy_bars = fetch_bars('SPY', self.start, self.end, resolution='1d')
            if not spy_bars:
                return {}
            prices = [b.close for b in spy_bars]
            dates = [b.timestamp[:10] for b in spy_bars]
            result = {}
            for i in range(50, len(prices)):
                sma50 = sum(prices[i - 49:i + 1]) / 50
                result[dates[i]] = prices[i] > sma50
            return result
        except Exception:
            return {}

    # ── Reusable helpers ──────────────────────────────────────

    def _recompute_composite(self, per_signal: Dict[str, np.ndarray],
                             weights: Dict[str, float]) -> np.ndarray:
        """Recompute composite from per-signal arrays with given weights."""
        n = len(next(iter(per_signal.values())))
        composite = np.zeros(n)
        total_w = sum(abs(w) for w in weights.values())
        if total_w < 1e-12:
            return composite
        for sig, w in weights.items():
            if sig in per_signal:
                composite += per_signal[sig] * (w / total_w)
        return composite

    def _forward_returns(self, prices: np.ndarray, horizon: int) -> np.ndarray:
        """Compute forward returns over a given horizon."""
        n = len(prices)
        if n <= horizon:
            return np.array([])
        return np.array([
            (prices[i + horizon] - prices[i]) / prices[i]
            for i in range(n - horizon)
        ])

    def _rolling_vol(self, prices: np.ndarray, window: int = 20) -> np.ndarray:
        """Rolling log-return standard deviation."""
        log_ret = np.diff(np.log(np.maximum(prices, 1e-8)))
        vol = np.zeros(len(log_ret))
        for i in range(len(log_ret)):
            start = max(0, i - window + 1)
            vol[i] = np.std(log_ret[start:i + 1]) if i > 0 else 0.0
        # Pad to match prices length
        return np.concatenate([[0.0], vol])

    def _rolling_sma(self, prices: np.ndarray, window: int = 50) -> np.ndarray:
        """Simple moving average."""
        sma = np.zeros(len(prices))
        for i in range(len(prices)):
            start = max(0, i - window + 1)
            sma[i] = np.mean(prices[start:i + 1])
        return sma

    def _date_from_timestamp(self, ts: str) -> str:
        """Extract YYYY-MM-DD from an ISO timestamp."""
        return ts[:10]

    def _hour_from_timestamp(self, ts: str) -> int:
        """Extract hour from an ISO timestamp."""
        try:
            # Handle various formats: 2024-06-01T10:00:00-04:00, etc.
            for fmt in ("%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%dT%H:%M:%S",
                        "%Y-%m-%d %H:%M:%S%z", "%Y-%m-%d %H:%M:%S"):
                try:
                    dt = datetime.strptime(ts, fmt)
                    return dt.hour
                except ValueError:
                    continue
            # Fallback: grab characters directly
            return int(ts[11:13]) if len(ts) > 12 else 12
        except Exception:
            return 12

    # ── Hypothesis generation ─────────────────────────────────

    def _generate_hypotheses(self) -> List[Hypothesis]:
        hypotheses: List[Hypothesis] = []
        idx = 0

        # ── A. Signal Selection (8 hypotheses) ───────────────
        for sig in SIGNAL_NAMES:
            def _drop(composite, returns, per_signal, prices, timestamps,
                      _sig=sig):
                weights = {s: (0.0 if s == _sig else 1.0) for s in SIGNAL_NAMES}
                mod = self._recompute_composite(per_signal, weights)
                n = min(len(mod), len(returns))
                return mod[:n], returns[:n], np.ones(n, dtype=bool)

            hypotheses.append(Hypothesis(
                id=f'A{idx}', category='signal_selection',
                name=f'Drop {sig}',
                description=f'Remove {sig} from composite (set weight to 0)',
                apply_fn=_drop,
            ))
            idx += 1

        # ── B. Signal Combination (6 hypotheses) ─────────────
        def _mr_only(composite, returns, per_signal, prices, timestamps):
            sig = per_signal.get('mean_reversion', composite)
            n = min(len(sig), len(returns))
            return sig[:n], returns[:n], np.ones(n, dtype=bool)

        hypotheses.append(Hypothesis(
            id=f'B0', category='combination',
            name='MR only',
            description='Only mean-reversion signal (strongest universal)',
            apply_fn=_mr_only,
        ))

        def _ofi_only(composite, returns, per_signal, prices, timestamps):
            sig = per_signal.get('order_flow', composite)
            n = min(len(sig), len(returns))
            return sig[:n], returns[:n], np.ones(n, dtype=bool)

        hypotheses.append(Hypothesis(
            id='B1', category='combination',
            name='OFI only',
            description='Only order flow signal',
            apply_fn=_ofi_only,
        ))

        def _mr_ofi_equal(composite, returns, per_signal, prices, timestamps):
            weights = {s: 0.0 for s in SIGNAL_NAMES}
            weights['mean_reversion'] = 0.5
            weights['order_flow'] = 0.5
            mod = self._recompute_composite(per_signal, weights)
            n = min(len(mod), len(returns))
            return mod[:n], returns[:n], np.ones(n, dtype=bool)

        hypotheses.append(Hypothesis(
            id='B2', category='combination',
            name='MR + OFI equal',
            description='Equal-weight mean-reversion + order flow only',
            apply_fn=_mr_ofi_equal,
        ))

        def _top3_by_ic(composite, returns, per_signal, prices, timestamps):
            # Compute IC for each signal on provided data
            ics = {}
            n = min(len(composite), len(returns))
            for s in SIGNAL_NAMES:
                if s in per_signal:
                    arr = per_signal[s][:n]
                    ics[s] = abs(information_coefficient(arr, returns[:n]))
                else:
                    ics[s] = 0.0
            # Top 3 by |IC|
            ranked = sorted(ics.items(), key=lambda x: x[1], reverse=True)[:3]
            weights = {s: 0.0 for s in SIGNAL_NAMES}
            for s, ic_val in ranked:
                weights[s] = 1.0
            mod = self._recompute_composite(per_signal, weights)
            return mod[:n], returns[:n], np.ones(n, dtype=bool)

        hypotheses.append(Hypothesis(
            id='B3', category='combination',
            name='Top-3 by IC',
            description='Dynamic selection: keep only 3 signals with highest |IC|',
            apply_fn=_top3_by_ic,
        ))

        def _inv_vol_weight(composite, returns, per_signal, prices, timestamps):
            n = min(len(composite), len(returns))
            weights = {}
            for s in SIGNAL_NAMES:
                if s in per_signal:
                    v = np.std(per_signal[s][:n])
                    weights[s] = 1.0 / max(v, 1e-8)
                else:
                    weights[s] = 1.0
            mod = self._recompute_composite(per_signal, weights)
            return mod[:n], returns[:n], np.ones(n, dtype=bool)

        hypotheses.append(Hypothesis(
            id='B4', category='combination',
            name='Inverse-vol weighted',
            description='Signals with lower variance get more weight',
            apply_fn=_inv_vol_weight,
        ))

        def _rank_weight(composite, returns, per_signal, prices, timestamps):
            n = min(len(composite), len(returns))
            ics = {}
            for s in SIGNAL_NAMES:
                if s in per_signal:
                    ics[s] = abs(information_coefficient(per_signal[s][:n], returns[:n]))
                else:
                    ics[s] = 0.0
            ranked = sorted(ics.items(), key=lambda x: x[1], reverse=True)
            weights = {}
            for rank, (s, _) in enumerate(ranked):
                weights[s] = max(len(SIGNAL_NAMES) - rank, 1)
            mod = self._recompute_composite(per_signal, weights)
            return mod[:n], returns[:n], np.ones(n, dtype=bool)

        hypotheses.append(Hypothesis(
            id='B5', category='combination',
            name='Rank-based weighting',
            description='Rank signals by IC, assign linearly decreasing weights',
            apply_fn=_rank_weight,
        ))

        # ── C. Regime Filters (8 hypotheses) ──────────────────
        def _make_vol_filter(above: bool):
            def _fn(composite, returns, per_signal, prices, timestamps):
                n = min(len(composite), len(returns), len(prices))
                vol = self._rolling_vol(prices[:n + 1])[:n]
                median_vol = np.median(vol[vol > 0]) if np.any(vol > 0) else 0.0
                if above:
                    mask = vol >= median_vol
                else:
                    mask = vol < median_vol
                # Require minimum observations
                if mask.sum() < 50:
                    mask = np.ones(n, dtype=bool)
                return composite[:n], returns[:n], mask
            return _fn

        hypotheses.append(Hypothesis(
            id='C0', category='regime',
            name='Low-vol only',
            description='Only trade when rolling vol is below median',
            apply_fn=_make_vol_filter(above=False),
        ))
        hypotheses.append(Hypothesis(
            id='C1', category='regime',
            name='High-vol only',
            description='Only trade when rolling vol is above median',
            apply_fn=_make_vol_filter(above=True),
        ))

        def _trending_filter(composite, returns, per_signal, prices, timestamps):
            n = min(len(composite), len(returns), len(prices))
            sma = self._rolling_sma(prices[:n], window=50)
            mask = prices[:n] > sma
            if mask.sum() < 50:
                mask = np.ones(n, dtype=bool)
            return composite[:n], returns[:n], mask

        hypotheses.append(Hypothesis(
            id='C2', category='regime',
            name='Trending up only',
            description='Only trade when price is above 50-bar SMA',
            apply_fn=_trending_filter,
        ))

        def _mean_reverting_filter(composite, returns, per_signal, prices, timestamps):
            n = min(len(composite), len(returns), len(prices))
            sma = self._rolling_sma(prices[:n], window=50)
            # "Near SMA" = within 1% of SMA
            dist = np.abs(prices[:n] - sma) / np.maximum(sma, 1e-8)
            mask = dist < 0.01
            if mask.sum() < 50:
                # Loosen to 2%
                mask = dist < 0.02
            if mask.sum() < 50:
                mask = np.ones(n, dtype=bool)
            return composite[:n], returns[:n], mask

        hypotheses.append(Hypothesis(
            id='C3', category='regime',
            name='Mean-reverting range',
            description='Only trade when price is near 50-bar SMA (within 1-2%)',
            apply_fn=_mean_reverting_filter,
        ))

        def _make_volume_filter(high: bool):
            def _fn(composite, returns, per_signal, prices, timestamps):
                n = min(len(composite), len(returns))
                rv = per_signal.get('relative_volume', np.ones(n))[:n]
                if high:
                    mask = rv > 1.5
                else:
                    mask = rv <= 1.0
                if mask.sum() < 50:
                    mask = np.ones(n, dtype=bool)
                return composite[:n], returns[:n], mask
            return _fn

        hypotheses.append(Hypothesis(
            id='C4', category='regime',
            name='High-volume only',
            description='Only trade when relative volume > 1.5x average',
            apply_fn=_make_volume_filter(high=True),
        ))
        hypotheses.append(Hypothesis(
            id='C5', category='regime',
            name='Low-volume only',
            description='Only trade when relative volume <= 1.0x average',
            apply_fn=_make_volume_filter(high=False),
        ))

        def _make_time_filter(morning: bool):
            def _fn(composite, returns, per_signal, prices, timestamps):
                n = min(len(composite), len(returns))
                if timestamps is None:
                    return composite[:n], returns[:n], np.ones(n, dtype=bool)
                hours = np.array([self._hour_from_timestamp(t) for t in timestamps[:n]])
                if morning:
                    mask = hours < 13  # before 1 PM
                else:
                    mask = hours >= 13  # 1 PM and after
                if mask.sum() < 50:
                    mask = np.ones(n, dtype=bool)
                return composite[:n], returns[:n], mask
            return _fn

        hypotheses.append(Hypothesis(
            id='C6', category='regime',
            name='Morning hours only',
            description='Only trade in morning session (before 1 PM)',
            apply_fn=_make_time_filter(morning=True),
        ))
        hypotheses.append(Hypothesis(
            id='C7', category='regime',
            name='Afternoon hours only',
            description='Only trade in afternoon session (1 PM and after)',
            apply_fn=_make_time_filter(morning=False),
        ))

        # C8: VIX contango filter — only trade when VIX term structure is in contango (calm)
        def _vix_contango(composite, returns, per_signal, prices, timestamps):
            """Only include bars where VIX/VIX3M < 0.95 (contango = calm market)."""
            n = min(len(composite), len(returns))
            if timestamps is None:
                return composite[:n], returns[:n], np.ones(n, dtype=bool)
            vix_ratios = self._get_daily_vix_ratio()
            if not vix_ratios:
                return composite[:n], returns[:n], np.ones(n, dtype=bool)
            mask = np.ones(n, dtype=bool)
            for i in range(n):
                day = self._date_from_timestamp(timestamps[i])
                ratio = vix_ratios.get(day)
                if ratio is not None and ratio >= 0.95:
                    mask[i] = False
            if mask.sum() < 50:
                mask = np.ones(n, dtype=bool)
            return composite[:n], returns[:n], mask

        hypotheses.append(Hypothesis(
            id='C8', category='regime',
            name='VIX contango only',
            description='Only trade when VIX/VIX3M < 0.95 (contango = calm market)',
            apply_fn=_vix_contango,
        ))

        # C9: Credit healthy filter — only trade when HYG/LQD ratio is improving (20d change > 0)
        def _credit_healthy(composite, returns, per_signal, prices, timestamps):
            """Only include bars where HYG/LQD 20-day change > 0 (credit improving)."""
            n = min(len(composite), len(returns))
            if timestamps is None:
                return composite[:n], returns[:n], np.ones(n, dtype=bool)
            credit_changes = self._get_daily_credit_change()
            if not credit_changes:
                return composite[:n], returns[:n], np.ones(n, dtype=bool)
            mask = np.ones(n, dtype=bool)
            for i in range(n):
                day = self._date_from_timestamp(timestamps[i])
                change = credit_changes.get(day)
                if change is not None and change <= 0:
                    mask[i] = False
            if mask.sum() < 50:
                mask = np.ones(n, dtype=bool)
            return composite[:n], returns[:n], mask

        hypotheses.append(Hypothesis(
            id='C9', category='regime',
            name='Credit healthy only',
            description='Only trade when HYG/LQD 20-day change > 0 (credit improving)',
            apply_fn=_credit_healthy,
        ))

        # C10: Breadth strong filter — only trade when market breadth > 50% (most sectors above 50d SMA)
        def _breadth_strong(composite, returns, per_signal, prices, timestamps):
            """Only include bars where > 50% of sectors are above their 50-day SMA."""
            n = min(len(composite), len(returns))
            if timestamps is None:
                return composite[:n], returns[:n], np.ones(n, dtype=bool)
            breadth = self._get_daily_breadth()
            if not breadth:
                return composite[:n], returns[:n], np.ones(n, dtype=bool)
            mask = np.ones(n, dtype=bool)
            for i in range(n):
                day = self._date_from_timestamp(timestamps[i])
                b = breadth.get(day)
                if b is not None and b <= 0.5:
                    mask[i] = False
            if mask.sum() < 50:
                mask = np.ones(n, dtype=bool)
            return composite[:n], returns[:n], mask

        hypotheses.append(Hypothesis(
            id='C10', category='regime',
            name='Breadth strong only',
            description='Only trade when > 50% of sectors are above 50-day SMA',
            apply_fn=_breadth_strong,
        ))

        # ── D. Resolution / Horizon ────────────────────────────
        # Test alternative horizons. Skip the one matching self.horizon_bars
        # since that's already the baseline.
        all_horizons = [(1, '1-bar'), (3, '3-bar'), (5, '5-bar'),
                        (10, '10-bar'), (20, '20-bar'), (50, '50-bar')]
        for horizon, label in all_horizons:
            if horizon == self.horizon_bars:
                continue  # this IS the baseline, skip

            def _horizon_fn(composite, returns, per_signal, prices, timestamps,
                            _h=horizon):
                fwd = self._forward_returns(prices, _h)
                n = min(len(composite), len(fwd))
                if n < 50:
                    return composite[:1], np.zeros(1), np.zeros(1, dtype=bool)
                return composite[:n], fwd[:n], np.ones(n, dtype=bool)

            hypotheses.append(Hypothesis(
                id=f'D{horizon}', category='resolution',
                name=f'{label} forward return',
                description=f'Use {label} forward return instead of h={self.horizon_bars}',
                apply_fn=_horizon_fn,
            ))

        # ── E. Algorithm Variants (6 hypotheses) ─────────────
        def _sign_only(composite, returns, per_signal, prices, timestamps):
            n = min(len(composite), len(returns))
            # Vote: count how many signals are positive vs negative
            votes = np.zeros(n)
            for s in SIGNAL_NAMES:
                if s in per_signal:
                    votes += np.sign(per_signal[s][:n])
            return votes, returns[:n], np.ones(n, dtype=bool)

        hypotheses.append(Hypothesis(
            id='E0', category='algorithm',
            name='Sign-only vote',
            description='Ignore magnitude, just vote direction across signals',
            apply_fn=_sign_only,
        ))

        def _rank_normalize(composite, returns, per_signal, prices, timestamps):
            from scipy.stats import rankdata
            n = min(len(composite), len(returns))
            ranked_signals = {}
            for s in SIGNAL_NAMES:
                if s in per_signal:
                    arr = per_signal[s][:n]
                    ranked_signals[s] = (rankdata(arr) / len(arr)) - 0.5  # center at 0
            weights = {s: 1.0 for s in SIGNAL_NAMES}
            mod = self._recompute_composite(ranked_signals, weights)
            return mod, returns[:n], np.ones(n, dtype=bool)

        hypotheses.append(Hypothesis(
            id='E1', category='algorithm',
            name='Rank-normalized',
            description='Convert all signals to percentile ranks before combining',
            apply_fn=_rank_normalize,
        ))

        def _exp_decay(composite, returns, per_signal, prices, timestamps):
            n = min(len(composite), len(returns))
            # Apply exponential decay: recent values weighted more
            alpha = 2.0 / (20 + 1)  # EMA-like with span=20
            ema = np.zeros(n)
            ema[0] = composite[0]
            for i in range(1, n):
                ema[i] = alpha * composite[i] + (1 - alpha) * ema[i - 1]
            return ema, returns[:n], np.ones(n, dtype=bool)

        hypotheses.append(Hypothesis(
            id='E2', category='algorithm',
            name='EMA composite',
            description='Exponential decay weighting of composite (span=20)',
            apply_fn=_exp_decay,
        ))

        def _contrarian(composite, returns, per_signal, prices, timestamps):
            n = min(len(composite), len(returns))
            return -composite[:n], returns[:n], np.ones(n, dtype=bool)

        hypotheses.append(Hypothesis(
            id='E3', category='algorithm',
            name='Contrarian',
            description='Invert the composite signal (fade the model)',
            apply_fn=_contrarian,
        ))

        def _abs_strength(composite, returns, per_signal, prices, timestamps):
            n = min(len(composite), len(returns))
            abs_comp = np.abs(composite[:n])
            median_strength = np.median(abs_comp)
            mask = abs_comp > median_strength
            if mask.sum() < 50:
                mask = np.ones(n, dtype=bool)
            return composite[:n], returns[:n], mask

        hypotheses.append(Hypothesis(
            id='E4', category='algorithm',
            name='Strong signals only',
            description='Only trade when |composite| > median |composite|',
            apply_fn=_abs_strength,
        ))

        def _zscore_norm(composite, returns, per_signal, prices, timestamps):
            n = min(len(composite), len(returns))
            window = 50
            zscored = np.zeros(n)
            for i in range(n):
                start = max(0, i - window + 1)
                seg = composite[start:i + 1]
                mu = np.mean(seg)
                std = np.std(seg)
                zscored[i] = (composite[i] - mu) / max(std, 1e-8)
            return zscored, returns[:n], np.ones(n, dtype=bool)

        hypotheses.append(Hypothesis(
            id='E5', category='algorithm',
            name='Z-score normalized',
            description='Normalize composite by rolling 50-bar mean/std',
            apply_fn=_zscore_norm,
        ))

        # ── F. Event Conditioning (4 hypotheses) ─────────────
        fomc_set = set(FOMC_DATES)
        event_dates = set(MAJOR_EVENTS.keys())

        def _skip_fomc(composite, returns, per_signal, prices, timestamps):
            n = min(len(composite), len(returns))
            if timestamps is None:
                return composite[:n], returns[:n], np.ones(n, dtype=bool)
            mask = np.ones(n, dtype=bool)
            for i in range(n):
                d = self._date_from_timestamp(timestamps[i])
                # Skip FOMC day and +/- 1 day
                d_dt = datetime.strptime(d, "%Y-%m-%d")
                for offset in [-1, 0, 1]:
                    check = (d_dt + timedelta(days=offset)).strftime("%Y-%m-%d")
                    if check in fomc_set:
                        mask[i] = False
                        break
            if mask.sum() < 50:
                mask = np.ones(n, dtype=bool)
            return composite[:n], returns[:n], mask

        hypotheses.append(Hypothesis(
            id='F0', category='event',
            name='Skip FOMC days',
            description="Don't trade on Fed days +/- 1 day",
            apply_fn=_skip_fomc,
        ))

        def _skip_events(composite, returns, per_signal, prices, timestamps):
            n = min(len(composite), len(returns))
            if timestamps is None:
                return composite[:n], returns[:n], np.ones(n, dtype=bool)
            mask = np.ones(n, dtype=bool)
            for i in range(n):
                d = self._date_from_timestamp(timestamps[i])
                d_dt = datetime.strptime(d, "%Y-%m-%d")
                for offset in [-1, 0, 1]:
                    check = (d_dt + timedelta(days=offset)).strftime("%Y-%m-%d")
                    if check in event_dates:
                        mask[i] = False
                        break
            if mask.sum() < 50:
                mask = np.ones(n, dtype=bool)
            return composite[:n], returns[:n], mask

        hypotheses.append(Hypothesis(
            id='F1', category='event',
            name='Skip major events',
            description="Don't trade on known major event days +/- 1",
            apply_fn=_skip_events,
        ))

        def _event_only(composite, returns, per_signal, prices, timestamps):
            n = min(len(composite), len(returns))
            if timestamps is None:
                return composite[:n], returns[:n], np.ones(n, dtype=bool)
            mask = np.zeros(n, dtype=bool)
            for i in range(n):
                d = self._date_from_timestamp(timestamps[i])
                d_dt = datetime.strptime(d, "%Y-%m-%d")
                for offset in [-2, -1, 0, 1, 2]:
                    check = (d_dt + timedelta(days=offset)).strftime("%Y-%m-%d")
                    if check in event_dates:
                        mask[i] = True
                        break
            if mask.sum() < 50:
                mask = np.ones(n, dtype=bool)
            return composite[:n], returns[:n], mask

        hypotheses.append(Hypothesis(
            id='F2', category='event',
            name='Event days only',
            description='Concentrate on high-info periods (within 2 days of major event)',
            apply_fn=_event_only,
        ))

        def _post_event_mr_boost(composite, returns, per_signal, prices, timestamps):
            n = min(len(composite), len(returns))
            if timestamps is None:
                return composite[:n], returns[:n], np.ones(n, dtype=bool)
            # After an event day, boost mean-reversion weight for 5 bars
            mr = per_signal.get('mean_reversion', np.zeros(n))[:n]
            mod = composite[:n].copy()
            event_bars = set()
            for i in range(n):
                d = self._date_from_timestamp(timestamps[i])
                if d in event_dates:
                    event_bars.add(i)
            for eb in event_bars:
                for j in range(eb + 1, min(eb + 6, n)):
                    # Shift composite toward MR by 50%
                    mod[j] = 0.5 * composite[j] + 0.5 * mr[j]
            return mod, returns[:n], np.ones(n, dtype=bool)

        hypotheses.append(Hypothesis(
            id='F3', category='event',
            name='Post-event MR boost',
            description='After event days, boost mean-reversion weight for 5 bars',
            apply_fn=_post_event_mr_boost,
        ))

        # ── G. Cross-Signal Interactions (6 hypotheses) ───────
        def _make_agree_filter(sig_a: str, sig_b: str):
            def _fn(composite, returns, per_signal, prices, timestamps):
                n = min(len(composite), len(returns))
                a = per_signal.get(sig_a, np.zeros(n))[:n]
                b = per_signal.get(sig_b, np.zeros(n))[:n]
                agree = np.sign(a) == np.sign(b)
                # Exclude where both are ~0
                nonzero = (np.abs(a) > 1e-6) & (np.abs(b) > 1e-6)
                mask = agree & nonzero
                if mask.sum() < 50:
                    mask = np.ones(n, dtype=bool)
                return composite[:n], returns[:n], mask
            return _fn

        hypotheses.append(Hypothesis(
            id='G0', category='interaction',
            name='VWAP + MR agree',
            description='Only trade when VWAP and mean-reversion agree on direction',
            apply_fn=_make_agree_filter('vwap', 'mean_reversion'),
        ))
        hypotheses.append(Hypothesis(
            id='G1', category='interaction',
            name='OFI + MR agree',
            description='Only trade when order flow and mean-reversion agree',
            apply_fn=_make_agree_filter('order_flow', 'mean_reversion'),
        ))
        hypotheses.append(Hypothesis(
            id='G2', category='interaction',
            name='VPIN + OFI agree',
            description='Only trade when VPIN and order flow agree on direction',
            apply_fn=_make_agree_filter('vpin', 'order_flow'),
        ))

        def _majority_vote(composite, returns, per_signal, prices, timestamps):
            n = min(len(composite), len(returns))
            # Top 3 signals by absolute mean value
            means = {}
            for s in SIGNAL_NAMES:
                if s in per_signal:
                    means[s] = np.mean(np.abs(per_signal[s][:n]))
            top3 = sorted(means.items(), key=lambda x: x[1], reverse=True)[:3]
            # Majority vote: at least 2 of 3 agree
            votes = np.zeros(n)
            for s, _ in top3:
                votes += np.sign(per_signal[s][:n])
            mask = np.abs(votes) >= 2  # at least 2 agree
            if mask.sum() < 50:
                mask = np.ones(n, dtype=bool)
            return composite[:n], returns[:n], mask

        hypotheses.append(Hypothesis(
            id='G3', category='interaction',
            name='Top-3 majority vote',
            description='Only trade when at least 2 of top 3 signals agree',
            apply_fn=_majority_vote,
        ))

        def _ofi_mr_disagree_fade(composite, returns, per_signal, prices, timestamps):
            n = min(len(composite), len(returns))
            ofi = per_signal.get('order_flow', np.zeros(n))[:n]
            mr = per_signal.get('mean_reversion', np.zeros(n))[:n]
            disagree = np.sign(ofi) != np.sign(mr)
            nonzero = (np.abs(ofi) > 1e-6) & (np.abs(mr) > 1e-6)
            mask = disagree & nonzero
            if mask.sum() < 50:
                mask = np.ones(n, dtype=bool)
            # When they disagree, fade (invert) the composite
            mod = composite[:n].copy()
            mod[mask] = -mod[mask]
            return mod, returns[:n], np.ones(n, dtype=bool)

        hypotheses.append(Hypothesis(
            id='G4', category='interaction',
            name='OFI-MR disagree fade',
            description='When OFI and MR disagree, fade (invert) the composite',
            apply_fn=_ofi_mr_disagree_fade,
        ))

        def _vpin_spike_trust_ofi(composite, returns, per_signal, prices, timestamps):
            n = min(len(composite), len(returns))
            vpin = per_signal.get('vpin', np.zeros(n))[:n]
            ofi = per_signal.get('order_flow', np.zeros(n))[:n]
            mod = composite[:n].copy()
            # When VPIN > 0.7 (toxic flow detected), trust order flow direction
            spike_mask = vpin > 0.7
            if spike_mask.sum() > 0:
                mod[spike_mask] = np.sign(ofi[spike_mask]) * np.abs(mod[spike_mask])
            return mod, returns[:n], np.ones(n, dtype=bool)

        hypotheses.append(Hypothesis(
            id='G5', category='interaction',
            name='VPIN spike -> trust OFI',
            description='When VPIN > 0.7, trust order flow direction for composite sign',
            apply_fn=_vpin_spike_trust_ofi,
        ))

        # ══════════════════════════════════════════════════════════
        # GENERATION 2 — Deeper hypotheses based on Round 1 findings
        # ══════════════════════════════════════════════════════════

        # ── H. Signal Momentum (derivative of signal) ──────────
        # Hypothesis: the CHANGE in a signal predicts better than its level.
        # A signal that just flipped bullish is more informative than one
        # that's been bullish for 50 bars.

        def _signal_momentum(composite, returns, per_signal, prices, timestamps):
            n = min(len(composite), len(returns))
            # Use the 1-bar change in composite as the signal
            delta = np.zeros(n)
            delta[1:] = np.diff(composite[:n])
            return delta, returns[:n], np.ones(n, dtype=bool)

        hypotheses.append(Hypothesis(
            id='H0', category='signal_momentum',
            name='Signal delta (1-bar)',
            description='Use 1-bar change in composite instead of level',
            apply_fn=_signal_momentum,
        ))

        def _signal_momentum_3(composite, returns, per_signal, prices, timestamps):
            n = min(len(composite), len(returns))
            delta = np.zeros(n)
            for i in range(3, n):
                delta[i] = composite[i] - composite[i - 3]
            return delta, returns[:n], np.ones(n, dtype=bool)

        hypotheses.append(Hypothesis(
            id='H1', category='signal_momentum',
            name='Signal delta (3-bar)',
            description='Use 3-bar change in composite instead of level',
            apply_fn=_signal_momentum_3,
        ))

        def _signal_acceleration(composite, returns, per_signal, prices, timestamps):
            n = min(len(composite), len(returns))
            # Second derivative: is the signal accelerating?
            delta1 = np.zeros(n)
            delta1[1:] = np.diff(composite[:n])
            accel = np.zeros(n)
            accel[1:] = np.diff(delta1)
            return accel, returns[:n], np.ones(n, dtype=bool)

        hypotheses.append(Hypothesis(
            id='H2', category='signal_momentum',
            name='Signal acceleration',
            description='Second derivative of composite — accelerating signals',
            apply_fn=_signal_acceleration,
        ))

        # Combine level + momentum (50/50 blend)
        def _level_plus_momentum(composite, returns, per_signal, prices, timestamps):
            n = min(len(composite), len(returns))
            delta = np.zeros(n)
            delta[1:] = np.diff(composite[:n])
            # Normalize both to same scale
            c_std = np.std(composite[:n])
            d_std = np.std(delta)
            if c_std > 1e-8 and d_std > 1e-8:
                c_norm = composite[:n] / c_std
                d_norm = delta / d_std
                combined = 0.5 * c_norm + 0.5 * d_norm
            else:
                combined = composite[:n].copy()
            return combined, returns[:n], np.ones(n, dtype=bool)

        hypotheses.append(Hypothesis(
            id='H3', category='signal_momentum',
            name='Level + momentum blend',
            description='50/50 blend of signal level and signal 1-bar change',
            apply_fn=_level_plus_momentum,
        ))

        # ── I. Z-score lookback sweep ──────────────────────────
        # E5 (z-score with window=50) was universal winner.
        # Test different lookback windows to find optimal.

        for zw in [20, 30, 75, 100, 200]:
            def _zscore_var(composite, returns, per_signal, prices, timestamps,
                            _window=zw):
                n = min(len(composite), len(returns))
                zscored = np.zeros(n)
                for i in range(n):
                    start = max(0, i - _window + 1)
                    seg = composite[start:i + 1]
                    mu = np.mean(seg)
                    std = np.std(seg)
                    zscored[i] = (composite[i] - mu) / max(std, 1e-8)
                return zscored, returns[:n], np.ones(n, dtype=bool)

            hypotheses.append(Hypothesis(
                id=f'I{zw}', category='zscore_tuning',
                name=f'Z-score window={zw}',
                description=f'Z-score normalization with {zw}-bar lookback',
                apply_fn=_zscore_var,
            ))

        # ── J. Conviction threshold sweep ──────────────────────
        # E4 (strong signals only, median threshold) was universal.
        # Test different percentile thresholds.

        for pctile in [60, 70, 75, 80, 90]:
            def _conviction(composite, returns, per_signal, prices, timestamps,
                            _p=pctile):
                n = min(len(composite), len(returns))
                abs_comp = np.abs(composite[:n])
                threshold = np.percentile(abs_comp, _p)
                mask = abs_comp > threshold
                if mask.sum() < 50:
                    mask = np.ones(n, dtype=bool)
                return composite[:n], returns[:n], mask

            hypotheses.append(Hypothesis(
                id=f'J{pctile}', category='conviction_tuning',
                name=f'Conviction p{pctile}',
                description=f'Only trade when |composite| > {pctile}th percentile',
                apply_fn=_conviction,
            ))

        # ── K. Asymmetric scoring ──────────────────────────────
        # Do signals predict up moves differently than down moves?

        def _long_only(composite, returns, per_signal, prices, timestamps):
            n = min(len(composite), len(returns))
            mask = composite[:n] > 0  # only trade bullish signals
            if mask.sum() < 50:
                mask = np.ones(n, dtype=bool)
            return composite[:n], returns[:n], mask

        hypotheses.append(Hypothesis(
            id='K0', category='asymmetric',
            name='Long-only signals',
            description='Only trade when composite is bullish (positive)',
            apply_fn=_long_only,
        ))

        def _short_only(composite, returns, per_signal, prices, timestamps):
            n = min(len(composite), len(returns))
            mask = composite[:n] < 0  # only trade bearish signals
            if mask.sum() < 50:
                mask = np.ones(n, dtype=bool)
            return composite[:n], returns[:n], mask

        hypotheses.append(Hypothesis(
            id='K1', category='asymmetric',
            name='Short-only signals',
            description='Only trade when composite is bearish (negative)',
            apply_fn=_short_only,
        ))

        # ── L. Volatility-adjusted composite ───────────────────
        # Scale signal magnitude by inverse of recent realized vol.
        # High vol → smaller positions. Low vol → bigger positions.

        def _vol_scaled(composite, returns, per_signal, prices, timestamps):
            n = min(len(composite), len(returns), len(prices))
            vol = self._rolling_vol(prices[:n + 1])[:n]
            median_vol = np.median(vol[vol > 0]) if np.any(vol > 0) else 1.0
            # Scale: inverse vol, capped at 2x
            scale = np.where(vol > 1e-8, median_vol / vol, 1.0)
            scale = np.clip(scale, 0.25, 2.0)
            return composite[:n] * scale, returns[:n], np.ones(n, dtype=bool)

        hypotheses.append(Hypothesis(
            id='L0', category='vol_adjustment',
            name='Inverse-vol scaling',
            description='Scale composite by inverse realized vol (bigger bets in calm markets)',
            apply_fn=_vol_scaled,
        ))

        def _vol_breakout(composite, returns, per_signal, prices, timestamps):
            n = min(len(composite), len(returns), len(prices))
            vol = self._rolling_vol(prices[:n + 1])[:n]
            # Rolling vol percentile
            vol_pctl = np.zeros(n)
            for i in range(50, n):
                window = vol[max(0, i - 252):i + 1]
                vol_pctl[i] = np.sum(window <= vol[i]) / len(window)
            # Boost signal when vol is expanding (breakout)
            boost = np.where(vol_pctl > 0.8, 1.5, 1.0)
            return composite[:n] * boost, returns[:n], np.ones(n, dtype=bool)

        hypotheses.append(Hypothesis(
            id='L1', category='vol_adjustment',
            name='Vol breakout boost',
            description='Boost composite 1.5x when vol is in top 20% of its range',
            apply_fn=_vol_breakout,
        ))

        # ── M. Cross-asset context ─────────────────────────────
        # Use SPY trend as a regime indicator for individual stocks.

        def _spy_trend_filter(composite, returns, per_signal, prices, timestamps):
            """Only trade when SPY is in an uptrend (above its 50-bar SMA)."""
            n = min(len(composite), len(returns))
            if timestamps is None:
                return composite[:n], returns[:n], np.ones(n, dtype=bool)
            # Fetch SPY daily trend from stored macro data
            spy_trend = self._get_spy_trend()
            if not spy_trend:
                return composite[:n], returns[:n], np.ones(n, dtype=bool)
            mask = np.ones(n, dtype=bool)
            for i in range(n):
                day = self._date_from_timestamp(timestamps[i])
                trend = spy_trend.get(day)
                if trend is not None and not trend:  # False = below SMA
                    mask[i] = False
            if mask.sum() < 50:
                mask = np.ones(n, dtype=bool)
            return composite[:n], returns[:n], mask

        hypotheses.append(Hypothesis(
            id='M0', category='cross_asset',
            name='SPY uptrend filter',
            description='Only trade when SPY is above its 50-day SMA',
            apply_fn=_spy_trend_filter,
        ))

        def _spy_trend_boost(composite, returns, per_signal, prices, timestamps):
            """Boost composite when aligned with SPY trend, dampen when against."""
            n = min(len(composite), len(returns))
            if timestamps is None:
                return composite[:n], returns[:n], np.ones(n, dtype=bool)
            spy_trend = self._get_spy_trend()
            if not spy_trend:
                return composite[:n], returns[:n], np.ones(n, dtype=bool)
            mod = composite[:n].copy()
            for i in range(n):
                day = self._date_from_timestamp(timestamps[i])
                trend = spy_trend.get(day)
                if trend is not None:
                    if trend and mod[i] > 0:  # SPY up + bullish = boost
                        mod[i] *= 1.3
                    elif not trend and mod[i] < 0:  # SPY down + bearish = boost
                        mod[i] *= 1.3
                    elif trend and mod[i] < 0:  # SPY up + bearish = dampen
                        mod[i] *= 0.5
                    elif not trend and mod[i] > 0:  # SPY down + bullish = dampen
                        mod[i] *= 0.5
            mod = np.clip(mod, -5, 5)
            return mod, returns[:n], np.ones(n, dtype=bool)

        hypotheses.append(Hypothesis(
            id='M1', category='cross_asset',
            name='SPY trend alignment',
            description='Boost when aligned with SPY trend, dampen when against',
            apply_fn=_spy_trend_boost,
        ))

        # ── N. Non-linear interactions ─────────────────────────
        # Test if signal products (interactions) predict better.

        def _vwap_x_mr(composite, returns, per_signal, prices, timestamps):
            """Product of VWAP and MR signals — captures when both are strong."""
            n = min(len(composite), len(returns))
            vwap = per_signal.get('vwap', np.zeros(n))[:n]
            mr = per_signal.get('mean_reversion', np.zeros(n))[:n]
            interaction = vwap * mr
            return interaction, returns[:n], np.ones(n, dtype=bool)

        hypotheses.append(Hypothesis(
            id='N0', category='nonlinear',
            name='VWAP x MR interaction',
            description='Product of VWAP and MR — captures mutual reinforcement',
            apply_fn=_vwap_x_mr,
        ))

        def _momentum_x_mr(composite, returns, per_signal, prices, timestamps):
            """Product of momentum and MR — should be negative (they oppose)."""
            n = min(len(composite), len(returns))
            mom = per_signal.get('momentum', np.zeros(n))[:n]
            mr = per_signal.get('mean_reversion', np.zeros(n))[:n]
            interaction = mom * mr
            return interaction, returns[:n], np.ones(n, dtype=bool)

        hypotheses.append(Hypothesis(
            id='N1', category='nonlinear',
            name='Momentum x MR interaction',
            description='Product of momentum and MR — captures regime (trend vs mean-revert)',
            apply_fn=_momentum_x_mr,
        ))

        def _composite_squared(composite, returns, per_signal, prices, timestamps):
            """Squared composite preserves sign — amplifies strong signals."""
            n = min(len(composite), len(returns))
            mod = np.sign(composite[:n]) * composite[:n] ** 2
            return mod, returns[:n], np.ones(n, dtype=bool)

        hypotheses.append(Hypothesis(
            id='N2', category='nonlinear',
            name='Squared composite',
            description='Square the composite (preserving sign) — amplifies extremes',
            apply_fn=_composite_squared,
        ))

        # ── O. Adaptive lookback combination ───────────────────
        # Combine multiple lookback windows of the composite.

        def _multi_timeframe(composite, returns, per_signal, prices, timestamps):
            """Blend fast and slow composites — like dual timeframe momentum."""
            n = min(len(composite), len(returns))
            # Fast = 10-bar SMA of composite, Slow = 50-bar SMA
            fast = np.zeros(n)
            slow = np.zeros(n)
            for i in range(n):
                fast[i] = np.mean(composite[max(0, i - 9):i + 1])
                slow[i] = np.mean(composite[max(0, i - 49):i + 1])
            # Signal = fast - slow (crossover-like)
            cross = fast - slow
            return cross, returns[:n], np.ones(n, dtype=bool)

        hypotheses.append(Hypothesis(
            id='O0', category='adaptive',
            name='Fast-slow composite cross',
            description='10-bar vs 50-bar SMA of composite — momentum of the signal',
            apply_fn=_multi_timeframe,
        ))

        def _ewm_blend(composite, returns, per_signal, prices, timestamps):
            """Exponentially weighted combination of 3 lookback windows."""
            n = min(len(composite), len(returns))
            ema5 = np.zeros(n)
            ema20 = np.zeros(n)
            ema50 = np.zeros(n)
            a5, a20, a50 = 2/6, 2/21, 2/51
            ema5[0] = ema20[0] = ema50[0] = composite[0]
            for i in range(1, n):
                ema5[i] = a5 * composite[i] + (1 - a5) * ema5[i - 1]
                ema20[i] = a20 * composite[i] + (1 - a20) * ema20[i - 1]
                ema50[i] = a50 * composite[i] + (1 - a50) * ema50[i - 1]
            # Weight: 50% fast, 30% medium, 20% slow
            blended = 0.5 * ema5 + 0.3 * ema20 + 0.2 * ema50
            return blended, returns[:n], np.ones(n, dtype=bool)

        hypotheses.append(Hypothesis(
            id='O1', category='adaptive',
            name='EWM multi-horizon blend',
            description='Blend EMA(5), EMA(20), EMA(50) of composite (50/30/20 weights)',
            apply_fn=_ewm_blend,
        ))

        # ── P. Purged walk-forward (meta-hypothesis) ───────────
        # Use train-window IC to dynamically weight signals in test window.
        # This is the "rolling IC rebalance" — B3 but with continuous weights.

        def _rolling_ic_weight(composite, returns, per_signal, prices, timestamps):
            """Weight each signal by its IC computed on a trailing window."""
            n = min(len(composite), len(returns))
            lookback = 100  # 100-bar trailing IC computation window
            mod = np.zeros(n)
            for i in range(lookback, n):
                train_r = returns[i - lookback:i]
                ic_weights = {}
                for s in SIGNAL_NAMES:
                    if s in per_signal:
                        train_s = per_signal[s][i - lookback:i]
                        ic_val = information_coefficient(train_s, train_r)
                        ic_weights[s] = max(ic_val, 0.0)  # only positive IC
                total_ic = sum(ic_weights.values())
                if total_ic > 1e-8:
                    for s, w in ic_weights.items():
                        mod[i] += per_signal[s][i] * (w / total_ic)
                else:
                    mod[i] = composite[i]
            # Fill warmup with original composite
            mod[:lookback] = composite[:lookback]
            return mod, returns[:n], np.ones(n, dtype=bool)

        hypotheses.append(Hypothesis(
            id='P0', category='adaptive_weight',
            name='Rolling IC rebalance',
            description='Weight signals by trailing 100-bar IC (positive IC only)',
            apply_fn=_rolling_ic_weight,
        ))

        def _rolling_ic_top2(composite, returns, per_signal, prices, timestamps):
            """Use only top 2 signals by trailing IC — more concentrated than B3."""
            n = min(len(composite), len(returns))
            lookback = 100
            mod = np.zeros(n)
            for i in range(lookback, n):
                train_r = returns[i - lookback:i]
                ics = {}
                for s in SIGNAL_NAMES:
                    if s in per_signal:
                        train_s = per_signal[s][i - lookback:i]
                        ics[s] = information_coefficient(train_s, train_r)
                top2 = sorted(ics.items(), key=lambda x: x[1], reverse=True)[:2]
                for s, _ in top2:
                    mod[i] += per_signal[s][i] * 0.5
            mod[:lookback] = composite[:lookback]
            return mod, returns[:n], np.ones(n, dtype=bool)

        hypotheses.append(Hypothesis(
            id='P1', category='adaptive_weight',
            name='Rolling IC top-2 only',
            description='Use only top 2 signals by trailing 100-bar IC',
            apply_fn=_rolling_ic_top2,
        ))

        # ── Q. Regime-switch: trend vs mean-reversion ──────────
        # Automatically switch between momentum and MR based on
        # recent price behavior (Hurst exponent proxy).

        def _regime_switch(composite, returns, per_signal, prices, timestamps):
            """Switch between momentum and MR based on autocorrelation."""
            n = min(len(composite), len(returns), len(prices))
            mom = per_signal.get('momentum', np.zeros(n))[:n]
            mr = per_signal.get('mean_reversion', np.zeros(n))[:n]
            mod = np.zeros(n)
            lookback = 50
            for i in range(lookback, n):
                # Compute return autocorrelation (lag-1)
                rets = np.diff(prices[max(0, i - lookback):i + 1]) / prices[max(0, i - lookback):i]
                if len(rets) > 10:
                    ac = np.corrcoef(rets[:-1], rets[1:])[0, 1]
                    if np.isnan(ac):
                        ac = 0.0
                else:
                    ac = 0.0
                # ac > 0 = trending → use momentum
                # ac < 0 = mean-reverting → use MR
                mom_w = max(0, ac)  # positive autocorr → momentum weight
                mr_w = max(0, -ac)   # negative autocorr → MR weight
                total = mom_w + mr_w
                if total > 1e-8:
                    mod[i] = (mom_w * mom[i] + mr_w * mr[i]) / total
                else:
                    mod[i] = composite[i]
            mod[:lookback] = composite[:lookback]
            return mod, returns[:n], np.ones(n, dtype=bool)

        hypotheses.append(Hypothesis(
            id='Q0', category='regime_switch',
            name='Autocorrelation regime switch',
            description='Switch mom/MR based on return autocorrelation (trend vs reversion)',
            apply_fn=_regime_switch,
        ))

        # ══════════════════════════════════════════════════════════
        # GENERATION 3 — From academic literature review
        # Sources: de Prado (AFML 2018), Carver (Systematic Trading 2015),
        #          Kakushadze (101 Formulaic Alphas), Qian/Sorensen/Hua (2007)
        # ══════════════════════════════════════════════════════════

        # ── R. Markowitz signal combination ────────────────────
        # Treat signals as assets, IC as returns, decorrelate via covariance.
        # (Kakushadze "Alpha Signal Combination" / Tulchinsky "Finding Alphas")

        def _markowitz_signals(composite, returns, per_signal, prices, timestamps):
            """Markowitz mean-variance optimal signal combination."""
            n = min(len(composite), len(returns))
            active = [s for s in SIGNAL_NAMES if s in per_signal
                      and np.std(per_signal[s][:n]) > 1e-8]
            if len(active) < 2:
                return composite[:n], returns[:n], np.ones(n, dtype=bool)

            # Build signal matrix and compute IC vector + covariance
            sig_matrix = np.column_stack([per_signal[s][:n] for s in active])
            ic_vec = np.array([information_coefficient(per_signal[s][:n], returns[:n])
                               for s in active])
            # Ledoit-Wolf-style shrinkage: blend sample cov with diagonal
            sample_cov = np.cov(sig_matrix.T)
            diag = np.diag(np.diag(sample_cov))
            shrunk_cov = 0.5 * sample_cov + 0.5 * diag  # 50% shrinkage

            try:
                inv_cov = np.linalg.inv(shrunk_cov + 1e-6 * np.eye(len(active)))
                w = inv_cov @ ic_vec
                w = w / (np.sum(np.abs(w)) + 1e-8)  # normalize
            except np.linalg.LinAlgError:
                w = np.ones(len(active)) / len(active)

            mod = sig_matrix @ w
            return mod, returns[:n], np.ones(n, dtype=bool)

        hypotheses.append(Hypothesis(
            id='R0', category='markowitz',
            name='Markowitz signal combo',
            description='Mean-variance optimal signal weights (Ledoit-Wolf shrinkage)',
            apply_fn=_markowitz_signals,
        ))

        # ── S. KAMA Efficiency Ratio filter ────────────────────
        # Kaufman: ER = |net move| / sum(|bar moves|). ER→1 = clean signal, ER→0 = noise.
        # Only trade when the composite signal has high efficiency.

        def _kama_efficiency(composite, returns, per_signal, prices, timestamps):
            """Filter: only trade when composite signal has high Efficiency Ratio."""
            n = min(len(composite), len(returns))
            lookback = 20
            er = np.zeros(n)
            for i in range(lookback, n):
                net_move = abs(composite[i] - composite[i - lookback])
                sum_moves = np.sum(np.abs(np.diff(composite[i - lookback:i + 1])))
                er[i] = net_move / max(sum_moves, 1e-8)
            mask = er > 0.3  # signal is trending coherently
            if mask.sum() < 50:
                mask = np.ones(n, dtype=bool)
            return composite[:n], returns[:n], mask

        hypotheses.append(Hypothesis(
            id='S0', category='signal_quality',
            name='KAMA efficiency filter',
            description='Only trade when signal Efficiency Ratio > 0.3 (trending signal)',
            apply_fn=_kama_efficiency,
        ))

        def _kama_adaptive_smooth(composite, returns, per_signal, prices, timestamps):
            """KAMA-style adaptive smoothing of composite based on Efficiency Ratio."""
            n = min(len(composite), len(returns))
            lookback = 10
            fast_alpha = 2.0 / (2 + 1)    # fast SC for trending signal
            slow_alpha = 2.0 / (30 + 1)   # slow SC for noisy signal
            kama = np.zeros(n)
            kama[0] = composite[0]
            for i in range(1, n):
                lb = min(lookback, i)
                net_move = abs(composite[i] - composite[max(0, i - lb)])
                sum_moves = np.sum(np.abs(np.diff(composite[max(0, i - lb):i + 1])))
                er = net_move / max(sum_moves, 1e-8)
                sc = (er * (fast_alpha - slow_alpha) + slow_alpha) ** 2
                kama[i] = kama[i - 1] + sc * (composite[i] - kama[i - 1])
            return kama, returns[:n], np.ones(n, dtype=bool)

        hypotheses.append(Hypothesis(
            id='S1', category='signal_quality',
            name='KAMA adaptive smooth',
            description='Kaufman adaptive MA of composite — fast in trends, slow in noise',
            apply_fn=_kama_adaptive_smooth,
        ))

        # ── T. Exponential Weights Algorithm (online learning) ──
        # Freund & Schapire multiplicative weights. Each signal is an "expert."
        # Upweight experts that predicted well recently, downweight losers.

        def _exp_weights_online(composite, returns, per_signal, prices, timestamps):
            """Online multiplicative weights — auto-adapt signal weights."""
            n = min(len(composite), len(returns))
            active = [s for s in SIGNAL_NAMES if s in per_signal
                      and np.std(per_signal[s][:n]) > 1e-8]
            if len(active) < 2:
                return composite[:n], returns[:n], np.ones(n, dtype=bool)

            eta = 0.1  # learning rate
            weights = np.ones(len(active)) / len(active)
            mod = np.zeros(n)

            for i in range(1, n):
                # Prediction: weighted combination
                signals = np.array([per_signal[s][i] for s in active])
                mod[i] = np.dot(weights, signals)

                # Update: reward signals that predicted correct direction
                actual_dir = np.sign(returns[i])
                for j, s in enumerate(active):
                    sig_dir = np.sign(per_signal[s][i - 1])  # lagged signal
                    loss = 0.0 if sig_dir == actual_dir else 1.0
                    weights[j] *= np.exp(-eta * loss)
                # Normalize
                weights /= weights.sum()

            return mod, returns[:n], np.ones(n, dtype=bool)

        hypotheses.append(Hypothesis(
            id='T0', category='online_learning',
            name='Multiplicative weights',
            description='Online learning: upweight signals that predicted correctly (eta=0.1)',
            apply_fn=_exp_weights_online,
        ))

        def _exp_weights_fast(composite, returns, per_signal, prices, timestamps):
            """Faster learning rate variant."""
            n = min(len(composite), len(returns))
            active = [s for s in SIGNAL_NAMES if s in per_signal
                      and np.std(per_signal[s][:n]) > 1e-8]
            if len(active) < 2:
                return composite[:n], returns[:n], np.ones(n, dtype=bool)

            eta = 0.3  # faster learning
            weights = np.ones(len(active)) / len(active)
            mod = np.zeros(n)

            for i in range(1, n):
                signals = np.array([per_signal[s][i] for s in active])
                mod[i] = np.dot(weights, signals)
                actual_dir = np.sign(returns[i])
                for j, s in enumerate(active):
                    sig_dir = np.sign(per_signal[s][i - 1])
                    loss = 0.0 if sig_dir == actual_dir else 1.0
                    weights[j] *= np.exp(-eta * loss)
                weights /= weights.sum()

            return mod, returns[:n], np.ones(n, dtype=bool)

        hypotheses.append(Hypothesis(
            id='T1', category='online_learning',
            name='Multiplicative weights (fast)',
            description='Online learning with faster adaptation (eta=0.3)',
            apply_fn=_exp_weights_fast,
        ))

        # ── U. Forecast Diversification Multiplier (Carver) ────
        # Rescale the combined forecast by the diversification benefit.
        # FDM = 1/sqrt(w'Cw) where C is signal correlation matrix.

        def _fdm_rescale(composite, returns, per_signal, prices, timestamps):
            """Apply Carver's Forecast Diversification Multiplier."""
            n = min(len(composite), len(returns))
            active = [s for s in SIGNAL_NAMES if s in per_signal
                      and np.std(per_signal[s][:n]) > 1e-8]
            if len(active) < 2:
                return composite[:n], returns[:n], np.ones(n, dtype=bool)

            sig_matrix = np.column_stack([per_signal[s][:n] for s in active])
            # Compute correlation matrix
            corr_matrix = np.corrcoef(sig_matrix.T)
            corr_matrix = np.nan_to_num(corr_matrix, nan=0.0)
            w = np.ones(len(active)) / len(active)  # equal weights
            portfolio_vol = np.sqrt(w @ corr_matrix @ w)
            fdm = 1.0 / max(portfolio_vol, 0.1)
            fdm = min(fdm, 3.0)  # cap at 3x

            mod = composite[:n] * fdm
            mod = np.clip(mod, -5, 5)
            return mod, returns[:n], np.ones(n, dtype=bool)

        hypotheses.append(Hypothesis(
            id='U0', category='carver',
            name='Forecast Div Multiplier',
            description="Carver's FDM — rescale composite by diversification benefit",
            apply_fn=_fdm_rescale,
        ))

        # ── V. Signal half-life decay weighting ────────────────
        # Weight each signal by exp(-ln(2) * age / half_life).
        # Signals with long half-lives (value) keep weight longer.
        # Signals with short half-lives (momentum) decay faster.

        def _halflife_decay(composite, returns, per_signal, prices, timestamps):
            """Weight signals by their estimated half-life (OU process)."""
            n = min(len(composite), len(returns))
            active = [s for s in SIGNAL_NAMES if s in per_signal
                      and np.std(per_signal[s][:n]) > 1e-8]
            if len(active) < 2:
                return composite[:n], returns[:n], np.ones(n, dtype=bool)

            # Estimate half-life for each signal via AR(1)
            half_lives = {}
            for s in active:
                sig = per_signal[s][:n]
                if len(sig) < 50:
                    half_lives[s] = 50  # default
                    continue
                y = sig[1:]
                x = sig[:-1]
                x_mean = np.mean(x)
                ss_xx = np.sum((x - x_mean) ** 2)
                if ss_xx < 1e-12:
                    half_lives[s] = 50
                    continue
                lam = np.sum((x - x_mean) * (y - np.mean(y))) / ss_xx - 1
                if lam >= 0 or lam < -0.99:
                    half_lives[s] = 200  # non-reverting or too fast
                else:
                    half_lives[s] = max(1, -np.log(2) / np.log(1 + lam))

            # Build composite with decay-adjusted weights
            mod = np.zeros(n)
            for i in range(n):
                total_w = 0.0
                for s in active:
                    hl = half_lives[s]
                    # "age" = how many bars since signal last crossed zero
                    age = 0
                    for j in range(i, max(i - 100, -1), -1):
                        if j > 0 and np.sign(per_signal[s][j]) != np.sign(per_signal[s][j - 1]):
                            break
                        age += 1
                    decay = np.exp(-np.log(2) * age / hl)
                    mod[i] += per_signal[s][i] * decay
                    total_w += decay
                if total_w > 1e-8:
                    mod[i] /= total_w

            return mod, returns[:n], np.ones(n, dtype=bool)

        hypotheses.append(Hypothesis(
            id='V0', category='decay',
            name='Half-life decay weights',
            description='Weight signals by OU half-life — stale signals decay faster',
            apply_fn=_halflife_decay,
        ))

        # ── W. Turnover penalty ────────────────────────────────
        # Penalize signal changes — smooth the composite to reduce whipsaws.
        # (Qian, Sorensen, Hua 2007)

        def _turnover_penalized(composite, returns, per_signal, prices, timestamps):
            """Blend current composite with previous value to reduce turnover."""
            n = min(len(composite), len(returns))
            mod = np.zeros(n)
            mod[0] = composite[0]
            lam = 0.7  # 70% carryover from previous bar
            for i in range(1, n):
                mod[i] = lam * mod[i - 1] + (1 - lam) * composite[i]
            return mod, returns[:n], np.ones(n, dtype=bool)

        hypotheses.append(Hypothesis(
            id='W0', category='turnover',
            name='Turnover penalty (lam=0.7)',
            description='Blend 70% previous + 30% current composite to reduce whipsaws',
            apply_fn=_turnover_penalized,
        ))

        def _turnover_penalized_light(composite, returns, per_signal, prices, timestamps):
            n = min(len(composite), len(returns))
            mod = np.zeros(n)
            mod[0] = composite[0]
            lam = 0.4  # lighter smoothing
            for i in range(1, n):
                mod[i] = lam * mod[i - 1] + (1 - lam) * composite[i]
            return mod, returns[:n], np.ones(n, dtype=bool)

        hypotheses.append(Hypothesis(
            id='W1', category='turnover',
            name='Turnover penalty (lam=0.4)',
            description='Blend 40% previous + 60% current composite (lighter smoothing)',
            apply_fn=_turnover_penalized_light,
        ))

        # ══════════════════════════════════════════════════════════
        # GENERATION 3 — Price-derived features for long-horizon prediction
        # ══════════════════════════════════════════════════════════
        # The existing composite relies on 3 live signals at hourly resolution.
        # Gen 3 builds predictors directly from price/volume data that don't
        # need trade classification. These target the h=50 horizon specifically.

        # ── X. Multi-lookback return signals ──────────────────────
        # Past returns at different lookbacks capture mean-reversion vs
        # momentum at different timescales. At h=50, short-term losers
        # often bounce (mean-reversion), while medium-term winners persist.

        for lookback, label in [(5, '5-bar'), (10, '10-bar'), (20, '20-bar'),
                                (50, '50-bar'), (100, '100-bar')]:
            def _past_return(composite, returns, per_signal, prices, timestamps,
                             _lb=lookback):
                n = min(len(composite), len(returns), len(prices))
                sig = np.zeros(n)
                for i in range(_lb, n):
                    sig[i] = (prices[i] - prices[i - _lb]) / prices[i - _lb]
                return sig, returns[:n], np.ones(n, dtype=bool)

            hypotheses.append(Hypothesis(
                id=f'X{lookback}', category='price_feature',
                name=f'{label} past return',
                description=f'Use {label} past return as signal (captures reversal/momentum)',
                apply_fn=_past_return,
            ))

        # Contrarian past returns (flip sign — short-term losers bounce)
        for lookback, label in [(5, '5-bar'), (10, '10-bar'), (20, '20-bar')]:
            def _contrarian_return(composite, returns, per_signal, prices, timestamps,
                                   _lb=lookback):
                n = min(len(composite), len(returns), len(prices))
                sig = np.zeros(n)
                for i in range(_lb, n):
                    sig[i] = -(prices[i] - prices[i - _lb]) / prices[i - _lb]
                return sig, returns[:n], np.ones(n, dtype=bool)

            hypotheses.append(Hypothesis(
                id=f'X{lookback}c', category='price_feature',
                name=f'{label} contrarian return',
                description=f'Fade {label} past return (short-term mean-reversion)',
                apply_fn=_contrarian_return,
            ))

        # ── Y. Volatility ratio signals ───────────────────────────
        # Short-term vol / long-term vol. Low ratio = compressed vol = breakout
        # imminent. High ratio = vol expanding = trend likely.

        def _vol_ratio(composite, returns, per_signal, prices, timestamps):
            """Short-term / long-term realized vol ratio as signal."""
            n = min(len(composite), len(returns), len(prices))
            log_ret = np.zeros(n)
            log_ret[1:] = np.diff(np.log(np.maximum(prices[:n], 1e-8)))
            sig = np.zeros(n)
            for i in range(50, n):
                short_vol = np.std(log_ret[i - 10:i]) if i >= 10 else 0
                long_vol = np.std(log_ret[i - 50:i]) if i >= 50 else 0
                sig[i] = (short_vol / long_vol - 1.0) if long_vol > 1e-8 else 0.0
            # Use composite direction but weight by vol regime
            mod = composite[:n] * (1.0 + sig)
            return mod, returns[:n], np.ones(n, dtype=bool)

        hypotheses.append(Hypothesis(
            id='Y0', category='vol_feature',
            name='Vol ratio weighted composite',
            description='Weight composite by short/long vol ratio (vol expansion = bigger bet)',
            apply_fn=_vol_ratio,
        ))

        def _vol_compression_filter(composite, returns, per_signal, prices, timestamps):
            """Only trade when vol is compressed (breakout setup)."""
            n = min(len(composite), len(returns), len(prices))
            log_ret = np.zeros(n)
            log_ret[1:] = np.diff(np.log(np.maximum(prices[:n], 1e-8)))
            mask = np.ones(n, dtype=bool)
            for i in range(50, n):
                short_vol = np.std(log_ret[i - 10:i]) if i >= 10 else 0
                long_vol = np.std(log_ret[i - 50:i]) if i >= 50 else 0
                ratio = short_vol / long_vol if long_vol > 1e-8 else 1.0
                if ratio > 1.2:  # vol expanding, skip
                    mask[i] = False
            if mask.sum() < 50:
                mask = np.ones(n, dtype=bool)
            return composite[:n], returns[:n], mask

        hypotheses.append(Hypothesis(
            id='Y1', category='vol_feature',
            name='Vol compression filter',
            description='Only trade when short/long vol ratio < 1.2 (compressed, pre-breakout)',
            apply_fn=_vol_compression_filter,
        ))

        # ── Z. Range position signal ──────────────────────────────
        # Where is price within its N-bar range? Near the bottom = oversold,
        # near the top = overbought. Classic mean-reversion at weekly horizons.

        for window in [20, 50, 100]:
            def _range_position(composite, returns, per_signal, prices, timestamps,
                                _w=window):
                n = min(len(composite), len(returns), len(prices))
                sig = np.zeros(n)
                for i in range(_w, n):
                    hi = np.max(prices[i - _w:i + 1])
                    lo = np.min(prices[i - _w:i + 1])
                    if hi - lo > 1e-8:
                        # 0 = at bottom, 1 = at top, centered at 0
                        sig[i] = (prices[i] - lo) / (hi - lo) - 0.5
                return sig, returns[:n], np.ones(n, dtype=bool)

            hypotheses.append(Hypothesis(
                id=f'Z{window}', category='range_feature',
                name=f'{window}-bar range position',
                description=f'Price position in {window}-bar high/low range (mean-reversion)',
                apply_fn=_range_position,
            ))

        # Contrarian range: fade the range (buy low, sell high)
        for window in [20, 50]:
            def _contrarian_range(composite, returns, per_signal, prices, timestamps,
                                  _w=window):
                n = min(len(composite), len(returns), len(prices))
                sig = np.zeros(n)
                for i in range(_w, n):
                    hi = np.max(prices[i - _w:i + 1])
                    lo = np.min(prices[i - _w:i + 1])
                    if hi - lo > 1e-8:
                        sig[i] = -((prices[i] - lo) / (hi - lo) - 0.5)
                return sig, returns[:n], np.ones(n, dtype=bool)

            hypotheses.append(Hypothesis(
                id=f'Z{window}c', category='range_feature',
                name=f'{window}-bar contrarian range',
                description=f'Fade {window}-bar range position (buy oversold, sell overbought)',
                apply_fn=_contrarian_range,
            ))

        # ── AA. Return autocorrelation regime ─────────────────────
        # Positive autocorrelation = trending. Use momentum signal.
        # Negative autocorrelation = mean-reverting. Use MR signal.
        # This adaptively picks the right signal for the regime.

        def _autocorr_adaptive(composite, returns, per_signal, prices, timestamps):
            """Blend MR and momentum based on trailing return autocorrelation."""
            n = min(len(composite), len(returns), len(prices))
            mom = per_signal.get('momentum', np.zeros(n))[:n]
            mr = per_signal.get('mean_reversion', np.zeros(n))[:n]
            mod = np.zeros(n)
            lb = 50
            for i in range(lb + 1, n):
                rets = np.diff(prices[i - lb:i + 1]) / prices[i - lb:i]
                if len(rets) < 2:
                    mod[i] = composite[i]
                    continue
                ac = np.corrcoef(rets[:-1], rets[1:])[0, 1]
                if np.isnan(ac):
                    ac = 0.0
                # ac > 0 = trending, use momentum. ac < 0 = reverting, use MR
                mr_weight = max(0, -ac * 5 + 0.5)  # range roughly 0-1
                mom_weight = max(0, ac * 5 + 0.5)
                total = mr_weight + mom_weight
                if total > 1e-8:
                    mod[i] = (mr[i] * mr_weight + mom[i] * mom_weight) / total
                else:
                    mod[i] = composite[i]
            mod[:lb + 1] = composite[:lb + 1]
            return mod, returns[:n], np.ones(n, dtype=bool)

        hypotheses.append(Hypothesis(
            id='AA0', category='regime_adaptive',
            name='Autocorrelation adaptive blend',
            description='Blend MR/momentum based on trailing 50-bar return autocorrelation',
            apply_fn=_autocorr_adaptive,
        ))

        # ── AB. Composite + price feature blends ─────────────────
        # Combine the existing composite with price-derived features.
        # The composite carries directional info, price features add context.

        def _composite_plus_mr_return(composite, returns, per_signal, prices, timestamps):
            """Blend composite with contrarian 20-bar return (mean-reversion overlay)."""
            n = min(len(composite), len(returns), len(prices))
            ret20 = np.zeros(n)
            for i in range(20, n):
                ret20[i] = -(prices[i] - prices[i - 20]) / prices[i - 20]
            # Normalize both to same scale
            c_std = np.std(composite[:n])
            r_std = np.std(ret20)
            if c_std > 1e-8 and r_std > 1e-8:
                c_norm = composite[:n] / c_std
                r_norm = ret20 / r_std
                mod = 0.5 * c_norm + 0.5 * r_norm
            else:
                mod = composite[:n].copy()
            return mod, returns[:n], np.ones(n, dtype=bool)

        hypotheses.append(Hypothesis(
            id='AB0', category='blend',
            name='Composite + 20-bar reversal',
            description='50/50 blend of composite and contrarian 20-bar return',
            apply_fn=_composite_plus_mr_return,
        ))

        def _composite_plus_range(composite, returns, per_signal, prices, timestamps):
            """Blend composite with 50-bar range position."""
            n = min(len(composite), len(returns), len(prices))
            rng = np.zeros(n)
            for i in range(50, n):
                hi = np.max(prices[i - 50:i + 1])
                lo = np.min(prices[i - 50:i + 1])
                if hi - lo > 1e-8:
                    rng[i] = -((prices[i] - lo) / (hi - lo) - 0.5)
            c_std = np.std(composite[:n])
            r_std = np.std(rng)
            if c_std > 1e-8 and r_std > 1e-8:
                mod = 0.5 * (composite[:n] / c_std) + 0.5 * (rng / r_std)
            else:
                mod = composite[:n].copy()
            return mod, returns[:n], np.ones(n, dtype=bool)

        hypotheses.append(Hypothesis(
            id='AB1', category='blend',
            name='Composite + range reversal',
            description='50/50 blend of composite and contrarian 50-bar range position',
            apply_fn=_composite_plus_range,
        ))

        def _composite_plus_vol_adjusted(composite, returns, per_signal, prices, timestamps):
            """Composite weighted by inverse short-term vol, plus contrarian return."""
            n = min(len(composite), len(returns), len(prices))
            log_ret = np.zeros(n)
            log_ret[1:] = np.diff(np.log(np.maximum(prices[:n], 1e-8)))
            ret10 = np.zeros(n)
            vol20 = np.zeros(n)
            for i in range(20, n):
                ret10[i] = -(prices[i] - prices[i - 10]) / prices[i - 10]
                vol20[i] = np.std(log_ret[i - 20:i])
            median_vol = np.median(vol20[vol20 > 0]) if np.any(vol20 > 0) else 1.0
            vol_scale = np.where(vol20 > 1e-8, median_vol / vol20, 1.0)
            vol_scale = np.clip(vol_scale, 0.25, 2.0)
            c_std = np.std(composite[:n])
            r_std = np.std(ret10)
            if c_std > 1e-8 and r_std > 1e-8:
                mod = 0.4 * (composite[:n] / c_std) * vol_scale + \
                      0.6 * (ret10 / r_std)
            else:
                mod = composite[:n].copy()
            return mod, returns[:n], np.ones(n, dtype=bool)

        hypotheses.append(Hypothesis(
            id='AB2', category='blend',
            name='Vol-adj composite + reversal',
            description='40% vol-scaled composite + 60% contrarian 10-bar return',
            apply_fn=_composite_plus_vol_adjusted,
        ))

        # ── AC. Pure price-only composites ────────────────────────
        # Bypass the composite entirely. Build signal from price alone.

        def _pure_reversal_composite(composite, returns, per_signal, prices, timestamps):
            """Multi-scale mean-reversion: blend contrarian returns at 5/10/20 bars."""
            n = min(len(composite), len(returns), len(prices))
            sig = np.zeros(n)
            for i in range(20, n):
                r5 = -(prices[i] - prices[i - 5]) / prices[i - 5]
                r10 = -(prices[i] - prices[i - 10]) / prices[i - 10]
                r20 = -(prices[i] - prices[i - 20]) / prices[i - 20]
                sig[i] = 0.5 * r5 + 0.3 * r10 + 0.2 * r20
            return sig, returns[:n], np.ones(n, dtype=bool)

        hypotheses.append(Hypothesis(
            id='AC0', category='price_only',
            name='Multi-scale reversal',
            description='Blend contrarian 5/10/20-bar returns (50/30/20 weights)',
            apply_fn=_pure_reversal_composite,
        ))

        def _pure_momentum_composite(composite, returns, per_signal, prices, timestamps):
            """Multi-scale momentum: blend past returns at 20/50/100 bars."""
            n = min(len(composite), len(returns), len(prices))
            sig = np.zeros(n)
            for i in range(100, n):
                r20 = (prices[i] - prices[i - 20]) / prices[i - 20]
                r50 = (prices[i] - prices[i - 50]) / prices[i - 50]
                r100 = (prices[i] - prices[i - 100]) / prices[i - 100]
                sig[i] = 0.5 * r20 + 0.3 * r50 + 0.2 * r100
            return sig, returns[:n], np.ones(n, dtype=bool)

        hypotheses.append(Hypothesis(
            id='AC1', category='price_only',
            name='Multi-scale momentum',
            description='Blend 20/50/100-bar past returns (50/30/20 weights)',
            apply_fn=_pure_momentum_composite,
        ))

        def _rsi_signal(composite, returns, per_signal, prices, timestamps):
            """RSI(14) as signal — classic oversold/overbought indicator."""
            n = min(len(composite), len(returns), len(prices))
            sig = np.zeros(n)
            for i in range(15, n):
                changes = np.diff(prices[i - 14:i + 1])
                gains = changes[changes > 0]
                losses = -changes[changes < 0]
                avg_gain = np.mean(gains) if len(gains) > 0 else 0
                avg_loss = np.mean(losses) if len(losses) > 0 else 1e-8
                rs = avg_gain / avg_loss if avg_loss > 1e-8 else 100
                rsi = 100 - (100 / (1 + rs))
                # Center at 0: RSI < 50 = bearish, > 50 = bullish
                sig[i] = (rsi - 50) / 50
            return sig, returns[:n], np.ones(n, dtype=bool)

        hypotheses.append(Hypothesis(
            id='AC2', category='price_only',
            name='RSI(14) signal',
            description='RSI centered at 0 — overbought/oversold indicator',
            apply_fn=_rsi_signal,
        ))

        def _contrarian_rsi(composite, returns, per_signal, prices, timestamps):
            """Contrarian RSI — fade extreme readings (buy oversold, sell overbought)."""
            n = min(len(composite), len(returns), len(prices))
            sig = np.zeros(n)
            for i in range(15, n):
                changes = np.diff(prices[i - 14:i + 1])
                gains = changes[changes > 0]
                losses = -changes[changes < 0]
                avg_gain = np.mean(gains) if len(gains) > 0 else 0
                avg_loss = np.mean(losses) if len(losses) > 0 else 1e-8
                rs = avg_gain / avg_loss if avg_loss > 1e-8 else 100
                rsi = 100 - (100 / (1 + rs))
                sig[i] = -(rsi - 50) / 50  # flip
            return sig, returns[:n], np.ones(n, dtype=bool)

        hypotheses.append(Hypothesis(
            id='AC3', category='price_only',
            name='Contrarian RSI(14)',
            description='Fade RSI extremes — buy oversold, sell overbought',
            apply_fn=_contrarian_rsi,
        ))

        # ── AD. Relative strength vs SPY ──────────────────────────
        # Is this stock outperforming or underperforming the market?
        # Relative strength tends to persist at weekly horizons (Jegadeesh & Titman).

        def _relative_strength_20(composite, returns, per_signal, prices, timestamps):
            """20-bar relative return vs composite as signal."""
            n = min(len(composite), len(returns), len(prices))
            sig = np.zeros(n)
            for i in range(20, n):
                # Use own 20-bar return (no SPY needed — absolute return works)
                r20 = (prices[i] - prices[i - 20]) / prices[i - 20]
                # Z-score it against trailing 100-bar window of 20-bar returns
                if i >= 100:
                    hist = np.array([(prices[j] - prices[j-20]) / prices[j-20]
                                     for j in range(max(20, i-100), i)])
                    mu = np.mean(hist)
                    std = np.std(hist)
                    sig[i] = (r20 - mu) / std if std > 1e-8 else 0
            return sig, returns[:n], np.ones(n, dtype=bool)

        hypotheses.append(Hypothesis(
            id='AD0', category='relative_strength',
            name='Z-scored 20-bar return',
            description='20-bar return z-scored against trailing 100-bar history',
            apply_fn=_relative_strength_20,
        ))

        # ── AE. Rolling VWAP variants (from exitpump research) ────
        # Standard VWAP resets daily. Rolling VWAP accumulates over N bars
        # and acts as a mean-reversion anchor at longer timescales.
        # Hypothesis: price distance from Rolling VWAP predicts reversals.

        def _compute_rolling_vwap(prices, volumes, window):
            """Compute rolling VWAP over a fixed window of bars."""
            n = len(prices)
            rvwap = np.full(n, np.nan)
            for i in range(window, n):
                pv = np.sum(prices[i-window:i] * volumes[i-window:i])
                vol = np.sum(volumes[i-window:i])
                rvwap[i] = pv / vol if vol > 0 else prices[i]
            return rvwap

        def _rvwap_distance_signal(prices, rvwap):
            """Contrarian signal: % distance from RVWAP, inverted.
            Price far above RVWAP -> negative (bearish, expect reversion).
            Price far below RVWAP -> positive (bullish, expect bounce)."""
            n = len(prices)
            sig = np.zeros(n)
            for i in range(n):
                if np.isnan(rvwap[i]) or rvwap[i] == 0:
                    continue
                dist_pct = (prices[i] - rvwap[i]) / rvwap[i]
                sig[i] = -dist_pct  # contrarian: distance inverted
            return sig

        # We need volume data. Estimate from price changes as proxy since
        # the apply_fn only gets prices. Use |return| as volume proxy.
        def _price_to_vol_proxy(prices):
            """Use |price change| as volume proxy when real volume unavailable."""
            vol = np.ones(len(prices))
            for i in range(1, len(prices)):
                vol[i] = max(abs(prices[i] - prices[i-1]), 1e-8)
            return vol

        # AE0: 30-bar Rolling VWAP as standalone signal (~1.5 trading days at hourly)
        def _rvwap_30(composite, returns, per_signal, prices, timestamps):
            n = min(len(composite), len(returns), len(prices))
            vol = _price_to_vol_proxy(prices[:n])
            rvwap = _compute_rolling_vwap(prices[:n], vol, 30)
            sig = _rvwap_distance_signal(prices[:n], rvwap)
            return sig, returns[:n], np.ones(n, dtype=bool)

        hypotheses.append(Hypothesis(
            id='AE0', category='rolling_vwap',
            name='Rolling VWAP 30-bar signal',
            description='Contrarian: price distance from 30-bar rolling VWAP (mean reversion)',
            apply_fn=_rvwap_30,
        ))

        # AE1: 150-bar Rolling VWAP (~1 month at hourly)
        def _rvwap_150(composite, returns, per_signal, prices, timestamps):
            n = min(len(composite), len(returns), len(prices))
            vol = _price_to_vol_proxy(prices[:n])
            rvwap = _compute_rolling_vwap(prices[:n], vol, 150)
            sig = _rvwap_distance_signal(prices[:n], rvwap)
            return sig, returns[:n], np.ones(n, dtype=bool)

        hypotheses.append(Hypothesis(
            id='AE1', category='rolling_vwap',
            name='Rolling VWAP 150-bar signal',
            description='Contrarian: price distance from 150-bar rolling VWAP (~1 month)',
            apply_fn=_rvwap_150,
        ))

        # AE2: 500-bar Rolling VWAP (~3 months at hourly)
        def _rvwap_500(composite, returns, per_signal, prices, timestamps):
            n = min(len(composite), len(returns), len(prices))
            vol = _price_to_vol_proxy(prices[:n])
            rvwap = _compute_rolling_vwap(prices[:n], vol, 500)
            sig = _rvwap_distance_signal(prices[:n], rvwap)
            return sig, returns[:n], np.ones(n, dtype=bool)

        hypotheses.append(Hypothesis(
            id='AE2', category='rolling_vwap',
            name='Rolling VWAP 500-bar signal',
            description='Contrarian: price distance from 500-bar rolling VWAP (~3 months)',
            apply_fn=_rvwap_500,
        ))

        # AE3: RVWAP as filter — only trade composite when price is near RVWAP
        # (within 1 std dev of distance). This tests the "first touch" thesis.
        def _rvwap_proximity_filter(composite, returns, per_signal, prices, timestamps):
            n = min(len(composite), len(returns), len(prices))
            vol = _price_to_vol_proxy(prices[:n])
            rvwap = _compute_rolling_vwap(prices[:n], vol, 150)
            mask = np.ones(n, dtype=bool)
            # Compute distance std over trailing window
            dists = np.zeros(n)
            for i in range(n):
                if not np.isnan(rvwap[i]) and rvwap[i] > 0:
                    dists[i] = abs(prices[i] - rvwap[i]) / rvwap[i]
            for i in range(200, n):
                trail_std = np.std(dists[i-100:i])
                if trail_std > 0 and dists[i] > 2 * trail_std:
                    mask[i] = False  # too far from RVWAP, skip
            if mask.sum() < 50:
                mask = np.ones(n, dtype=bool)
            return composite[:n], returns[:n], mask

        hypotheses.append(Hypothesis(
            id='AE3', category='rolling_vwap',
            name='RVWAP proximity filter',
            description='Only trade when price is within 2σ of 150-bar RVWAP (near mean)',
            apply_fn=_rvwap_proximity_filter,
        ))

        # AE4: RVWAP cross — signal flips when price crosses RVWAP
        def _rvwap_cross(composite, returns, per_signal, prices, timestamps):
            n = min(len(composite), len(returns), len(prices))
            vol = _price_to_vol_proxy(prices[:n])
            rvwap = _compute_rolling_vwap(prices[:n], vol, 150)
            sig = np.zeros(n)
            for i in range(1, n):
                if np.isnan(rvwap[i]) or np.isnan(rvwap[i-1]):
                    continue
                # Cross up = bullish, cross down = bearish
                above_now = prices[i] > rvwap[i]
                above_prev = prices[i-1] > rvwap[i-1]
                if above_now and not above_prev:
                    sig[i] = 1.0  # crossed above
                elif not above_now and above_prev:
                    sig[i] = -1.0  # crossed below
                else:
                    sig[i] = sig[i-1] * 0.95  # decay
            return sig, returns[:n], np.ones(n, dtype=bool)

        hypotheses.append(Hypothesis(
            id='AE4', category='rolling_vwap',
            name='RVWAP crossover',
            description='Momentum: +1 on cross above 150-bar RVWAP, -1 on cross below, decay',
            apply_fn=_rvwap_cross,
        ))

        # AE5: Multi-period VWAP confluence — trade only when 30-bar and 150-bar
        # RVWAP agree on direction (both above or both below price)
        def _multi_rvwap_confluence(composite, returns, per_signal, prices, timestamps):
            n = min(len(composite), len(returns), len(prices))
            vol = _price_to_vol_proxy(prices[:n])
            rv30 = _compute_rolling_vwap(prices[:n], vol, 30)
            rv150 = _compute_rolling_vwap(prices[:n], vol, 150)
            sig = np.zeros(n)
            for i in range(n):
                if np.isnan(rv30[i]) or np.isnan(rv150[i]):
                    continue
                above_30 = prices[i] > rv30[i]
                above_150 = prices[i] > rv150[i]
                if above_30 and above_150:
                    sig[i] = 1.0  # bullish confluence
                elif not above_30 and not above_150:
                    sig[i] = -1.0  # bearish confluence
                # else: mixed -> 0 (no signal)
            return sig, returns[:n], np.ones(n, dtype=bool)

        hypotheses.append(Hypothesis(
            id='AE5', category='rolling_vwap',
            name='Multi-RVWAP confluence',
            description='Trade direction only when 30-bar and 150-bar RVWAP agree',
            apply_fn=_multi_rvwap_confluence,
        ))

        # AE6: RVWAP band mean-reversion — buy at -1σ band, sell at +1σ band
        def _rvwap_band_mr(composite, returns, per_signal, prices, timestamps):
            n = min(len(composite), len(returns), len(prices))
            vol = _price_to_vol_proxy(prices[:n])
            rvwap = _compute_rolling_vwap(prices[:n], vol, 150)
            sig = np.zeros(n)
            for i in range(200, n):
                if np.isnan(rvwap[i]):
                    continue
                # Compute rolling std of price around RVWAP
                dists = prices[i-100:i] - rvwap[i-100:i]
                valid = ~np.isnan(dists)
                if valid.sum() < 20:
                    continue
                std = np.std(dists[valid])
                if std < 1e-8:
                    continue
                dist = prices[i] - rvwap[i]
                z = dist / std
                # Contrarian: z > 1 -> sell, z < -1 -> buy
                sig[i] = np.clip(-z, -2, 2) / 2  # normalize to [-1, 1]
            return sig, returns[:n], np.ones(n, dtype=bool)

        hypotheses.append(Hypothesis(
            id='AE6', category='rolling_vwap',
            name='RVWAP band reversion',
            description='Z-score of price vs 150-bar RVWAP bands, contrarian (VAH/VAL)',
            apply_fn=_rvwap_band_mr,
        ))

        # AE7: Blend RVWAP signal with existing composite (50/50)
        def _rvwap_blend(composite, returns, per_signal, prices, timestamps):
            n = min(len(composite), len(returns), len(prices))
            vol = _price_to_vol_proxy(prices[:n])
            rvwap = _compute_rolling_vwap(prices[:n], vol, 150)
            rvwap_sig = _rvwap_distance_signal(prices[:n], rvwap)
            # Normalize RVWAP signal to same scale as composite
            rvwap_std = np.std(rvwap_sig[150:]) if len(rvwap_sig) > 150 else 1.0
            comp_std = np.std(composite[:n]) if len(composite) > 0 else 1.0
            if rvwap_std > 1e-8 and comp_std > 1e-8:
                rvwap_scaled = rvwap_sig * (comp_std / rvwap_std)
            else:
                rvwap_scaled = rvwap_sig
            blended = 0.5 * composite[:n] + 0.5 * rvwap_scaled
            return blended, returns[:n], np.ones(n, dtype=bool)

        hypotheses.append(Hypothesis(
            id='AE7', category='rolling_vwap',
            name='Composite + RVWAP blend',
            description='50/50 blend of existing composite with 150-bar RVWAP signal',
            apply_fn=_rvwap_blend,
        ))

        return hypotheses

    # ── Walk-forward testing ──────────────────────────────────

    def _walk_forward_test(self, apply_fn: Callable,
                           composite: np.ndarray,
                           returns: np.ndarray,
                           per_signal: Dict[str, np.ndarray],
                           prices: np.ndarray,
                           timestamps: Optional[List[str]],
                           ) -> Tuple[float, float, int, float]:
        """
        Walk-forward OOS test of a hypothesis.

        Returns (avg_hr, avg_ic, total_n, selection_pct).
        """
        n = len(returns)
        train_bars = TRAIN_DAYS * BARS_PER_DAY
        test_bars = TEST_DAYS * BARS_PER_DAY
        step_bars = STEP_DAYS * BARS_PER_DAY

        hrs, ics, ns = [], [], []
        total_selected = 0
        total_possible = 0

        start = 0
        while start + train_bars + test_bars <= n:
            test_start = start + train_bars
            test_end = test_start + test_bars

            # Slice test window
            c_test = composite[test_start:test_end]
            r_test = returns[test_start:test_end]
            p_test = prices[test_start:test_end]
            ps_test = {s: arr[test_start:test_end] for s, arr in per_signal.items()}
            ts_test = timestamps[test_start:test_end] if timestamps else None

            try:
                mod_c, mod_r, mask = apply_fn(c_test, r_test, ps_test, p_test, ts_test)
            except Exception:
                start += step_bars
                continue

            m_len = min(len(mod_c), len(mod_r), len(mask))
            mod_c, mod_r, mask = mod_c[:m_len], mod_r[:m_len], mask[:m_len]

            selected = mask.sum()
            total_selected += selected
            total_possible += m_len

            if selected < 20:
                start += step_bars
                continue

            hr_val = hit_rate(mod_c[mask], mod_r[mask])
            ic_val = information_coefficient(mod_c[mask], mod_r[mask])

            hrs.append(hr_val)
            ics.append(ic_val)
            ns.append(int(selected))

            start += step_bars

        if not hrs:
            return 0.5, 0.0, 0, 1.0

        # Weighted average by window size
        total_n = sum(ns)
        avg_hr = sum(h * nn for h, nn in zip(hrs, ns)) / total_n
        avg_ic = sum(ic * nn for ic, nn in zip(ics, ns)) / total_n
        sel_pct = total_selected / max(total_possible, 1)

        return avg_hr, avg_ic, total_n, sel_pct

    # ── Permutation p-value ───────────────────────────────────

    def _permutation_p_value(self, apply_fn: Callable,
                              observed_delta_hr: float,
                              observed_delta_ic: float,
                              composite: np.ndarray,
                              returns: np.ndarray,
                              per_signal: Dict[str, np.ndarray],
                              prices: np.ndarray,
                              timestamps: Optional[List[str]],
                              baseline_hr: float,
                              baseline_ic: float,
                              ) -> float:
        """
        Permutation test: shuffle returns, re-test, count how often
        the shuffled delta >= observed delta.
        """
        rng = np.random.default_rng(seed=42)
        count_ge = 0

        for _ in range(N_PERMUTATIONS):
            shuffled_returns = rng.permutation(returns)

            mod_hr, mod_ic, _, _ = self._walk_forward_test(
                apply_fn, composite, shuffled_returns,
                per_signal, prices, timestamps,
            )

            # Baseline on shuffled (identity hypothesis)
            def _identity(c, r, ps, p, t):
                n = min(len(c), len(r))
                return c[:n], r[:n], np.ones(n, dtype=bool)

            base_hr_shuf, base_ic_shuf, _, _ = self._walk_forward_test(
                _identity, composite, shuffled_returns,
                per_signal, prices, timestamps,
            )

            shuf_delta_hr = mod_hr - base_hr_shuf
            shuf_delta_ic = mod_ic - base_ic_shuf

            # Count if shuffled improvement >= observed improvement
            # Use combined metric: either HR or IC improvement matches
            if shuf_delta_hr >= observed_delta_hr and shuf_delta_ic >= observed_delta_ic:
                count_ge += 1

        return (count_ge + 1) / (N_PERMUTATIONS + 1)  # +1 for continuity correction

    # ── Benjamini-Hochberg FDR ────────────────────────────────

    @staticmethod
    def _benjamini_hochberg(p_values: List[float], alpha: float = 0.05) -> List[bool]:
        """
        Benjamini-Hochberg procedure for controlling false discovery rate.
        Returns list of booleans: True if the hypothesis survives correction.
        """
        n = len(p_values)
        if n == 0:
            return []

        # Sort p-values and track original indices
        indexed = sorted(enumerate(p_values), key=lambda x: x[1])
        significant = [False] * n

        # Find largest k where p_(k) <= (k/n) * alpha
        max_k = -1
        for k_idx, (orig_idx, p) in enumerate(indexed):
            k = k_idx + 1  # 1-based rank
            threshold = (k / n) * alpha
            if p <= threshold:
                max_k = k_idx

        # All hypotheses with rank <= max_k are significant
        if max_k >= 0:
            for k_idx in range(max_k + 1):
                orig_idx = indexed[k_idx][0]
                significant[orig_idx] = True

        return significant

    # ── Main runner ───────────────────────────────────────────

    def run_all(self, on_progress: Callable = None) -> EngineReport:
        """Run all hypotheses and produce a comprehensive report."""
        t0 = time.time()

        if on_progress:
            on_progress("Loading 2-year hourly data...")
        self._load_data()

        if self._prices is None or len(self._prices) < 200:
            log.info("  [HypothesisEngine] Insufficient data, aborting.")
            return self._empty_report()

        n = len(self._prices)
        composite = self._composites[:n]
        returns = self._returns_1bar[:n]
        per_signal = {s: arr[:n] for s, arr in self._per_signal.items()}
        prices = self._prices[:n]
        timestamps = self._timestamps[:n] if self._timestamps else None

        # ── Baseline (identity hypothesis) ────────────────────
        def _identity(c, r, ps, p, t):
            nn = min(len(c), len(r))
            return c[:nn], r[:nn], np.ones(nn, dtype=bool)

        if on_progress:
            on_progress("Computing baseline walk-forward metrics...")

        baseline_hr, baseline_ic, baseline_n, _ = self._walk_forward_test(
            _identity, composite, returns, per_signal, prices, timestamps,
        )
        log.info(f"\n  Baseline: HR={baseline_hr:.1%}  IC={baseline_ic:+.4f}  "
              f"(n={baseline_n})")

        # ── Test each hypothesis ──────────────────────────────
        log.info(f"  Testing {len(self.hypotheses)} hypotheses...\n")

        p_values: List[float] = []

        for i, hyp in enumerate(self.hypotheses):
            if on_progress:
                on_progress(f"Testing {hyp.id}: {hyp.name} ({i+1}/{len(self.hypotheses)})")

            mod_hr, mod_ic, mod_n, sel_pct = self._walk_forward_test(
                hyp.apply_fn, composite, returns, per_signal, prices, timestamps,
            )

            delta_hr = mod_hr - baseline_hr
            delta_ic = mod_ic - baseline_ic

            # Permutation p-value
            p_val = self._permutation_p_value(
                hyp.apply_fn, delta_hr, delta_ic,
                composite, returns, per_signal, prices, timestamps,
                baseline_hr, baseline_ic,
            )
            p_values.append(p_val)

            # Accept/reject decision (before BH correction)
            accepted = False
            reason = ""
            if delta_hr > MIN_IMPROVEMENT_HR and delta_ic > MIN_IMPROVEMENT_IC:
                accepted = True
                reason = f"Improved HR by {delta_hr*100:+.1f}pp and IC by {delta_ic:+.4f}"
            elif delta_hr > MIN_IMPROVEMENT_HR * 2:
                accepted = True
                reason = f"Improved HR by {delta_hr*100:+.1f}pp (IC: {delta_ic:+.4f})"
            elif delta_ic > MIN_IMPROVEMENT_IC * 2:
                accepted = True
                reason = f"Improved IC by {delta_ic:+.4f} (HR: {delta_hr*100:+.1f}pp)"
            elif delta_hr < -MIN_IMPROVEMENT_HR:
                reason = f"Hurt HR by {delta_hr*100:.1f}pp"
            elif delta_ic < -MIN_IMPROVEMENT_IC:
                reason = f"Hurt IC by {delta_ic:+.4f}"
            else:
                reason = f"Inconclusive (HR {delta_hr*100:+.1f}pp, IC {delta_ic:+.4f})"

            result = HypothesisResult(
                hypothesis_id=hyp.id,
                hypothesis_name=hyp.name,
                category=hyp.category,
                description=hyp.description,
                baseline_hr=baseline_hr,
                baseline_ic=baseline_ic,
                modified_hr=mod_hr,
                modified_ic=mod_ic,
                delta_hr=delta_hr,
                delta_ic=delta_ic,
                p_value=p_val,
                bh_significant=False,  # filled in after BH
                n_observations=mod_n,
                selection_pct=sel_pct,
                accepted=accepted,
                reason=reason,
            )
            self.results.append(result)

            status = "ACCEPT" if accepted else "reject"
            log.info(f"  [{status:7s}] {hyp.id}: {hyp.name:25s}  "
                  f"HR: {delta_hr*100:+5.1f}pp  IC: {delta_ic:+.4f}  p={p_val:.3f}")

        # ── Benjamini-Hochberg correction ─────────────────────
        bh_flags = self._benjamini_hochberg(p_values)
        for i, flag in enumerate(bh_flags):
            self.results[i].bh_significant = flag
            # Override acceptance: require BH significance for final acceptance
            if self.results[i].accepted and not flag:
                self.results[i].reason += " (but fails BH correction)"

        bh_survivors = sum(bh_flags)

        # ── Stack accepted + BH-significant hypotheses ────────
        # Greedy forward selection with:
        #   1. Exclusion groups — prevent contradictory hypotheses (e.g. "drop X" + "top-3 IC")
        #   2. Selection floor — reject stacks that keep <25% of data
        #   3. Each addition must improve HR without degrading below floor
        # This prevents the naive "stack everything" selection bias that inflated
        # TSLA to 75% by cherry-picking a tiny subset of high-conviction bars.

        accepted_bh = [r for r in self.results if r.accepted and r.bh_significant]
        best_config: Dict = {'modifications': [], 'stacked_hr': baseline_hr,
                             'stacked_ic': baseline_ic}

        # Exclusion groups: only one hypothesis from each group can be in the stack
        EXCLUSION_GROUPS = {
            'signal_mod': ['A', 'B'],     # signal selection and signal combination conflict
            'algorithm': ['E', 'I'],      # algorithm variants and z-score tuning conflict
            'signal_transform': ['H', 'N', 'O'],  # signal momentum, nonlinear, adaptive all transform composite
            'weighting': ['P'],           # adaptive weighting methods conflict with B
            'regime': ['Q'],              # regime switch conflicts with signal_mod
        }

        def _get_group(hyp_id: str) -> str:
            prefix = hyp_id.rstrip('0123456789')
            for group, prefixes in EXCLUSION_GROUPS.items():
                if prefix in prefixes:
                    return group
            return hyp_id  # unique group (C, D, F, G each get their own)

        if accepted_bh:
            # Sort by HR improvement descending — greedy picks best first
            accepted_bh_sorted = sorted(accepted_bh, key=lambda r: r.delta_hr, reverse=True)
            accepted_hyps_map = {h.id: h for h in self.hypotheses}

            # Greedy forward selection
            selected_hyps = []
            used_groups = set()
            current_best_hr = baseline_hr

            MIN_SELECTION_PCT = 0.50  # must keep at least 50% of bars

            for result in accepted_bh_sorted:
                hyp = accepted_hyps_map.get(result.hypothesis_id)
                if not hyp:
                    continue

                group = _get_group(result.hypothesis_id)

                # Skip if this group already has a representative
                if group in used_groups:
                    continue

                # Build candidate stack
                candidate_hyps = selected_hyps + [hyp]

                def _make_stacked(hyps):
                    def _fn(c, r, ps, p, t):
                        current_c = c.copy()
                        current_r = r.copy()
                        combined_mask = np.ones(min(len(c), len(r)), dtype=bool)
                        for h in hyps:
                            try:
                                mc, mr, mask = h.apply_fn(current_c, current_r, ps, p, t)
                                m_len = min(len(mc), len(mr), len(mask), len(combined_mask))
                                current_c = mc[:m_len]
                                current_r = mr[:m_len]
                                combined_mask = combined_mask[:m_len] & mask[:m_len]
                            except Exception:
                                pass
                        n = min(len(current_c), len(current_r), len(combined_mask))
                        return current_c[:n], current_r[:n], combined_mask[:n]
                    return _fn

                cand_hr, cand_ic, cand_n, cand_pct = self._walk_forward_test(
                    _make_stacked(candidate_hyps),
                    composite, returns, per_signal, prices, timestamps,
                )

                # Reject if selection drops below floor
                if cand_pct < MIN_SELECTION_PCT:
                    continue

                # Accept only if it improves HR over current best
                if cand_hr > current_best_hr:
                    selected_hyps = candidate_hyps
                    used_groups.add(group)
                    current_best_hr = cand_hr
                    best_config = {
                        'modifications': [h.name for h in selected_hyps],
                        'stacked_hr': cand_hr,
                        'stacked_ic': cand_ic,
                        'stacked_n': cand_n,
                        'selection_pct': cand_pct,
                    }

        # ── Print report ──────────────────────────────────────
        accepted_count = sum(1 for r in self.results if r.accepted)
        improvement_hr = best_config.get('stacked_hr', baseline_hr) - baseline_hr
        improvement_ic = best_config.get('stacked_ic', baseline_ic) - baseline_ic

        self._print_report(baseline_hr, baseline_ic, best_config,
                           accepted_count, bh_survivors)

        # ── Save to disk ──────────────────────────────────────
        report = EngineReport(
            symbol=self.symbol,
            period=f"{self.start} to {self.end}",
            horizon_bars=self.horizon_bars,
            total_hypotheses=len(self.hypotheses),
            accepted_count=accepted_count,
            bh_survivors=bh_survivors,
            results=[asdict(r) for r in self.results],
            best_config=best_config,
            improvement_hr=improvement_hr,
            improvement_ic=improvement_ic,
        )

        ts = int(time.time())
        h_suffix = f"_h{self.horizon_bars}" if self.horizon_bars > 1 else ""
        outfile = REPORT_DIR / f"hypothesis_report_{self.symbol}{h_suffix}_{ts}.json"
        outfile.write_text(json.dumps(asdict(report), indent=2))
        log.info(f"\n  Saved to: {outfile}")

        # Feed results back into the hypothesis generation policy
        try:
            from src.hypothesis_policy import update_policy
            policy = update_policy(str(outfile))
            log.info(f"  Policy updated (run #{policy.runs_ingested}, "
                  f"budget: {policy.exploit_pct:.0%}/{policy.explore_pct:.0%}/{policy.random_pct:.0%})")
        except Exception as e:
            log.warning(f"  Policy update skipped: {e}")

        log.info(f"  Total time: {time.time() - t0:.1f}s")

        return report

    # ── Report formatting ─────────────────────────────────────

    def _print_report(self, baseline_hr: float, baseline_ic: float,
                      best_config: Dict, accepted_count: int,
                      bh_survivors: int):
        """Print a formatted category-grouped report."""
        total = len(self.results)
        h_label = f"h={self.horizon_bars}" if self.horizon_bars > 1 else "1-bar"
        log.info(f"\n{'=' * 60}")
        log.info(f"  HYPOTHESIS ENGINE REPORT")
        log.info(f"  Symbol: {self.symbol} | {total} hypotheses | "
              f"horizon={h_label} | 2-year hourly data")
        log.info(f"  Baseline: HR={baseline_hr:.1%}  IC={baseline_ic:+.4f}")
        log.info(f"{'=' * 60}")

        # Group by category
        categories = [
            ('signal_selection', 'A. Signal Selection'),
            ('combination', 'B. Signal Combination'),
            ('regime', 'C. Regime Filters'),
            ('resolution', 'D. Resolution / Horizon'),
            ('algorithm', 'E. Algorithm Variants'),
            ('event', 'F. Event Conditioning'),
            ('interaction', 'G. Cross-Signal Interactions'),
        ]

        for cat_key, cat_label in categories:
            cat_results = [r for r in self.results if r.category == cat_key]
            if not cat_results:
                continue

            tested = len(cat_results)
            log.info(f"\n  --- {cat_label} ({tested} tested) ---")
            for r in cat_results:
                if r.accepted and r.bh_significant:
                    tag = "ACCEPT*"
                elif r.accepted:
                    tag = "ACCEPT "
                else:
                    tag = "reject "

                bh_str = "  BH: YES" if r.bh_significant else ""
                pct_str = f"  sel:{r.selection_pct:.0%}" if r.selection_pct < 0.99 else ""
                log.info(f"    [{tag}] {r.hypothesis_id}: {r.hypothesis_name:25s}  "
                      f"HR: {r.delta_hr*100:+5.1f}pp  IC: {r.delta_ic:+.4f}  "
                      f"p={r.p_value:.3f}{bh_str}{pct_str}")

        log.info(f"\n  SUMMARY: {accepted_count}/{total} accepted, "
              f"{bh_survivors}/{total} survive BH correction")

        if best_config.get('modifications'):
            mods = " + ".join(best_config['modifications'])
            log.info(f"  Best stacked config: {mods}")
            log.info(f"    Stacked HR: {best_config['stacked_hr']:.1%} "
                  f"({(best_config['stacked_hr'] - baseline_hr)*100:+.1f}pp over baseline)")
            log.info(f"    Stacked IC: {best_config['stacked_ic']:+.4f} "
                  f"({best_config['stacked_ic'] - baseline_ic:+.4f} over baseline)")
        else:
            log.info(f"  No hypotheses survived BH correction. Baseline is best.")

    # ── Empty report ──────────────────────────────────────────

    def _empty_report(self) -> EngineReport:
        return EngineReport(
            symbol=self.symbol,
            period=f"{self.start} to {self.end}",
            horizon_bars=self.horizon_bars,
            total_hypotheses=0,
            accepted_count=0,
            bh_survivors=0,
            results=[],
            best_config={},
            improvement_hr=0.0,
            improvement_ic=0.0,
        )


# ── Multi-Horizon Runner ─────────────────────────────────────────


class MultiHorizonRunner:
    """
    Run HypothesisEngine across multiple prediction horizons.

    Produces per-horizon reports plus a combined comparison showing
    which horizons carry signal and which hypothesis categories work
    at each timescale.
    """

    # Default horizons skip h=1 (confirmed dead: 0/85 BH survivors)
    DEFAULT_HORIZONS = [10, 20, 50]

    def __init__(self, symbol: str, start: str, end: str,
                 horizons: List[int] = None):
        self.symbol = symbol.upper()
        self.start = start
        self.end = end
        self.horizons = horizons or self.DEFAULT_HORIZONS

    def run_all(self, on_progress: Callable = None) -> Dict[int, EngineReport]:
        """Run full hypothesis engine at each horizon. Returns {horizon: report}."""
        t0 = time.time()
        results: Dict[int, EngineReport] = {}

        for i, h in enumerate(self.horizons):
            days_approx = h / BARS_PER_DAY
            log.info(f"\n{'=' * 70}")
            log.info(f"  HORIZON {i+1}/{len(self.horizons)}: "
                  f"h={h} bars (~{days_approx:.1f} trading days)")
            log.info(f"{'=' * 70}")

            if on_progress:
                on_progress(f"Horizon h={h} ({i+1}/{len(self.horizons)})")

            engine = HypothesisEngine(
                self.symbol, self.start, self.end, horizon_bars=h,
            )
            results[h] = engine.run_all(on_progress=on_progress)

        self._print_comparison(results)
        self._save_combined(results)

        total_time = time.time() - t0
        log.info(f"\n  Multi-horizon total time: {total_time:.0f}s "
              f"({total_time/60:.1f}min)")

        return results

    def _print_comparison(self, results: Dict[int, EngineReport]):
        """Print a comparison table across horizons."""
        log.info(f"\n{'=' * 70}")
        log.info(f"  MULTI-HORIZON COMPARISON: {self.symbol}")
        log.info(f"{'=' * 70}")
        log.info(f"  {'Horizon':<12} {'Baseline HR':>12} {'Baseline IC':>12} "
              f"{'Best HR':>10} {'Best IC':>10} {'BH Surv':>8}")
        log.info(f"  {'-'*12} {'-'*12} {'-'*12} {'-'*10} {'-'*10} {'-'*8}")

        for h in self.horizons:
            r = results.get(h)
            if r is None:
                continue
            # Baseline = first result's baseline (all share same baseline)
            baseline_hr = r.results[0]['baseline_hr'] if r.results else 0.5
            baseline_ic = r.results[0]['baseline_ic'] if r.results else 0.0
            best_hr = r.best_config.get('stacked_hr', baseline_hr)
            best_ic = r.best_config.get('stacked_ic', baseline_ic)
            days = h / BARS_PER_DAY
            label = f"h={h} (~{days:.0f}d)"

            log.info(f"  {label:<12} {baseline_hr:>11.1%} {baseline_ic:>+12.4f} "
                  f"{best_hr:>9.1%} {best_ic:>+10.4f} "
                  f"{r.bh_survivors:>5}/{r.total_hypotheses}")

        # Find best horizon
        best_h = max(
            self.horizons,
            key=lambda h: results[h].best_config.get('stacked_hr', 0)
            if h in results else 0,
        )
        best_r = results.get(best_h)
        if best_r:
            log.info(f"\n  Winner: h={best_h} "
                  f"(HR={best_r.best_config.get('stacked_hr', 0):.1%}, "
                  f"IC={best_r.best_config.get('stacked_ic', 0):+.4f})")
            mods = best_r.best_config.get('modifications', [])
            if mods:
                log.info(f"  Stack: {', '.join(mods)}")

    def _save_combined(self, results: Dict[int, EngineReport]):
        """Save combined multi-horizon report to disk."""
        ts = int(time.time())
        combined = {
            'symbol': self.symbol,
            'period': f"{self.start} to {self.end}",
            'horizons': self.horizons,
            'per_horizon': {},
        }

        for h, report in results.items():
            combined['per_horizon'][str(h)] = asdict(report)

        outfile = REPORT_DIR / f"multi_horizon_{self.symbol}_{ts}.json"
        outfile.write_text(json.dumps(combined, indent=2))
        log.info(f"\n  Combined report saved to: {outfile}")
