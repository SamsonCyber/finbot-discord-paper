"""
Enhanced Research — Multi-horizon ensemble + regime-conditional optimization.

Goes beyond single-horizon optimization to improve prediction accuracy:

1. Multi-horizon ensemble: combine predictions at 5, 10, 20, 50 ticks
   and vote across horizons. If 3/4 horizons agree on direction, confidence is higher.

2. Regime-conditional weights: different signal weights when VIX/volatility
   is high vs low. Mean reversion works better in low vol, order flow
   works better in high vol.

3. Signal interactions: detect when VPIN + momentum agree vs disagree.
   Agreement amplifies the signal, disagreement reduces confidence.

4. Per-stock profiling: measures how each stock responds to each signal
   differently (e.g., NVDA is order-flow driven, AAPL is mean-reversion driven).
"""

import os
import json
import time
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple
from dataclasses import dataclass, asdict

from .signal_recorder import SignalRecorder
from .metrics import compute_signal_metrics, information_coefficient
from .weight_optimizer import ic_weights, adaptive_shrinkage


OUTPUT_DIR = Path("data/research")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class StockProfile:
    """How a specific stock responds to each signal."""
    symbol: str
    best_horizon: int
    composite_hr: float
    composite_ic: float
    per_signal_ic: Dict[str, float]
    optimal_weights: Dict[str, float]
    regime_analysis: Dict[str, Dict]  # high_vol vs low_vol performance
    multi_horizon_hr: float           # ensemble hit rate across horizons
    multi_horizon_ic: float
    n_observations: int
    profiled_at: str


@dataclass
class EnhancedResult:
    """Results from enhanced multi-horizon research."""
    symbol: str
    # Single best horizon (legacy)
    single_horizon_hr: float
    single_horizon_ic: float
    single_best_horizon: int
    # Multi-horizon ensemble
    ensemble_hr: float
    ensemble_ic: float
    improvement_over_single: float  # percentage points
    # Regime analysis
    high_vol_hr: float
    low_vol_hr: float
    regime_matters: bool  # true if >3% difference
    # Per-signal breakdown
    per_signal_ic: Dict[str, float]
    signal_interactions: Dict[str, float]  # e.g., "vpin+momentum_agree": 0.08
    # Optimal config
    optimal_weights: Dict[str, float]
    optimal_horizons: List[int]  # which horizons to include in ensemble
    # Profile
    stock_personality: str  # "mean-reversion driven", "flow driven", etc.


def run_enhanced_research(symbol: str, start: str = "", end: str = "") -> EnhancedResult:
    """
    Run the full enhanced research pipeline on a single stock.
    """
    from datetime import datetime, timedelta

    if not start:
        start = (datetime.now() - timedelta(days=60)).strftime("%Y-%m-%d")
    if not end:
        end = datetime.now().strftime("%Y-%m-%d")

    print(f"  Enhanced research: {symbol} ({start} to {end})")

    # Fetch and process data once
    ticks, signal_data = _fetch_and_compute(symbol, start, end)
    if not ticks or len(ticks) < 200:
        return _empty_result(symbol)

    prices = np.array([t.mid_price for t in ticks])
    n = len(prices)

    # ═══ 1. Multi-Horizon Analysis ═══
    horizons = [5, 10, 20, 50]
    horizon_results = {}
    horizon_predictions = {}  # {horizon: array of direction predictions}

    for h in horizons:
        if h >= n - 50:
            continue

        returns = np.zeros(n - h)
        for i in range(n - h):
            returns[i] = (prices[i + h] - prices[i]) / prices[i]

        # Compute composite signal for this data
        composite = np.array([sd['composite'] for sd in signal_data[:n - h]])

        m = compute_signal_metrics(f'composite_{h}', composite, returns)
        horizon_results[h] = m
        horizon_predictions[h] = np.sign(composite)

        print(f"    Horizon {h:>3d}t: HR={m.hit_rate:.1%} IC={m.ic:+.4f}")

    # ═══ 2. Ensemble: vote across horizons ═══
    if len(horizon_predictions) >= 2:
        # For each tick, count how many horizons agree on direction
        min_len = min(len(v) for v in horizon_predictions.values())
        votes = np.zeros(min_len)
        for h_preds in horizon_predictions.values():
            votes += h_preds[:min_len]

        # Ensemble signal: strong when most horizons agree
        ensemble_signal = votes / len(horizon_predictions)

        # Measure ensemble against the shortest horizon's returns
        best_h = min(horizon_predictions.keys())
        ens_returns = np.array([(prices[i + best_h] - prices[i]) / prices[i]
                                for i in range(min_len)])

        ens_metrics = compute_signal_metrics('ensemble', ensemble_signal, ens_returns)
        ensemble_hr = ens_metrics.hit_rate
        ensemble_ic = ens_metrics.ic
        print(f"    Ensemble:      HR={ensemble_hr:.1%} IC={ensemble_ic:+.4f}")
    else:
        ensemble_hr = 0.5
        ensemble_ic = 0.0

    # Best single horizon
    if horizon_results:
        best_single = max(horizon_results.items(), key=lambda x: x[1].ic)
        single_hr = best_single[1].hit_rate
        single_ic = best_single[1].ic
        single_best_h = best_single[0]
    else:
        single_hr, single_ic, single_best_h = 0.5, 0.0, 20

    # ═══ 3. Per-Signal IC at best horizon ═══
    best_h_returns = np.zeros(n - single_best_h)
    for i in range(n - single_best_h):
        best_h_returns[i] = (prices[i + single_best_h] - prices[i]) / prices[i]

    per_signal_ic = {}
    signal_names = set()
    for sd in signal_data:
        signal_names.update(sd.get('signals', {}).keys())

    for sig_name in signal_names:
        sig_values = np.array([sd.get('signals', {}).get(sig_name, 0.0)
                               for sd in signal_data[:n - single_best_h]])
        ic = information_coefficient(sig_values, best_h_returns)
        per_signal_ic[sig_name] = round(ic, 6)

    # ═══ 4. Regime Analysis (high vol vs low vol) ═══
    if len(prices) > 100:
        # Compute rolling volatility
        returns_1 = np.diff(np.log(np.maximum(prices, 1e-10)))
        vol_window = 20
        rolling_vol = np.array([np.std(returns_1[max(0, i - vol_window):i])
                                for i in range(1, len(returns_1) + 1)])

        median_vol = np.median(rolling_vol)

        # Split into high and low vol regimes
        composite_all = np.array([sd['composite'] for sd in signal_data[:n - single_best_h]])

        high_vol_mask = rolling_vol[:n - single_best_h] > median_vol
        low_vol_mask = ~high_vol_mask

        if high_vol_mask.sum() > 50 and low_vol_mask.sum() > 50:
            hv_m = compute_signal_metrics('high_vol', composite_all[high_vol_mask],
                                          best_h_returns[high_vol_mask])
            lv_m = compute_signal_metrics('low_vol', composite_all[low_vol_mask],
                                          best_h_returns[low_vol_mask])
            high_vol_hr = hv_m.hit_rate
            low_vol_hr = lv_m.hit_rate
            print(f"    High vol HR: {high_vol_hr:.1%}  Low vol HR: {low_vol_hr:.1%}")
        else:
            high_vol_hr = single_hr
            low_vol_hr = single_hr
    else:
        high_vol_hr = single_hr
        low_vol_hr = single_hr

    regime_matters = abs(high_vol_hr - low_vol_hr) > 0.03

    # ═══ 5. Signal Interactions ═══
    interactions = {}
    sig_keys = list(per_signal_ic.keys())
    for i, s1 in enumerate(sig_keys):
        for s2 in sig_keys[i + 1:]:
            v1 = np.array([sd.get('signals', {}).get(s1, 0) for sd in signal_data[:n - single_best_h]])
            v2 = np.array([sd.get('signals', {}).get(s2, 0) for sd in signal_data[:n - single_best_h]])

            # Agreement: both positive or both negative
            agree = np.sign(v1) == np.sign(v2)
            if agree.sum() > 50:
                agree_ic = information_coefficient(
                    (v1 + v2)[agree] / 2, best_h_returns[agree]
                )
                interactions[f"{s1}+{s2}_agree"] = round(agree_ic, 4)

    # ═══ 6. Optimal Weights ═══
    shrinkage = adaptive_shrinkage(n, len(per_signal_ic))
    optimal_weights = ic_weights(per_signal_ic, shrinkage)

    # ═══ 7. Stock Personality ═══
    top_signal = max(per_signal_ic.items(), key=lambda x: x[1]) if per_signal_ic else ('', 0)
    personalities = {
        'Mean Reversion': 'mean-reversion driven (prices snap back from extremes)',
        'Order Flow': 'flow driven (directional buy/sell pressure dominates)',
        'VPIN': 'toxicity sensitive (informed trading creates opportunities)',
        'VWAP': 'institutional benchmark driven',
        'Momentum': 'trend following at this horizon',
    }
    personality = personalities.get(top_signal[0], f'{top_signal[0]} driven')

    improvement = (ensemble_hr - single_hr) * 100  # percentage points

    result = EnhancedResult(
        symbol=symbol,
        single_horizon_hr=round(single_hr, 4),
        single_horizon_ic=round(single_ic, 6),
        single_best_horizon=single_best_h,
        ensemble_hr=round(ensemble_hr, 4),
        ensemble_ic=round(ensemble_ic, 6),
        improvement_over_single=round(improvement, 2),
        high_vol_hr=round(high_vol_hr, 4),
        low_vol_hr=round(low_vol_hr, 4),
        regime_matters=regime_matters,
        per_signal_ic=per_signal_ic,
        signal_interactions=dict(sorted(interactions.items(), key=lambda x: abs(x[1]), reverse=True)[:5]),
        optimal_weights=optimal_weights,
        optimal_horizons=[h for h in horizons if h in horizon_results],
        stock_personality=personality,
    )

    # Save
    from src.input_guard import safe_ticker
    outfile = OUTPUT_DIR / f"enhanced_{safe_ticker(symbol)}_{int(time.time())}.json"
    with open(outfile, 'w') as f:
        json.dump(asdict(result), f, indent=2)
    print(f"  Saved to {outfile}")

    return result


def _fetch_and_compute(symbol: str, start: str, end: str):
    """Fetch historical data and compute all signals."""
    from src.feeds.historical_feed import HistoricalFeed
    from src.models.vpin import VPINTracker
    from src.models.microprice import MicropriceTracker
    from src.models.book_imbalance import BookImbalanceTracker
    from src.models.order_flow import OrderFlowTracker
    from src.models.vwap import VWAPTracker
    from src.models.mean_reversion import MeanReversionTracker
    from src.models.momentum import MomentumTracker
    from src.models.relative_volume import RelativeVolumeTracker
    from src.models.signal_score import SignalScorer

    api_key = os.environ.get("ALPACA_API_KEY", "")
    api_secret = os.environ.get("ALPACA_API_SECRET", "")

    try:
        feed = HistoricalFeed(api_key=api_key, api_secret=api_secret,
                              symbol=symbol, start=start, end=end, timeframe="1Min")
        feed.load()
    except Exception as e:
        print(f"    Failed to load data: {e}")
        return [], []

    ticks = []
    while True:
        tick = feed.next_tick()
        if tick is None:
            break
        ticks.append(tick)

    if not ticks:
        return [], []

    print(f"    Loaded {len(ticks)} ticks")

    # Compute signals
    scorer = SignalScorer(symbol=symbol)
    vpin = VPINTracker(bucket_volume=300.0)
    mp = MicropriceTracker()
    bi = BookImbalanceTracker()
    ofi = OrderFlowTracker()
    vw = VWAPTracker()
    mr = MeanReversionTracker()
    mom = MomentumTracker()
    rv = RelativeVolumeTracker()

    signal_data = []

    for tick in ticks:
        mid = tick.mid_price
        for trade in tick.trades:
            vpin.add_trade(trade.size, trade.is_buy)
            ofi.add_trade(trade.size, trade.is_buy)
            vw.add_trade(trade.price, trade.size)
            rv.add_volume(trade.size)

        metrics = {
            'vpin': vpin.compute(), 'book_imbalance': bi.update([50], [50]),
            'order_flow': ofi.compute(), 'microprice': mp.update(mid - 0.01, mid + 0.01, 50, 50),
            'momentum': mom.update(mid), 'mean_reversion': mr.update(mid),
            'vwap': vw.compute(mid), 'relative_volume': rv.compute(),
        }
        signal = scorer.compute(metrics)

        # Store composite and per-signal scores
        sd = {'composite': (signal.score - 5.0) / 5.0, 'signals': {}}
        for contrib in signal.breakdown:
            sd['signals'][contrib.name] = contrib.score
        signal_data.append(sd)

    return ticks, signal_data


def _empty_result(symbol: str) -> EnhancedResult:
    return EnhancedResult(
        symbol=symbol, single_horizon_hr=0.5, single_horizon_ic=0.0,
        single_best_horizon=20, ensemble_hr=0.5, ensemble_ic=0.0,
        improvement_over_single=0.0, high_vol_hr=0.5, low_vol_hr=0.5,
        regime_matters=False, per_signal_ic={}, signal_interactions={},
        optimal_weights={}, optimal_horizons=[], stock_personality='unknown',
    )


def profile_stock(symbol: str, start: str = "", end: str = "") -> StockProfile:
    """
    Generate a complete stock profile: how this stock responds to signals.
    """
    result = run_enhanced_research(symbol, start, end)

    return StockProfile(
        symbol=symbol,
        best_horizon=result.single_best_horizon,
        composite_hr=result.ensemble_hr,
        composite_ic=result.ensemble_ic,
        per_signal_ic=result.per_signal_ic,
        optimal_weights=result.optimal_weights,
        regime_analysis={
            'high_vol': {'hit_rate': result.high_vol_hr},
            'low_vol': {'hit_rate': result.low_vol_hr},
            'regime_matters': result.regime_matters,
        },
        multi_horizon_hr=result.ensemble_hr,
        multi_horizon_ic=result.ensemble_ic,
        n_observations=0,
        profiled_at=time.strftime("%Y-%m-%d %H:%M:%S"),
    )
