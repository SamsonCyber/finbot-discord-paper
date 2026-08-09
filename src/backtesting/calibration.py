"""
Per-Ticker Calibration — Learns how a stock moves and adjusts signal weights.

When a user selects a ticker, this runs a quick background calibration:
1. Fetches 20 trading days of minute bars
2. Runs all signals through the data
3. Measures per-signal IC at multiple horizons
4. Picks the best horizon for this ticker
5. Computes IC-weighted signal weights with shrinkage
6. Caches results so next load is instant

Takes ~10-15 seconds on first run. Cached indefinitely after that.
Re-calibrate by deleting the cache file or calling recalibrate().
"""

import os
import json
import time
import numpy as np
from pathlib import Path
from typing import Dict, Optional, Tuple
from dataclasses import dataclass, asdict

from .signal_recorder import SignalRecorder
from .metrics import compute_signal_metrics, information_coefficient
from .weight_optimizer import ic_weights, adaptive_shrinkage


CACHE_DIR = Path("data/calibration")
HORIZONS = [5, 10, 20, 50]
CALIBRATION_DAYS = 20  # trading days of history to use
MIN_TICKS_FOR_CALIBRATION = 500


@dataclass
class CalibrationResult:
    """Result of calibrating a single ticker."""
    symbol: str
    calibrated_at: str
    best_horizon: int
    composite_ic: float
    composite_hr: float
    per_signal_ic: Dict[str, float]
    weights: Dict[str, float]
    n_ticks: int
    data_start: str
    data_end: str
    status: str  # "calibrated", "insufficient_data", "error"
    calibrated_by: str = ""  # web username who ran calibration


def get_cache_path(symbol: str) -> Path:
    from src.input_guard import safe_ticker
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR / f"{safe_ticker(symbol)}.json"


def is_calibrated(symbol: str) -> bool:
    """Check if a ticker has been calibrated."""
    return get_cache_path(symbol).exists()


def load_calibration(symbol: str) -> Optional[CalibrationResult]:
    """Load cached calibration for a ticker."""
    path = get_cache_path(symbol)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text())
        return CalibrationResult(**data)
    except Exception:
        return None


def get_calibrated_weights(symbol: str) -> Optional[Dict[str, float]]:
    """Get calibrated weights for a ticker, or None if not calibrated."""
    cal = load_calibration(symbol)
    if cal and cal.status == "calibrated":
        return cal.weights
    return None


def calibrate(symbol: str, force: bool = False, calibrated_by: str = "") -> CalibrationResult:
    """
    Run calibration for a ticker.

    Fetches recent history, runs signals, measures predictive power,
    computes optimized weights. Caches the result.

    Args:
        symbol: ticker to calibrate (e.g., "AAPL")
        force: if True, recalibrate even if cached

    Returns:
        CalibrationResult with weights and metrics
    """
    symbol = symbol.upper()

    # Check cache
    if not force:
        cached = load_calibration(symbol)
        if cached and cached.status == "calibrated":
            return cached

    api_key = os.environ.get("ALPACA_API_KEY", "")
    api_secret = os.environ.get("ALPACA_API_SECRET", "")

    if not api_key:
        return CalibrationResult(
            symbol=symbol, calibrated_at=time.strftime("%Y-%m-%d %H:%M:%S"),
            best_horizon=20, composite_ic=0.0, composite_hr=0.5,
            per_signal_ic={}, weights={}, n_ticks=0,
            data_start="", data_end="", status="error",
        )

    from datetime import datetime, timedelta
    end_date = datetime.now().strftime("%Y-%m-%d")
    start_date = (datetime.now() - timedelta(days=CALIBRATION_DAYS + 10)).strftime("%Y-%m-%d")

    # Fetch data and run signals at each horizon
    best_horizon = 20
    best_ic = -1.0
    best_per_signal_ic = {}
    best_hr = 0.5
    total_ticks = 0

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

    # Fetch data once
    try:
        feed = HistoricalFeed(
            api_key=api_key, api_secret=api_secret,
            symbol=symbol, start=start_date, end=end_date,
            timeframe="1Min",
        )
        n = feed.load()
    except Exception as e:
        return CalibrationResult(
            symbol=symbol, calibrated_at=time.strftime("%Y-%m-%d %H:%M:%S"),
            best_horizon=20, composite_ic=0.0, composite_hr=0.5,
            per_signal_ic={}, weights={}, n_ticks=0,
            data_start=start_date, data_end=end_date, status=f"error",
        )

    # Collect all ticks
    ticks = []
    while True:
        tick = feed.next_tick()
        if tick is None:
            break
        ticks.append(tick)

    if len(ticks) < MIN_TICKS_FOR_CALIBRATION:
        return CalibrationResult(
            symbol=symbol, calibrated_at=time.strftime("%Y-%m-%d %H:%M:%S"),
            best_horizon=20, composite_ic=0.0, composite_hr=0.5,
            per_signal_ic={}, weights={}, n_ticks=len(ticks),
            data_start=start_date, data_end=end_date, status="insufficient_data",
        )

    total_ticks = len(ticks)

    # Run signals through data
    scorer = SignalScorer()
    recorder = SignalRecorder()

    vpin = VPINTracker(bucket_volume=300.0)
    mp = MicropriceTracker()
    bi = BookImbalanceTracker()
    ofi = OrderFlowTracker()
    vw = VWAPTracker()
    mr = MeanReversionTracker()
    mom = MomentumTracker()
    rv = RelativeVolumeTracker()

    for tick_num, tick in enumerate(ticks):
        mid = tick.mid_price
        for trade in tick.trades:
            vpin.add_trade(trade.size, trade.is_buy)
            ofi.add_trade(trade.size, trade.is_buy)
            vw.add_trade(trade.price, trade.size)
            rv.add_volume(trade.size)

        metrics = {
            'vpin': vpin.compute(),
            'book_imbalance': bi.update([50], [50]),
            'order_flow': ofi.compute(),
            'microprice': mp.update(mid - 0.01, mid + 0.01, 50, 50),
            'momentum': mom.update(mid),
            'mean_reversion': mr.update(mid),
            'vwap': vw.compute(mid),
            'relative_volume': rv.compute(),
        }
        signal = scorer.compute(metrics)
        recorder.record(tick=tick_num, price=mid, signal_result=signal)

    recorder.fill_forward_returns()

    # Test each horizon
    for horizon in HORIZONS:
        horizon_key = f'ret_{horizon}'
        arrays = recorder.to_arrays(horizon_key)

        if 'returns' not in arrays or len(arrays['returns']) < 100:
            continue

        returns = arrays['returns']

        # Composite IC
        if 'composite' in arrays:
            m = compute_signal_metrics('composite', arrays['composite'], returns)
            if m.ic > best_ic:
                best_ic = m.ic
                best_horizon = horizon
                best_hr = m.hit_rate

                # Per-signal IC at this horizon
                best_per_signal_ic = {}
                for name, values in arrays.items():
                    if name in ('returns', 'composite'):
                        continue
                    sm = compute_signal_metrics(name, values, returns)
                    best_per_signal_ic[name] = sm.ic

    # Compute optimized weights from best horizon's ICs
    if best_per_signal_ic:
        shrinkage = adaptive_shrinkage(total_ticks, len(best_per_signal_ic))
        weights = ic_weights(best_per_signal_ic, shrinkage)
    else:
        weights = {}

    result = CalibrationResult(
        symbol=symbol,
        calibrated_at=time.strftime("%Y-%m-%d %H:%M:%S"),
        calibrated_by=calibrated_by,
        best_horizon=best_horizon,
        composite_ic=round(best_ic, 6),
        composite_hr=round(best_hr, 4),
        per_signal_ic={k: round(v, 6) for k, v in best_per_signal_ic.items()},
        weights={k: round(v, 6) for k, v in weights.items()},
        n_ticks=total_ticks,
        data_start=start_date,
        data_end=end_date,
        status="calibrated",
    )

    # Cache
    try:
        path = get_cache_path(symbol)
        path.write_text(json.dumps(asdict(result), indent=2))
    except Exception:
        pass

    return result


# ─── Rolling Calibration (yfinance, no API key needed) ───────────────


def rolling_calibrate(
    symbol: str,
    window_months: int = 3,
    force: bool = False,
    calibrated_by: str = "",
) -> CalibrationResult:
    """
    Rolling calibration using yfinance hourly data.

    Unlike calibrate() which needs Alpaca 1-min data, this uses
    freely available yfinance hourly bars. Works market-closed.

    Uses a sliding window of the last N months to adapt to
    regime changes instead of training on stale data.

    Args:
        symbol: ticker to calibrate
        window_months: months of history to use (default 3)
        force: recalibrate even if cached and fresh
    """
    from datetime import datetime, timedelta
    from .data_fetcher import fetch_bars, compute_signals_from_bars
    from .metrics import compute_signal_metrics

    symbol = symbol.upper()

    # Check if cached result is fresh enough (< 7 days old)
    if not force:
        cached = load_calibration(symbol)
        if cached and cached.status == "calibrated":
            try:
                cal_time = datetime.strptime(cached.calibrated_at, "%Y-%m-%d %H:%M:%S")
                if (datetime.now() - cal_time).days < 7:
                    return cached
            except (ValueError, TypeError):
                pass

    end_date = datetime.now().strftime("%Y-%m-%d")
    start_date = (datetime.now() - timedelta(days=window_months * 30)).strftime("%Y-%m-%d")

    # Fetch hourly bars via yfinance (cached, free)
    # Use longer window if 3 months isn't enough
    bars = fetch_bars(symbol, start_date, end_date, '1h')
    if bars and len(bars) < 300:
        # Extend to 6 months
        start_date = (datetime.now() - timedelta(days=window_months * 60)).strftime("%Y-%m-%d")
        bars = fetch_bars(symbol, start_date, end_date, '1h')

    min_bars = 200  # hourly bars: 200 = ~6 weeks of trading
    if not bars or len(bars) < min_bars:
        return CalibrationResult(
            symbol=symbol, calibrated_at=time.strftime("%Y-%m-%d %H:%M:%S"),
            best_horizon=20, composite_ic=0.0, composite_hr=0.5,
            per_signal_ic={}, weights={}, n_ticks=len(bars) if bars else 0,
            data_start=start_date, data_end=end_date,
            status="insufficient_data",
        )

    total_ticks = len(bars)

    # Compute signals from bars — pass resolution so flow signals are
    # disabled at hourly+ (they're noise with synthetic trade classification)
    composites, prices, returns_1bar, per_signal = compute_signals_from_bars(
        bars, resolution='1h'
    )

    # Signals that are disabled at hourly resolution produce constant zeros,
    # which gives IC=0. Exclude them so they don't dilute the composite IC
    # or waste weight budget. Only calibrate signals that actually vary.
    dead_signals = set()
    for sig_name, sig_vals in per_signal.items():
        if np.std(sig_vals) < 1e-10:  # constant (all zeros)
            dead_signals.add(sig_name)

    # Test each horizon
    best_horizon = 20
    best_ic = -999.0
    best_per_signal_ic = {}
    best_hr = 0.5

    for horizon in HORIZONS:
        if horizon >= len(prices) - 60:
            continue

        # Compute forward returns at this horizon
        n = len(prices)
        fwd_returns = np.zeros(n)
        for i in range(n - horizon):
            if prices[i] > 0:
                fwd_returns[i] = (prices[i + horizon] - prices[i]) / prices[i]

        valid = slice(50, n - horizon)  # skip warmup
        rets = fwd_returns[valid]
        comp = (composites[valid] - 5.0) / 5.0  # map 0-10 to [-1, 1]

        if len(rets) < 100:
            continue

        # Composite IC
        m = compute_signal_metrics('composite', comp, rets)
        if m.ic > best_ic:
            best_ic = m.ic
            best_horizon = horizon
            best_hr = m.hit_rate

            # Per-signal IC at this horizon — skip dead signals
            best_per_signal_ic = {}
            for sig_name, sig_vals in per_signal.items():
                if sig_name in dead_signals:
                    continue
                # Per-signal values are already directional scores [-1, +1]
                # from the SignalScorer (not raw tracker values), so no
                # z-score normalization needed. Z-scoring destroyed stationarity
                # for contrarian signals — see p0-investigate-ic-sign-82533.
                sv = sig_vals[valid]
                sm = compute_signal_metrics(sig_name, sv, rets)
                best_per_signal_ic[sig_name] = sm.ic

    # Compute optimized weights
    if best_per_signal_ic:
        shrinkage = adaptive_shrinkage(total_ticks, len(best_per_signal_ic))
        weights = ic_weights(best_per_signal_ic, shrinkage)
    else:
        weights = {}

    result = CalibrationResult(
        symbol=symbol,
        calibrated_at=time.strftime("%Y-%m-%d %H:%M:%S"),
        calibrated_by=calibrated_by,
        best_horizon=best_horizon,
        composite_ic=round(best_ic, 6),
        composite_hr=round(best_hr, 4),
        per_signal_ic={k: round(v, 6) for k, v in best_per_signal_ic.items()},
        weights={k: round(v, 6) for k, v in weights.items()},
        n_ticks=total_ticks,
        data_start=start_date,
        data_end=end_date,
        status="calibrated",
    )

    # Cache
    try:
        path = get_cache_path(symbol)
        path.write_text(json.dumps(asdict(result), indent=2))
    except Exception:
        pass

    return result


def recalibrate_all(
    symbols: list = None,
    window_months: int = 3,
    include_universe: bool = False,
) -> Dict[str, CalibrationResult]:
    """
    Re-calibrate all tracked symbols with rolling window.
    Call this weekly (or on-demand) to keep weights fresh.

    If include_universe=True, samples from the full universe (including
    delisted/failed stocks) to check for survivorship bias in signal weights.
    """
    if symbols is None:
        if include_universe:
            try:
                from .universe import sample_universe
                symbols = sample_universe(n=20, include_delisted=True)
                log.info("Calibrating on full universe sample: %s", symbols)
            except Exception:
                symbols = ['AAPL', 'SPY', 'NVDA', 'QQQ']
        else:
            symbols = ['AAPL', 'SPY', 'NVDA', 'QQQ']

    results = {}
    for sym in symbols:
        try:
            results[sym] = rolling_calibrate(sym, window_months, force=True)
        except Exception:
            pass
    return results
