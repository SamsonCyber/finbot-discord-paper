"""
Bar-Mode Signal Engine — runs the metric pipeline on 1-minute OHLCV bars.

Tick-level metrics (VPIN, OFI) use a close-vs-VWAP heuristic to approximate
buy/sell classification from bar data. This loses ~20-30% accuracy vs tick data,
so weights are adjusted accordingly.

Price-only metrics (momentum, mean reversion, IV) work at full fidelity.

Usage:
    engine = BarEngine("AAPL")
    for bar in bars:
        result = engine.process_bar(bar)
        if result.signal_score >= 8:
            fire_alert(result)
"""

from __future__ import annotations

# Direct file imports — bypass src.models.__init__.py which imports the
# entire model zoo (Hawkes, GEX, Almgren-Chriss, etc.) and blocks for ~30s.
import importlib.util
import os
import sys
from collections import deque
from dataclasses import dataclass
from typing import Final

import numpy as np


def _direct_import(filepath, module_name):
    """Import a .py file directly without triggering package __init__.py."""
    if module_name in sys.modules:
        return sys.modules[module_name]
    base = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    full = os.path.join(base, filepath.replace('/', os.sep))
    spec = importlib.util.spec_from_file_location(module_name, full)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod

_vpin_mod = _direct_import('src/models/vpin.py', '_bar_vpin')
_ofi_mod = _direct_import('src/models/order_flow.py', '_bar_ofi')
_mom_mod = _direct_import('src/models/momentum.py', '_bar_mom')
_mr_mod = _direct_import('src/models/mean_reversion.py', '_bar_mr')
_rv_mod = _direct_import('src/models/relative_volume.py', '_bar_rv')
_ss_mod = _direct_import('src/models/signal_score.py', '_bar_ss')

VPINTracker = _vpin_mod.VPINTracker
OrderFlowTracker = _ofi_mod.OrderFlowTracker
MomentumTracker = _mom_mod.MomentumTracker
MeanReversionTracker = _mr_mod.MeanReversionTracker
RelativeVolumeTracker = _rv_mod.RelativeVolumeTracker
SignalScorer = _ss_mod.SignalScorer


@dataclass
class BarResult:
    """Result from processing a single bar through the metric engine."""
    symbol: str
    timestamp: float
    price: float
    volume: float

    # Composite signal
    signal_score: float = 5.0       # 0-10
    direction: str = "NEUTRAL"      # BULLISH / BEARISH / NEUTRAL
    confidence: str = "LOW"         # HIGH / MEDIUM / LOW

    # Individual metrics
    momentum_signal: str = "FLAT"
    momentum_composite: float = 0.0
    mean_rev_signal: str = "NEUTRAL"
    mean_rev_z: float = 0.0
    vpin: float = 0.0
    vpin_alert: str = "SAFE"
    ofi_trend: str = "NEUTRAL"
    ofi_cumulative: float = 0.0
    relative_volume: float = 1.0

    # State transitions (for alert generation)
    signal_flipped: bool = False
    prev_direction: str = "NEUTRAL"
    momentum_broke: bool = False
    prev_momentum: str = "FLAT"
    vpin_spiked: bool = False
    prev_vpin_alert: str = "SAFE"
    mean_rev_extreme: bool = False
    volume_spike: float = 0.0       # ratio vs baseline (0 = no spike)


class BarEngine:
    """Lightweight metric engine that processes 1-minute bars."""

    # Bar-mode weights — ONLY metrics that receive real data from process_bar().
    # Placeholder metrics (gex, iv_analysis, put_call_ratio, dark_pool,
    # social_volume) are zeroed because they always return neutral defaults,
    # which compresses the score range and prevents extreme signals.
    # Weights sum to 1.0 across the 5 active metrics.
    BAR_WEIGHTS: Final[dict[str, float]] = {
        'momentum': 0.30,           # full fidelity on bars, strongest single signal
        'mean_reversion': 0.30,     # full fidelity on bars, strong contrarian
        'relative_volume': 0.15,    # bar volume works well
        'vpin': 0.10,               # approximate from bars (synthetic buy/sell)
        'order_flow': 0.10,         # approximate from bars (synthetic buy/sell)
        'vwap': 0.05,               # approximate from bar VWAP
        'kyle_lambda': 0.00,        # not fed from process_bar, disabled
        'iv_analysis': 0.00,        # no options data in bars, disabled
        'gex': 0.00,                # no options data in bars, disabled
        'put_call_ratio': 0.00,     # no options data in bars, disabled
        'dark_pool': 0.00,          # no dark pool data in bars, disabled
        'social_volume': 0.00,      # no social data in bars, disabled
        'book_imbalance': 0.00,     # needs L2 data, disabled
        'microprice': 0.00,         # needs L2 data, disabled
    }

    VOLUME_SPIKE_THRESHOLDS: Final[list[tuple[float, str]]] = [
        (5.0, "CRITICAL"), (3.0, "HIGH"), (2.0, "MEDIUM")
    ]

    def __init__(self, symbol: str):
        self.symbol = symbol.upper()

        # Metric trackers
        self.vpin = VPINTracker(bucket_volume=300)
        self.ofi = OrderFlowTracker()
        self.momentum = MomentumTracker()
        self.mean_rev = MeanReversionTracker()
        self.rel_vol = RelativeVolumeTracker()
        # Create scorer without symbol to skip heavy init chain
        # (get_weights → community ensemble → calibration). We set
        # weights manually below for bar mode.
        self.scorer = SignalScorer()

        # Load per-symbol optimized weights if available, adapted for bar mode.
        # Optimized weights come from hourly IC research — we keep the relative
        # proportions but zero out metrics that don't have real bar data,
        # and cap low-signal metrics (order_flow, vpin) so normalization
        # doesn't inflate them when stronger metrics are zeroed.
        BAR_STRONG = {'momentum', 'mean_reversion', 'relative_volume', 'vwap'}
        BAR_WEAK = {'vpin', 'order_flow'}  # synthetic from bars, ~90% neutral
        BAR_WEAK_CAP = 0.10  # max weight for weak metrics after normalization
        try:
            from src.backtesting.optimized_weights import (
                CONSENSUS_WEIGHTS,
                PER_SYMBOL,
                get_filters,
                get_strategy,
            )
            # Use direct dict lookup — avoids the heavy get_weights() chain
            # (community ensemble, calibration, research file loading)
            profile = PER_SYMBOL.get(self.symbol)
            opt = profile['weights'] if profile else CONSENSUS_WEIGHTS
            if opt:
                # Zero out inactive metrics
                bar_opt = {}
                for k, v in opt.items():
                    if k in BAR_STRONG:
                        bar_opt[k] = v
                    elif k in BAR_WEAK:
                        bar_opt[k] = min(v, BAR_WEAK_CAP)
                    else:
                        bar_opt[k] = 0.0
                total = sum(bar_opt.values())
                if total > 0:
                    bar_opt = {k: v / total for k, v in bar_opt.items()}
                    self.scorer.WEIGHTS = bar_opt
                else:
                    self.scorer.WEIGHTS = dict(self.BAR_WEIGHTS)
                self.scorer._strategy = get_strategy(self.symbol)
                # Don't carry over strong_signals_only filter — it kills
                # single-metric strategies in bar mode by blending toward 5.0
                filters = get_filters(self.symbol)
                filters.pop('strong_signals_only', None)
                self.scorer._filters = filters
            else:
                self.scorer.WEIGHTS = dict(self.BAR_WEIGHTS)
        except Exception:
            self.scorer.WEIGHTS = dict(self.BAR_WEIGHTS)

        # Amplify signal — gain compensates for metric cancellation.
        # Calibrated per active metric count:
        #   2-3 active metrics (momentum-only): gain 1.5 (already wide range)
        #   4-5 active metrics (composite):     gain 2.5 (more cancellation)
        #   6+  active metrics:                 gain 3.0
        active_count = sum(1 for v in self.scorer.WEIGHTS.values() if v > 0.01)
        if active_count <= 3:
            self.scorer.signal_gain = 1.5
        elif active_count <= 5:
            self.scorer.signal_gain = 2.5
        else:
            self.scorer.signal_gain = 3.0

        # State tracking
        self._prices: deque = deque(maxlen=500)
        self._volumes: deque = deque(maxlen=500)
        self._volume_baseline: float = 0.0
        self._prev_direction = "NEUTRAL"
        self._prev_momentum = "FLAT"
        self._prev_vpin_alert = "SAFE"
        self._bar_count = 0

    def process_bar(self, bar: dict) -> BarResult:
        """Process a single 1-minute OHLCV bar through all metrics.

        Bar format: {timestamp, open, high, low, close, volume, vwap, trade_count}
        """
        price = bar["close"]
        volume = bar.get("volume", 0)
        vwap = bar.get("vwap", 0) or price
        self._bar_count += 1

        self._prices.append(price)
        self._volumes.append(volume)

        # --- Approximate buy/sell from bar data ---
        # Heuristic: if close > VWAP, net buying pressure; else net selling
        # Split volume proportionally based on close position within high-low range
        if bar["high"] != bar["low"]:
            buy_ratio = (price - bar["low"]) / (bar["high"] - bar["low"])
        else:
            buy_ratio = 0.5
        buy_ratio = max(0.1, min(0.9, buy_ratio))  # clamp

        buy_vol = volume * buy_ratio
        sell_vol = volume * (1 - buy_ratio)

        # --- Feed tick-approximate data to trackers ---
        # VPIN: feed synthetic buy/sell volumes
        if volume > 0:
            self.vpin.add_trade(buy_vol, True)
            self.vpin.add_trade(sell_vol, False)

        # OFI: net flow
        if volume > 0:
            self.ofi.add_trade(buy_vol, True)
            self.ofi.add_trade(sell_vol, False)

        # Momentum & Mean Reversion: price-only, full fidelity
        mom_reading = self.momentum.update(price)
        mr_reading = self.mean_rev.update(price)

        # --- Bar-mode signal reclassification ---
        # Momentum thresholds are calibrated for multi-minute/hourly data
        # (UP at 0.3%, STRONG at 1.0%). On 1-min bars the composite is
        # ~20x smaller (std ≈ 0.015), so we reclassify using bar-scale
        # thresholds derived from the data (1σ and 2σ).
        c = mom_reading.composite
        if c > 0.025:
            mom_reading.signal = "STRONG_UP"
        elif c > 0.012:
            mom_reading.signal = "UP"
        elif c < -0.025:
            mom_reading.signal = "STRONG_DOWN"
        elif c < -0.012:
            mom_reading.signal = "DOWN"
        else:
            mom_reading.signal = "FLAT"

        # Relative volume
        if volume > 0:
            self.rel_vol.add_volume(volume)

        # Compute VPIN
        vpin_reading = self.vpin.compute()

        # Compute OFI
        ofi_reading = self.ofi.compute()

        # Relative volume
        rv_reading = self.rel_vol.compute()

        # --- Volume baseline ---
        if self._bar_count <= 20:
            # Warm up baseline from first 20 bars
            self._volume_baseline = float(np.mean(self._volumes))
        elif self._bar_count % 20 == 0:
            # Update baseline with exponential moving average
            recent_avg = float(np.mean(list(self._volumes)[-20:]))
            self._volume_baseline = 0.9 * self._volume_baseline + 0.1 * recent_avg

        # Volume spike detection
        vol_ratio = volume / self._volume_baseline if self._volume_baseline > 0 else 0
        volume_spike = 0.0
        for threshold, _ in self.VOLUME_SPIKE_THRESHOLDS:
            if vol_ratio >= threshold:
                volume_spike = vol_ratio
                break

        # --- VWAP position ---
        # Compare close to bar VWAP. Threshold 0.02% — meaningful on 1-min bars
        class _VWAPReading:
            def __init__(self, pos): self.price_vs_vwap = pos
        if vwap > 0 and price > vwap * 1.0002:
            vwap_reading = _VWAPReading("ABOVE")
        elif vwap > 0 and price < vwap * 0.9998:
            vwap_reading = _VWAPReading("BELOW")
        else:
            vwap_reading = _VWAPReading("AT")

        # --- Build metrics dict for SignalScorer ---
        metrics = {
            'vpin': vpin_reading,
            'order_flow': ofi_reading,
            'momentum': mom_reading,
            'mean_reversion': mr_reading,
            'relative_volume': rv_reading,
            'vwap': vwap_reading,
        }

        # Compute composite signal
        try:
            signal = self.scorer.compute(metrics)
            score = signal.score
            direction = signal.direction
            confidence = signal.confidence
        except Exception:
            score = 5.0
            direction = "NEUTRAL"
            confidence = "LOW"

        # --- Detect state transitions ---
        signal_flipped = direction != self._prev_direction and self._prev_direction != "NEUTRAL"
        momentum_broke = mom_reading.signal != self._prev_momentum and mom_reading.signal in ("STRONG_UP", "STRONG_DOWN")
        vpin_spiked = (
            vpin_reading.alert_level != self._prev_vpin_alert
            and vpin_reading.alert_level in ("HIGH", "CRITICAL")
        ) if hasattr(vpin_reading, 'alert_level') else False
        mean_rev_extreme = abs(mr_reading.composite_z) > 2.0

        result = BarResult(
            symbol=self.symbol,
            timestamp=bar["timestamp"],
            price=price,
            volume=volume,
            signal_score=score,
            direction=direction,
            confidence=confidence,
            momentum_signal=mom_reading.signal,
            momentum_composite=mom_reading.composite,
            mean_rev_signal=mr_reading.signal,
            mean_rev_z=mr_reading.composite_z,
            vpin=vpin_reading.vpin if hasattr(vpin_reading, 'vpin') else 0,
            vpin_alert=vpin_reading.alert_level if hasattr(vpin_reading, 'alert_level') else "SAFE",
            ofi_trend=ofi_reading.trend if hasattr(ofi_reading, 'trend') else "NEUTRAL",
            ofi_cumulative=ofi_reading.cumulative_delta if hasattr(ofi_reading, 'cumulative_delta') else 0,
            relative_volume=rv_reading.relative_volume if hasattr(rv_reading, 'relative_volume') else 1.0,
            signal_flipped=signal_flipped,
            prev_direction=self._prev_direction,
            momentum_broke=momentum_broke,
            prev_momentum=self._prev_momentum,
            vpin_spiked=vpin_spiked,
            prev_vpin_alert=self._prev_vpin_alert,
            mean_rev_extreme=mean_rev_extreme,
            volume_spike=volume_spike,
        )

        # Update previous state
        self._prev_direction = direction
        self._prev_momentum = mom_reading.signal
        self._prev_vpin_alert = vpin_reading.alert_level if hasattr(vpin_reading, 'alert_level') else "SAFE"

        return result
