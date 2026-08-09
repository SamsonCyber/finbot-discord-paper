"""
Signal Recorder — Records signal states and future returns for backtesting.

For each tick, records:
- All 17 individual signal sub-scores
- Composite signal score and direction
- The actual future returns at multiple horizons

This creates the dataset needed to measure predictive accuracy.
"""

import numpy as np
from typing import Dict, List, Optional
from dataclasses import dataclass, field


@dataclass
class TickRecord:
    """One observation: signal state + future outcome."""
    tick: int
    timestamp: float
    price: float

    # Individual signal scores (from SignalScorer breakdown)
    signal_scores: Dict[str, float] = field(default_factory=dict)

    # Composite
    composite_score: float = 5.0  # 0-10
    composite_direction: str = "NEUTRAL"

    # Market state snapshot
    vpin: float = 0.0
    book_imbalance: float = 0.5
    momentum: float = 0.0
    z_score: float = 0.0

    # Future returns (filled in after replay)
    ret_1: Optional[float] = None     # 1-tick forward return
    ret_5: Optional[float] = None     # 5-tick
    ret_10: Optional[float] = None    # 10-tick
    ret_20: Optional[float] = None    # 20-tick
    ret_50: Optional[float] = None    # 50-tick


class SignalRecorder:
    """
    Records signal states during a historical replay.
    After replay, fills in forward returns for accuracy measurement.
    """

    def __init__(self):
        self.records: List[TickRecord] = []
        self._prices: List[float] = []

    def record(self, tick: int, price: float, signal_result,
               metrics: Dict = None, timestamp: float = 0.0):
        """
        Record a tick's signal state.

        Args:
            tick: tick number
            price: mid price at this tick
            signal_result: CompositeSignal from SignalScorer.compute()
            metrics: raw metric readings dict
            timestamp: optional timestamp
        """
        self._prices.append(price)

        # Extract individual signal scores from breakdown
        signal_scores = {}
        if hasattr(signal_result, 'breakdown'):
            for contrib in signal_result.breakdown:
                signal_scores[contrib.name] = contrib.score

        record = TickRecord(
            tick=tick,
            timestamp=timestamp,
            price=price,
            signal_scores=signal_scores,
            composite_score=signal_result.score if hasattr(signal_result, 'score') else 5.0,
            composite_direction=signal_result.direction if hasattr(signal_result, 'direction') else "NEUTRAL",
            vpin=metrics.get('vpin', 0) if metrics else 0,
            book_imbalance=metrics.get('book_imbalance', 0.5) if metrics else 0.5,
            momentum=metrics.get('momentum', 0) if metrics else 0,
            z_score=metrics.get('z_score', 0) if metrics else 0,
        )
        self.records.append(record)

    def fill_forward_returns(self):
        """
        After replay completes, fill in future returns for each tick.
        This is NOT lookahead — it's labeling historical data for evaluation.
        """
        prices = np.array(self._prices)
        n = len(prices)

        for i, record in enumerate(self.records):
            p = record.price
            if p <= 0:
                continue

            for horizon, attr in [(1, 'ret_1'), (5, 'ret_5'),
                                   (10, 'ret_10'), (20, 'ret_20'),
                                   (50, 'ret_50')]:
                if i + horizon < n:
                    setattr(record, attr, (prices[i + horizon] - p) / p)

    def to_arrays(self, horizon: str = 'ret_20') -> Dict[str, np.ndarray]:
        """
        Convert records to numpy arrays for metric computation.

        Returns dict with:
        - 'returns': forward returns at the specified horizon
        - 'composite': composite signal mapped to [-1, 1]
        - One key per individual signal name
        """
        # Filter records that have the specified return
        valid = [r for r in self.records if getattr(r, horizon) is not None]
        if not valid:
            return {}

        returns = np.array([getattr(r, horizon) for r in valid])

        # Composite: map 0-10 to [-1, 1]
        composite = np.array([(r.composite_score - 5.0) / 5.0 for r in valid])

        result = {
            'returns': returns,
            'composite': composite,
        }

        # Individual signals
        all_names = set()
        for r in valid:
            all_names.update(r.signal_scores.keys())

        for name in all_names:
            values = np.array([r.signal_scores.get(name, 0.0) for r in valid])
            result[name] = values

        return result

    def reset(self):
        """Clear all records."""
        self.records = []
        self._prices = []

    @property
    def n_records(self) -> int:
        return len(self.records)
