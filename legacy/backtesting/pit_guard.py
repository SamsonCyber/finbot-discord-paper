"""
Point-in-Time Data Guard — Structural look-ahead bias prevention.

Every data point gets a `known_at` timestamp at ingestion time.
The backtest engine refuses to read anything with `known_at > current_sim_time`.
Turns a discipline problem into an impossible-to-violate constraint.

Adapted from Qlib's point-in-time database concept, implemented as a
lightweight wrapper that sits between data_fetcher and walk_forward.

Usage:
    from src.backtesting.pit_guard import PITGuard, pit_wrap_bars

    # Wrap bars at ingestion time (data_fetcher output)
    bars = fetch_bars("AAPL", start, end)
    pit_bars = pit_wrap_bars(bars)

    # Filter during backtest — only see what you'd know at sim_time
    visible = PITGuard.filter(pit_bars, sim_time="2026-03-15T14:30:00+00:00")

    # Validate a dataset has no future leakage
    PITGuard.validate(pit_bars, sim_time="2026-03-15T14:30:00+00:00")
"""

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import List, Optional, Dict, Any

log = logging.getLogger(__name__)


@dataclass
class PITBar:
    """A bar with point-in-time metadata."""
    timestamp: str       # when the bar's period started (original bar.timestamp)
    known_at: str        # when this data became available (bar close + delivery lag)
    open: float
    high: float
    low: float
    close: float
    volume: float

    @property
    def mid(self) -> float:
        return (self.high + self.low) / 2

    def to_dict(self) -> dict:
        return {
            'timestamp': self.timestamp,
            'known_at': self.known_at,
            'open': self.open,
            'high': self.high,
            'low': self.low,
            'close': self.close,
            'volume': self.volume,
        }


def _parse_ts(ts: str) -> datetime:
    """Parse ISO timestamp to tz-aware datetime."""
    dt = datetime.fromisoformat(ts)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _compute_known_at(bar_timestamp: str, resolution: str = "1h") -> str:
    """
    Compute when a bar's data becomes available.

    A bar with timestamp T at resolution R is fully known at T + R + lag.
    The lag accounts for exchange reporting delay and feed propagation.

    - 1min bars: known 2 minutes after bar open (1min duration + 1min lag)
    - hourly bars: known 65 minutes after bar open
    - daily bars: known at next market open (~17h after close for US equities)
    """
    dt = _parse_ts(bar_timestamp)

    from datetime import timedelta
    lag_map = {
        "1m": timedelta(minutes=2),
        "1min": timedelta(minutes=2),
        "2m": timedelta(minutes=3),
        "5m": timedelta(minutes=6),
        "15m": timedelta(minutes=16),
        "1h": timedelta(minutes=65),
        "60min": timedelta(minutes=65),
        "1hour": timedelta(minutes=65),
        "1d": timedelta(hours=17),
        "1day": timedelta(hours=17),
    }

    lag = lag_map.get(resolution.lower(), timedelta(minutes=65))
    known_dt = dt + lag
    return known_dt.isoformat()


def pit_wrap_bars(bars: list, resolution: str = "1h") -> List[PITBar]:
    """
    Wrap raw Bar objects with point-in-time metadata.

    Call this at ingestion time (right after fetch_bars).
    Each bar gets a known_at timestamp computed from its period end + delivery lag.
    """
    pit_bars = []
    for bar in bars:
        ts = bar.timestamp if isinstance(bar.timestamp, str) else bar.timestamp.isoformat()
        known_at = _compute_known_at(ts, resolution)
        pit_bars.append(PITBar(
            timestamp=ts,
            known_at=known_at,
            open=bar.open,
            high=bar.high,
            low=bar.low,
            close=bar.close,
            volume=bar.volume,
        ))
    return pit_bars


def pit_wrap_dicts(records: List[Dict], timestamp_key: str = "timestamp",
                   resolution: str = "1h") -> List[PITBar]:
    """Wrap dict-format bars (e.g., from JSON cache) with PIT metadata."""
    pit_bars = []
    for r in records:
        ts = r[timestamp_key]
        known_at = r.get("known_at") or _compute_known_at(ts, resolution)
        pit_bars.append(PITBar(
            timestamp=ts,
            known_at=known_at,
            open=r["open"],
            high=r["high"],
            low=r["low"],
            close=r["close"],
            volume=r["volume"],
        ))
    return pit_bars


class PITGuard:
    """
    Point-in-time gatekeeper.

    Filters and validates data access to prevent look-ahead bias.
    Sits between data storage and consumers (backtests, signal computation).
    """

    @staticmethod
    def filter(pit_bars: List[PITBar], sim_time: str) -> List[PITBar]:
        """
        Return only bars that would be known at sim_time.

        This is the core constraint: no bar with known_at > sim_time
        can be seen by any computation running at sim_time.
        """
        cutoff = _parse_ts(sim_time)
        return [b for b in pit_bars if _parse_ts(b.known_at) <= cutoff]

    @staticmethod
    def filter_index(pit_bars: List[PITBar], sim_time: str) -> int:
        """
        Return the index of the last visible bar (for slicing numpy arrays).

        Useful when you have parallel arrays (prices, signals) aligned
        with pit_bars and need to slice them all at the same boundary.
        """
        cutoff = _parse_ts(sim_time)
        last_visible = -1
        for i, b in enumerate(pit_bars):
            if _parse_ts(b.known_at) <= cutoff:
                last_visible = i
            else:
                break
        return last_visible + 1  # exclusive end index for slicing

    @staticmethod
    def validate(pit_bars: List[PITBar], sim_time: str,
                 label: str = "") -> bool:
        """
        Check that no bar in the list has known_at > sim_time.

        Use this as an assertion in backtest code:
            assert PITGuard.validate(bars, current_time, "train window")

        Returns True if clean, raises ValueError if contaminated.
        """
        cutoff = _parse_ts(sim_time)
        for i, b in enumerate(pit_bars):
            if _parse_ts(b.known_at) > cutoff:
                msg = (
                    f"PIT violation{' in ' + label if label else ''}: "
                    f"bar[{i}] timestamp={b.timestamp} known_at={b.known_at} "
                    f"but sim_time={sim_time}"
                )
                log.error(msg)
                raise ValueError(msg)
        return True

    @staticmethod
    def validate_forward_returns(
        pit_bars: List[PITBar],
        signal_index: int,
        horizon: int,
        label: str = "",
    ) -> bool:
        """
        Validate that forward return computation doesn't leak.

        When computing fwd_ret for bar[signal_index] with horizon N:
        - The signal is computed using data up to bar[signal_index]
        - The return is measured from bar[signal_index] to bar[signal_index + horizon]
        - The return is LABELED at bar[signal_index] but OBSERVED at bar[signal_index + horizon]

        This check ensures the return observation bar exists and its
        known_at is after the signal bar's known_at (causal ordering).
        """
        if signal_index + horizon >= len(pit_bars):
            return False  # not enough data, not a violation

        signal_bar = pit_bars[signal_index]
        return_bar = pit_bars[signal_index + horizon]

        signal_known = _parse_ts(signal_bar.known_at)
        return_known = _parse_ts(return_bar.known_at)

        if return_known <= signal_known:
            msg = (
                f"PIT forward return violation{' in ' + label if label else ''}: "
                f"return bar[{signal_index + horizon}] known_at={return_bar.known_at} "
                f"<= signal bar[{signal_index}] known_at={signal_bar.known_at}. "
                f"This means the 'future' return was already observable when the "
                f"signal was computed."
            )
            log.error(msg)
            raise ValueError(msg)
        return True

    @staticmethod
    def safe_fwd_return_end(
        pit_bars: List[PITBar],
        train_end_index: int,
        horizon: int,
    ) -> int:
        """
        Compute the last signal index whose forward return doesn't leak
        into the future beyond what's available.

        For walk-forward: signals computed in the train window should have
        their forward returns fully resolved within available data,
        but the return observation must NOT extend into the test window's
        unknown territory.

        Returns the last valid signal index (inclusive).
        """
        max_signal_idx = len(pit_bars) - horizon - 1
        return min(train_end_index, max_signal_idx)
