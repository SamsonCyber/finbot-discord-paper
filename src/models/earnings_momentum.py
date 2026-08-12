"""
Post-Earnings Announcement Drift (PEAD) Signal

One of the oldest and most robust anomalies in finance. After earnings
surprises, stocks drift in the direction of the surprise for ~60 trading
days. The market underreacts to earnings news — it prices in the surprise
gradually rather than instantly.

Academic basis: Ball & Brown (1968), Bernard & Thomas (1989).

Signal logic:
    surprise = (actual_eps - estimate_eps) / abs(estimate_eps)
    If surprise > 0 → BUY drift (positive PEAD)
    If surprise < 0 → SELL drift (negative PEAD)
    Drift strength decays over 60 days post-announcement.

Integrates with EarningsTracker from feeds/earnings_calendar.py for
pre-earnings alerting. This module handles the POST-earnings signal.
"""

import time
from collections import deque
from dataclasses import dataclass


@dataclass
class PEADReading:
    surprise_pct: float       # earnings surprise as percentage
    drift_direction: str      # "UP" / "DOWN" / "NONE"
    drift_strength: float     # 0.0 to 1.0, decays over drift window
    days_since_earnings: int  # trading days since announcement
    signal: str               # "STRONG_BUY" / "BUY" / "SELL" / "STRONG_SELL" / "NO_SIGNAL"


class PEADTracker:
    """
    Tracks post-earnings announcement drift for a single ticker.

    Usage:
        tracker = PEADTracker()
        # When earnings are reported:
        tracker.record_earnings(actual_eps=1.25, estimate_eps=1.10)
        # On each subsequent trading day:
        reading = tracker.update()
    """

    DRIFT_WINDOW = 60  # trading days of expected drift

    def __init__(self):
        self._surprise_pct: float = 0.0
        self._drift_direction: str = "NONE"
        self._earnings_timestamp: float | None = None
        self._days_elapsed: int = 0
        self._history: deque = deque(maxlen=10)  # recent readings
        self._last = PEADReading(0, "NONE", 0, 0, "NO_SIGNAL")

    def record_earnings(
        self,
        actual_eps: float,
        estimate_eps: float,
        timestamp: float | None = None,
    ):
        """
        Record an earnings announcement. Call once per earnings event.

        Args:
            actual_eps: reported EPS
            estimate_eps: consensus estimate EPS
            timestamp: unix timestamp of announcement (defaults to now)
        """
        if estimate_eps == 0:
            # Avoid division by zero — use absolute surprise instead
            self._surprise_pct = actual_eps * 100 if actual_eps != 0 else 0.0
        else:
            self._surprise_pct = ((actual_eps - estimate_eps) / abs(estimate_eps)) * 100

        self._drift_direction = "UP" if self._surprise_pct > 0 else "DOWN" if self._surprise_pct < 0 else "NONE"
        self._earnings_timestamp = timestamp or time.time()
        self._days_elapsed = 0

    def update(self) -> PEADReading:
        """
        Call once per trading day (or per bar) after earnings are recorded.
        Returns the current PEAD reading with decaying drift strength.
        """
        if self._earnings_timestamp is None or self._drift_direction == "NONE":
            self._last = PEADReading(0, "NONE", 0, 0, "NO_SIGNAL")
            return self._last

        self._days_elapsed += 1

        # Drift strength decays linearly over the drift window
        if self._days_elapsed <= self.DRIFT_WINDOW:
            drift_strength = 1.0 - (self._days_elapsed / self.DRIFT_WINDOW)
        else:
            drift_strength = 0.0

        # Scale by surprise magnitude — bigger surprises = stronger drift
        surprise_magnitude = min(abs(self._surprise_pct) / 20.0, 1.0)  # cap at 20% surprise
        drift_strength *= surprise_magnitude

        # Signal classification
        if drift_strength <= 0.05:
            signal = "NO_SIGNAL"
        elif self._drift_direction == "UP":
            signal = "STRONG_BUY" if drift_strength > 0.5 else "BUY"
        else:
            signal = "STRONG_SELL" if drift_strength > 0.5 else "SELL"

        self._last = PEADReading(
            surprise_pct=round(self._surprise_pct, 2),
            drift_direction=self._drift_direction,
            drift_strength=round(drift_strength, 4),
            days_since_earnings=self._days_elapsed,
            signal=signal,
        )
        self._history.append(self._last)
        return self._last

    @property
    def current(self) -> PEADReading:
        return self._last

    @property
    def has_active_drift(self) -> bool:
        """True if within the drift window with a non-zero surprise."""
        return (
            self._earnings_timestamp is not None
            and self._days_elapsed <= self.DRIFT_WINDOW
            and self._drift_direction != "NONE"
        )
