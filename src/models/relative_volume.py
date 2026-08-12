"""
Relative Volume — Activity Detector

    RelVol = current_session_volume / average_session_volume

    > 2.0x = something significant is happening, pay attention
    > 3.0x = major event, high conviction signals
    < 0.5x = dead market, stay out (wide spreads, poor fills)
    0.8 - 1.2x = normal

Simple but essential context for all other signals.
"""

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass
class RelativeVolumeReading:
    relative_volume: float    # current / average
    current_volume: float     # this session's volume
    average_volume: float     # 20-session average
    signal: str               # "ELEVATED" / "NORMAL" / "DEAD"


class RelativeVolumeTracker:
    def __init__(self, lookback: int = 20):
        self._session_volumes: deque = deque(maxlen=lookback)
        self._current_volume = 0.0
        self._last = RelativeVolumeReading(1.0, 0, 0, "NORMAL")

    def add_volume(self, volume: float):
        self._current_volume += volume

    def compute(self) -> RelativeVolumeReading:
        if len(self._session_volumes) > 0:
            avg = np.mean(list(self._session_volumes))
        else:
            avg = self._current_volume if self._current_volume > 0 else 1.0

        rel_vol = self._current_volume / avg if avg > 0 else 1.0

        if rel_vol > 2.0:
            signal = "ELEVATED"
        elif rel_vol < 0.5:
            signal = "DEAD"
        else:
            signal = "NORMAL"

        self._last = RelativeVolumeReading(
            relative_volume=rel_vol,
            current_volume=self._current_volume,
            average_volume=avg,
            signal=signal,
        )
        return self._last

    def end_session(self):
        """Call at session end to record this session's volume."""
        self._session_volumes.append(self._current_volume)
        self._current_volume = 0.0

    @property
    def current(self) -> RelativeVolumeReading:
        return self._last
