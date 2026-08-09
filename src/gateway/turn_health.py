"""Slow-turn smoke detector.

Counts agent_turn_slow + agent_turn_timeout events in a sliding window.
When the rate crosses a threshold, emits a `slow_turn_cluster` alert event
through the same chat_emit pipeline so it lands in the jsonl + journal
with the recent trace_ids for grep-ability.

Design intent: the per-intent wall is a *budget*; this module is the
*smoke detector* that pages someone when the budget is being blown too
often. One slow turn is a blip. Three in ten minutes means something
structural is wrong (degraded X API, a runaway tool, a retry storm).

Tunables via env:
  FINBOT_SLOW_WINDOW_S      window size in seconds (default 600 = 10 min)
  FINBOT_SLOW_THRESHOLD     events in window to trigger cluster (default 3)
  FINBOT_SLOW_MIN_INTERVAL  min seconds between cluster alerts (default 1800 = 30 min)
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections import deque
from typing import Any

log = logging.getLogger("finbot.turn_health")

_WINDOW_S = float(os.environ.get("FINBOT_SLOW_WINDOW_S", "600"))
_THRESHOLD = int(os.environ.get("FINBOT_SLOW_THRESHOLD", "3"))
_MIN_INTERVAL_S = float(os.environ.get("FINBOT_SLOW_MIN_INTERVAL", "1800"))

# Events we count toward the cluster.
_WATCHED_EVENTS: frozenset[str] = frozenset({"agent_turn_slow", "agent_turn_timeout"})

# Sliding window of (ts, event, trace_id, user_id, latency_ms).
_lock = threading.Lock()
_window: deque[tuple[float, str, str, Any, float | None]] = deque()
_last_cluster_ts: float = 0.0


def _prune(now: float) -> None:
    """Drop events older than the window. Caller holds _lock."""
    cutoff = now - _WINDOW_S
    while _window and _window[0][0] < cutoff:
        _window.popleft()


def record(
    event: str, *, trace_id: str | None = None, user_id: Any = None, latency_ms: float | None = None
) -> dict[str, Any] | None:
    """Record a slow/timeout event. Returns a cluster alert payload if the
    threshold was crossed, else None. Thread-safe.

    The caller (chat_log.emit) is responsible for actually emitting the
    `slow_turn_cluster` event so we don't recurse.
    """
    global _last_cluster_ts
    if event not in _WATCHED_EVENTS:
        return None
    now = time.time()
    with _lock:
        _window.append((now, event, trace_id or "-", user_id, latency_ms))
        _prune(now)
        if len(_window) < _THRESHOLD:
            return None
        # Rate-limit cluster alerts so a storm doesn't page every turn.
        if now - _last_cluster_ts < _MIN_INTERVAL_S:
            return None
        _last_cluster_ts = now
        # Build the alert payload from the current window contents.
        counts: dict[str, int] = {}
        traces: list[str] = []
        users: set[str] = set()
        max_latency: float = 0.0
        for _ts, ev, tid, uid, lat in _window:
            counts[ev] = counts.get(ev, 0) + 1
            if tid and tid != "-" and tid not in traces:
                traces.append(tid)
            if uid is not None:
                users.add(str(uid))
            if lat and lat > max_latency:
                max_latency = float(lat)
        return {
            "window_s": int(_WINDOW_S),
            "threshold": _THRESHOLD,
            "counts": counts,
            "total": sum(counts.values()),
            "trace_ids": traces[-10:],  # last 10 for grep
            "user_ids": sorted(users),
            "max_latency_ms": max_latency,
        }


def reset() -> None:
    """Test hook: clear the window + rate limiter."""
    global _last_cluster_ts
    with _lock:
        _window.clear()
        _last_cluster_ts = 0.0
