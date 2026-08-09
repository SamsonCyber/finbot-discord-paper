"""Process metrics - prove idle = zero agent turns / Grok calls."""

from __future__ import annotations

import threading
import time
from typing import Any


class Metrics:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._started = time.time()
        self._c: dict[str, int] = {
            "inbound_total": 0,
            "inbound_dropped_dedup": 0,
            "inbound_dropped_bot": 0,
            "inbound_dropped_guild": 0,
            "inbound_dropped_auth": 0,
            "inbound_dropped_empty": 0,
            "local_slash": 0,
            "security_blocked": 0,
            "busy_ack": 0,
            "turns_started": 0,
            "turns_ok": 0,
            "turns_error": 0,
            "turns_timeout": 0,
            "turns_cancelled": 0,
            "grok_http_calls": 0,
            "tools_called": 0,
        }
        self._last_turn_at: float | None = None

    def inc(self, key: str, n: int = 1) -> None:
        with self._lock:
            self._c[key] = self._c.get(key, 0) + n
            if key == "turns_started":
                self._last_turn_at = time.time()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            now = time.time()
            idle = now - (self._last_turn_at or self._started)
            return {
                **dict(self._c),
                "uptime_s": round(now - self._started, 1),
                "idle_since_turn_s": round(idle, 1),
            }


# Process singleton
METRICS = Metrics()
