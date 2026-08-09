"""Per-user turn lease - one in-flight research turn per user.

Different users may run agent turns in parallel (asyncio.to_thread).
The same user is serialized: second message gets a busy ack.
"""

from __future__ import annotations

import asyncio
import threading


class TurnLeaseRegistry:
    def __init__(self) -> None:
        self._locks: dict[str, asyncio.Lock] = {}
        # Guard map mutation if ever touched from multiple threads
        self._map_lock = threading.Lock()

    def _lock(self, user_id: str) -> asyncio.Lock:
        key = str(user_id)
        with self._map_lock:
            lock = self._locks.get(key)
            if lock is None:
                lock = asyncio.Lock()
                self._locks[key] = lock
            return lock

    def is_busy(self, user_id: str) -> bool:
        key = str(user_id)
        with self._map_lock:
            lock = self._locks.get(key)
        return bool(lock and lock.locked())

    def lock_for(self, user_id: str) -> asyncio.Lock:
        return self._lock(str(user_id))
