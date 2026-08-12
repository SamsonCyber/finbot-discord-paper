"""Strong-reference task spawner for background asyncio work.

asyncio does not keep a strong reference to a task created without one, so a
bare ``asyncio.create_task(...)`` can be garbage-collected mid-flight (bare
``ensure_future``/``loop.create_task`` carorts the same). Those silent drops
are the RUF006 class of bug. This module is the single sanctioned way to fire
background coroutines with a strong ref held for the task's lifetime.

R6 (scope): the ref-set is module-private; callers never touch it.
R5 (contract): raises TypeError synchronously if a coroutine is not supplied,
  so a mistyped argument fails fast at the call site, not later on the loop.
"""

from __future__ import annotations

import asyncio
from typing import Any, Coroutine

_bg_tasks: set[asyncio.Task] = set()


def spawn_bg(coro: Coroutine[Any, Any, Any]) -> asyncio.Task:
    """Schedule ``coro`` to run on the running loop, holding a strong ref.

    Contract: ``coro`` must be a coroutine (not an awaitable). The returned
    task is removed from the strong-ref set once finished.
    """
    if not asyncio.iscoroutine(coro):
        raise TypeError("spawn_bg requires a coroutine, got %r" % type(coro).__name__)
    task = asyncio.create_task(coro)
    _bg_tasks.add(task)
    task.add_done_callback(_bg_tasks.discard)
    return task
