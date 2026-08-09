"""
Session State Manager — Per-user isolation for concurrent access.

Instead of global mutable state shared across all users, each user
gets their own isolated state (engine, threads, results). Access
is protected by locks to prevent race conditions.

Think of it like a restaurant: each table (user) gets their own
order ticket. The lock is the waiter making sure two people don't
write on the same ticket at once.
"""

import asyncio
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Optional, Set
from collections import deque
from fastapi import WebSocket


# ─── Per-User Session State ───

@dataclass
class UserSession:
    """Isolated state for one user's session."""
    user_id: int
    username: str

    # Simulation state
    engine: Any = None
    sim_thread: Optional[threading.Thread] = None
    mode: str = "idle"  # "idle", "sim", "live", "backtest"

    # Background job tracking
    calibration_jobs: dict = field(default_factory=dict)
    research_jobs: dict = field(default_factory=dict)

    # Timestamps
    created_at: float = field(default_factory=time.time)
    last_active: float = field(default_factory=time.time)

    def touch(self):
        """Update last active timestamp."""
        self.last_active = time.time()


# ─── Session Manager ───

class SessionStateManager:
    """
    Thread-safe manager for per-user session state.

    All access goes through this manager, which handles:
    - Creating/retrieving user sessions
    - Locking shared resources
    - Cleaning up stale sessions
    """

    def __init__(self, max_sessions: int = 50, session_ttl: int = 3600):
        self._sessions: dict[int, UserSession] = {}
        self._lock = threading.Lock()
        self._async_lock = asyncio.Lock()
        self.max_sessions = max_sessions
        self.session_ttl = session_ttl  # seconds before auto-cleanup

    def get_or_create(self, user_id: int, username: str = "") -> UserSession:
        """Get existing session or create a new one. Thread-safe."""
        with self._lock:
            if user_id not in self._sessions:
                # Clean stale sessions if at capacity
                if len(self._sessions) >= self.max_sessions:
                    self._cleanup_stale()

                self._sessions[user_id] = UserSession(
                    user_id=user_id,
                    username=username,
                )

            session = self._sessions[user_id]
            session.touch()
            return session

    def get(self, user_id: int) -> Optional[UserSession]:
        """Get session if it exists. Thread-safe."""
        with self._lock:
            session = self._sessions.get(user_id)
            if session:
                session.touch()
            return session

    def remove(self, user_id: int):
        """Remove a user's session. Thread-safe."""
        with self._lock:
            session = self._sessions.pop(user_id, None)
            if session and session.engine:
                # Stop any running engine
                try:
                    session.engine.stop()
                except Exception:
                    pass

    def all_sessions(self) -> list[UserSession]:
        """Get all active sessions. Thread-safe."""
        with self._lock:
            return list(self._sessions.values())

    def _cleanup_stale(self):
        """Remove sessions older than TTL. Must be called with lock held."""
        now = time.time()
        stale = [
            uid for uid, s in self._sessions.items()
            if now - s.last_active > self.session_ttl
        ]
        for uid in stale:
            session = self._sessions.pop(uid, None)
            if session and session.engine:
                try:
                    session.engine.stop()
                except Exception:
                    pass

    @property
    def active_count(self) -> int:
        with self._lock:
            return len(self._sessions)


# ─── Shared Resource Locks ───

class SharedLocks:
    """
    Locks for resources that are truly shared (not per-user).

    Some things ARE global by nature — the WebSocket client set,
    the tick broadcast queue, the simulation mode indicator.
    These need locks, not per-user isolation.
    """

    def __init__(self):
        # For WebSocket client sets
        self.ws_clients = asyncio.Lock()

        # For tick queue read/write
        self.tick_queue = threading.Lock()

        # For calibration results (shared across users — same ticker)
        self.calibration = threading.Lock()

        # For report cache (prevents duplicate Claude API calls)
        self.report_cache = asyncio.Lock()

        # For arena state (single arena, multiple viewers)
        self.arena = threading.Lock()

        # For watchlist file read-modify-write
        self.watchlist = threading.Lock()

        # For mode changes (start/stop sim)
        self.mode = asyncio.Lock()


# ─── Playwright Browser Pool ───

class BrowserPool:
    """
    Controls concurrent Playwright browser instances.

    Instead of launching a new Chrome for every social scrape request,
    we limit to max_concurrent browsers and queue the rest. This prevents
    OOM when multiple users request social data simultaneously.

    Think of it like a DMV — only N windows open at once, everyone else
    waits in line.
    """

    def __init__(self, max_concurrent: int = 3):
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self._browser = None
        self._browser_lock = asyncio.Lock()
        self._active_count = 0

    async def acquire(self):
        """Wait for a browser slot. Returns when one is available."""
        await self._semaphore.acquire()
        self._active_count += 1

    def release(self):
        """Release a browser slot."""
        self._active_count -= 1
        self._semaphore.release()

    @property
    def active(self) -> int:
        return self._active_count

    @property
    def available(self) -> int:
        return self._semaphore._value


# ─── Thread-Safe WebSocket Set ───

class SafeWebSocketSet:
    """
    Thread-safe WebSocket client set that won't corrupt on
    concurrent add/remove operations.
    """

    def __init__(self):
        self._clients: Set[WebSocket] = set()
        self._lock = asyncio.Lock()

    async def add(self, ws: WebSocket):
        async with self._lock:
            self._clients.add(ws)

    async def remove(self, ws: WebSocket):
        async with self._lock:
            self._clients.discard(ws)

    async def broadcast(self, message: str):
        """Send to all connected clients, removing dead ones."""
        async with self._lock:
            dead = []
            for ws in self._clients:
                try:
                    await ws.send_text(message)
                except Exception:
                    dead.append(ws)
            for ws in dead:
                self._clients.discard(ws)

    async def broadcast_json(self, data: dict):
        """Send JSON to all connected clients."""
        import json
        await self.broadcast(json.dumps(data))

    @property
    def count(self) -> int:
        return len(self._clients)

    def __len__(self) -> int:
        return len(self._clients)


# ─── Thread-Safe Job Tracker ───

class JobTracker:
    """
    Tracks background jobs with unique IDs and prevents collisions.

    The old pattern used `int(time.time())` as job ID which can collide
    when two users start jobs in the same second. This uses UUID4.
    """

    def __init__(self):
        self._jobs: dict[str, dict] = {}
        self._lock = threading.Lock()

    def create(self, job_type: str = "job", user_id: int = 0) -> str:
        """Create a new job, returns unique job ID."""
        job_id = f"{job_type}_{uuid.uuid4().hex[:8]}"
        with self._lock:
            self._jobs[job_id] = {
                "status": "running",
                "user_id": user_id,
                "created_at": time.time(),
                "result": None,
            }
        return job_id

    def update(self, job_id: str, status: str, result: Any = None):
        """Update job status. Thread-safe."""
        with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id]["status"] = status
                self._jobs[job_id]["result"] = result

    def get(self, job_id: str) -> Optional[dict]:
        """Get job status. Thread-safe."""
        with self._lock:
            return self._jobs.get(job_id, {}).copy()

    def get_by_key(self, key: str) -> Optional[dict]:
        """Get job by a custom key (e.g., ticker symbol). Thread-safe."""
        with self._lock:
            return self._jobs.get(key, {}).copy()

    def set_by_key(self, key: str, value: dict):
        """Set job by a custom key. Thread-safe."""
        with self._lock:
            self._jobs[key] = value

    def exists_running(self, key: str) -> bool:
        """Check if a job with given key is currently running. Thread-safe."""
        with self._lock:
            job = self._jobs.get(key)
            return job is not None and job.get("status") == "running"

    def cleanup_old(self, max_age: int = 3600):
        """Remove completed jobs older than max_age seconds."""
        now = time.time()
        with self._lock:
            stale = [
                jid for jid, j in self._jobs.items()
                if j.get("status") != "running" and now - j.get("created_at", 0) > max_age
            ]
            for jid in stale:
                del self._jobs[jid]


# ─── Global Singletons ───
# These are created once at import time and used throughout the app.

sessions = SessionStateManager()
locks = SharedLocks()
browser_pool = BrowserPool(max_concurrent=3)

# Thread-safe WebSocket sets (replace bare set() globals)
dashboard_clients = SafeWebSocketSet()
alert_clients = SafeWebSocketSet()
arena_clients = SafeWebSocketSet()

# Thread-safe job trackers (replace bare dict globals)
calibration_jobs = JobTracker()
research_jobs = JobTracker()
