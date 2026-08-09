"""
Agent Memory — Persistent memory system for agent adaptation.

Agents remember past market regimes and their outcomes, enabling
them to adapt behavior across simulation rounds. Inspired by
MiroFish's Zep-based agent memory, but implemented locally with JSON.

Memory entries track:
- Market regime classification (TOXIC_FLOW, TRENDING, HIGH_VOL, etc.)
- Actions taken during that regime
- P&L outcomes
- Context metrics (VPIN, z-score, momentum, etc.)
"""

import json
import os
import time
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any, Optional
from pathlib import Path


@dataclass
class MemoryEntry:
    """A single memory of a market regime and outcome."""
    timestamp: float
    market_regime: str
    action_taken: str        # BUY, SELL, HOLD, QUOTING, etc.
    outcome_pnl: float       # P&L change during this regime
    context: Dict[str, Any] = field(default_factory=dict)
    tick: int = 0
    session: int = 0


@dataclass
class RegimeStats:
    """Aggregated statistics for a market regime."""
    regime: str
    count: int
    avg_pnl: float
    win_rate: float
    best_action: str
    total_pnl: float
    worst_pnl: float
    best_pnl: float


class AgentMemory:
    """
    Persistent memory for a single agent. Stores regime/outcome pairs
    and provides recall and adaptation queries.
    """

    MAX_ENTRIES = 500
    STORAGE_DIR = "data/agent_memory"

    def __init__(self, agent_id: str, storage_dir: str = None):
        self.agent_id = agent_id
        self.storage_dir = Path(storage_dir or self.STORAGE_DIR)
        self.entries: List[MemoryEntry] = []
        self._session_count = 0
        self._current_regime: Optional[str] = None
        self._regime_start_pnl: float = 0.0
        self._regime_start_tick: int = 0
        self._pending_action: str = "HOLD"

    # Minimum memories to retain per regime, even when trimming.
    # Rare regimes (flash crash, toxic flow) are the most valuable memories —
    # losing them because NORMAL filled the buffer is a critical failure mode.
    MIN_PER_REGIME = 20

    def record(self, entry: MemoryEntry):
        """Add a memory entry with stratified trimming.

        When the buffer exceeds MAX_ENTRIES, we trim using a stratified
        approach: keep at least MIN_PER_REGIME entries per observed regime,
        then fill the remaining budget with the most recent entries overall.

        This prevents common regimes (NORMAL) from crowding out rare but
        high-value regime memories (TOXIC_FLOW, EXTREME_DEVIATION).
        """
        self.entries.append(entry)
        if len(self.entries) > self.MAX_ENTRIES:
            self._stratified_trim()

    def _stratified_trim(self):
        """Trim memory while preserving rare regime experiences.

        Algorithm:
        1. Group entries by regime
        2. For each regime, keep the most recent MIN_PER_REGIME entries (protected)
        3. From the remaining (unprotected) entries, keep the most recent
           until total = MAX_ENTRIES
        4. Sort final list by tick order to maintain temporal ordering
        """
        from collections import defaultdict

        by_regime: Dict[str, List[MemoryEntry]] = defaultdict(list)
        for e in self.entries:
            by_regime[e.market_regime].append(e)

        protected = []
        unprotected = []

        for regime, entries in by_regime.items():
            # Sort by tick (most recent last)
            entries.sort(key=lambda e: (e.session, e.tick))
            # Protect the most recent MIN_PER_REGIME
            n_protect = min(len(entries), self.MIN_PER_REGIME)
            protected.extend(entries[-n_protect:])
            # The rest are candidates for trimming
            if len(entries) > n_protect:
                unprotected.extend(entries[:-n_protect])

        # Budget for unprotected entries
        budget = self.MAX_ENTRIES - len(protected)
        if budget > 0:
            # Keep the most recent unprotected entries
            unprotected.sort(key=lambda e: (e.session, e.tick))
            kept_unprotected = unprotected[-budget:]
        else:
            kept_unprotected = []

        # Merge and restore temporal order
        self.entries = sorted(
            protected + kept_unprotected,
            key=lambda e: (e.session, e.tick),
        )

    def recall(self, regime: str, n: int = 10) -> List[MemoryEntry]:
        """Retrieve the most recent memories matching a regime."""
        matches = [e for e in self.entries if e.market_regime == regime]
        return matches[-n:]

    def get_regime_stats(self, regime: str) -> Optional[RegimeStats]:
        """Get aggregated stats for a regime. Returns None if no data."""
        matches = [e for e in self.entries if e.market_regime == regime]
        if not matches:
            return None

        pnls = [e.outcome_pnl for e in matches]
        actions = [e.action_taken for e in matches]

        # Find best action (action with highest avg PnL)
        action_pnls: Dict[str, List[float]] = {}
        for entry in matches:
            action_pnls.setdefault(entry.action_taken, []).append(entry.outcome_pnl)

        best_action = max(action_pnls, key=lambda a: sum(action_pnls[a]) / len(action_pnls[a]))

        return RegimeStats(
            regime=regime,
            count=len(matches),
            avg_pnl=sum(pnls) / len(pnls),
            win_rate=sum(1 for p in pnls if p > 0) / len(pnls),
            best_action=best_action,
            total_pnl=sum(pnls),
            worst_pnl=min(pnls),
            best_pnl=max(pnls),
        )

    # Exponential decay half-life in sessions. Memories from 10 sessions ago
    # carry half the weight of current session memories. This prevents stale
    # adaptations from dominating when market conditions shift.
    DECAY_HALFLIFE_SESSIONS = 10

    def get_adaptation_factor(self, regime: str) -> Dict[str, float]:
        """
        Get adaptation multipliers for a regime based on past performance.

        Uses exponentially-weighted statistics — recent experiences count more
        than old ones. Decay half-life = 10 sessions (memories from 10 sessions
        ago contribute 50% as much as current session memories).

        Returns dict with:
        - size_mult: position size multiplier (0.5 - 1.5)
        - confidence: how much data we have (0 - 1)
        - aggression: whether to be more/less aggressive (-1 to 1)
        """
        matches = [e for e in self.entries if e.market_regime == regime]
        if len(matches) < 5:
            return {"size_mult": 1.0, "confidence": 0.0, "aggression": 0.0}

        # Exponential decay weights: w_i = 2^(-(current_session - entry_session) / halflife)
        import math
        current_session = self._session_count
        halflife = self.DECAY_HALFLIFE_SESSIONS

        weights = []
        pnls = []
        for e in matches:
            age = max(current_session - e.session, 0)
            w = math.pow(2, -age / max(halflife, 1))
            weights.append(w)
            pnls.append(e.outcome_pnl)

        total_w = sum(weights)
        if total_w < 1e-8:
            return {"size_mult": 1.0, "confidence": 0.0, "aggression": 0.0}

        # Weighted average PnL
        weighted_pnl = sum(w * p for w, p in zip(weights, pnls)) / total_w

        # Weighted win rate
        weighted_wins = sum(w for w, p in zip(weights, pnls) if p > 0)
        win_rate = weighted_wins / total_w

        # Confidence scales with effective sample size (sum of weights)
        # A memory pool with 30 equally-weighted entries → confidence 1.0
        effective_n = total_w  # decayed count
        confidence = min(effective_n / 30, 1.0)

        # Size adjustment
        if weighted_pnl > 0:
            size_mult = 1.0 + min(0.5, win_rate * 0.3) * confidence
        else:
            size_mult = max(0.5, 1.0 - (1.0 - win_rate) * 0.3 * confidence)

        # Aggression: positive = more aggressive, negative = cautious
        aggression = (win_rate - 0.5) * 2.0 * confidence

        return {
            "size_mult": round(size_mult, 3),
            "confidence": round(confidence, 3),
            "aggression": round(aggression, 3),
            "effective_n": round(effective_n, 1),
            "weighted_win_rate": round(win_rate, 3),
            "weighted_avg_pnl": round(weighted_pnl, 4),
        }

    def observe_tick(self, market_state: Dict, current_pnl: float,
                     action: str, tick: int):
        """
        Called each tick to observe the market and record regime transitions.
        Records a memory entry when the regime changes.
        """
        regime = self.classify_regime(market_state)
        self._pending_action = action

        if regime != self._current_regime:
            # Regime changed — record the previous regime's outcome
            if self._current_regime is not None:
                pnl_delta = current_pnl - self._regime_start_pnl
                entry = MemoryEntry(
                    timestamp=time.time(),
                    market_regime=self._current_regime,
                    action_taken=self._pending_action,
                    outcome_pnl=pnl_delta,
                    context={
                        k: market_state.get(k, 0)
                        for k in ['vpin', 'book_imbalance', 'z_score',
                                  'momentum_signal', 'relative_volume']
                        if k in market_state
                    },
                    tick=tick,
                    session=self._session_count,
                )
                self.record(entry)

            # Start tracking new regime
            self._current_regime = regime
            self._regime_start_pnl = current_pnl
            self._regime_start_tick = tick

    def new_session(self):
        """Called at the start of a new simulation session."""
        self._session_count += 1
        self._current_regime = None

    @staticmethod
    def classify_regime(market_state: Dict) -> str:
        """
        Classify the current market into a regime based on key metrics.
        Uses a simple rule-based classifier.
        """
        vpin = market_state.get('vpin', 0.0)
        momentum = market_state.get('momentum_signal', 'FLAT')
        gex = market_state.get('gex_regime', 'POSITIVE')
        relative_vol = market_state.get('relative_volume', 1.0)

        # Priority-ordered regime classification
        if vpin > 0.6:
            return "TOXIC_FLOW"
        if relative_vol > 2.5:
            return "HIGH_VOLUME"
        if gex == "NEGATIVE":
            return "NEGATIVE_GAMMA"

        z_score = market_state.get('z_score', 0.0)
        if isinstance(z_score, (int, float)):
            if abs(z_score) > 2.0:
                return "EXTREME_DEVIATION"

        if momentum in ("STRONG_UP", "UP"):
            return "TRENDING_UP"
        if momentum in ("STRONG_DOWN", "DOWN"):
            return "TRENDING_DOWN"

        return "NORMAL"

    def save(self):
        """Persist memory to disk."""
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        filepath = self.storage_dir / f"{self.agent_id}.json"
        data = {
            "agent_id": self.agent_id,
            "session_count": self._session_count,
            "entries": [asdict(e) for e in self.entries],
        }
        with open(filepath, "w") as f:
            json.dump(data, f, indent=2)

    def load(self):
        """Load memory from disk."""
        filepath = self.storage_dir / f"{self.agent_id}.json"
        if not filepath.exists():
            return

        try:
            with open(filepath, "r") as f:
                data = json.load(f)
            self._session_count = data.get("session_count", 0)
            self.entries = [
                MemoryEntry(**e) for e in data.get("entries", [])
            ]
        except (json.JSONDecodeError, TypeError, KeyError):
            pass  # Corrupted file, start fresh

    def summary(self) -> Dict[str, Any]:
        """Get a summary of memory state for display."""
        regimes = set(e.market_regime for e in self.entries)
        regime_counts = {r: sum(1 for e in self.entries if e.market_regime == r)
                        for r in regimes}

        return {
            "total_memories": len(self.entries),
            "sessions_observed": self._session_count,
            "current_regime": self._current_regime,
            "regime_counts": regime_counts,
            "adaptations": {
                r: self.get_adaptation_factor(r) for r in regimes
            },
        }
