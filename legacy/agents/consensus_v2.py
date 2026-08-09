"""
Consensus Engine V2 — Enhanced swarm intelligence with hypothesis improvements.

Each improvement is toggleable via feature flags for A/B testing.

Round 1 (validated March 22):
  H1: exclude_noise      — Remove NoiseTrader agents from consensus voting [ACCEPTED]
  H2: fix_brier          — Fix Brier calibration bug [ACCEPTED - correctness]
  H3: regime_weighting   — Upweight agents by market regime [ACCEPTED]
  H4: accuracy_weighting — Weight by directional accuracy [REJECTED]
  H5: anti_correlation   — Invert reliably-wrong agents [REJECTED]
  H6: adaptive_alpha     — Adjust extremization by agreement [REJECTED]

Round 2 (new hypotheses):
  H7: conviction_match   — Penalize agents whose direction contradicts inventory
  H8: consensus_momentum — Boost confidence when agreement is increasing
  H9: vpin_gating        — Suppress confidence in high-toxicity environments
  H10: informed_boost    — Extra weight for InformedTrader agent
  H11: drawdown_conserve — Reduce extremization during price drawdowns
  H12: traded_confidence — Weight by whether agents actually traded (not just signaled)
  H13: microprice_filter — Gate consensus by microprice agreement
  H14: median_voting     — Use median direction instead of weighted mean

Round 3 (all rejected on real data — removed):
  H15-H18: Arena VIX integrations — synthetic fear index tested for consensus
  modulation, signal accuracy gating, regime enrichment, vol estimation.
  All rejected: signals don't degrade in high-VIX, RV alone beats composite.
"""

import math
from dataclasses import dataclass
from typing import List, Dict, Optional
from collections import deque

from .consensus import ConsensusEngine, AgentVote, ConsensusResult
from .memory import AgentMemory
# ArenaVIX import removed — H15-H18 all rejected


class ConsensusEngineV2(ConsensusEngine):
    """
    Enhanced consensus engine with toggleable hypothesis improvements.

    Usage:
        # Baseline (identical to V1)
        engine = ConsensusEngineV2()

        # Single hypothesis
        engine = ConsensusEngineV2(exclude_noise=True)

        # All improvements
        engine = ConsensusEngineV2(
            exclude_noise=True, fix_brier=True, regime_weighting=True,
            accuracy_weighting=True, anti_correlation=True, adaptive_alpha=True,
        )
    """

    def __init__(self,
                 # Round 1
                 exclude_noise: bool = False,
                 fix_brier: bool = False,
                 regime_weighting: bool = False,
                 accuracy_weighting: bool = False,
                 anti_correlation: bool = False,
                 adaptive_alpha: bool = False,
                 # Round 2
                 conviction_match: bool = False,
                 consensus_momentum: bool = False,
                 vpin_gating: bool = False,
                 informed_boost: bool = False,
                 drawdown_conserve: bool = False,
                 traded_confidence: bool = False,
                 microprice_filter: bool = False,
                 median_voting: bool = False,
                 # Round 3 (all rejected — kept as flags for documentation)
                 arena_vix: bool = False):
        super().__init__()

        # Round 1 flags
        self.exclude_noise = exclude_noise
        self.fix_brier = fix_brier
        self.regime_weighting = regime_weighting
        self.accuracy_weighting = accuracy_weighting
        self.anti_correlation = anti_correlation
        self.adaptive_alpha = adaptive_alpha

        # Round 2 flags
        self.conviction_match = conviction_match
        self.consensus_momentum = consensus_momentum
        self.vpin_gating = vpin_gating
        self.informed_boost = informed_boost
        self.drawdown_conserve = drawdown_conserve
        self.traded_confidence = traded_confidence
        self.microprice_filter = microprice_filter
        self.median_voting = median_voting

        # H4/H5: Per-agent directional accuracy tracking
        self._agent_accuracy: Dict[str, deque] = {}
        self._pending_predictions: List[Dict] = []

        # H2: Separate resolved Brier scores from pending predictions
        self._resolved_briers: deque = deque(maxlen=self.BRIER_WINDOW)

        # H3: Current regime (updated each compute call)
        self._current_regime: str = "NORMAL"

        # H8: Previous agreement for momentum tracking
        self._prev_agreement: float = 0.5
        self._prev_direction: float = 0.0

        # Round 3 flags (all rejected — no-ops)
        self.arena_vix = arena_vix

        # Store market_state ref for use in sub-methods
        self._market_state: Dict = {}

    def compute(self, agents: list, market_state: Dict, tick: int) -> ConsensusResult:
        """
        Compute consensus with optional improvements applied.
        """
        self._market_state = market_state

        # H3: Classify current regime
        if self.regime_weighting:
            self._current_regime = AgentMemory.classify_regime(market_state)

        # H4/H5: Resolve pending predictions from previous ticks
        if self.accuracy_weighting or self.anti_correlation:
            self._resolve_pending_predictions(market_state, tick)

        votes = self._extract_votes(agents)
        if not votes:
            return self._empty_result(tick)

        # H7: Penalize agents whose direction contradicts their inventory
        if self.conviction_match:
            self._apply_conviction_match(votes, agents)

        # H12: Boost confidence for agents that actually traded
        if self.traded_confidence:
            self._apply_traded_confidence(votes, agents)

        # Step 1: Assign weights (includes H3, H4, H10)
        self._assign_weights(votes, tick)

        # H5: Invert reliably-wrong agents
        if self.anti_correlation:
            self._apply_anti_correlation(votes)

        # Step 2: Directional aggregation
        if self.median_voting:
            raw_direction = self._median_direction(votes)
        else:
            raw_direction = self._weighted_average(votes)

        # Step 3: Compute agreement
        agreement = self._compute_agreement(votes)

        # Step 3b: Extremization
        if self.adaptive_alpha:
            extremized = self._extremize_adaptive(raw_direction, agreement, len(votes))
        elif self.drawdown_conserve:
            extremized = self._extremize_drawdown(raw_direction, market_state)
        else:
            extremized = self._extremize(raw_direction)

        # Step 4: Confidence
        confidence = min(1.0, abs(extremized) * agreement)

        # H8: Boost confidence when agreement is increasing
        if self.consensus_momentum:
            confidence = self._apply_consensus_momentum(confidence, agreement, extremized)

        # H9: Suppress confidence in high VPIN
        if self.vpin_gating:
            confidence = self._apply_vpin_gating(confidence, market_state)

        # H13: Gate by microprice agreement
        if self.microprice_filter:
            confidence = self._apply_microprice_filter(confidence, extremized, market_state)

        # H15: Arena VIX — REJECTED (removed)

        # Track agreement for H8 momentum
        self._prev_agreement = agreement
        self._prev_direction = extremized

        # Classify
        signal = self._classify_signal(extremized, confidence)
        strength = self._classify_strength(agreement, len(votes))

        bulls = sum(1 for v in votes if v.direction > 0.1)
        bears = sum(1 for v in votes if v.direction < -0.1)
        neutrals = len(votes) - bulls - bears
        top_reason = self._extract_top_reason(votes)

        # Calibration
        if self.fix_brier:
            self._update_calibration_fixed(extremized, market_state, tick)
        else:
            self._update_calibration(extremized, market_state, tick)

        if self.accuracy_weighting or self.anti_correlation:
            self._record_predictions(votes, market_state, tick)

        vote_dicts = [
            {
                'agent_id': v.agent_id,
                'display_name': v.display_name,
                'agent_type': v.agent_type,
                'direction': round(v.direction, 3),
                'confidence': round(v.confidence, 2),
                'weight': round(v.weight, 3),
                'signal': v.signal,
                'reasoning': v.reasoning[:100],
            }
            for v in sorted(votes, key=lambda v: abs(v.direction * v.weight), reverse=True)
        ]

        self._prediction_count += 1

        return ConsensusResult(
            direction=round(extremized, 4),
            confidence=round(confidence, 3),
            signal=signal,
            strength=strength,
            bull_count=bulls,
            bear_count=bears,
            neutral_count=neutrals,
            agreement=round(agreement, 3),
            top_reason=top_reason,
            brier_score=round(self._brier_score, 4),
            prediction_count=self._prediction_count,
            votes=vote_dicts,
            tick=tick,
        )

    # ═══════════════════════════════════════════════════════════════
    # H1: Exclude noise traders from voting
    # ═══════════════════════════════════════════════════════════════

    def _extract_votes(self, agents: list) -> List[AgentVote]:
        """Override to optionally filter noise traders."""
        if self.exclude_noise:
            agents = [a for a in agents if a.state.agent_type != "noise"]
        return super()._extract_votes(agents)

    # ═══════════════════════════════════════════════════════════════
    # H2: Fix Brier calibration bug
    # ═══════════════════════════════════════════════════════════════

    def _update_calibration_fixed(self, prediction: float, market_state: Dict,
                                  tick: int):
        """
        Fixed Brier tracking — resolve predictions exactly once.

        Bug in V1: resolved predictions stayed in the deque and got
        re-scored every tick against changing prices. Fix: move resolved
        predictions to a separate resolved list, score once.
        """
        prices = market_state.get('price_history', [])
        if len(prices) < 2:
            return

        # Record current prediction
        self._history.append({
            'tick': tick,
            'prediction': prediction,
            'price': prices[-1],
            'resolved': False,
        })

        # Resolve predictions that have aged 20+ ticks — ONCE
        current_price = prices[-1]
        to_remove = []
        for i, h in enumerate(self._history):
            if h.get('resolved'):
                continue
            if tick - h['tick'] >= 20:
                actual_move = current_price - h['price']
                prob = (h['prediction'] + 1) / 2  # [-1,1] -> [0,1]
                outcome = 1.0 if actual_move > 0 else 0.0
                brier = (prob - outcome) ** 2
                self._resolved_briers.append(brier)
                h['resolved'] = True

        # Brier score from resolved predictions only
        if self._resolved_briers:
            self._brier_score = sum(self._resolved_briers) / len(self._resolved_briers)

    # ═══════════════════════════════════════════════════════════════
    # H3: Regime-conditional agent weighting
    # ═══════════════════════════════════════════════════════════════

    # Agent type -> regime affinity multipliers
    # Higher = more weight in that regime
    REGIME_AFFINITY = {
        "TRENDING_UP": {
            "momentum": 2.0, "mean_reversion": 0.5, "market_maker": 0.8,
            "informed": 1.5, "institutional": 1.3, "hft_scalper": 1.0,
            "options_dealer": 1.0, "sentiment": 1.2,
        },
        "TRENDING_DOWN": {
            "momentum": 2.0, "mean_reversion": 0.5, "market_maker": 0.8,
            "informed": 1.5, "institutional": 1.3, "hft_scalper": 1.0,
            "options_dealer": 1.0, "sentiment": 1.2,
        },
        "EXTREME_DEVIATION": {
            "momentum": 0.5, "mean_reversion": 2.0, "market_maker": 1.0,
            "informed": 0.8, "institutional": 0.8, "hft_scalper": 1.2,
            "options_dealer": 1.0, "sentiment": 0.8,
        },
        "TOXIC_FLOW": {
            "momentum": 0.7, "mean_reversion": 0.7, "market_maker": 1.5,
            "informed": 1.8, "institutional": 1.0, "hft_scalper": 0.5,
            "options_dealer": 1.0, "sentiment": 0.8,
        },
        "NEGATIVE_GAMMA": {
            "momentum": 1.2, "mean_reversion": 0.7, "market_maker": 0.8,
            "informed": 1.0, "institutional": 1.0, "hft_scalper": 0.8,
            "options_dealer": 2.0, "sentiment": 1.0,
        },
        "HIGH_VOLUME": {
            "momentum": 1.3, "mean_reversion": 0.8, "market_maker": 1.2,
            "informed": 1.0, "institutional": 1.3, "hft_scalper": 1.5,
            "options_dealer": 1.0, "sentiment": 0.8,
        },
    }

    def _assign_weights(self, votes: List[AgentVote], tick: int):
        """
        Override to apply regime-conditional and/or accuracy-based weighting.
        """
        if self.accuracy_weighting and tick >= self.MIN_HISTORY_FOR_WEIGHTING:
            self._assign_accuracy_weights(votes, tick)
        else:
            super()._assign_weights(votes, tick)

        # H3: Apply regime multiplier on top of base weights
        if self.regime_weighting and self._current_regime != "NORMAL":
            affinities = self.REGIME_AFFINITY.get(self._current_regime, {})
            for v in votes:
                mult = affinities.get(v.agent_type, 1.0)
                v.weight *= mult

            total = sum(v.weight for v in votes)
            if total > 0:
                for v in votes:
                    v.weight /= total

        # H10: Boost informed trader weight
        if self.informed_boost:
            for v in votes:
                if v.agent_type == "informed":
                    v.weight *= 1.8
            total = sum(v.weight for v in votes)
            if total > 0:
                for v in votes:
                    v.weight /= total

    # ═══════════════════════════════════════════════════════════════
    # H4: Accuracy-based weighting
    # ═══════════════════════════════════════════════════════════════

    def _record_predictions(self, votes: List[AgentVote], market_state: Dict,
                            tick: int):
        """Record each agent's directional prediction for later resolution."""
        prices = market_state.get('price_history', [])
        if not prices:
            return

        for v in votes:
            if abs(v.direction) < 0.05:
                continue  # Skip near-neutral predictions
            self._pending_predictions.append({
                'tick': tick,
                'agent_id': v.agent_id,
                'direction_sign': 1 if v.direction > 0 else -1,
                'price': prices[-1],
            })

    def _resolve_pending_predictions(self, market_state: Dict, tick: int):
        """Resolve pending predictions that are 20+ ticks old."""
        prices = market_state.get('price_history', [])
        if not prices:
            return

        current_price = prices[-1]
        still_pending = []

        for pred in self._pending_predictions:
            if tick - pred['tick'] >= 20:
                actual_return = current_price - pred['price']
                if abs(actual_return) < 1e-8:
                    continue  # Skip zero returns (uninformative)

                actual_sign = 1 if actual_return > 0 else -1
                agent_id = pred['agent_id']

                if agent_id not in self._agent_accuracy:
                    self._agent_accuracy[agent_id] = deque(maxlen=100)

                self._agent_accuracy[agent_id].append(
                    (pred['direction_sign'], actual_sign)
                )
            else:
                still_pending.append(pred)

        self._pending_predictions = still_pending

    def _get_agent_hit_rate(self, agent_id: str) -> Optional[float]:
        """Get rolling directional hit rate for an agent. None if insufficient data."""
        history = self._agent_accuracy.get(agent_id)
        if not history or len(history) < 10:
            return None
        correct = sum(1 for pred, actual in history if pred == actual)
        return correct / len(history)

    def _assign_accuracy_weights(self, votes: List[AgentVote], tick: int):
        """
        Weight agents by their rolling directional accuracy.
        Uses softmax to prevent any single agent from dominating.
        Falls back to PnL-based weighting for agents without sufficient history.
        """
        # Compute accuracy scores (or fallback to normalized PnL)
        scores = []
        pnls = [v.pnl for v in votes]
        pnl_range = max(max(pnls) - min(pnls), 1.0)
        min_pnl = min(pnls)

        for v in votes:
            hit_rate = self._get_agent_hit_rate(v.agent_id)
            if hit_rate is not None:
                # Accuracy score: center at 0.5, range [0, 1]
                scores.append(hit_rate)
            else:
                # Fallback: normalized PnL mapped to [0.3, 0.7]
                normalized = (v.pnl - min_pnl) / pnl_range
                scores.append(0.3 + normalized * 0.4)

        # Softmax with temperature
        temperature = 2.0
        exp_weights = [math.exp(s / temperature) for s in scores]
        total = sum(exp_weights)

        for v, w in zip(votes, exp_weights):
            v.weight = w / total

    # ═══════════════════════════════════════════════════════════════
    # H5: Anti-correlation inversion
    # ═══════════════════════════════════════════════════════════════

    ANTI_CORR_THRESHOLD = 0.40   # Below this hit rate = reliably wrong
    ANTI_CORR_MIN_SAMPLES = 30   # Need this many resolved predictions

    def _apply_anti_correlation(self, votes: List[AgentVote]):
        """
        Invert direction for agents with consistently below-chance accuracy.

        If an agent is right less than 40% of the time over 30+ predictions,
        their signal is inverted — a reliably wrong agent is useful as a
        contrarian indicator.
        """
        for v in votes:
            history = self._agent_accuracy.get(v.agent_id)
            if not history or len(history) < self.ANTI_CORR_MIN_SAMPLES:
                continue

            hit_rate = sum(1 for p, a in history if p == a) / len(history)
            if hit_rate < self.ANTI_CORR_THRESHOLD:
                v.direction *= -1.0
                # Confidence scaled by how wrong they are (more wrong = more confident inversion)
                wrongness = (0.5 - hit_rate) / 0.5  # 0 at 50%, 1 at 0%
                v.confidence = max(v.confidence, wrongness * 0.7)

    # ═══════════════════════════════════════════════════════════════
    # H6: Adaptive extremization alpha
    # ═══════════════════════════════════════════════════════════════

    def _extremize_adaptive(self, direction: float, agreement: float,
                            n_votes: int) -> float:
        """
        Adaptive extremization — push harder when agents agree,
        conserve when they disagree.

        Baron et al. (2014) showed optimal alpha depends on forecaster
        correlation. High agreement = low effective correlation = push harder.
        Low agreement = high noise = conserve.
        """
        if abs(direction) < 0.01:
            return 0.0

        # Adaptive alpha: 1.1 (split) to 2.2 (unanimous)
        # Linear interpolation based on agreement
        alpha_min = 1.1   # When agreement < 0.3 (split)
        alpha_max = 2.2   # When agreement > 0.9 (unanimous)

        # Clamp agreement to [0.3, 0.9] range for interpolation
        t = max(0.0, min(1.0, (agreement - 0.3) / 0.6))
        alpha = alpha_min + t * (alpha_max - alpha_min)

        # Scale slightly by forecaster count (more forecasters = more extremize)
        if n_votes >= 8:
            alpha *= 1.05
        elif n_votes <= 4:
            alpha *= 0.95

        sign = 1.0 if direction > 0 else -1.0
        magnitude = abs(direction)
        extremized = magnitude ** (1.0 / alpha)

        return sign * min(1.0, extremized)

    # ═══════════════════════════════════════════════════════════════
    # H7: Conviction matching — penalize signal/inventory mismatch
    # ═══════════════════════════════════════════════════════════════

    def _apply_conviction_match(self, votes: List[AgentVote], agents: list):
        """
        Agents whose directional signal contradicts their inventory position
        have their confidence reduced. A bullish agent with short inventory
        is hedging or wrong — either way, less conviction.
        """
        agent_map = {a.agent_id: a for a in agents}
        for v in votes:
            agent = agent_map.get(v.agent_id)
            if not agent or abs(v.direction) < 0.1:
                continue
            inv = agent.state.inventory
            if abs(inv) < 5:
                continue  # No meaningful position
            # Signal and inventory agree = full confidence
            # Signal and inventory disagree = reduce confidence by 40%
            signal_long = v.direction > 0
            position_long = inv > 0
            if signal_long != position_long:
                v.confidence *= 0.6

    # ═══════════════════════════════════════════════════════════════
    # H8: Consensus momentum — boost when agreement is increasing
    # ═══════════════════════════════════════════════════════════════

    def _apply_consensus_momentum(self, confidence: float, agreement: float,
                                  direction: float) -> float:
        """
        When agreement is rapidly increasing and direction is consistent,
        the crowd is converging on information — boost confidence.
        When agreement is falling, agents are losing conviction — reduce.
        """
        agreement_delta = agreement - self._prev_agreement
        direction_consistent = (direction * self._prev_direction) > 0

        if agreement_delta > 0.05 and direction_consistent:
            # Agreement increasing + same direction = information convergence
            boost = min(0.15, agreement_delta * 0.5)
            confidence = min(1.0, confidence + boost)
        elif agreement_delta < -0.1:
            # Agreement falling = uncertainty rising
            penalty = min(0.1, abs(agreement_delta) * 0.3)
            confidence = max(0.0, confidence - penalty)

        return confidence

    # ═══════════════════════════════════════════════════════════════
    # H9: VPIN gating — suppress confidence in toxic flow
    # ═══════════════════════════════════════════════════════════════

    def _apply_vpin_gating(self, confidence: float, market_state: Dict) -> float:
        """
        In high-VPIN environments, informed traders dominate flow and
        consensus becomes unreliable. Reduce confidence proportionally.
        Easley et al. (2012): VPIN > 0.6 = 4x higher adverse price moves.
        """
        vpin = market_state.get('vpin', 0.0)
        if vpin > 0.7:
            confidence *= 0.5   # Severe toxicity
        elif vpin > 0.6:
            confidence *= 0.7   # Elevated toxicity
        elif vpin > 0.5:
            confidence *= 0.85  # Mild toxicity
        return confidence

    # ═══════════════════════════════════════════════════════════════
    # H11: Drawdown conservatism — reduce extremization in crashes
    # ═══════════════════════════════════════════════════════════════

    def _extremize_drawdown(self, direction: float, market_state: Dict) -> float:
        """
        During price drawdowns, use lower extremization alpha.
        Price cascades are self-reinforcing — conservative predictions
        outperform aggressive ones during stress.
        """
        if abs(direction) < 0.01:
            return 0.0

        prices = market_state.get('price_history', [])
        alpha = self.EXTREMIZATION_ALPHA  # default 1.5

        if len(prices) >= 20:
            peak = max(prices[-20:])
            current = prices[-1]
            drawdown_pct = (peak - current) / peak if peak > 0 else 0

            if drawdown_pct > 0.05:
                alpha = 1.1  # Heavy drawdown — very conservative
            elif drawdown_pct > 0.03:
                alpha = 1.2  # Moderate drawdown
            elif drawdown_pct > 0.01:
                alpha = 1.35  # Mild drawdown

        sign = 1.0 if direction > 0 else -1.0
        magnitude = abs(direction)
        extremized = magnitude ** (1.0 / alpha)
        return sign * min(1.0, extremized)

    # ═══════════════════════════════════════════════════════════════
    # H12: Traded confidence — weight by actual trading activity
    # ═══════════════════════════════════════════════════════════════

    def _apply_traded_confidence(self, votes: List[AgentVote], agents: list):
        """
        Agents who actually traded (not just signaled) have higher conviction.
        Actions speak louder than words — an agent putting capital to work
        on its signal is more informative than one just observing.
        """
        agent_map = {a.agent_id: a for a in agents}
        for v in votes:
            agent = agent_map.get(v.agent_id)
            if not agent:
                continue
            n_trades = agent.state.n_trades
            if n_trades > 10:
                v.confidence = min(1.0, v.confidence * 1.3)
            elif n_trades > 3:
                v.confidence = min(1.0, v.confidence * 1.1)
            elif n_trades == 0:
                v.confidence *= 0.7  # Never traded = low conviction

    # ═══════════════════════════════════════════════════════════════
    # H13: Microprice divergence filter
    # ═══════════════════════════════════════════════════════════════

    def _apply_microprice_filter(self, confidence: float, direction: float,
                                 market_state: Dict) -> float:
        """
        If consensus direction disagrees with microprice-vs-mid signal,
        reduce confidence. Microprice (Gatheral 2012) is a more accurate
        fair value than the midpoint — disagreement indicates noise.
        """
        mid = market_state.get('mid_price', 0)
        microprice = market_state.get('microprice', 0)
        if mid <= 0 or microprice <= 0:
            return confidence

        micro_divergence = (microprice - mid) / mid
        # Microprice above mid = bullish fair value signal
        microprice_bullish = micro_divergence > 0.0001
        consensus_bullish = direction > 0.05

        if abs(direction) > 0.05 and abs(micro_divergence) > 0.0001:
            if microprice_bullish != consensus_bullish:
                # Disagree — reduce confidence
                confidence *= 0.7
            else:
                # Agree — slight boost
                confidence = min(1.0, confidence * 1.1)

        return confidence

    # ═══════════════════════════════════════════════════════════════
    # H14: Median voting (Condorcet)
    # ═══════════════════════════════════════════════════════════════

    def _median_direction(self, votes: List[AgentVote]) -> float:
        """
        Use weighted median direction instead of weighted mean.
        More robust to outliers (one agent with extreme signal).
        Condorcet Jury Theorem suggests majority-based aggregation
        outperforms averaging when individual accuracy > 50%.
        """
        if not votes:
            return 0.0

        # Sort by direction, find weighted median
        sorted_votes = sorted(votes, key=lambda v: v.direction)
        total_weight = sum(v.weight * v.confidence for v in sorted_votes)
        if total_weight < 0.001:
            return 0.0

        cumulative = 0.0
        for v in sorted_votes:
            cumulative += v.weight * v.confidence
            if cumulative >= total_weight / 2:
                return v.direction

        return sorted_votes[-1].direction

    # H15-H18 (Arena VIX) — ALL REJECTED on real data validation.
    # Removed: _apply_arena_vix method and ArenaVIX model.
    # See tests/test_arena_vix_integration.py for evidence.

    # ═══════════════════════════════════════════════════════════════
    # Diagnostics
    # ═══════════════════════════════════════════════════════════════

    def get_agent_accuracies(self) -> Dict[str, Dict]:
        """Return per-agent accuracy stats for diagnostics."""
        results = {}
        for agent_id, history in self._agent_accuracy.items():
            if not history:
                continue
            n = len(history)
            correct = sum(1 for p, a in history if p == a)
            results[agent_id] = {
                'samples': n,
                'hit_rate': round(correct / n, 3) if n > 0 else 0,
                'inverted': n >= self.ANTI_CORR_MIN_SAMPLES and (correct / n) < self.ANTI_CORR_THRESHOLD,
            }
        return results

    def get_active_flags(self) -> Dict[str, bool]:
        """Return which improvements are active."""
        return {
            'H1_exclude_noise': self.exclude_noise,
            'H2_fix_brier': self.fix_brier,
            'H3_regime_weighting': self.regime_weighting,
            'H4_accuracy_weighting': self.accuracy_weighting,
            'H5_anti_correlation': self.anti_correlation,
            'H6_adaptive_alpha': self.adaptive_alpha,
        }
