"""
Strategy Evaluator — runs all installed blueprints in parallel on every tick.

When a user installs blueprints from The Forge, this evaluator scores
each one against the same live market data and reports:
- Which strategies are firing right now
- What each would signal (bullish/bearish/neutral + score)
- Which ones agree (strategy confluence)
- What a strategy "would have done" historically

Designed to be cheap — reuses the same metric objects, just applies
different weight vectors. One SignalScorer.compute() per strategy per tick.
"""

from typing import Dict, List, Optional
from dataclasses import dataclass


@dataclass
class StrategySignal:
    """Result of running one strategy against current metrics."""
    name: str
    ticker: str
    score: float          # 0-10
    direction: str        # BULLISH / BEARISH / NEUTRAL
    confidence: str       # HIGH / MEDIUM / LOW
    weights: Dict[str, float]
    top_driver: str       # which signal is pushing this strategy
    top_driver_value: str


@dataclass
class EvaluatorResult:
    """Combined result from all strategies on one tick."""
    strategies: List[StrategySignal]
    agreement: str        # ALL_BULLISH / ALL_BEARISH / MIXED / NEUTRAL
    firing_count: int     # how many have strong signals (score >= 7 or <= 3)
    best_strategy: Optional[str]  # name of highest-conviction strategy
    narrative: str        # plain English summary


class StrategyEvaluator:
    """Evaluates multiple installed blueprints against the same tick data.

    Instantiate once per session with user_id and symbol.
    Call evaluate(metrics) on each tick — it's cheap (just weight multiplication).
    """

    def __init__(self, user_id: int, symbol: str, scorer_class=None):
        self._user_id = user_id
        self._symbol = symbol.upper()
        self._strategies: Dict[str, object] = {}  # SignalScorer instances
        self._strategy_meta: Dict[str, dict] = {}
        # Accept pre-imported SignalScorer class to avoid triggering heavy __init__.py chain
        self._scorer_class = scorer_class
        self._load_strategies()

    def _load_strategies(self):
        """Load all installed blueprints for this user + symbol."""
        SignalScorer = self._scorer_class
        if SignalScorer is None:
            # Fallback: try import (may be slow if scipy.stats is hanging)
            try:
                from src.models.signal_score import SignalScorer as _SS
                SignalScorer = _SS
            except Exception:
                return  # Can't load without scorer

        # Load user's installed profiles
        try:
            from src.backtesting.optimized_weights import load_user_profile
            profile = load_user_profile(self._user_id, self._symbol)
            if profile and profile.get("weights"):
                scorer = SignalScorer(self._symbol)
                scorer.set_weights(profile["weights"])
                name = profile.get("source", "My Profile")
                if "forge_blueprint" in name:
                    name = f"Installed: {profile.get('installed_from', 'Forge')}"
                elif name == "auto_research":
                    name = "Auto-Research"
                else:
                    name = "My Profile"
                self._strategies[name] = scorer
                self._strategy_meta[name] = profile
        except Exception:
            pass

        # Load the Forge blueprints for this symbol (top 5 by installs)
        try:
            from src.forge import browse
            blueprints = browse(ticker=self._symbol, sort="installs", limit=5)
            for bp in blueprints:
                if bp.get("publisher_name") == "Raven Research" or bp.get("publisher_id", 0) < 0:
                    label = bp.get("description", "")[:40] or f"{self._symbol} Blueprint"
                else:
                    label = f"{bp['publisher_name']}'s {self._symbol}"

                # Don't duplicate user's own profile
                if label in self._strategies:
                    continue

                scorer = SignalScorer(self._symbol)
                # Reconstruct weights from top_weights
                weights = {}
                for tw in bp.get("top_weights", []):
                    weights[tw["signal"]] = tw["weight"]
                if weights:
                    scorer.set_weights(weights)
                    self._strategies[label] = scorer
                    self._strategy_meta[label] = bp
        except Exception:
            pass

        # Always include the default balanced strategy as baseline
        if "Default" not in self._strategies and SignalScorer is not None:
            self._strategies["Default"] = SignalScorer(self._symbol)
            self._strategy_meta["Default"] = {"description": "Balanced default weights"}

    @property
    def strategy_count(self) -> int:
        return len(self._strategies)

    @property
    def strategy_names(self) -> List[str]:
        return list(self._strategies.keys())

    def evaluate(self, metrics: dict) -> EvaluatorResult:
        """Run all strategies against the current tick metrics.

        Args:
            metrics: The same metrics dict passed to SignalScorer.compute()

        Returns:
            EvaluatorResult with per-strategy signals and agreement summary.
        """
        signals: List[StrategySignal] = []

        for name, scorer in self._strategies.items():
            result = scorer.compute(metrics)

            # Find the top driver
            top_driver = ""
            top_driver_value = ""
            if result.breakdown:
                best = max(result.breakdown, key=lambda c: abs(c.score))
                top_driver = best.name
                top_driver_value = best.explanation

            signals.append(StrategySignal(
                name=name,
                ticker=self._symbol,
                score=result.score,
                direction=result.direction,
                confidence=result.confidence,
                weights=dict(scorer.WEIGHTS),
                top_driver=top_driver,
                top_driver_value=top_driver_value,
            ))

        # Agreement analysis
        bullish = [s for s in signals if s.score >= 7]
        bearish = [s for s in signals if s.score <= 3]
        firing = bullish + bearish

        if len(bullish) == len(signals) and len(signals) > 0:
            agreement = "ALL_BULLISH"
        elif len(bearish) == len(signals) and len(signals) > 0:
            agreement = "ALL_BEARISH"
        elif len(bullish) > 0 and len(bearish) > 0:
            agreement = "SPLIT"
        elif len(firing) > 0:
            agreement = "LEANING"
        else:
            agreement = "NEUTRAL"

        # Best strategy = highest conviction (furthest from 5)
        best = None
        if signals:
            best_sig = max(signals, key=lambda s: abs(s.score - 5))
            if abs(best_sig.score - 5) >= 2:
                best = best_sig.name

        # Narrative
        narrative = self._build_narrative(signals, agreement, firing, best)

        return EvaluatorResult(
            strategies=signals,
            agreement=agreement,
            firing_count=len(firing),
            best_strategy=best,
            narrative=narrative,
        )

    def _build_narrative(self, signals, agreement, firing, best):
        if not signals:
            return "No strategies loaded."

        total = len(signals)
        firing_count = len(firing)

        if agreement == "ALL_BULLISH":
            return f"All {total} strategies agree: bullish. High conviction setup."
        if agreement == "ALL_BEARISH":
            return f"All {total} strategies agree: bearish. High conviction setup."
        if agreement == "SPLIT":
            bull_names = [s.name for s in firing if s.score >= 7]
            bear_names = [s.name for s in firing if s.score <= 3]
            return (
                f"Strategies disagree — {', '.join(bull_names)} say bullish, "
                f"{', '.join(bear_names)} say bearish. Wait for alignment."
            )
        if firing_count > 0:
            names = [f"{s.name} ({s.direction.lower()} {s.score:.1f})" for s in firing]
            return f"{firing_count} of {total} strategies firing: {', '.join(names)}."
        return f"All {total} strategies neutral — no strong signals."

    def to_dict(self, result: EvaluatorResult) -> dict:
        """Serialize for WebSocket/API delivery."""
        return {
            "strategies": [
                {
                    "name": s.name,
                    "score": round(s.score, 1),
                    "direction": s.direction,
                    "confidence": s.confidence,
                    "top_driver": s.top_driver,
                    "top_driver_detail": s.top_driver_value,
                }
                for s in result.strategies
            ],
            "agreement": result.agreement,
            "firing_count": result.firing_count,
            "best_strategy": result.best_strategy,
            "narrative": result.narrative,
        }
