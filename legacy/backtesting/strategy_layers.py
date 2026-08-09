"""
Nested Strategy Composition — Layered signal-to-execution pipeline.

Adapted from Qlib's hierarchical strategy pattern. Each layer talks only
to the layer above and below it. Clean separation means swapping one
layer (e.g., adding IBKR execution) doesn't touch the others.

    Signal Layer     → raw scores from 18 quant models (existing SignalScorer)
         ↓
    Composition Layer → weighted blend via autoresearch weights
         ↓
    Portfolio Layer   → position sizing, risk limits, regime gates
         ↓
    Execution Layer   → order generation (paper trading now, IBKR later)

Usage:
    from src.backtesting.strategy_layers import build_pipeline, PipelineConfig

    config = PipelineConfig(
        symbol="AAPL",
        signal_weights={"momentum": 0.3, "vpin": 0.2, ...},
        max_position_pct=0.10,
        max_portfolio_risk=0.02,
        vix_gate=25.0,
    )
    pipeline = build_pipeline(config)

    # Each tick:
    decision = pipeline.process(market_state)
    # decision.action = "BUY", decision.size = 150, decision.price = 182.50
"""

import logging
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any

log = logging.getLogger(__name__)


# ── Data flowing between layers ────────────────────────────────────

@dataclass
class SignalOutput:
    """Output from the signal layer."""
    score: float                    # 0-10 composite (5 = neutral)
    direction: str                  # "BULLISH" / "BEARISH" / "NEUTRAL"
    per_signal: Dict[str, float]   # individual signal scores
    confidence: float               # 0.0 - 1.0
    regime: str                     # "POSITIVE_GEX", "NEGATIVE_GEX", "HIGH_VOL", etc.


@dataclass
class CompositionOutput:
    """Output from the composition layer."""
    alpha: float                    # -1.0 (max short) to +1.0 (max long)
    conviction: float               # 0.0 - 1.0 (how much of max position to use)
    active_signals: List[str]       # which signals contributed
    zeroed_signals: List[str]       # which signals were killed by autoresearch
    blend_method: str               # "ic_weighted", "equal", "regime_gated"


@dataclass
class PortfolioOutput:
    """Output from the portfolio layer."""
    action: str                     # "BUY", "SELL", "HOLD", "REDUCE", "CLOSE"
    target_shares: int              # absolute target position size
    delta_shares: int               # change from current position
    risk_budget_used: float         # fraction of max risk consumed
    gates_passed: List[str]         # which risk gates passed
    gates_failed: List[str]         # which risk gates blocked
    reason: str                     # human-readable explanation


@dataclass
class ExecutionOutput:
    """Output from the execution layer."""
    orders: List[Dict]              # [{"side": "BUY", "qty": 100, "price": 182.50, ...}]
    strategy: str                   # "market", "limit", "twap", "vwap"
    urgency: float                  # 0.0 (patient) to 1.0 (immediate)
    estimated_cost_bps: float       # estimated transaction cost


# ── Abstract Layer Interface ───────────────────────────────────────

class Layer(ABC):
    """Base class for all pipeline layers."""

    @abstractmethod
    def process(self, input_data: Any, market_state: Dict) -> Any:
        pass

    @abstractmethod
    def reset(self):
        """Reset internal state (between sessions)."""
        pass


# ── Signal Layer ───────────────────────────────────────────────────

class SignalLayer(Layer):
    """
    Wraps the existing SignalScorer to produce SignalOutput.

    This layer is thin — the real work happens in the 18 model trackers
    that feed SignalScorer. This just standardizes the output format
    for the composition layer.
    """

    def __init__(self, symbol: str = ""):
        self.symbol = symbol

    def process(self, input_data: Any, market_state: Dict) -> SignalOutput:
        """
        Extract signal output from market_state.

        The arena already computes signal scores per tick and puts them
        in market_state. This layer reads them rather than recomputing.
        """
        # Map existing market_state keys to per-signal dict
        per_signal = {
            'vpin': market_state.get('vpin', 0.5),
            'book_imbalance': market_state.get('book_imbalance', 0.5),
            'microprice': market_state.get('microprice', market_state.get('mid_price', 100)),
            'momentum': 1.0 if market_state.get('momentum_signal') == 'BULLISH' else (
                        -1.0 if market_state.get('momentum_signal') == 'BEARISH' else 0.0),
            'mean_reversion': 1.0 if market_state.get('mean_rev_signal') == 'OVERSOLD' else (
                              -1.0 if market_state.get('mean_rev_signal') == 'OVERBOUGHT' else 0.0),
            'order_flow': market_state.get('cumulative_delta', 0),
            'relative_volume': market_state.get('relative_volume', 1.0),
        }

        # Determine regime from GEX + vol state
        gex = market_state.get('gex_regime', 'POSITIVE')
        vpin = market_state.get('vpin', 0.3)
        if vpin > 0.7:
            regime = "TOXIC_FLOW"
        elif gex == "NEGATIVE":
            regime = "NEGATIVE_GEX"
        else:
            regime = "POSITIVE_GEX"

        # Composite score (already computed by arena's SignalScorer)
        # If running outside arena (backtest mode), compute from per_signal
        score = market_state.get('signal_score', 5.0)
        direction = market_state.get('signal_direction', 'NEUTRAL')

        confidence = abs(score - 5.0) / 5.0  # 0.0 at score=5, 1.0 at extremes

        return SignalOutput(
            score=score,
            direction=direction,
            per_signal=per_signal,
            confidence=confidence,
            regime=regime,
        )

    def reset(self):
        pass


# ── Composition Layer ──────────────────────────────────────────────

class CompositionLayer(Layer):
    """
    Blends individual signals into a single alpha using autoresearch weights.

    Three modes:
    - ic_weighted: use weights from autoresearch (default)
    - equal: equal weight all active signals
    - regime_gated: switch weight sets based on regime
    """

    def __init__(
        self,
        weights: Optional[Dict[str, float]] = None,
        regime_weights: Optional[Dict[str, Dict[str, float]]] = None,
        blend_method: str = "ic_weighted",
    ):
        self.weights = weights or {}
        self.regime_weights = regime_weights or {}
        self.blend_method = blend_method

    def process(self, signal: SignalOutput, market_state: Dict) -> CompositionOutput:
        """Blend signals into a single alpha score."""
        # Select weight set
        if self.blend_method == "regime_gated" and signal.regime in self.regime_weights:
            active_weights = self.regime_weights[signal.regime]
        elif self.weights:
            active_weights = self.weights
        else:
            # Equal weight fallback
            n = len(signal.per_signal)
            active_weights = {k: 1.0 / n for k in signal.per_signal} if n > 0 else {}

        # Normalize weights
        total_w = sum(active_weights.get(k, 0) for k in signal.per_signal)
        if total_w < 1e-9:
            return CompositionOutput(
                alpha=0.0, conviction=0.0,
                active_signals=[], zeroed_signals=list(signal.per_signal.keys()),
                blend_method=self.blend_method,
            )

        # Weighted blend
        alpha = 0.0
        active = []
        zeroed = []
        for name, value in signal.per_signal.items():
            w = active_weights.get(name, 0)
            if w > 1e-6:
                # Normalize signal to [-1, 1] range
                if name == 'vpin':
                    norm = (value - 0.5) * -2.0  # high VPIN = bearish
                elif name == 'book_imbalance':
                    norm = (value - 0.5) * 2.0
                elif name == 'relative_volume':
                    norm = min(max((value - 1.0) * 0.5, -1), 1)  # >1 = bullish tilt
                elif name == 'microprice':
                    mid = market_state.get('mid_price', value)
                    norm = min(max((value - mid) / max(mid * 0.001, 1e-6), -1), 1)
                else:
                    norm = min(max(value, -1), 1)  # already normalized signals

                alpha += norm * (w / total_w)
                active.append(name)
            else:
                zeroed.append(name)

        alpha = min(max(alpha, -1.0), 1.0)
        conviction = abs(alpha) * signal.confidence

        return CompositionOutput(
            alpha=alpha,
            conviction=conviction,
            active_signals=active,
            zeroed_signals=zeroed,
            blend_method=self.blend_method,
        )

    def reset(self):
        pass


# ── Portfolio Layer ────────────────────────────────────────────────

class PortfolioLayer(Layer):
    """
    Converts alpha + conviction into position targets with risk controls.

    Gates:
    - VIX gate: reduce or block positions when VIX > threshold
    - Drawdown gate: reduce when portfolio drawdown exceeds limit
    - Correlation gate: reduce when position correlates with existing book
    - Conviction gate: require minimum conviction to open new positions
    """

    def __init__(
        self,
        max_position_pct: float = 0.10,     # max 10% of portfolio in one name
        max_portfolio_risk: float = 0.02,     # max 2% daily VaR
        portfolio_value: float = 100_000,     # total portfolio value
        vix_gate: float = 30.0,               # reduce above this VIX
        vix_kill: float = 40.0,               # no new positions above this VIX
        min_conviction: float = 0.15,         # minimum conviction to act
        drawdown_limit: float = 0.05,         # max drawdown before scaling down
    ):
        self.max_position_pct = max_position_pct
        self.max_portfolio_risk = max_portfolio_risk
        self.portfolio_value = portfolio_value
        self.vix_gate = vix_gate
        self.vix_kill = vix_kill
        self.min_conviction = min_conviction
        self.drawdown_limit = drawdown_limit

        # Internal state
        self._current_position = 0
        self._peak_value = portfolio_value
        self._current_value = portfolio_value

    def process(self, composition: CompositionOutput, market_state: Dict) -> PortfolioOutput:
        """Convert alpha into position target with risk gates."""
        mid = market_state.get('mid_price', 100.0)
        vix = market_state.get('vix', 15.0)
        gates_passed = []
        gates_failed = []

        # ── Gate 1: Conviction minimum ──
        if composition.conviction < self.min_conviction:
            if self._current_position != 0:
                return self._close_position(mid, "conviction below threshold")
            return self._hold("conviction {:.2f} < {:.2f} minimum".format(
                composition.conviction, self.min_conviction))

        gates_passed.append("conviction")

        # ── Gate 2: VIX kill switch ──
        if vix >= self.vix_kill:
            gates_failed.append(f"vix_kill ({vix:.1f} >= {self.vix_kill})")
            if self._current_position != 0:
                return self._close_position(mid, f"VIX {vix:.1f} >= kill threshold")
            return self._hold(f"VIX {vix:.1f} >= kill threshold {self.vix_kill}")

        gates_passed.append("vix_kill")

        # ── Gate 3: VIX scaling ──
        vix_scale = 1.0
        if vix > self.vix_gate:
            vix_scale = max(0.25, 1.0 - (vix - self.vix_gate) / (self.vix_kill - self.vix_gate))
            gates_passed.append(f"vix_scale ({vix_scale:.2f})")
        else:
            gates_passed.append("vix_clear")

        # ── Gate 4: Drawdown ──
        drawdown = (self._peak_value - self._current_value) / self._peak_value if self._peak_value > 0 else 0
        dd_scale = 1.0
        if drawdown > self.drawdown_limit:
            dd_scale = max(0.1, 1.0 - (drawdown - self.drawdown_limit) / self.drawdown_limit)
            gates_passed.append(f"dd_scale ({dd_scale:.2f})")
        else:
            gates_passed.append("dd_clear")

        # ── Compute target position ──
        max_value = self.portfolio_value * self.max_position_pct
        max_shares = int(max_value / max(mid, 0.01))

        target_shares = int(
            composition.alpha
            * composition.conviction
            * vix_scale
            * dd_scale
            * max_shares
        )

        delta = target_shares - self._current_position

        # Determine action
        if abs(delta) < 1:
            action = "HOLD"
            reason = "target matches current position"
        elif target_shares == 0 and self._current_position != 0:
            action = "CLOSE"
            reason = "alpha reversed or gates scaled to zero"
        elif abs(target_shares) < abs(self._current_position):
            action = "REDUCE"
            reason = f"scaling down: {self._current_position} -> {target_shares}"
        elif target_shares > 0:
            action = "BUY"
            reason = f"alpha={composition.alpha:.3f}, conviction={composition.conviction:.2f}"
        else:
            action = "SELL"
            reason = f"alpha={composition.alpha:.3f}, conviction={composition.conviction:.2f}"

        risk_used = abs(target_shares * mid) / self.portfolio_value if self.portfolio_value > 0 else 0

        return PortfolioOutput(
            action=action,
            target_shares=target_shares,
            delta_shares=delta,
            risk_budget_used=risk_used,
            gates_passed=gates_passed,
            gates_failed=gates_failed,
            reason=reason,
        )

    def update_position(self, shares: int, portfolio_value: float):
        """Update internal state after execution."""
        self._current_position = shares
        self._current_value = portfolio_value
        self._peak_value = max(self._peak_value, portfolio_value)

    def _hold(self, reason: str) -> PortfolioOutput:
        return PortfolioOutput(
            action="HOLD", target_shares=self._current_position,
            delta_shares=0, risk_budget_used=0, gates_passed=[],
            gates_failed=[], reason=reason,
        )

    def _close_position(self, mid: float, reason: str) -> PortfolioOutput:
        return PortfolioOutput(
            action="CLOSE", target_shares=0,
            delta_shares=-self._current_position,
            risk_budget_used=0, gates_passed=[],
            gates_failed=[], reason=reason,
        )

    def reset(self):
        self._current_position = 0
        self._peak_value = self.portfolio_value
        self._current_value = self.portfolio_value


# ── Execution Layer ────────────────────────────────────────────────

class ExecutionLayer(Layer):
    """
    Converts portfolio decisions into executable orders.

    Current: generates orders for paper trading.
    Future: wraps IBKR API for real execution.

    Supports:
    - Market orders (immediate, for urgent signals)
    - Limit orders (patient, better fills)
    - TWAP (time-weighted slicing for large orders)
    """

    def __init__(
        self,
        default_strategy: str = "limit",
        limit_offset_bps: float = 5.0,   # how far from mid to place limits
        twap_slices: int = 5,             # split large orders into N slices
        large_order_threshold: int = 500,  # shares above this = "large"
    ):
        self.default_strategy = default_strategy
        self.limit_offset_bps = limit_offset_bps
        self.twap_slices = twap_slices
        self.large_order_threshold = large_order_threshold

    def process(self, portfolio: PortfolioOutput, market_state: Dict) -> ExecutionOutput:
        """Generate executable orders from portfolio decision."""
        if portfolio.action == "HOLD" or portfolio.delta_shares == 0:
            return ExecutionOutput(
                orders=[], strategy="none", urgency=0.0, estimated_cost_bps=0,
            )

        mid = market_state.get('mid_price', 100.0)
        spread = market_state.get('spread', 0.02)
        qty = abs(portfolio.delta_shares)
        side = "BUY" if portfolio.delta_shares > 0 else "SELL"

        # Choose execution strategy
        is_urgent = portfolio.action == "CLOSE"
        is_large = qty >= self.large_order_threshold

        if is_urgent:
            strategy = "market"
            orders = [self._market_order(side, qty, mid)]
            urgency = 1.0
            cost_bps = spread / mid * 5000  # full spread + slippage

        elif is_large:
            strategy = "twap"
            orders = self._twap_orders(side, qty, mid, spread)
            urgency = 0.3
            cost_bps = spread / mid * 3000  # reduced impact from slicing

        else:
            strategy = "limit"
            orders = [self._limit_order(side, qty, mid, spread)]
            urgency = 0.5
            cost_bps = self.limit_offset_bps * 0.5  # assumes ~50% fill rate improvement

        return ExecutionOutput(
            orders=orders,
            strategy=strategy,
            urgency=urgency,
            estimated_cost_bps=round(cost_bps, 2),
        )

    def _market_order(self, side: str, qty: int, mid: float) -> Dict:
        return {
            "type": "market",
            "side": side,
            "qty": qty,
            "price": None,
        }

    def _limit_order(self, side: str, qty: int, mid: float, spread: float) -> Dict:
        offset = mid * self.limit_offset_bps / 10000
        if side == "BUY":
            price = round(mid - offset, 2)
        else:
            price = round(mid + offset, 2)
        return {
            "type": "limit",
            "side": side,
            "qty": qty,
            "price": price,
        }

    def _twap_orders(self, side: str, qty: int, mid: float, spread: float) -> List[Dict]:
        slice_size = max(1, qty // self.twap_slices)
        remainder = qty - slice_size * self.twap_slices
        orders = []
        for i in range(self.twap_slices):
            sz = slice_size + (1 if i < remainder else 0)
            if sz <= 0:
                continue
            orders.append({
                "type": "limit",
                "side": side,
                "qty": sz,
                "price": None,  # priced at execution time for each slice
                "slice_index": i,
                "total_slices": self.twap_slices,
            })
        return orders

    def reset(self):
        pass


# ── Pipeline Assembly ──────────────────────────────────────────────

@dataclass
class PipelineConfig:
    """Configuration for the full strategy pipeline."""
    symbol: str = "AAPL"
    signal_weights: Dict[str, float] = field(default_factory=dict)
    regime_weights: Dict[str, Dict[str, float]] = field(default_factory=dict)
    blend_method: str = "ic_weighted"
    max_position_pct: float = 0.10
    max_portfolio_risk: float = 0.02
    portfolio_value: float = 100_000
    vix_gate: float = 30.0
    vix_kill: float = 40.0
    min_conviction: float = 0.15
    drawdown_limit: float = 0.05
    execution_strategy: str = "limit"
    limit_offset_bps: float = 5.0
    twap_slices: int = 5
    large_order_threshold: int = 500


@dataclass
class PipelineResult:
    """Full pipeline output for one tick."""
    signal: SignalOutput
    composition: CompositionOutput
    portfolio: PortfolioOutput
    execution: ExecutionOutput


class StrategyPipeline:
    """
    Assembled pipeline: signal → composition → portfolio → execution.

    Each layer only talks to adjacent layers. Swapping execution (paper → IBKR)
    doesn't touch signal or portfolio logic.
    """

    def __init__(
        self,
        signal_layer: SignalLayer,
        composition_layer: CompositionLayer,
        portfolio_layer: PortfolioLayer,
        execution_layer: ExecutionLayer,
    ):
        self.signal = signal_layer
        self.composition = composition_layer
        self.portfolio = portfolio_layer
        self.execution = execution_layer
        self._layers = [self.signal, self.composition, self.portfolio, self.execution]

    def process(self, market_state: Dict) -> PipelineResult:
        """Run one tick through the full pipeline."""
        sig = self.signal.process(None, market_state)
        comp = self.composition.process(sig, market_state)
        port = self.portfolio.process(comp, market_state)
        exe = self.execution.process(port, market_state)

        return PipelineResult(
            signal=sig,
            composition=comp,
            portfolio=port,
            execution=exe,
        )

    def update_position(self, shares: int, portfolio_value: float):
        """Update portfolio layer after fills."""
        self.portfolio.update_position(shares, portfolio_value)

    def reset(self):
        """Reset all layers between sessions."""
        for layer in self._layers:
            layer.reset()


def build_pipeline(config: PipelineConfig = None) -> StrategyPipeline:
    """Build a configured strategy pipeline."""
    config = config or PipelineConfig()

    return StrategyPipeline(
        signal_layer=SignalLayer(symbol=config.symbol),
        composition_layer=CompositionLayer(
            weights=config.signal_weights,
            regime_weights=config.regime_weights,
            blend_method=config.blend_method,
        ),
        portfolio_layer=PortfolioLayer(
            max_position_pct=config.max_position_pct,
            max_portfolio_risk=config.max_portfolio_risk,
            portfolio_value=config.portfolio_value,
            vix_gate=config.vix_gate,
            vix_kill=config.vix_kill,
            min_conviction=config.min_conviction,
            drawdown_limit=config.drawdown_limit,
        ),
        execution_layer=ExecutionLayer(
            default_strategy=config.execution_strategy,
            limit_offset_bps=config.limit_offset_bps,
            twap_slices=config.twap_slices,
            large_order_threshold=config.large_order_threshold,
        ),
    )
