"""
Avellaneda-Stoikov Market Maker (2008)

The core quoting engine. Quotes bid and ask around an
inventory-adjusted "reservation price" — NOT the market mid.

Reservation price:
    r_t = s_t - q · γ · σ² · (T - t)

    When long (q > 0): r < s → shade price DOWN to attract sells
    When short (q < 0): r > s → shade price UP to attract buys

Optimal spread:
    δ_bid = r - s + (1/γ)·ln(1 + γ/κ)
    δ_ask = s - r + (1/γ)·ln(1 + γ/κ)

where:
    γ = risk aversion (higher → wider spread, faster inventory unload)
    σ = price volatility
    κ = intensity of incoming executions (from Hawkes)
    T = session horizon

For equities: σ comes from realized vol or implied vol for options.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple, Optional


@dataclass
class Fill:
    """A completed trade (our quote got hit)."""
    timestamp: float
    side: str       # "BUY" or "SELL"
    price: float
    size: float
    inventory_after: float
    pnl_after: float


@dataclass
class MMState:
    """Complete market maker state at any point in time."""
    mid_price: float = 100.0
    bid: float = 99.99
    ask: float = 100.01
    reservation_price: float = 100.0
    inventory: float = 0.0      # shares (+ = long, - = short)
    cash: float = 0.0
    session_pnl: float = 0.0
    max_drawdown: float = 0.0
    peak_pnl: float = 0.0
    n_fills: int = 0
    quotes_pulled: bool = False  # VPIN circuit breaker active
    spread: float = 0.02
    fills: List[Fill] = field(default_factory=list)
    pnl_history: List[float] = field(default_factory=list)


class AvellanedaStoikovMM:
    """
    Market maker using the Avellaneda-Stoikov model.
    Adapted for equity markets with VPIN circuit breaker integration.
    """

    def __init__(
        self,
        gamma: float = 0.01,       # risk aversion
        kappa: float = 1.5,        # execution intensity
        sigma: float = 0.02,       # price volatility (per period)
        T_horizon: float = 390.0,  # trading session length (6.5hrs in minutes)
        max_inventory: int = 500,  # hard limit in shares
        min_spread: float = 0.01,  # minimum spread (1 cent for equities)
    ):
        self.gamma = gamma
        self.kappa = kappa
        self.sigma = sigma
        self.T = T_horizon
        self.max_inventory = max_inventory
        self.min_spread = min_spread
        self.state = MMState()

    def reservation_price(
        self, mid: float, inventory: float, time_remaining: float
    ) -> float:
        """
        Inventory-adjusted fair price.
        Large long → shade down. Large short → shade up.
        """
        return mid - inventory * self.gamma * self.sigma ** 2 * time_remaining

    def optimal_half_spread(self, time_remaining: float) -> float:
        """Optimal half-spread from the A-S model."""
        base = self.gamma * self.sigma ** 2 * time_remaining
        execution = (1.0 / self.gamma) * np.log(1 + self.gamma / self.kappa)
        return max(base + execution, self.min_spread / 2)

    def quote(
        self,
        mid: float,
        time_remaining: float,
        vpin_multiplier: float = 1.0,
    ) -> Tuple[float, float]:
        """
        Compute bid and ask quotes.

        Args:
            mid: current market mid-price
            time_remaining: time left in session
            vpin_multiplier: spread multiplier from VPIN (1.0 = normal)

        Returns:
            (bid, ask) tuple
        """
        # VPIN circuit breaker — pull quotes entirely
        if vpin_multiplier == float('inf'):
            self.state.quotes_pulled = True
            self.state.bid = 0.0
            self.state.ask = float('inf')
            return (0.0, float('inf'))

        self.state.quotes_pulled = False

        r = self.reservation_price(mid, self.state.inventory, time_remaining)
        half_spread = self.optimal_half_spread(time_remaining) * vpin_multiplier

        bid = r - half_spread
        ask = r + half_spread

        # Floor/ceiling
        bid = max(bid, 0.01)
        ask = max(ask, bid + self.min_spread)

        # Inventory blowup protection: aggressive unloading near limits
        # When too long, lower ask toward mid to attract sellers faster.
        # When too short, raise bid toward mid to attract buyers faster.
        # Never cross mid — that's giving away edge.
        inv_ratio = abs(self.state.inventory) / self.max_inventory
        if inv_ratio > 0.8:
            urgency = (inv_ratio - 0.8) / 0.2  # 0→1 as ratio goes 0.8→1.0
            if self.state.inventory > 0:
                # Too long — lower ask to attract buyers (tighten sell side)
                aggressive_ask = mid + self.min_spread * (1 - urgency * 0.8)
                ask = min(ask, aggressive_ask)
                ask = max(ask, mid + self.min_spread * 0.1)  # never below mid
            else:
                # Too short — raise bid to attract sellers (tighten buy side)
                aggressive_bid = mid - self.min_spread * (1 - urgency * 0.8)
                bid = max(bid, aggressive_bid)
                bid = min(bid, mid - self.min_spread * 0.1)  # never above mid
            ask = max(ask, bid + self.min_spread)

        self.state.mid_price = mid
        self.state.bid = bid
        self.state.ask = ask
        self.state.reservation_price = r
        self.state.spread = ask - bid

        return (bid, ask)

    def fill_bid(self, price: float, size: float, timestamp: float = 0.0):
        """Our bid was hit — we BOUGHT shares."""
        self.state.inventory += size
        self.state.cash -= price * size
        self._record_fill("BUY", price, size, timestamp)

    def fill_ask(self, price: float, size: float, timestamp: float = 0.0):
        """Our ask was lifted — we SOLD shares."""
        self.state.inventory -= size
        self.state.cash += price * size
        self._record_fill("SELL", price, size, timestamp)

    def mark_to_market(self, mid: float) -> float:
        """Current P&L: cash + inventory value at mid."""
        pnl = self.state.cash + self.state.inventory * mid
        self.state.session_pnl = pnl

        # Track drawdown
        if pnl > self.state.peak_pnl:
            self.state.peak_pnl = pnl
        dd = self.state.peak_pnl - pnl
        if dd > self.state.max_drawdown:
            self.state.max_drawdown = dd

        self.state.pnl_history.append(pnl)
        return pnl

    def _record_fill(self, side: str, price: float, size: float, timestamp: float):
        pnl = self.state.cash + self.state.inventory * self.state.mid_price
        fill = Fill(
            timestamp=timestamp,
            side=side,
            price=price,
            size=size,
            inventory_after=self.state.inventory,
            pnl_after=pnl,
        )
        self.state.fills.append(fill)
        self.state.n_fills += 1

    def reset(self):
        """Reset state for a new session."""
        self.state = MMState()

    def update_params(
        self,
        kappa: Optional[float] = None,
        sigma: Optional[float] = None,
    ):
        """Live-update parameters from Hawkes/vol estimation."""
        if kappa is not None:
            self.kappa = kappa
        if sigma is not None:
            self.sigma = sigma
