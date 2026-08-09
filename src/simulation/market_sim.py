"""
Market Simulation — Synthetic Price + Order Flow Generator

Generates realistic equity price movement and order flow:
- GBM (geometric Brownian motion) with mean-reversion for price
- Hawkes process for order arrival times
- Random trade sizes from exponential distribution
- Occasional "informed trader" events that spike VPIN
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional
from ..models.hawkes import HawkesProcess


@dataclass
class Trade:
    timestamp: float
    price: float
    size: float
    is_buy: bool
    is_informed: bool = False


@dataclass
class MarketTick:
    timestamp: float
    mid_price: float
    trades: List[Trade]
    volatility: float  # realized vol at this point


class MarketSimulator:
    """
    Generates synthetic equity market data.

    Price follows GBM with optional mean-reversion.
    Order flow follows a Hawkes process with buy/sell asymmetry.
    Periodically injects "informed trading" bursts to test VPIN.
    """

    def __init__(
        self,
        initial_price: float = 100.0,
        annual_vol: float = 0.25,       # 25% annual volatility
        mean_reversion: float = 0.001,  # pull toward initial price
        hawkes_mu: float = 2.0,         # ~2 trades/sec baseline
        hawkes_alpha: float = 0.8,
        hawkes_beta: float = 2.5,
        avg_trade_size: float = 100.0,  # shares
        informed_prob: float = 0.05,    # 5% chance of informed burst per tick
        informed_intensity: float = 5.0,  # how aggressive informed traders are
        seed: Optional[int] = None,
    ):
        self.initial_price = initial_price
        self.price = initial_price

        # Convert annual vol to per-tick vol (assume ~250 trading days, 390 min/day)
        # ~97,500 minutes/year → per-minute vol
        self.tick_vol = annual_vol / np.sqrt(250 * 390)
        self.mean_reversion = mean_reversion

        self.hawkes = HawkesProcess(mu=hawkes_mu, alpha=hawkes_alpha, beta=hawkes_beta)
        self.avg_trade_size = avg_trade_size
        self.informed_prob = informed_prob
        self.informed_intensity = informed_intensity

        self.rng = np.random.RandomState(seed)
        self.time = 0.0
        self.price_history: List[float] = [initial_price]
        self.vol_window: List[float] = []

    def tick(self, dt: float = 1.0) -> MarketTick:
        """
        Advance one time step and generate trades.

        Args:
            dt: time step in seconds

        Returns:
            MarketTick with price update and any trades
        """
        self.time += dt

        # Price evolution: GBM + mean reversion
        drift = self.mean_reversion * (self.initial_price - self.price)
        shock = self.rng.normal(0, self.tick_vol * self.price)
        self.price = max(self.price + drift + shock, 0.01)
        self.price_history.append(self.price)

        # Track realized vol
        if len(self.price_history) >= 2:
            ret = np.log(self.price_history[-1] / self.price_history[-2])
            self.vol_window.append(ret)
            if len(self.vol_window) > 100:
                self.vol_window.pop(0)

        realized_vol = np.std(self.vol_window) * np.sqrt(390) if len(self.vol_window) > 5 else self.tick_vol

        # Generate trades via Hawkes-like arrival
        # Simplified: use intensity to determine number of trades this tick
        n_trades = self.rng.poisson(self.hawkes.mu * dt)

        # Informed trading burst?
        is_informed_burst = self.rng.random() < self.informed_prob
        if is_informed_burst:
            n_trades += int(self.informed_intensity)

        trades = []
        for _ in range(n_trades):
            size = max(1, int(self.rng.exponential(self.avg_trade_size)))

            if is_informed_burst:
                # Informed traders are directional (70% one side)
                is_buy = self.rng.random() < 0.85
                is_informed = True
            else:
                # Normal flow: roughly balanced with slight buy bias
                is_buy = self.rng.random() < 0.52
                is_informed = False

            # Trade price: mid ± half-spread noise
            noise = self.rng.normal(0, 0.005) * self.price
            trade_price = self.price + (0.005 if is_buy else -0.005) + noise

            trades.append(Trade(
                timestamp=self.time,
                price=round(trade_price, 4),
                size=size,
                is_buy=is_buy,
                is_informed=is_informed,
            ))

        return MarketTick(
            timestamp=self.time,
            mid_price=round(self.price, 4),
            trades=trades,
            volatility=realized_vol,
        )

    def reset(self):
        self.price = self.initial_price
        self.time = 0.0
        self.price_history = [self.initial_price]
        self.vol_window = []
