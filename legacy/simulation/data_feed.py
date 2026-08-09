"""
Data Feed Abstraction

Currently wraps MarketSimulator for synthetic data.
Designed to be swapped out for real market data feeds later
(Alpaca, Polygon.io, IBKR WebSocket, etc.)
"""

from abc import ABC, abstractmethod
from typing import Optional
from .market_sim import MarketTick, MarketSimulator


class DataFeed(ABC):
    """Abstract base class for market data feeds."""

    @abstractmethod
    def next_tick(self) -> Optional[MarketTick]:
        """Get the next market tick. Returns None if feed is exhausted."""
        ...

    @abstractmethod
    def reset(self):
        """Reset the feed to the beginning."""
        ...


class SimulatedFeed(DataFeed):
    """Synthetic market data from MarketSimulator."""

    def __init__(
        self,
        initial_price: float = 100.0,
        annual_vol: float = 0.25,
        session_ticks: int = 23400,  # 6.5 hours * 3600 seconds
        seed: Optional[int] = None,
        **kwargs,
    ):
        self.session_ticks = session_ticks
        self.seed = seed
        self.sim = MarketSimulator(
            initial_price=initial_price,
            annual_vol=annual_vol,
            seed=seed,
            **kwargs,
        )
        self._tick_count = 0

    def next_tick(self) -> Optional[MarketTick]:
        if self._tick_count >= self.session_ticks:
            return None

        self._tick_count += 1
        return self.sim.tick(dt=1.0)

    def reset(self):
        self.sim.reset()
        self._tick_count = 0


# Future: class AlpacaFeed(DataFeed), class PolygonFeed(DataFeed), etc.
