"""
Simulated L2 Order Book

Generates a realistic order book around a mid-price with:
- Multiple price levels on each side
- Size distribution that increases with depth (realistic shape)
- Our market maker's quotes injected at the appropriate levels
"""

import numpy as np
from dataclasses import dataclass
from typing import List, Tuple


@dataclass
class BookLevel:
    price: float
    size: int
    cumulative_depth: int
    is_ours: bool = False  # whether this is our MM quote


@dataclass
class OrderBook:
    asks: List[BookLevel]   # sorted low to high
    bids: List[BookLevel]   # sorted high to low
    mid: float
    spread: float
    our_bid: float
    our_ask: float


def generate_book(
    mid: float,
    our_bid: float,
    our_ask: float,
    tick_size: float = 0.01,
    n_levels: int = 8,
    base_size: int = 50,
    seed: int = None,
) -> OrderBook:
    """
    Generate a simulated L2 order book around the mid-price.

    The book has realistic properties:
    - Size increases further from mid (passive limit orders accumulate)
    - Random variation in sizes
    - Our quotes injected at the right level
    """
    if seed is not None:
        rng = np.random.RandomState(seed)
    else:
        rng = np.random.RandomState()

    asks = []
    bids = []

    # Generate ask levels (above mid)
    cumulative = 0
    for i in range(n_levels):
        price = round(mid + (i + 1) * tick_size, 4)
        # Size grows with distance from mid, with randomness
        size = int(base_size * (1 + i * 0.5) * rng.uniform(0.5, 1.5))
        cumulative += size

        is_ours = abs(price - our_ask) < tick_size / 2
        asks.append(BookLevel(price=price, size=size,
                              cumulative_depth=cumulative, is_ours=is_ours))

    # Generate bid levels (below mid)
    cumulative = 0
    for i in range(n_levels):
        price = round(mid - (i + 1) * tick_size, 4)
        size = int(base_size * (1 + i * 0.5) * rng.uniform(0.5, 1.5))
        cumulative += size

        is_ours = abs(price - our_bid) < tick_size / 2
        bids.append(BookLevel(price=price, size=size,
                              cumulative_depth=cumulative, is_ours=is_ours))

    spread = asks[0].price - bids[0].price if asks and bids else 0.0

    return OrderBook(
        asks=asks,
        bids=bids,
        mid=mid,
        spread=spread,
        our_bid=our_bid,
        our_ask=our_ask,
    )
