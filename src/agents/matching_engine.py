"""
Matching Engine — FIFO Price-Time Priority Order Book

A real matching engine that accepts limit/market orders from agents,
matches them, and produces fills. This replaces the simulated order book
for multi-agent mode.
"""

import time
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Tuple
from collections import defaultdict
import heapq


@dataclass
class Order:
    """A single order in the book."""
    id: str
    agent_id: str
    side: str           # "BUY" or "SELL"
    price: float        # limit price (0 = market order)
    size: float
    remaining: float    # unfilled portion
    timestamp: float
    is_market: bool = False

    def __lt__(self, other):
        # For heapq: buys sorted high-to-low, sells low-to-high
        if self.side == "BUY":
            return (-self.price, self.timestamp) < (-other.price, other.timestamp)
        return (self.price, self.timestamp) < (other.price, other.timestamp)


@dataclass
class Fill:
    """A matched trade between two agents."""
    timestamp: float
    price: float
    size: float
    buyer_id: str
    seller_id: str
    buyer_order_id: str
    seller_order_id: str
    aggressor: str      # "BUY" or "SELL" — who crossed the spread


@dataclass
class BookLevel:
    """Aggregated price level for display."""
    price: float
    size: float
    order_count: int
    cumulative_depth: float = 0.0


@dataclass
class BookSnapshot:
    """Current state of the order book."""
    bids: List[BookLevel]
    asks: List[BookLevel]
    mid: float
    spread: float
    best_bid: float
    best_ask: float
    total_bid_depth: float
    total_ask_depth: float


class MatchingEngine:
    """
    Price-time priority matching engine.

    Maintains two sorted heaps (bids descending, asks ascending).
    Incoming orders are matched immediately if they cross the spread,
    otherwise rested in the book.
    """

    def __init__(self):
        self._bids: List[Order] = []  # max-heap (negate price)
        self._asks: List[Order] = []  # min-heap
        self._orders: Dict[str, Order] = {}  # id → order
        self._fills: List[Fill] = []
        self._order_counter = 0
        self._last_trade_price: float = 100.0
        self._trade_history: List[Tuple[float, float, float]] = []  # (time, price, size)

    @property
    def last_trade_price(self) -> float:
        return self._last_trade_price

    @property
    def mid_price(self) -> float:
        bb = self.best_bid
        ba = self.best_ask
        if bb and ba:
            return (bb + ba) / 2
        return self._last_trade_price

    @property
    def best_bid(self) -> Optional[float]:
        self._clean_bids()
        return self._bids[0].price if self._bids else None

    @property
    def best_ask(self) -> Optional[float]:
        self._clean_asks()
        return self._asks[0].price if self._asks else None

    @property
    def spread(self) -> float:
        bb, ba = self.best_bid, self.best_ask
        if bb and ba:
            return ba - bb
        return 0.0

    def submit_order(self, agent_id: str, side: str, price: float,
                     size: float, is_market: bool = False) -> Tuple[str, List[Fill]]:
        """
        Submit an order to the matching engine.

        Returns:
            (order_id, list_of_fills)
        """
        self._order_counter += 1
        order_id = f"{agent_id}_{self._order_counter}"

        order = Order(
            id=order_id,
            agent_id=agent_id,
            side=side,
            price=price if not is_market else (999999.0 if side == "BUY" else 0.01),
            size=size,
            remaining=size,
            timestamp=time.time(),
            is_market=is_market,
        )

        fills = self._match(order)

        # If order has remaining size and is a limit order, rest it
        if order.remaining > 0 and not is_market:
            self._orders[order_id] = order
            if side == "BUY":
                heapq.heappush(self._bids, order)
            else:
                heapq.heappush(self._asks, order)

        return order_id, fills

    def cancel_order(self, order_id: str) -> bool:
        """Cancel a resting order."""
        if order_id in self._orders:
            self._orders[order_id].remaining = 0  # Mark as dead
            del self._orders[order_id]
            return True
        return False

    def cancel_all(self, agent_id: str):
        """Cancel all orders for an agent."""
        to_remove = [oid for oid, o in self._orders.items() if o.agent_id == agent_id]
        for oid in to_remove:
            self.cancel_order(oid)

    def get_book_snapshot(self, depth: int = 15) -> BookSnapshot:
        """Get aggregated book view for display."""
        self._clean_bids()
        self._clean_asks()

        # Aggregate bids by price level
        bid_levels: Dict[float, float] = defaultdict(float)
        bid_counts: Dict[float, int] = defaultdict(int)
        for o in self._bids:
            if o.remaining > 0:
                p = round(o.price, 2)
                bid_levels[p] += o.remaining
                bid_counts[p] += 1

        ask_levels: Dict[float, float] = defaultdict(float)
        ask_counts: Dict[float, int] = defaultdict(int)
        for o in self._asks:
            if o.remaining > 0:
                p = round(o.price, 2)
                ask_levels[p] += o.remaining
                ask_counts[p] += 1

        # Sort and build levels
        sorted_bids = sorted(bid_levels.keys(), reverse=True)[:depth]
        sorted_asks = sorted(ask_levels.keys())[:depth]

        cum = 0.0
        bids = []
        for p in sorted_bids:
            cum += bid_levels[p]
            bids.append(BookLevel(price=p, size=bid_levels[p],
                                  order_count=bid_counts[p], cumulative_depth=cum))

        cum = 0.0
        asks = []
        for p in sorted_asks:
            cum += ask_levels[p]
            asks.append(BookLevel(price=p, size=ask_levels[p],
                                  order_count=ask_counts[p], cumulative_depth=cum))

        bb = sorted_bids[0] if sorted_bids else self._last_trade_price - 0.05
        ba = sorted_asks[0] if sorted_asks else self._last_trade_price + 0.05
        mid = (bb + ba) / 2

        total_bid = sum(bid_levels.values())
        total_ask = sum(ask_levels.values())

        return BookSnapshot(
            bids=bids, asks=asks, mid=mid, spread=ba - bb,
            best_bid=bb, best_ask=ba,
            total_bid_depth=total_bid, total_ask_depth=total_ask,
        )

    def get_recent_fills(self, n: int = 50) -> List[Fill]:
        return self._fills[-n:]

    def get_agent_fills(self, agent_id: str, n: int = 20) -> List[Fill]:
        return [f for f in self._fills if f.buyer_id == agent_id or f.seller_id == agent_id][-n:]

    def _match(self, incoming: Order) -> List[Fill]:
        """Match incoming order against resting orders."""
        fills = []

        if incoming.side == "BUY":
            while incoming.remaining > 0 and self._asks:
                self._clean_asks()
                if not self._asks:
                    break
                best = self._asks[0]
                if incoming.price < best.price and not incoming.is_market:
                    break  # No match

                # Prevent self-trading — skip own orders
                if incoming.agent_id == best.agent_id:
                    heapq.heappop(self._asks)
                    # Re-push after matching loop if still has remaining
                    if best.remaining > 0:
                        self._orders.pop(best.id, None)
                    continue

                fill_size = min(incoming.remaining, best.remaining)
                fill_price = best.price  # Passive side gets price

                fill = Fill(
                    timestamp=time.time(),
                    price=fill_price,
                    size=fill_size,
                    buyer_id=incoming.agent_id,
                    seller_id=best.agent_id,
                    buyer_order_id=incoming.id,
                    seller_order_id=best.id,
                    aggressor="BUY",
                )
                fills.append(fill)
                self._fills.append(fill)
                self._last_trade_price = fill_price
                self._trade_history.append((fill.timestamp, fill_price, fill_size))

                incoming.remaining -= fill_size
                best.remaining -= fill_size

                if best.remaining <= 0:
                    heapq.heappop(self._asks)
                    self._orders.pop(best.id, None)

        else:  # SELL
            while incoming.remaining > 0 and self._bids:
                self._clean_bids()
                if not self._bids:
                    break
                best = self._bids[0]
                if incoming.price > best.price and not incoming.is_market:
                    break

                # Prevent self-trading
                if incoming.agent_id == best.agent_id:
                    heapq.heappop(self._bids)
                    if best.remaining > 0:
                        self._orders.pop(best.id, None)
                    continue

                fill_size = min(incoming.remaining, best.remaining)
                fill_price = best.price

                fill = Fill(
                    timestamp=time.time(),
                    price=fill_price,
                    size=fill_size,
                    buyer_id=best.agent_id,
                    seller_id=incoming.agent_id,
                    buyer_order_id=best.id,
                    seller_order_id=incoming.id,
                    aggressor="SELL",
                )
                fills.append(fill)
                self._fills.append(fill)
                self._last_trade_price = fill_price
                self._trade_history.append((fill.timestamp, fill_price, fill_size))

                incoming.remaining -= fill_size
                best.remaining -= fill_size

                if best.remaining <= 0:
                    heapq.heappop(self._bids)
                    self._orders.pop(best.id, None)

        # Trim history
        if len(self._fills) > 5000:
            self._fills = self._fills[-3000:]
        if len(self._trade_history) > 5000:
            self._trade_history = self._trade_history[-3000:]

        return fills

    def _clean_bids(self):
        while self._bids and self._bids[0].remaining <= 0:
            heapq.heappop(self._bids)

    def _clean_asks(self):
        while self._asks and self._asks[0].remaining <= 0:
            heapq.heappop(self._asks)
