"""
Transaction Cost Model — Answers "does the edge survive real-world costs?"

The core question: our signals show 2-4% directional edge. But every trade
costs money — you pay the spread, exchange fees, and your order moves the
price against you. This module models all three costs and computes:

1. Net PnL after costs (is it still positive?)
2. Breakeven signal threshold (minimum confidence to trade profitably)
3. Optimal position sizing given costs

The key equation:

    Net Return = Gross Return - Spread Cost - Fee - Market Impact

Where:
    Spread Cost = spread / (2 * price)           # Half-spread per side
    Fee         = fee_per_share / price           # Exchange fee as %
    Impact      = lambda * sqrt(volume_fraction)  # Kyle's Lambda model

References:
    - Kyle (1985) for market impact (lambda)
    - Almgren & Chriss (2000) for optimal execution
    - Kissell (2013) for transaction cost analysis
"""

import math
import numpy as np
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class CostParams:
    """Transaction cost parameters for a specific ticker."""
    symbol: str

    # Spread costs
    avg_spread_bps: float = 3.0        # Average bid-ask spread in basis points
    spread_dollars: float = 0.01       # Average spread in dollars

    # Exchange fees (maker-taker model)
    taker_fee: float = 0.003           # $/share for taking liquidity
    maker_rebate: float = 0.002        # $/share rebate for providing liquidity
    sec_fee_rate: float = 0.0000278    # SEC fee per $ sold (only on sells)

    # Market impact (Kyle's Lambda)
    kyle_lambda: float = 0.0001        # Price impact per unit of order flow
    avg_daily_volume: float = 50_000_000  # Shares/day for impact scaling

    # Slippage
    slippage_bps: float = 1.0          # Estimated slippage in basis points

    # Position sizing
    default_shares: int = 100          # Default trade size in shares
    default_notional: float = 10_000   # Default trade size in dollars

    @property
    def half_spread_pct(self) -> float:
        """Half the bid-ask spread as a percentage (cost per side)."""
        return self.avg_spread_bps / 2 / 10_000

    @property
    def round_trip_spread_pct(self) -> float:
        """Full round-trip spread cost as percentage."""
        return self.avg_spread_bps / 10_000


@dataclass
class TradeResult:
    """Result of a single hypothetical trade after costs."""
    gross_return_pct: float        # Signal-predicted return
    spread_cost_pct: float         # Half-spread cost
    fee_cost_pct: float            # Exchange fee cost
    impact_cost_pct: float         # Market impact cost
    slippage_cost_pct: float       # Slippage cost
    total_cost_pct: float          # Sum of all costs
    net_return_pct: float          # Gross - total cost
    profitable: bool               # net_return > 0
    cost_ratio: float              # total_cost / |gross_return| — how much edge is consumed


@dataclass
class CostAnalysis:
    """Comprehensive cost analysis for a backtest."""
    symbol: str
    cost_params: dict

    # Trade-level stats
    total_trades: int = 0
    profitable_trades: int = 0
    gross_hit_rate: float = 0.0        # Before costs
    net_hit_rate: float = 0.0          # After costs
    hit_rate_decay: float = 0.0        # How much costs erode accuracy

    # Return stats
    avg_gross_return_bps: float = 0.0
    avg_net_return_bps: float = 0.0
    avg_total_cost_bps: float = 0.0

    # Cost breakdown
    avg_spread_cost_bps: float = 0.0
    avg_fee_cost_bps: float = 0.0
    avg_impact_cost_bps: float = 0.0
    avg_slippage_cost_bps: float = 0.0

    # Profitability
    gross_sharpe: float = 0.0
    net_sharpe: float = 0.0
    sharpe_decay_pct: float = 0.0      # How much costs erode Sharpe

    # Breakeven
    breakeven_signal_threshold: float = 0.0  # Minimum signal strength to profit
    breakeven_edge_bps: float = 0.0          # Minimum required edge in bps

    # Position sizing
    optimal_position_pct: float = 0.0  # Kelly fraction of portfolio

    # Verdict
    verdict: str = ""                  # "VIABLE", "MARGINAL", "NOT VIABLE"
    explanation: str = ""


def estimate_costs_for_ticker(
    symbol: str,
    price: float = 100.0,
    avg_spread: float = 0.01,
    avg_daily_volume: float = 50_000_000,
    kyle_lambda: float = 0.0001,
) -> CostParams:
    """
    Estimate transaction cost parameters for a ticker.

    Can be called with real data from our quant engine, or with
    reasonable defaults for quick estimation.
    """
    spread_bps = (avg_spread / price) * 10_000

    return CostParams(
        symbol=symbol,
        avg_spread_bps=spread_bps,
        spread_dollars=avg_spread,
        kyle_lambda=kyle_lambda,
        avg_daily_volume=avg_daily_volume,
    )


def compute_trade_cost(
    gross_return_pct: float,
    price: float,
    shares: int,
    params: CostParams,
) -> TradeResult:
    """
    Compute the full transaction cost for a single trade.

    This models a round-trip: enter at signal, exit at horizon.
    Both sides pay half-spread + fees + impact.
    """
    notional = price * shares

    # 1. Spread cost (half-spread per side, round trip = full spread)
    spread_cost_pct = params.round_trip_spread_pct * 100

    # 2. Exchange fees (both sides)
    fee_per_side = params.taker_fee * shares / notional * 100  # as %
    fee_cost_pct = fee_per_side * 2  # round trip

    # 3. Market impact (Kyle's model)
    # Impact = lambda * sqrt(shares / ADV) * price
    # As percentage of price:
    volume_fraction = shares / max(params.avg_daily_volume, 1)
    impact_pct = params.kyle_lambda * math.sqrt(volume_fraction) * 100 * 2  # both sides

    # 4. Slippage
    slippage_pct = params.slippage_bps / 10_000 * 100 * 2  # both sides

    # Total cost
    total_cost_pct = spread_cost_pct + fee_cost_pct + impact_pct + slippage_pct

    # Net return
    net_return_pct = abs(gross_return_pct) - total_cost_pct

    # Cost ratio: what fraction of the edge gets eaten
    cost_ratio = total_cost_pct / max(abs(gross_return_pct), 0.0001)

    return TradeResult(
        gross_return_pct=gross_return_pct,
        spread_cost_pct=spread_cost_pct,
        fee_cost_pct=fee_cost_pct,
        impact_cost_pct=impact_pct,
        slippage_cost_pct=slippage_pct,
        total_cost_pct=total_cost_pct,
        net_return_pct=net_return_pct,
        profitable=net_return_pct > 0,
        cost_ratio=cost_ratio,
    )


def analyze_backtest_with_costs(
    gross_returns: np.ndarray,
    signal_scores: np.ndarray,
    prices: np.ndarray,
    params: CostParams,
    shares_per_trade: int = 100,
    signal_threshold: float = 0.0,
) -> CostAnalysis:
    """
    Analyze a full backtest accounting for transaction costs.

    Args:
        gross_returns: Array of forward returns (%) per tick
        signal_scores: Array of composite signal values per tick
        prices: Array of prices per tick
        params: Cost parameters for the ticker
        shares_per_trade: Position size in shares
        signal_threshold: Only trade when |signal| > threshold

    Returns:
        CostAnalysis with full breakdown
    """
    n = len(gross_returns)
    if n < 10:
        return CostAnalysis(
            symbol=params.symbol,
            cost_params={},
            verdict="INSUFFICIENT DATA",
            explanation=f"Only {n} data points, need at least 10",
        )

    # Filter to trades where signal exceeds threshold
    mask = np.abs(signal_scores) > signal_threshold
    if mask.sum() < 10:
        return CostAnalysis(
            symbol=params.symbol,
            cost_params={},
            verdict="NO TRADES",
            explanation=f"Only {mask.sum()} trades passed threshold {signal_threshold}",
        )

    filtered_returns = gross_returns[mask]
    filtered_prices = prices[mask]
    filtered_signals = signal_scores[mask]

    # Compute costs for each trade
    trade_results = []
    for i in range(len(filtered_returns)):
        tr = compute_trade_cost(
            gross_return_pct=filtered_returns[i],
            price=filtered_prices[i],
            shares=shares_per_trade,
            params=params,
        )
        trade_results.append(tr)

    # Aggregate metrics
    gross_rets = np.array([t.gross_return_pct for t in trade_results])
    net_rets = np.array([t.net_return_pct for t in trade_results])
    spread_costs = np.array([t.spread_cost_pct for t in trade_results])
    fee_costs = np.array([t.fee_cost_pct for t in trade_results])
    impact_costs = np.array([t.impact_cost_pct for t in trade_results])
    slippage_costs = np.array([t.slippage_cost_pct for t in trade_results])
    total_costs = np.array([t.total_cost_pct for t in trade_results])

    # Direction-correct returns (signal tells us long or short)
    directions = np.sign(filtered_signals)
    directed_gross = gross_rets * directions
    directed_net = directed_gross - total_costs  # costs always subtract

    # Hit rates
    gross_correct = (np.sign(gross_rets) == directions).sum()
    net_profitable = (directed_net > 0).sum()

    gross_hr = gross_correct / len(trade_results)
    net_hr = net_profitable / len(trade_results)

    # Sharpe ratios (annualized from minute-level)
    ann_factor = math.sqrt(252 * 390)  # minutes per year
    gross_sharpe = (np.mean(directed_gross) / max(np.std(directed_gross), 1e-8)) * ann_factor
    net_sharpe = (np.mean(directed_net) / max(np.std(directed_net), 1e-8)) * ann_factor
    sharpe_decay = (1 - net_sharpe / max(gross_sharpe, 1e-8)) * 100 if gross_sharpe > 0 else 0

    # Breakeven analysis
    avg_cost_bps = float(np.mean(total_costs)) * 100  # convert % to bps
    breakeven_edge = float(np.mean(total_costs))  # minimum required edge in %

    # Find breakeven signal threshold via binary search
    breakeven_threshold = _find_breakeven_threshold(
        gross_returns, signal_scores, prices, params, shares_per_trade
    )

    # Kelly criterion for optimal position sizing
    # f* = (p * b - q) / b where p = win rate, b = avg win / avg loss
    wins = directed_net[directed_net > 0]
    losses = directed_net[directed_net < 0]
    if len(wins) > 0 and len(losses) > 0:
        avg_win = float(np.mean(wins))
        avg_loss = float(np.mean(np.abs(losses)))
        p = len(wins) / len(directed_net)
        b = avg_win / max(avg_loss, 1e-8)
        kelly = max(0, (p * b - (1 - p)) / b)
        # Half-Kelly for safety
        optimal_pct = kelly * 0.5 * 100
    else:
        optimal_pct = 0

    # Verdict
    if net_sharpe > 0.5 and net_hr > 0.51:
        verdict = "VIABLE"
        explanation = (
            f"Edge survives costs. Net Sharpe {net_sharpe:.2f}, "
            f"net hit rate {net_hr:.1%}. "
            f"Costs consume {sharpe_decay:.0f}% of gross Sharpe. "
            f"Minimum signal threshold: {breakeven_threshold:.3f}."
        )
    elif net_sharpe > 0 and net_hr > 0.50:
        verdict = "MARGINAL"
        explanation = (
            f"Edge exists but thin after costs. Net Sharpe {net_sharpe:.2f}, "
            f"net hit rate {net_hr:.1%}. "
            f"Costs consume {sharpe_decay:.0f}% of gross Sharpe. "
            f"Only trade above threshold {breakeven_threshold:.3f}."
        )
    else:
        verdict = "NOT VIABLE"
        explanation = (
            f"Costs consume the edge. Net Sharpe {net_sharpe:.2f}, "
            f"net hit rate {net_hr:.1%}. "
            f"Average cost per trade: {float(np.mean(total_costs)):.4f}%. "
            f"Average gross return: {float(np.mean(np.abs(gross_rets))):.4f}%. "
            f"The strategy needs a stronger signal or lower-cost execution."
        )

    return CostAnalysis(
        symbol=params.symbol,
        cost_params={
            "spread_bps": params.avg_spread_bps,
            "taker_fee": params.taker_fee,
            "kyle_lambda": params.kyle_lambda,
            "slippage_bps": params.slippage_bps,
        },
        total_trades=len(trade_results),
        profitable_trades=int(net_profitable),
        gross_hit_rate=float(gross_hr),
        net_hit_rate=float(net_hr),
        hit_rate_decay=float(gross_hr - net_hr),
        avg_gross_return_bps=float(np.mean(np.abs(gross_rets))) * 100,
        avg_net_return_bps=float(np.mean(directed_net)) * 100,
        avg_total_cost_bps=float(np.mean(total_costs)) * 100,
        avg_spread_cost_bps=float(np.mean(spread_costs)) * 100,
        avg_fee_cost_bps=float(np.mean(fee_costs)) * 100,
        avg_impact_cost_bps=float(np.mean(impact_costs)) * 100,
        avg_slippage_cost_bps=float(np.mean(slippage_costs)) * 100,
        gross_sharpe=float(gross_sharpe),
        net_sharpe=float(net_sharpe),
        sharpe_decay_pct=float(sharpe_decay),
        breakeven_signal_threshold=float(breakeven_threshold),
        breakeven_edge_bps=float(breakeven_edge) * 100,
        optimal_position_pct=float(optimal_pct),
        verdict=verdict,
        explanation=explanation,
    )


def _find_breakeven_threshold(
    gross_returns: np.ndarray,
    signal_scores: np.ndarray,
    prices: np.ndarray,
    params: CostParams,
    shares: int,
    steps: int = 20,
) -> float:
    """
    Binary search for the minimum signal threshold where
    net-of-cost returns become positive.

    Returns the threshold value (0 to 1 scale of signal percentile).
    """
    # Try thresholds from 0 to 95th percentile of signal magnitude
    abs_signals = np.abs(signal_scores)
    max_thresh = float(np.percentile(abs_signals, 95))

    best_thresh = max_thresh  # Default: max threshold (most conservative)

    for i in range(steps):
        thresh = max_thresh * i / steps
        mask = abs_signals > thresh

        if mask.sum() < 10:
            continue

        filtered_rets = gross_returns[mask]
        filtered_prices = prices[mask]
        filtered_sigs = signal_scores[mask]
        directions = np.sign(filtered_sigs)

        # Compute average cost at this threshold
        costs = []
        for j in range(len(filtered_rets)):
            tr = compute_trade_cost(filtered_rets[j], filtered_prices[j], shares, params)
            costs.append(tr.total_cost_pct)

        avg_cost = np.mean(costs)
        directed_gross = filtered_rets * directions
        avg_directed = np.mean(directed_gross)

        if avg_directed > avg_cost:
            best_thresh = thresh
            break  # Found the lowest threshold that's still profitable

    return best_thresh


def quick_cost_check(
    symbol: str,
    edge_bps: float,
    price: float = 100.0,
    spread: float = 0.01,
    shares: int = 100,
    adv: float = 50_000_000,
) -> dict:
    """
    Quick back-of-envelope cost check.

    "I have a 3bps edge on AAPL. Does it survive costs?"

    Returns a simple dict with the answer.
    """
    params = estimate_costs_for_ticker(symbol, price, spread, adv)
    gross_return = edge_bps / 100  # bps to %

    result = compute_trade_cost(gross_return, price, shares, params)

    return {
        "symbol": symbol,
        "gross_edge_bps": edge_bps,
        "total_cost_bps": result.total_cost_pct * 100,
        "net_edge_bps": result.net_return_pct * 100,
        "profitable": result.profitable,
        "cost_breakdown": {
            "spread_bps": result.spread_cost_pct * 100,
            "fees_bps": result.fee_cost_pct * 100,
            "impact_bps": result.impact_cost_pct * 100,
            "slippage_bps": result.slippage_cost_pct * 100,
        },
        "cost_consumes_pct": result.cost_ratio * 100,
        "verdict": "PROFITABLE" if result.profitable else "COSTS EXCEED EDGE",
    }
