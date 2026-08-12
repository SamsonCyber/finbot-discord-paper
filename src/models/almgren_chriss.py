"""
Almgren-Chriss Optimal Execution (2001)

When you need to execute a large order, splitting it optimally
minimizes total transaction costs while managing market risk.

Optimal trajectory:
    X_k* = X_0 · sinh(κ·(T - t_k)) / sinh(κ·T)

where κ is the urgency parameter derived from risk aversion
and market impact parameters.

Higher risk aversion → trade faster → larger early orders.
Lower risk aversion → spread it evenly over time.

On equities, sloppy execution of a $100k position can easily
cost $500-$2000 in avoidable slippage.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class AlmgrenChrissParams:
    total_shares: float     # Total position to execute
    T: float                # Execution horizon (hours)
    N: int                  # Number of intervals
    sigma: float            # Volatility ($/hour^0.5)
    eta: float              # Permanent impact ($ per share)
    gamma: float            # Temporary impact ($ per share/interval)
    risk_aversion: float    # λ: 0 = ignore risk, large = trade fast


@dataclass
class ExecutionSchedule:
    times: np.ndarray
    remaining: np.ndarray
    trade_sizes: np.ndarray
    expected_cost: float
    implementation_shortfall_pct: float
    kappa: float
    urgency: str


def almgren_chriss_schedule(p: AlmgrenChrissParams) -> ExecutionSchedule:
    """
    Compute the optimal execution schedule.

    Returns the trade sizes at each interval that minimize
    the expected cost of execution.
    """
    tau = p.T / p.N

    # Urgency parameter (Almgren-Chriss 2001, eq. 20)
    # kappa^2 = lambda * sigma^2 / (eta * total_shares)
    # where lambda = risk_aversion, sigma = vol ($/sqrt(hour)),
    # eta = permanent impact ($/share)
    if p.eta > 0 and p.total_shares > 0:
        kappa_sq = p.risk_aversion * p.sigma ** 2 / (p.eta * abs(p.total_shares))
    else:
        kappa_sq = 0.01
    kappa = np.sqrt(max(kappa_sq, 1e-10))

    times = np.linspace(0, p.T, p.N + 1)

    # Optimal remaining position at each time
    sinh_kT = np.sinh(kappa * p.T)
    if abs(sinh_kT) < 1e-10:
        # kappa ≈ 0 → uniform execution
        remaining = p.total_shares * (1 - times / p.T)
    else:
        remaining = p.total_shares * np.sinh(kappa * (p.T - times)) / sinh_kT

    # Trade sizes per interval
    trade_sizes = -np.diff(remaining)

    # Expected costs
    # Temporary impact: sum of gamma * (trade_rate)^2 * tau
    temporary_impact = p.gamma * np.sum(trade_sizes ** 2) / tau if tau > 0 else 0
    # Permanent impact: eta * integral of remaining position trajectory
    # For the optimal trajectory: 0.5 * eta * X_0 * sum(trade_sizes)
    # This equals eta * X_0^2 * (tanh(kappa*T/2) / (2*sinh(kappa*T)))
    # but a clean approximation is eta * cumulative signed flow
    permanent_impact = p.eta * np.sum(remaining[:-1] * trade_sizes)
    total_cost = temporary_impact + abs(permanent_impact)

    shortfall_pct = (total_cost / (p.total_shares * 100)) * 100 if p.total_shares > 0 else 0

    if kappa > 2:
        urgency = "HIGH — trade fast"
    elif kappa < 0.5:
        urgency = "LOW — spread evenly"
    else:
        urgency = "MODERATE"

    return ExecutionSchedule(
        times=times[:-1],
        remaining=remaining[:-1],
        trade_sizes=trade_sizes,
        expected_cost=total_cost,
        implementation_shortfall_pct=shortfall_pct,
        kappa=kappa,
        urgency=urgency,
    )
