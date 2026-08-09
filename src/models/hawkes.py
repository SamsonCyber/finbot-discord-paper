"""
Hawkes Process — Self-Exciting Order Flow Model

From Hawkes (1971): each event increases the probability of the next one.
Real order flow clusters: news → burst → quiet → burst.

Intensity function:
    λ(t) = μ + Σ α·exp(-β·(t - t_i))

where:
    μ = baseline intensity (background flow)
    α = excitation (how much each trade excites future ones)
    β = decay rate
    α/β = branching ratio (fraction of trades caused by prior trades)

Stationarity requires α < β (otherwise: activity explosion).
Typical equity markets: branching ratio 0.5-0.9.

If branching ratio jumps from 0.6 to 0.85 — something happened,
the market is running hot. Widen the spread.
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional

# Lazy scipy import — scipy can hang on some Windows systems
_minimize = None
def _get_minimize():
    global _minimize
    if _minimize is None:
        from scipy.optimize import minimize
        _minimize = minimize
    return _minimize


@dataclass
class HawkesParams:
    mu: float           # baseline intensity (events/sec)
    alpha: float        # excitation parameter
    beta: float         # decay parameter
    branching_ratio: float
    log_likelihood: float
    avg_intensity: float

    @property
    def interpretation(self) -> str:
        br = self.branching_ratio
        if br > 0.85:
            return f"HOT market ({br:.0%} reactive) — widen spread"
        elif br > 0.7:
            return f"Active ({br:.0%} reactive) — normal"
        elif br > 0.5:
            return f"Moderate ({br:.0%} reactive)"
        else:
            return f"Calm ({br:.0%} reactive) — exogenous-driven"


class HawkesProcess:
    """Univariate Hawkes process for order flow modeling."""

    def __init__(self, mu: float = 1.0, alpha: float = 0.6, beta: float = 2.0):
        self.mu = mu
        self.alpha = alpha
        self.beta = beta

    @property
    def branching_ratio(self) -> float:
        return self.alpha / self.beta if self.beta > 0 else 0.0

    def intensity(self, t: float, history: np.ndarray) -> float:
        """Compute intensity at time t given event history."""
        past = history[history < t]
        if len(past) == 0:
            return self.mu
        return self.mu + self.alpha * np.sum(np.exp(-self.beta * (t - past)))

    def simulate(self, T: float, seed: Optional[int] = None) -> np.ndarray:
        """
        Simulate a Hawkes process via thinning algorithm.

        Args:
            T: observation window length (seconds)
            seed: random seed

        Returns:
            array of event times
        """
        if seed is not None:
            np.random.seed(seed)

        times = []
        t = 0.0

        while t < T:
            # Upper bound on intensity
            if times:
                lambda_bar = self.mu + self.alpha * sum(
                    np.exp(-self.beta * (t - ti)) for ti in times
                )
            else:
                lambda_bar = self.mu

            lambda_bar = max(lambda_bar, self.mu)

            # Next candidate event
            dt = np.random.exponential(1.0 / lambda_bar)
            t += dt

            if t > T:
                break

            # Accept/reject
            lambda_t = self.intensity(t, np.array(times) if times else np.array([]))
            if np.random.uniform() < lambda_t / lambda_bar:
                times.append(t)

        return np.array(times)

    @staticmethod
    def fit(event_times: np.ndarray, T: float, n_starts: int = 10) -> 'HawkesParams':
        """
        Fit Hawkes process parameters via MLE.

        The log-likelihood landscape is non-convex, so we use
        multiple random starting points.
        """
        best_result = None
        best_ll = np.inf

        for _ in range(n_starts):
            x0 = [
                np.random.uniform(0.1, 2.0),   # mu
                np.random.uniform(0.1, 0.8),   # alpha
                np.random.uniform(1.0, 5.0),   # beta
            ]
            result = _get_minimize()(
                HawkesProcess._neg_log_likelihood,
                x0,
                args=(event_times, T),
                method='Nelder-Mead',
                options={'xatol': 1e-6, 'fatol': 1e-6, 'maxiter': 5000},
            )
            if result.fun < best_ll:
                best_ll = result.fun
                best_result = result

        mu, alpha, beta = best_result.x
        branching_ratio = alpha / beta

        return HawkesParams(
            mu=mu,
            alpha=alpha,
            beta=beta,
            branching_ratio=branching_ratio,
            log_likelihood=-best_ll,
            avg_intensity=mu / (1 - branching_ratio) if branching_ratio < 1 else float('inf'),
        )

    @staticmethod
    def _neg_log_likelihood(params, event_times, T):
        """Negative log-likelihood for MLE fitting. O(n) recursive computation."""
        mu, alpha, beta = params
        if mu <= 0 or alpha <= 0 or beta <= 0 or alpha >= beta:
            return 1e10

        n = len(event_times)
        if n == 0:
            return mu * T

        # Compensator (integral of intensity)
        integral_term = mu * T
        integral_term += (alpha / beta) * np.sum(
            1 - np.exp(-beta * (T - event_times))
        )

        # Recursive computation of intensity at each event
        R = np.zeros(n)
        for i in range(1, n):
            R[i] = np.exp(-beta * (event_times[i] - event_times[i - 1])) * (1 + R[i - 1])

        log_intensities = np.log(mu + alpha * R)
        ll = np.sum(log_intensities) - integral_term

        return -ll
