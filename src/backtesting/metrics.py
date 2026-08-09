"""
Backtesting Metrics — Proper scoring rules for prediction evaluation.

All metrics are designed to answer one question:
"Does this signal actually predict future returns?"

Based on:
- Brier (1950): proper scoring rule
- Murphy (1973): Brier decomposition
- Spearman IC: rank correlation between signal and outcome
- White (2000): reality check for data snooping
"""

import warnings
import numpy as np
from typing import Dict, List, Tuple
from dataclasses import dataclass


@dataclass
class SignalMetrics:
    """Complete accuracy metrics for a single signal."""
    name: str
    hit_rate: float          # % correct direction predictions
    brier_score: float       # proper scoring rule (lower = better)
    ic: float                # information coefficient (Spearman rank corr)
    ic_lower: float          # bootstrap CI lower bound on IC
    ic_upper: float          # bootstrap CI upper bound on IC
    sharpe: float            # raw Sharpe ratio of signal-implied strategy
    sharpe_annualized: float # annualized Sharpe ratio
    n_observations: int
    p_value: float           # vs random baseline
    significant: bool        # p < 0.05


def brier_score(predictions: np.ndarray, outcomes: np.ndarray) -> float:
    """
    Brier score: mean squared error of probability predictions.
    predictions: array of probabilities [0, 1]
    outcomes: array of binary outcomes {0, 1}
    Lower = better. 0.25 = coin flip. 0.0 = perfect.
    """
    predictions = np.clip(predictions, 0, 1)
    return float(np.mean((predictions - outcomes) ** 2))


def hit_rate(signals: np.ndarray, returns: np.ndarray) -> float:
    """
    Directional accuracy: % of times sign(signal) == sign(return).
    Excludes ticks where signal or return is near zero.
    """
    mask = (np.abs(signals) > 0.01) & (np.abs(returns) > 1e-6)
    if mask.sum() < 10:
        return 0.5

    correct = np.sign(signals[mask]) == np.sign(returns[mask])
    return float(correct.mean())


def hit_rate_filtered(signals: np.ndarray, returns: np.ndarray,
                      min_magnitude: float = 0.0001) -> float:
    """
    Hit rate excluding near-zero returns (|return| < min_magnitude).

    Near-zero returns are trivially "correct" and inflate naive hit rate.
    This filters them out so only meaningfully-sized moves are scored.
    """
    mask = (np.abs(signals) > 0.01) & (np.abs(returns) > min_magnitude)
    if mask.sum() < 10:
        return 0.5
    correct = np.sign(signals[mask]) == np.sign(returns[mask])
    return float(correct.mean())


def information_coefficient(signals: np.ndarray, returns: np.ndarray) -> float:
    """
    Spearman rank correlation between signal and future return.
    IC > 0.02 is considered meaningful in quant finance.
    IC > 0.05 is strong.

    Note on bid-ask bounce (Roll, 1984):
        At minute-bar resolution, the IC for mean-reversion signals may be
        partially inflated by mechanical bid-ask bounce.  Roll (1984) showed
        that the autocovariance of transaction-price changes includes a
        negative component equal to -c^2 (where c is the half-spread).  This
        creates a spurious mean-reverting pattern that a signal can appear to
        predict even when it carries no genuine information.  When evaluating
        mean-reversion IC on minute bars, consider comparing against a
        bid-ask-adjusted mid-price series or applying a Roll-style spread
        estimate to gauge the magnitude of the bias.
    """
    if len(signals) < 20:
        return 0.0

    from scipy import stats
    from scipy.stats import ConstantInputWarning
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConstantInputWarning)
        corr, _ = stats.spearmanr(signals, returns, nan_policy='omit')
    return float(corr) if not np.isnan(corr) else 0.0


def signal_sharpe(signals: np.ndarray, returns: np.ndarray) -> float:
    """
    Raw Sharpe ratio of a strategy that goes long when signal > 0, short when < 0.
    Returns the raw (non-annualized) Sharpe ratio.
    """
    # Strategy returns: sign(signal) * actual_return
    mask = np.abs(signals) > 0.01
    if mask.sum() < 20:
        return 0.0

    strat_returns = np.sign(signals[mask]) * returns[mask]
    if strat_returns.std() < 1e-10:
        return 0.0

    return float(strat_returns.mean() / strat_returns.std())


def annualized_sharpe(signals: np.ndarray, returns: np.ndarray,
                      annualization: float = np.sqrt(252 * 390)) -> float:
    """
    Annualized Sharpe ratio of a strategy that goes long when signal > 0, short when < 0.
    annualization: sqrt(trading_periods_per_year) for minute bars
    """
    raw = signal_sharpe(signals, returns)
    return raw * annualization


# ---------------------------------------------------------------------------
# Bid-ask bounce correction — Roll (1984)
# ---------------------------------------------------------------------------

def roll_spread_estimate(prices: np.ndarray) -> float:
    """
    Roll (1984) implied spread estimator.

    The bid-ask bounce creates negative first-order autocovariance in
    transaction-price returns. The implied half-spread is:
        c = sqrt(-Cov(r_t, r_{t-1}))   if Cov < 0
        c = 0                           if Cov >= 0

    Returns the estimated round-trip spread as a fraction of price.
    """
    if len(prices) < 30:
        return 0.0

    returns = np.diff(prices) / prices[:-1]
    if len(returns) < 2:
        return 0.0

    cov = np.cov(returns[:-1], returns[1:])[0, 1]

    if cov >= 0:
        return 0.0  # No bounce detected

    half_spread = np.sqrt(-cov)
    avg_price = np.mean(prices)
    if avg_price <= 0:
        return 0.0
    return float(2 * half_spread / avg_price)


def debounce_returns(prices: np.ndarray) -> np.ndarray:
    """
    Remove estimated bid-ask bounce from a price series.

    Constructs a mid-price estimate by smoothing away the Roll (1984)
    bounce component. Uses a simple approach: if consecutive returns
    have opposite signs and both are smaller than the estimated spread,
    replace the second price with the average of its neighbors.

    Returns the cleaned return series (one element shorter than input).
    """
    if len(prices) < 30:
        return np.diff(prices) / prices[:-1]

    spread = roll_spread_estimate(prices)
    if spread < 1e-8:
        return np.diff(prices) / prices[:-1]

    # Smooth prices where bounce pattern detected
    cleaned = prices.copy().astype(float)
    returns = np.diff(prices) / prices[:-1]
    threshold = spread * 0.75  # bounce if return is within 75% of spread

    for i in range(1, len(returns)):
        if (returns[i - 1] * returns[i] < 0 and
            abs(returns[i - 1]) < threshold and
            abs(returns[i]) < threshold):
            # Likely bounce — smooth
            cleaned[i] = (cleaned[i - 1] + cleaned[i + 1]) / 2 if i + 1 < len(cleaned) else cleaned[i - 1]

    return np.diff(cleaned) / cleaned[:-1]


def information_coefficient_adjusted(signals: np.ndarray, prices: np.ndarray) -> Dict[str, float]:
    """
    Compute IC with and without bid-ask bounce correction.

    Returns:
        {
            "ic_raw": float,         # Standard IC on raw returns
            "ic_adjusted": float,    # IC on debounced returns
            "roll_spread": float,    # Estimated spread (Roll 1984)
            "bounce_impact": float,  # ic_raw - ic_adjusted (how much bounce inflated IC)
        }
    """
    raw_returns = np.diff(prices) / prices[:-1]

    # Align signals to returns (drop first signal)
    sig = signals[1:] if len(signals) == len(prices) else signals
    sig = sig[:len(raw_returns)]
    raw_returns = raw_returns[:len(sig)]

    ic_raw = information_coefficient(sig, raw_returns)

    adj_returns = debounce_returns(prices)
    adj_returns = adj_returns[:len(sig)]
    ic_adj = information_coefficient(sig, adj_returns)

    spread = roll_spread_estimate(prices)

    return {
        "ic_raw": round(ic_raw, 6),
        "ic_adjusted": round(ic_adj, 6),
        "roll_spread": round(spread, 6),
        "bounce_impact": round(ic_raw - ic_adj, 6),
    }


def random_baseline(n_observations: int, n_trials: int = 1000,
                    seed: int = 42) -> Dict[str, float]:
    """
    Bootstrap null distribution for hit rate.
    Returns percentiles to compare your signal against.
    """
    rng = np.random.RandomState(seed)
    hit_rates = []

    for _ in range(n_trials):
        random_signals = rng.choice([-1, 1], size=n_observations)
        random_returns = rng.randn(n_observations)
        hr = hit_rate(random_signals.astype(float), random_returns)
        hit_rates.append(hr)

    hit_rates = np.array(hit_rates)
    return {
        'mean': float(hit_rates.mean()),
        'std': float(hit_rates.std()),
        'p95': float(np.percentile(hit_rates, 95)),
        'p99': float(np.percentile(hit_rates, 99)),
    }


def bootstrap_ic_ci(signals: np.ndarray, returns: np.ndarray,
                    n_bootstrap: int = 1000, ci: float = 0.95) -> Tuple[float, float]:
    """
    Bootstrap confidence interval on the Information Coefficient (Spearman rank correlation).

    Returns (lower, upper) bounds at the given confidence level.
    """
    if len(signals) < 20:
        return (0.0, 0.0)

    rng = np.random.RandomState(42)
    ics = []
    n = len(signals)

    for _ in range(n_bootstrap):
        idx = rng.choice(n, size=n, replace=True)
        ic_val = information_coefficient(signals[idx], returns[idx])
        ics.append(ic_val)

    ics = np.array(ics)
    alpha = 1 - ci
    lower = float(np.percentile(ics, 100 * alpha / 2))
    upper = float(np.percentile(ics, 100 * (1 - alpha / 2)))
    return (lower, upper)


def bonferroni_correct(p_values: List[float], alpha: float = 0.05) -> List[bool]:
    """
    Apply Bonferroni correction for multiple testing.

    Returns a list of booleans indicating which signals are still significant
    after correction.
    """
    n = len(p_values)
    if n == 0:
        return []
    adjusted_alpha = alpha / n
    return [p < adjusted_alpha for p in p_values]


def compute_p_value(observed_hit_rate: float, n_observations: int,
                    null_rate: float = 0.5) -> float:
    """
    One-sided binomial test: is the hit rate significantly above 50%?
    """
    if n_observations < 20:
        return 1.0

    from scipy import stats
    k = int(observed_hit_rate * n_observations)
    result = stats.binomtest(k, n_observations, null_rate, alternative='greater')
    return float(result.pvalue)


def compute_signal_metrics(name: str, signals: np.ndarray,
                          returns: np.ndarray) -> SignalMetrics:
    """Compute all metrics for a single signal."""
    # Convert signal to probability for Brier score
    sig_prob = (np.clip(signals, -1, 1) + 1) / 2  # map [-1,1] to [0,1]
    outcomes = (returns > 0).astype(float)

    hr = hit_rate(signals, returns)
    bs = brier_score(sig_prob, outcomes)
    ic = information_coefficient(signals, returns)
    ic_lo, ic_hi = bootstrap_ic_ci(signals, returns)
    sh = signal_sharpe(signals, returns)
    sh_ann = annualized_sharpe(signals, returns)
    n = len(signals)
    pv = compute_p_value(hr, n)

    return SignalMetrics(
        name=name,
        hit_rate=hr,
        brier_score=bs,
        ic=ic,
        ic_lower=ic_lo,
        ic_upper=ic_hi,
        sharpe=sh,
        sharpe_annualized=sh_ann,
        n_observations=n,
        p_value=pv,
        significant=pv < 0.05,
    )


# ---------------------------------------------------------------------------
# Benchmark comparison functions
# ---------------------------------------------------------------------------

def buy_and_hold_return(returns: np.ndarray) -> float:
    """
    Buy-and-hold return over the period.

    Computes the cumulative compounded return from a series of per-bar returns.
    Useful as a naive benchmark: any signal-based strategy should be compared
    against the return you'd get by simply holding throughout.
    """
    if len(returns) == 0:
        return 0.0
    return float(np.prod(1 + returns) - 1)


def simple_momentum_hr(prices: np.ndarray, horizon: int = 20) -> float:
    """
    Hit rate of a simple momentum strategy: go long if the sum of the last
    *horizon* returns was positive, short otherwise.

    This serves as a benchmark hit rate.  A signal is only interesting if its
    directional accuracy materially exceeds what this trivial momentum rule
    achieves on the same data.

    Parameters
    ----------
    prices : np.ndarray
        Price series (not returns).  Returns are computed internally.
    horizon : int
        Look-back window in bars for the momentum signal.

    Returns
    -------
    float
        Hit rate of the momentum strategy.
    """
    if len(prices) < horizon + 2:
        return 0.5

    returns = np.diff(prices) / prices[:-1]
    correct = 0
    total = 0

    for i in range(horizon, len(returns) - 1):
        past_return = np.sum(returns[i - horizon:i])
        signal = np.sign(past_return)
        actual = np.sign(returns[i])
        if signal == 0 or actual == 0:
            continue
        total += 1
        if signal == actual:
            correct += 1

    if total < 10:
        return 0.5
    return float(correct / total)


# ---------------------------------------------------------------------------
# Equity curve & advanced benchmarks
# ---------------------------------------------------------------------------

def equity_curve(signals: np.ndarray, returns: np.ndarray,
                 cost_bps: float = 1.5) -> Dict[str, object]:
    """
    Compute cumulative PnL of a long/short strategy with transaction costs.

    Goes long when signal > 0, short when signal < 0.  Applies round-trip
    transaction cost (in basis points) on each position change.

    Parameters
    ----------
    signals : np.ndarray
        Signal values; only the sign matters.
    returns : np.ndarray
        Per-bar returns of the underlying.
    cost_bps : float
        Round-trip transaction cost in basis points (1 bp = 0.01%).

    Returns
    -------
    dict with cumulative_returns, gross_sharpe, net_sharpe, max_drawdown,
    calmar_ratio, total_return_pct, n_trades, cost_drag_bps.
    """
    n = min(len(signals), len(returns))
    signals = signals[:n]
    returns = returns[:n]

    positions = np.sign(signals)
    # Strategy gross returns per bar
    gross_returns = positions * returns

    # Detect position changes (trades)
    pos_changes = np.zeros(n)
    pos_changes[0] = 1.0 if positions[0] != 0 else 0.0
    pos_changes[1:] = np.abs(np.diff(positions)) > 0

    n_trades = int(pos_changes.sum())
    cost_per_trade = cost_bps / 10_000.0
    trade_costs = pos_changes * cost_per_trade

    net_returns = gross_returns - trade_costs

    # Cumulative wealth (proper compounding)
    gross_wealth = np.cumprod(1.0 + gross_returns)
    net_wealth = np.cumprod(1.0 + net_returns)

    # Sharpe ratios (per-tick, NOT annualized)
    def _sharpe(r: np.ndarray) -> float:
        if len(r) < 20 or r.std() < 1e-10:
            return 0.0
        return float(r.mean() / r.std())

    gross_sharpe = _sharpe(gross_returns)
    net_sharpe = _sharpe(net_returns)

    # Max drawdown on wealth curve
    gross_peak = np.maximum.accumulate(gross_wealth)
    gross_dd = (gross_peak - gross_wealth) / gross_peak
    max_dd_gross = float(gross_dd.max()) if len(gross_dd) > 0 else 0.0

    net_peak = np.maximum.accumulate(net_wealth)
    net_dd = (net_peak - net_wealth) / net_peak
    max_dd_net = float(net_dd.max()) if len(net_dd) > 0 else 0.0

    # Total returns
    gross_total = float(gross_wealth[-1] - 1.0) if len(gross_wealth) > 0 else 0.0
    net_total = float(net_wealth[-1] - 1.0) if len(net_wealth) > 0 else 0.0

    # Annualized return (minute bars: 252 days * 390 min)
    bars_per_year = 252 * 390
    holding_fraction = n / bars_per_year
    ann_gross = (1.0 + gross_total) ** (1.0 / max(holding_fraction, 0.01)) - 1.0
    ann_net = (1.0 + net_total) ** (1.0 / max(holding_fraction, 0.01)) - 1.0

    # Calmar ratio: annualized return / max drawdown
    calmar = float(ann_net / max_dd_net) if max_dd_net > 1e-10 else 0.0

    total_cost_drag = float(trade_costs.sum() * 10_000)  # back to bps

    return {
        'cumulative_returns': net_wealth - 1.0,
        'gross_sharpe': gross_sharpe,
        'net_sharpe': net_sharpe,
        'max_drawdown_gross': max_dd_gross,
        'max_drawdown_net': max_dd_net,
        'calmar_ratio': calmar,
        'total_return_gross_pct': float(gross_total * 100),
        'total_return_net_pct': float(net_total * 100),
        'ann_return_gross_pct': float(ann_gross * 100),
        'ann_return_net_pct': float(ann_net * 100),
        'n_trades': n_trades,
        'cost_drag_bps': total_cost_drag,
    }


def buy_and_hold_metrics(returns: np.ndarray) -> Dict[str, float]:
    """
    Benchmark metrics for a buy-and-hold strategy.

    Returns total return (%), Sharpe ratio, and max drawdown.
    """
    wealth = np.cumprod(1.0 + returns)
    total_return = float(wealth[-1] - 1.0) if len(wealth) > 0 else 0.0

    # Sharpe (per-tick)
    sharpe = 0.0
    if len(returns) >= 20 and returns.std() > 1e-10:
        sharpe = float(returns.mean() / returns.std())

    # Max drawdown on wealth curve
    peak = np.maximum.accumulate(wealth)
    dd = (peak - wealth) / peak
    max_dd = float(dd.max()) if len(dd) > 0 else 0.0

    return {
        'total_return_pct': total_return * 100,
        'sharpe': sharpe,
        'max_drawdown_pct': max_dd * 100,
    }


def simple_momentum_metrics(prices: np.ndarray, returns: np.ndarray,
                            horizon: int = 20) -> Dict[str, float]:
    """
    Benchmark: simple momentum strategy — long if price > price[t-horizon],
    short otherwise.

    Returns hit rate, information coefficient, and Sharpe ratio.
    """
    n = min(len(prices), len(returns))
    if n < horizon + 2:
        return {'hit_rate': 0.5, 'ic': 0.0, 'sharpe': 0.0}

    # Build momentum signal: sign(price[t] - price[t - horizon])
    mom_signals = np.zeros(n)
    for i in range(horizon, n):
        mom_signals[i] = np.sign(prices[i] - prices[i - horizon])

    # Slice to where we have valid signals
    valid_mask = np.abs(mom_signals) > 0
    if valid_mask.sum() < 20:
        return {'hit_rate': 0.5, 'ic': 0.0, 'sharpe': 0.0}

    valid_signals = mom_signals[valid_mask]
    valid_returns = returns[valid_mask]

    hr = hit_rate(valid_signals, valid_returns)
    ic = information_coefficient(valid_signals, valid_returns)
    sh = signal_sharpe(valid_signals, valid_returns)

    return {
        'hit_rate': hr,
        'ic': ic,
        'sharpe': sh,
    }


def brier_decomposition(predictions: np.ndarray,
                        outcomes: np.ndarray) -> Dict[str, float]:
    """
    Murphy (1973) decomposition of the Brier score into reliability,
    resolution, and uncertainty.

    Parameters
    ----------
    predictions : np.ndarray
        Probability predictions in [0, 1].
    outcomes : np.ndarray
        Binary outcomes in {0, 1}.

    Returns
    -------
    dict with reliability, resolution, uncertainty, brier_score.

    Notes
    -----
    Brier = reliability - resolution + uncertainty
    - reliability: lower is better (well-calibrated)
    - resolution: higher is better (predictions vary from base rate)
    - uncertainty: inherent, cannot be improved
    """
    predictions = np.clip(predictions, 0, 1)
    outcomes = outcomes.astype(float)
    n = len(predictions)

    if n < 10:
        return {
            'reliability': 0.0,
            'resolution': 0.0,
            'uncertainty': 0.25,
            'brier_score': 0.25,
        }

    base_rate = outcomes.mean()
    uncertainty = base_rate * (1 - base_rate)

    # Bin predictions into 10 bins for decomposition
    n_bins = 10
    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_indices = np.digitize(predictions, bin_edges[1:-1])  # 0..n_bins-1

    reliability = 0.0
    resolution = 0.0

    for k in range(n_bins):
        mask = bin_indices == k
        n_k = mask.sum()
        if n_k == 0:
            continue

        mean_pred_k = predictions[mask].mean()
        mean_outcome_k = outcomes[mask].mean()

        reliability += n_k * (mean_pred_k - mean_outcome_k) ** 2
        resolution += n_k * (mean_outcome_k - base_rate) ** 2

    reliability /= n
    resolution /= n

    bs = reliability - resolution + uncertainty

    return {
        'reliability': float(reliability),
        'resolution': float(resolution),
        'uncertainty': float(uncertainty),
        'brier_score': float(bs),
    }


def magnitude_filtered_regime_hr(signals: np.ndarray, returns: np.ndarray,
                                 volatilities: np.ndarray,
                                 min_return_magnitude: float = 0.0001
                                 ) -> Dict[str, float]:
    """
    Hit rate split by volatility regime, filtering out tiny returns.

    Splits data at the median volatility into low-vol and high-vol regimes,
    then computes directional accuracy on each subset after removing returns
    with |return| < min_return_magnitude.

    Parameters
    ----------
    signals : np.ndarray
        Signal values.
    returns : np.ndarray
        Realized returns.
    volatilities : np.ndarray
        Per-bar volatility estimates (same length as signals).
    min_return_magnitude : float
        Filter out |return| < this value.

    Returns
    -------
    dict with low_vol_hr, high_vol_hr, low_vol_n, high_vol_n,
    filtered_difference.
    """
    n = min(len(signals), len(returns), len(volatilities))
    signals = signals[:n]
    returns = returns[:n]
    volatilities = volatilities[:n]

    # Magnitude filter
    mag_mask = np.abs(returns) >= min_return_magnitude

    if mag_mask.sum() < 20:
        return {
            'low_vol_hr': 0.5,
            'high_vol_hr': 0.5,
            'low_vol_n': 0,
            'high_vol_n': 0,
            'filtered_difference': 0.0,
        }

    vol_median = np.median(volatilities[mag_mask])

    low_vol_mask = mag_mask & (volatilities <= vol_median)
    high_vol_mask = mag_mask & (volatilities > vol_median)

    def _regime_hr(mask):
        if mask.sum() < 10:
            return 0.5, int(mask.sum())
        correct = np.sign(signals[mask]) == np.sign(returns[mask])
        return float(correct.mean()), int(mask.sum())

    low_hr, low_n = _regime_hr(low_vol_mask)
    high_hr, high_n = _regime_hr(high_vol_mask)

    return {
        'low_vol_hr': low_hr,
        'high_vol_hr': high_hr,
        'low_vol_n': low_n,
        'high_vol_n': high_n,
        'filtered_difference': low_hr - high_hr,
    }
