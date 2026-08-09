"""
Setup Validator — tests whether screener setups historically produce returns.

Integrated into Raven's backtesting pipeline. Called after the scanner finds
candidates to filter EDGE setups from TRAP setups before alerting.

Usage:
    from src.backtesting.setup_validator import validate_setup, validate_batch

    result = validate_setup('NKE', 'oversold')
    # Returns: {'ticker': 'NKE', 'setup': 'oversold', 'verdict': 'EDGE', 'hit_rate_20d': 68.2, ...}

    results = validate_batch(['NKE', 'CELH', 'QCOM'], 'oversold')
    # Returns: list of results, sorted by edge strength
"""
import warnings
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings('ignore')


# ─── VIX regime classification ───

VIX_REGIME_THRESHOLDS = {
    'LOW': (0, 16),
    'NORMAL': (16, 22),
    'ELEVATED': (22, 30),
    'CRISIS': (30, float('inf')),
}

# Ordered so iteration matches ascending VIX
VIX_REGIME_ORDER = ['LOW', 'NORMAL', 'ELEVATED', 'CRISIS']


def _classify_vix_regime(vix_value: float) -> str:
    """Classify a VIX level into a regime bucket."""
    for regime, (lo, hi) in VIX_REGIME_THRESHOLDS.items():
        if lo <= vix_value < hi:
            return regime
    return 'CRISIS'  # fallback for extreme values


def _get_current_regime() -> Optional[dict]:
    """
    Fetch current ^VIX and classify the regime.
    Returns {'vix': float, 'regime': str} or None on failure.
    """
    try:
        vix = yf.download('^VIX', period='5d', progress=False)
        if vix.empty:
            return None
        if isinstance(vix.columns, pd.MultiIndex):
            vix.columns = vix.columns.get_level_values(0)
        current_vix = float(vix['Close'].dropna().iloc[-1])
        return {'vix': round(current_vix, 2), 'regime': _classify_vix_regime(current_vix)}
    except Exception:
        return None


def _get_regime_at_date(date, vix_history: pd.Series) -> Optional[str]:
    """
    Classify VIX regime at a historical date using cached VIX data.
    Uses the closest prior date if exact match isn't available.
    """
    if vix_history is None or vix_history.empty:
        return None
    try:
        # Find closest date at or before the target
        valid = vix_history.loc[:date]
        if valid.empty:
            return None
        return _classify_vix_regime(float(valid.iloc[-1]))
    except Exception:
        return None


def _fetch_vix_history(start, end) -> Optional[pd.Series]:
    """Fetch ^VIX close prices for a date range. Returns Series indexed by date, or None."""
    try:
        vix = yf.download('^VIX', start=start, end=end, progress=False)
        if vix.empty:
            return None
        if isinstance(vix.columns, pd.MultiIndex):
            vix.columns = vix.columns.get_level_values(0)
        series = vix['Close'].dropna()
        # Normalize index to date-only for alignment with daily price data
        series.index = series.index.normalize()
        return series
    except Exception:
        return None


def _compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/period, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1/period, min_periods=period).mean()
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def _compute_macd(series: pd.Series, fast=12, slow=26, signal=9):
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def _add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['RSI'] = _compute_rsi(df['Close'])
    df['MACD'], df['MACD_signal'], df['MACD_hist'] = _compute_macd(df['Close'])
    df['BB_mid'] = df['Close'].rolling(20).mean()
    df['BB_std'] = df['Close'].rolling(20).std()
    df['BB_upper'] = df['BB_mid'] + 2 * df['BB_std']
    df['BB_lower'] = df['BB_mid'] - 2 * df['BB_std']
    df['EMA10'] = df['Close'].ewm(span=10, adjust=False).mean()
    df['EMA20'] = df['Close'].ewm(span=20, adjust=False).mean()
    df['EMA50'] = df['Close'].ewm(span=50, adjust=False).mean()
    df['SMA20'] = df['Close'].rolling(20).mean()
    df['SMA50'] = df['Close'].rolling(50).mean()
    df['SMA200'] = df['Close'].rolling(200).mean()
    df['Vol_SMA20'] = df['Volume'].rolling(20).mean()
    df['Rel_Vol'] = df['Volume'] / df['Vol_SMA20']
    df['Change_pct'] = df['Close'].pct_change() * 100
    df['Volatility'] = df['Close'].pct_change().rolling(20).std() * 100
    return df


# ─── Setup condition masks ───

SETUP_CONDITIONS = {
    'oversold': lambda df: df['RSI'] < 30,
    'deep_oversold': lambda df: df['RSI'] < 20,
    'overbought': lambda df: df['RSI'] > 70,
    'extreme_overbought': lambda df: df['RSI'] > 80,
    'coiling': lambda df: (
        (df['Volatility'] < 2) &
        (df['RSI'].between(45, 60)) &
        (df['MACD_hist'] > 0) &
        (df['Close'] > df['EMA50'])
    ),
    'basing': lambda df: (
        (df['RSI'].between(35, 50)) &
        (df['MACD_hist'] > 0) &
        (df['MACD_hist'].shift(1) < 0) &
        (df['Change_pct'] > 0)
    ),
    'accumulation': lambda df: (
        (df['Rel_Vol'] > 1.8) &
        (df['Change_pct'].between(-2, 2)) &
        (df['RSI'].between(40, 65))
    ),
    'breakout': lambda df: (
        (df['RSI'].between(55, 80)) &
        (df['MACD_hist'] > 0) &
        (df['Rel_Vol'] > 1.5) &
        (df['Change_pct'] > 2)
    ),
    'reversal': lambda df: (df['RSI'] < 25) & (df['Rel_Vol'] > 2.0),
    'momentum_shift': lambda df: (
        (df['RSI'].between(48, 65)) &
        (df['MACD'] > 0) &
        (df['MACD'].shift(1) < 0)
    ),
    'macd_bullish_cross': lambda df: (df['MACD_hist'] > 0) & (df['MACD_hist'].shift(1) < 0),
    'gap_down': lambda df: (df['Open'] / df['Close'].shift(1) - 1) * 100 < -5,
    'gap_up': lambda df: (df['Open'] / df['Close'].shift(1) - 1) * 100 > 5,
    'qullamaggie': lambda df: (
        (df['Close'] > df['EMA10']) &
        (df['EMA10'] > df['SMA20']) &
        (df['SMA20'] > df['SMA50']) &
        (df['SMA50'] > df['SMA200']) &
        (df['RSI'].between(50, 75))
    ),
    'pullback_8w': lambda df: (
        (df['SMA50'] > df['SMA200']) &
        (df['Close'] > df['SMA200']) &
        (df['Close'] < df['SMA20']) &
        (df['Close'] > df['SMA50']) &
        (((df['Close'] - df['SMA50']) / df['SMA50'] * 100) <= 5) &
        (df['RSI'].between(35, 60))
    ),
}

# Map scanner preset names to validator setup names
SCANNER_TO_VALIDATOR = {
    'oversold': 'oversold',
    'overbought': 'overbought',
    'coiling': 'coiling',
    'basing': 'basing',
    'accumulation': 'accumulation',
    'momentum': 'momentum_shift',
    'short_squeeze': 'reversal',
    'gap_up': 'gap_up',
    'gap_down': 'gap_down',
    'big_movers_up': 'gap_up',
    'big_movers_down': 'gap_down',
    'qullamaggie': 'qullamaggie',
    'pullback_8w': 'pullback_8w',
}

FORWARD_DAYS = [1, 3, 5, 10, 20]


def _compute_return_stats(returns: list) -> dict:
    """Compute hit rate, PF, and distribution stats from a list of % returns."""
    if not returns:
        return {'n': 0}
    arr = np.array(returns)
    wins = arr[arr > 0]
    losses = arr[arr <= 0]
    return {
        'n': len(arr),
        'hit_rate': round(len(wins) / len(arr) * 100, 1),
        'avg_return': round(float(np.mean(arr)), 2),
        'median_return': round(float(np.median(arr)), 2),
        'best': round(float(np.max(arr)), 2),
        'worst': round(float(np.min(arr)), 2),
        'profit_factor': round(
            abs(np.sum(wins) / np.sum(losses)) if len(losses) > 0 and np.sum(losses) != 0 else 99.0,
            2
        ),
    }


def _compute_forward_returns(
    df: pd.DataFrame,
    mask: pd.Series,
    forward_days: list,
    regime_data: Optional[pd.Series] = None,
) -> tuple:
    """
    Compute forward returns for instances where mask is True.

    If regime_data is provided (a Series of VIX values aligned with df's index),
    also computes per-regime breakdowns.

    Returns:
        (results_dict, regime_breakdown_dict)
        regime_breakdown_dict is empty if regime_data is None.
    """
    # Collect raw returns and their regime labels per horizon
    horizon_returns = {days: [] for days in forward_days}
    horizon_regimes = {days: [] for days in forward_days}

    for idx_pos in range(len(df)):
        if not mask.iloc[idx_pos]:
            continue
        entry = df['Close'].iloc[idx_pos]
        entry_date = df.index[idx_pos]

        # Determine regime at entry (if VIX data available)
        entry_regime = None
        if regime_data is not None:
            entry_regime = _get_regime_at_date(entry_date, regime_data)

        for days in forward_days:
            future_pos = idx_pos + days
            if future_pos >= len(df):
                continue
            exit_ = df['Close'].iloc[future_pos]
            ret = (exit_ / entry - 1) * 100
            horizon_returns[days].append(ret)
            horizon_regimes[days].append(entry_regime)

    # Aggregate overall stats
    results = {}
    for days in forward_days:
        results[f'{days}d'] = _compute_return_stats(horizon_returns[days])

    # Aggregate per-regime stats
    regime_breakdown = {}
    if regime_data is not None:
        for days in forward_days:
            key = f'{days}d'
            for regime in VIX_REGIME_ORDER:
                regime_rets = [
                    r for r, rg in zip(horizon_returns[days], horizon_regimes[days])
                    if rg == regime
                ]
                if not regime_rets:
                    continue
                if regime not in regime_breakdown:
                    regime_breakdown[regime] = {}
                stats = _compute_return_stats(regime_rets)
                regime_breakdown[regime][f'n_{key}'] = stats['n']
                regime_breakdown[regime][f'hit_rate_{key}'] = stats.get('hit_rate', 0)
                regime_breakdown[regime][f'pf_{key}'] = stats.get('profit_factor', 0)

        # Add total instance count per regime
        for regime in list(regime_breakdown.keys()):
            # Use the longest available horizon for 'n'
            for days in reversed(forward_days):
                key = f'n_{days}d'
                if key in regime_breakdown[regime]:
                    regime_breakdown[regime]['n'] = regime_breakdown[regime][key]
                    break

    return results, regime_breakdown


def _compute_walkforward_returns(df, mask, forward_days, train_months=12, purge_days=21, test_months=3):
    """
    Walk-forward validation: train on train_months, skip purge_days, test on test_months, roll forward.
    Returns aggregate stats across all test windows, plus per-window breakdown.

    This catches signal decay that full-sample validation misses.
    """
    results = {}
    total_bars = len(df)
    train_bars = train_months * 21  # approx trading days per month
    purge_bars = purge_days
    test_bars = test_months * 21
    step_bars = test_bars  # non-overlapping test windows

    for days in forward_days:
        all_returns = []
        windows = []

        start = 0
        while start + train_bars + purge_bars + test_bars + days <= total_bars:
            train_end = start + train_bars
            test_start = train_end + purge_bars
            test_end = test_start + test_bars

            # Collect returns from mask hits in the test window only
            window_returns = []
            for idx_pos in range(test_start, min(test_end, total_bars)):
                if not mask.iloc[idx_pos]:
                    continue
                future_pos = idx_pos + days
                if future_pos >= total_bars:
                    continue
                entry = df['Close'].iloc[idx_pos]
                exit_ = df['Close'].iloc[future_pos]
                ret = (exit_ / entry - 1) * 100
                window_returns.append(ret)
                all_returns.append(ret)

            if window_returns:
                arr = np.array(window_returns)
                wins = arr[arr > 0]
                windows.append({
                    'start_date': df.index[test_start].strftime('%Y-%m-%d') if hasattr(df.index[test_start], 'strftime') else str(df.index[test_start]),
                    'end_date': df.index[min(test_end - 1, total_bars - 1)].strftime('%Y-%m-%d') if hasattr(df.index[min(test_end - 1, total_bars - 1)], 'strftime') else '',
                    'n': len(arr),
                    'hit_rate': round(len(wins) / len(arr) * 100, 1),
                    'avg_return': round(float(np.mean(arr)), 2),
                })

            start += step_bars

        if not all_returns:
            results[f'{days}d'] = {'n': 0, 'n_windows': 0}
            continue

        arr = np.array(all_returns)
        wins = arr[arr > 0]
        losses = arr[arr <= 0]

        results[f'{days}d'] = {
            'n': len(arr),
            'n_windows': len(windows),
            'hit_rate': round(len(wins) / len(arr) * 100, 1),
            'avg_return': round(float(np.mean(arr)), 2),
            'profit_factor': round(abs(np.sum(wins) / np.sum(losses)) if len(losses) > 0 and np.sum(losses) != 0 else 99.0, 2),
            'windows': windows,
            'consistency': round(sum(1 for w in windows if w['hit_rate'] > 50) / len(windows) * 100, 1) if windows else 0,
        }

    return results


def validate_setup(
    ticker: str,
    setup: str,
    years: int = 3,
    forward_days: list = None,
) -> Optional[dict]:
    """
    Validate whether a setup has historical edge for a ticker.

    Returns dict with:
        ticker, setup, total_bars, instances_found, forward_returns,
        verdict (EDGE/NEUTRAL/TRAP), current_in_setup, summary
    """
    if forward_days is None:
        forward_days = FORWARD_DAYS

    if setup not in SETUP_CONDITIONS:
        return None

    end = datetime.now()
    start = end - timedelta(days=years * 365)

    try:
        df = yf.download(ticker, start=start, end=end, progress=False)
        if df.empty or len(df) < 100:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
    except Exception:
        return None

    df = _add_indicators(df)
    df = df.dropna()
    if len(df) < 50:
        return None

    # Fetch VIX history for regime-conditional analysis
    vix_history = _fetch_vix_history(start, end)
    current_regime_info = _get_current_regime()

    mask = SETUP_CONDITIONS[setup](df)
    total_instances = int(mask.sum())

    if total_instances == 0:
        result = {
            'ticker': ticker,
            'setup': setup,
            'total_bars': len(df),
            'instances_found': 0,
            'verdict': 'NO_DATA',
            'summary': f'{ticker} has never triggered {setup} in {years}yr',
        }
        if current_regime_info:
            result['current_regime'] = current_regime_info
        return result

    fwd, regime_breakdown = _compute_forward_returns(df, mask, forward_days, regime_data=vix_history)

    # Walk-forward validation
    wf = _compute_walkforward_returns(df, mask, forward_days)

    # Determine verdict based on 10d and 20d performance
    verdict = 'NEUTRAL'
    best_horizon = None
    best_hr = 0

    for period_key in ['10d', '20d', '5d']:
        stats = fwd.get(period_key, {})
        n = stats.get('n', 0)
        hr = stats.get('hit_rate', 50)
        pf = stats.get('profit_factor', 1.0)

        if n >= 10 and hr > 55 and pf > 1.3:
            if hr > best_hr:
                verdict = 'EDGE'
                best_hr = hr
                best_horizon = period_key
        elif n >= 15 and hr < 40 and pf < 0.8:
            verdict = 'TRAP'
            best_horizon = period_key
            break

    # Regime-conditional verdict adjustment:
    # If EDGE overall but the current regime shows TRAP-like stats, downgrade to NEUTRAL
    regime_note = None
    if verdict == 'EDGE' and current_regime_info and regime_breakdown:
        cur_regime = current_regime_info['regime']
        regime_stats = regime_breakdown.get(cur_regime, {})
        if best_horizon:
            regime_hr = regime_stats.get(f'hit_rate_{best_horizon}', None)
            regime_pf = regime_stats.get(f'pf_{best_horizon}', None)
            regime_n = regime_stats.get(f'n_{best_horizon}', 0)
            if regime_n >= 3 and regime_hr is not None and regime_pf is not None:
                if regime_hr < 40 and regime_pf < 0.8:
                    verdict = 'NEUTRAL'
                    regime_note = (
                        f"Downgraded from EDGE: {regime_hr}% HR in current "
                        f"{cur_regime} regime (VIX {current_regime_info['vix']})"
                    )

    # Walk-forward consistency downgrade:
    # If EDGE overall but the setup only wins in < 40% of test windows, downgrade.
    wf_note = None
    wf_consistency = wf.get('10d', {}).get('consistency', 0) if wf else 0
    if verdict == 'EDGE' and wf:
        # Check the best_horizon first, fall back to 10d
        check_key = best_horizon if best_horizon else '10d'
        wf_stats = wf.get(check_key, {})
        consistency = wf_stats.get('consistency', 0)
        n_windows = wf_stats.get('n_windows', 0)
        if n_windows >= 2 and consistency < 40:
            verdict = 'NEUTRAL'
            wf_note = (
                f"full-sample EDGE but inconsistent across time windows "
                f"({consistency}% consistency, {n_windows} windows)"
            )
            wf_consistency = consistency

    # Build summary with regime context
    if verdict == 'EDGE':
        stats = fwd[best_horizon]
        summary = f"{best_horizon} edge: {stats['hit_rate']}% HR, {stats['profit_factor']}x PF across {stats['n']} instances"
        # Append regime-specific HR if available
        if current_regime_info and regime_breakdown:
            cur_regime = current_regime_info['regime']
            regime_hr_key = f'hit_rate_{best_horizon}'
            regime_stats = regime_breakdown.get(cur_regime, {})
            if regime_hr_key in regime_stats:
                summary += f", {regime_stats[regime_hr_key]}% in current {cur_regime} vol regime"
    elif verdict == 'TRAP':
        stats = fwd[best_horizon]
        summary = f"TRAP on {best_horizon}: {stats['hit_rate']}% HR, {stats['profit_factor']}x PF — historically loses"
    else:
        summary = f"Neutral — no strong edge or trap signal across {total_instances} instances"
        if wf_note:
            summary += f" ({wf_note})"
        elif regime_note:
            summary += f" ({regime_note})"

    result = {
        'ticker': ticker,
        'setup': setup,
        'total_bars': len(df),
        'instances_found': total_instances,
        'frequency': f"1 every {len(df) // max(total_instances, 1)} bars",
        'forward_returns': fwd,
        'verdict': verdict,
        'best_horizon': best_horizon,
        'summary': summary,
        'current_in_setup': bool(mask.iloc[-1]) if len(mask) > 0 else False,
        'current_rsi': round(float(df['RSI'].iloc[-1]), 1),
        'walkforward': wf,
        'wf_consistency': wf_consistency,
    }

    # Attach walk-forward note if present
    if wf_note:
        result['wf_note'] = wf_note

    # Attach regime data if available
    if current_regime_info:
        result['current_regime'] = current_regime_info
    if regime_breakdown:
        result['regime_breakdown'] = regime_breakdown
    if regime_note:
        result['regime_note'] = regime_note

    return result


def validate_batch(
    tickers: list,
    setup: str,
    years: int = 3,
) -> list:
    """
    Validate a setup across multiple tickers. Returns results sorted by edge strength.
    Edges first, then neutrals, then traps.
    """
    results = []
    for ticker in tickers:
        result = validate_setup(ticker, setup, years)
        if result:
            results.append(result)

    # Sort: EDGE first (by best hit rate), then NEUTRAL, then TRAP
    verdict_order = {'EDGE': 0, 'NEUTRAL': 1, 'NO_DATA': 2, 'TRAP': 3}
    results.sort(key=lambda r: (
        verdict_order.get(r['verdict'], 2),
        -r.get('forward_returns', {}).get('10d', {}).get('hit_rate', 0),
    ))
    return results


def get_validator_for_preset(preset: str) -> Optional[str]:
    """Map a scanner preset name to the corresponding validator setup name."""
    return SCANNER_TO_VALIDATOR.get(preset)
