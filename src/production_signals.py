"""
Production signal generator — daily ensemble direction predictions.

Extracts the validated wave10 signal logic (64.8% accuracy, 304 holdout windows)
into a production-ready module that generates daily predictions for a symbol watchlist.

Usage:
    from src.production_signals import generate_daily_signals
    predictions = generate_daily_signals()  # returns list of SignalPrediction dicts

The signal computation, normalization, gating, and ensemble logic are copied
directly from run_wave10_real.py with zero refactoring to preserve the validated
behavior. Any change to the signal math must be re-validated against wave10.

Critical: training forward returns stop at tr_e - FWD (no look-ahead).
Critical: signal normalization uses only data up to training cutoff.
"""
import logging
import math
import os
import warnings
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

import numpy as np

warnings.filterwarnings('ignore')

logger = logging.getLogger("production_signals")

FWD = 21  # 21-day forward horizon

# ── Watchlist ─────────────────────────────────────────────────────────

WATCHLIST = [
    # ETFs
    'SPY', 'QQQ', 'IWM', 'DIA', 'VTI', 'XLK', 'XLF', 'XLE', 'XLV',
    'XLI', 'XLP', 'XLY', 'XLU', 'XLRE', 'XLB', 'XLC', 'ITA', 'ARKK',
    # Large-cap
    'AAPL', 'MSFT', 'NVDA', 'GOOGL', 'AMZN', 'META', 'TSLA', 'AMD',
    'NFLX', 'CRM', 'ORCL', 'INTC', 'AVGO', 'ADBE',
    # Mid-cap
    'CRWD', 'DDOG', 'ZS', 'NET', 'SNOW', 'PANW', 'FTNT', 'SHOP',
    'HOOD', 'SOFI', 'NOW', 'AEHR', 'IREN',
    # Small-cap
    'OPEN', 'AEHR', 'TLRY', 'ACHR', 'OKLO',
]

SECTOR_MAP = {
    'AAPL': 'XLK', 'MSFT': 'XLK', 'NVDA': 'XLK', 'AMD': 'XLK', 'INTC': 'XLK',
    'AVGO': 'XLK', 'ADBE': 'XLK', 'CRM': 'XLK', 'ORCL': 'XLK', 'NOW': 'XLK',
    'CRWD': 'XLK', 'DDOG': 'XLK', 'ZS': 'XLK', 'NET': 'XLK', 'SNOW': 'XLK',
    'PANW': 'XLK', 'FTNT': 'XLK', 'AEHR': 'XLK', 'IREN': 'XLK',
    'GOOGL': 'XLC', 'META': 'XLC', 'NFLX': 'XLC',
    'AMZN': 'XLY', 'TSLA': 'XLY', 'SHOP': 'XLY',
    'HOOD': 'XLF', 'SOFI': 'XLF',
    'OPEN': 'XLRE', 'ACHR': 'XLI', 'OKLO': 'XLE',
    'TLRY': 'XLP',
    'VTI': 'SPY', 'DIA': 'SPY', 'IWM': 'SPY', 'ARKK': 'XLK',
}

ETFS = {
    'SPY', 'QQQ', 'IWM', 'DIA', 'VTI', 'XLK', 'XLF', 'XLE', 'XLV',
    'XLI', 'XLP', 'XLY', 'XLU', 'XLRE', 'XLB', 'XLC', 'ITA', 'ARKK',
}

LARGE_CAPS = {
    'AAPL', 'MSFT', 'NVDA', 'GOOGL', 'AMZN', 'META', 'TSLA', 'AMD',
    'NFLX', 'CRM', 'ORCL', 'INTC', 'AVGO', 'ADBE',
}

SMALL_CAPS = {'OPEN', 'AEHR', 'TLRY', 'ACHR', 'OKLO'}


# ── Category-specific configs (locked from run_cat_push70.py) ─────────

CONFIGS = {
    'ETF': {
        'train_days': 300, 'top_k': 8, 'min_agree': 5,
        'gate_hr': 0.60, 'gate_n': 12,
    },
    'LARGE': {
        'train_days': 300, 'top_k': 8, 'min_agree': 4,
        'gate_hr': 0.65, 'gate_n': 15,
    },
    'MID': {
        'train_days': 300, 'top_k': 8, 'min_agree': 5,
        'gate_hr': 0.60, 'gate_n': 12,
    },
    'SMALL': {
        'train_days': 300, 'top_k': 8, 'min_agree': 6,
        'gate_hr': 0.65, 'gate_n': 12,
    },
}


def get_category(sym: str) -> str:
    if sym in ETFS:
        return 'ETF'
    if sym in SMALL_CAPS:
        return 'SMALL'
    if sym in LARGE_CAPS:
        return 'LARGE'
    return 'MID'


# ── Market data (fetched once per run) ────────────────────────────────

_market_cache = {}


def _fetch_market_data():
    """Fetch VIX, SPY breadth, and sector ETF prices. Cached per run."""
    import yfinance as yf

    if _market_cache:
        return _market_cache

    logger.info("Fetching market data (VIX, SPY, sector ETFs)...")

    # VIX
    vix_df = yf.download('^VIX', period='500d', interval='1d', progress=False)
    if hasattr(vix_df.columns, 'levels') and len(vix_df.columns.levels) > 1:
        vix_df.columns = vix_df.columns.get_level_values(0)
    vix_map = {d.strftime('%Y-%m-%d'): float(v)
               for d, v in zip(vix_df.index, vix_df['Close'])}

    # SPY breadth
    spy_df = yf.download('SPY', period='500d', interval='1d', progress=False)
    if hasattr(spy_df.columns, 'levels') and len(spy_df.columns.levels) > 1:
        spy_df.columns = spy_df.columns.get_level_values(0)
    spy_prices = spy_df['Close'].values.astype(float)
    spy_dates = [d.strftime('%Y-%m-%d') for d in spy_df.index]
    spy_breadth_map = {}
    for i in range(50, len(spy_prices)):
        ma50 = np.mean(spy_prices[i - 50:i])
        spy_breadth_map[spy_dates[i]] = 1.0 if spy_prices[i] > ma50 else -1.0

    # Sector ETFs
    sector_etfs_needed = list(set(SECTOR_MAP.values()))
    sector_prices = {}
    for etf in sector_etfs_needed:
        df = yf.download(etf, period='500d', interval='1d', progress=False)
        if not df.empty:
            if hasattr(df.columns, 'levels') and len(df.columns.levels) > 1:
                df.columns = df.columns.get_level_values(0)
            sector_prices[etf] = {d.strftime('%Y-%m-%d'): float(v)
                                  for d, v in zip(df.index, df['Close'])}

    _market_cache['vix_map'] = vix_map
    _market_cache['spy_breadth_map'] = spy_breadth_map
    _market_cache['sector_prices'] = sector_prices
    logger.info(f"  Loaded VIX ({len(vix_map)} days), SPY breadth, {len(sector_prices)} sector ETFs")
    return _market_cache


# ── Signal computation (exact copy from run_wave10_real.py) ───────────
# DO NOT REFACTOR — this is validated code. Changes must be re-validated.

def build_signals(prices, volume, high, low, opn, dates, n, sector_etf=None):
    """13 signals, unnormalized. Exact copy from wave10."""
    mkt = _fetch_market_data()
    vix_map = mkt['vix_map']
    spy_breadth_map = mkt['spy_breadth_map']
    sector_prices = mkt['sector_prices']

    log_ret = np.zeros(n)
    log_ret[1:] = np.diff(np.log(np.maximum(prices, 1e-8)))
    sigs = {}

    # 1. OBV divergence
    obv = np.zeros(n)
    for i in range(1, n):
        obv[i] = obv[i - 1] + (volume[i] if prices[i] > prices[i - 1] else
                                -volume[i] if prices[i] < prices[i - 1] else 0)
    s = np.zeros(n)
    for i in range(10, n):
        s[i] = (obv[i] - obv[i - 10]) / max(abs(obv[i - 10]), 1)
        if i >= 5:
            s[i] -= (prices[i] - prices[i - 5]) / prices[i - 5]
    sigs['obv'] = s

    # 2. MR + volume
    rsi = np.full(n, 50.0)
    for i in range(15, n):
        ch = np.diff(prices[i - 14:i + 1])
        g, l = ch[ch > 0], -ch[ch < 0]
        ag = np.mean(g) if len(g) > 0 else 0
        al = np.mean(l) if len(l) > 0 else 1e-8
        rsi[i] = 100 - 100 / (1 + ag / al)
    rv = np.ones(n)
    for i in range(20, n):
        av = np.mean(volume[i - 20:i])
        rv[i] = volume[i] / av if av > 0 else 1
    sigs['mr'] = ((50 - rsi) / 50) * np.where(rv > 1.5, 1.5, 1.0)

    # 3. Gap trend
    gap = np.zeros(n)
    for i in range(1, n):
        gap[i] = (opn[i] - prices[i - 1]) / prices[i - 1] if prices[i - 1] > 0 else 0
    s = np.zeros(n)
    for i in range(20, n):
        s[i] = np.sum(gap[i - 5:i]) + 0.5 * (prices[i] - prices[i - 20]) / prices[i - 20]
    sigs['gap'] = s

    # 4. Range contrarian
    s = np.zeros(n)
    for i in range(20, n):
        hi, lo = np.max(prices[i - 20:i + 1]), np.min(prices[i - 20:i + 1])
        s[i] = -((prices[i] - lo) / (hi - lo) - 0.5) if hi - lo > 1e-8 else 0
    sigs['range'] = s

    # 5. Momentum 20d
    s = np.zeros(n)
    for i in range(20, n):
        s[i] = (prices[i] - prices[i - 20]) / prices[i - 20]
    sigs['mom'] = s

    # 6. Contrarian 5d
    s = np.zeros(n)
    for i in range(5, n):
        s[i] = -(prices[i] - prices[i - 5]) / prices[i - 5]
    sigs['cmom'] = s

    # 7. Volume surge
    s = np.zeros(n)
    for i in range(20, n):
        av = np.mean(volume[i - 20:i])
        if av > 0 and volume[i] > av * 1.5:
            s[i] = 1.0 if prices[i] > opn[i] else -1.0
    sigs['vsurge'] = s

    # 8. VIX regime
    s = np.zeros(n)
    vix_arr = np.zeros(n)
    for i, d in enumerate(dates):
        vix_arr[i] = vix_map.get(d, vix_arr[i - 1] if i > 0 else 20)
    for i in range(100, n):
        s[i] = 0.5 - np.sum(vix_arr[:i] <= vix_arr[i]) / i
    sigs['vix'] = s

    # 9. Relative strength vs sector
    s = np.zeros(n)
    if sector_etf and sector_etf in sector_prices:
        sp = sector_prices[sector_etf]
        sec_arr = np.zeros(n)
        for i, d in enumerate(dates):
            sec_arr[i] = sp.get(d, sec_arr[i - 1] if i > 0 else 0)
        for i in range(20, n):
            if sec_arr[i - 20] > 0 and prices[i - 20] > 0:
                s[i] = (prices[i] - prices[i - 20]) / prices[i - 20] - \
                       (sec_arr[i] - sec_arr[i - 20]) / sec_arr[i - 20]
    sigs['relstr'] = s

    # 10. Bollinger
    s = np.zeros(n)
    for i in range(20, n):
        w = prices[i - 19:i + 1]
        mu, sd = np.mean(w), np.std(w)
        if sd > 1e-8:
            s[i] = -(prices[i] - mu) / sd
    sigs['boll'] = s

    # 11. A/D line
    ad = np.zeros(n)
    for i in range(1, n):
        clv = ((prices[i] - low[i]) - (high[i] - prices[i]))
        rng = high[i] - low[i]
        if rng > 1e-8:
            clv /= rng
        ad[i] = ad[i - 1] + clv * volume[i]
    s = np.zeros(n)
    for i in range(20, n):
        if abs(ad[i - 20]) > 1e-8:
            s[i] = (ad[i] - ad[i - 20]) / max(abs(ad[i - 20]), 1) - \
                   (prices[i] - prices[i - 20]) / prices[i - 20]
    sigs['ad'] = s

    # 12. ATR expansion
    atr_v = np.zeros(n)
    for i in range(1, n):
        atr_v[i] = max(high[i] - low[i], abs(high[i] - prices[i - 1]),
                       abs(low[i] - prices[i - 1]))
    s = np.zeros(n)
    for i in range(20, n):
        aa = np.mean(atr_v[i - 20:i])
        if aa > 1e-8 and atr_v[i] / aa > 1.5:
            s[i] = 1.0 if prices[i] > opn[i] else -1.0
    sigs['atr_exp'] = s

    # 13. Market breadth
    s = np.zeros(n)
    for i, d in enumerate(dates):
        s[i] = spy_breadth_map.get(d, 0)
    sigs['breadth'] = s

    return sigs, vix_arr, log_ret


def normalize_signals_to(sigs, cutoff):
    """Normalize each signal using std computed only up to cutoff (no future)."""
    normed = {}
    for k, v in sigs.items():
        segment = v[:cutoff]
        std = np.std(segment)
        if std > 1e-8:
            normed[k] = v / std
        else:
            normed[k] = v.copy()
    return normed


# ── Production forward pass ───────────────────────────────────────────

def generate_signal_for_symbol(sym: str, df, cfg: dict) -> Optional[dict]:
    """
    Generate a single prediction for one symbol using today's data.

    Uses the last `train_days` as training window to rank signals and
    compute gates, then predicts direction for today (the last bar).

    Returns dict with direction, confidence, signals_used, training_hr
    or None if gates reject the signal.
    """
    prices = df['Close'].values.astype(float)
    volume = df['Volume'].values.astype(float)
    high_p = df['High'].values.astype(float)
    low_p = df['Low'].values.astype(float)
    opn_p = df['Open'].values.astype(float)
    dates = [d.strftime('%Y-%m-%d') for d in df.index]
    n = len(prices)

    if n < cfg['train_days'] + 100:
        return None

    sector_etf = SECTOR_MAP.get(sym)
    raw_sigs, vix_arr, log_ret = build_signals(
        prices, volume, high_p, low_p, opn_p, dates, n, sector_etf)

    # Forward returns for training (stops at n - FWD to prevent look-ahead)
    fwd_ret = np.zeros(n)
    for i in range(n - FWD):
        fwd_ret[i] = (prices[i + FWD] - prices[i]) / prices[i]

    # Training window: use last train_days bars
    tr_e = n  # training ends at the last bar
    tr_s = max(0, tr_e - cfg['train_days'])
    train_end = tr_e - FWD  # safe cutoff for fwd_ret

    if train_end <= tr_s + 100:
        return None

    # Normalize using only training data
    sigs = normalize_signals_to(raw_sigs, tr_e)
    sig_names = list(sigs.keys())

    # Signal ranking (C kernel → NumPy fallback)
    try:
        from src.wf_kernel_native import rank_signals
    except Exception:
        from src.wf_kernel import rank_signals
    sig_hrs, sig_long_hrs, sig_short_hrs = rank_signals(
        sigs, fwd_ret, tr_s, train_end)

    ranked = sorted(sig_hrs.items(), key=lambda x: -x[1])
    selected = [(name, hr) for name, hr in ranked[:cfg['top_k']] if hr > 0.50]
    if len(selected) < cfg['min_agree']:
        return None

    sel_names = [x[0] for x in selected]
    sel_weights = np.array([x[1] - 0.5 for x in selected])
    sel_weights /= sel_weights.sum() + 1e-8

    # Directional bias
    all_long_hr = np.mean([sig_long_hrs[sn] for sn in sel_names])
    all_short_hr = np.mean([sig_short_hrs[sn] for sn in sel_names])
    allowed_dir = 0
    if all_long_hr > 0.60 and all_short_hr < 0.50:
        allowed_dir = 1
    elif all_short_hr > 0.60 and all_long_hr < 0.50:
        allowed_dir = -1

    # VIX filter + conviction + training accuracy (C kernel → NumPy fallback)
    try:
        from src.wf_kernel_native import compute_conviction_threshold, evaluate_training_window
        from src.wf_kernel import compute_vix_quintile_filter  # VIX filter stays NumPy (small loop)
    except Exception:
        from src.wf_kernel import compute_vix_quintile_filter, compute_conviction_threshold, evaluate_training_window

    good_vix_q, vix_quintiles = compute_vix_quintile_filter(
        vix_arr, sigs, fwd_ret, sel_names, sel_weights, tr_s, tr_e, train_end)

    conv_threshold = compute_conviction_threshold(
        sigs, sel_names, sel_weights, tr_s, train_end)

    train_correct, train_total = evaluate_training_window(
        sigs, fwd_ret, vix_arr, log_ret, prices,
        sel_names, sel_weights, good_vix_q, vix_quintiles,
        conv_threshold, allowed_dir, cfg['min_agree'], tr_s, train_end)

    train_hr = train_correct / train_total if train_total > 0 else 0
    if train_total < cfg['gate_n'] or train_hr < cfg['gate_hr']:
        return None

    # ── Generate today's signal (last bar) ────────────────────────
    i = n - 1

    # VIX gate
    if len(good_vix_q) < 5:
        v = vix_arr[i]
        qi = sum(1 for t in vix_quintiles if v > t)
        if qi not in good_vix_q:
            return None

    dirs = np.array([np.sign(sigs[sn][i]) for sn in sel_names])
    nonzero = np.abs(dirs) > 0.5
    if nonzero.sum() < cfg['min_agree']:
        return None

    weighted_vote = np.sum(dirs * sel_weights)
    direction = np.sign(weighted_vote)
    bullish = int(np.sum(dirs > 0))
    bearish = int(np.sum(dirs < 0))
    if max(bullish, bearish) < cfg['min_agree']:
        return None

    if abs(weighted_vote) < conv_threshold:
        return None

    if allowed_dir != 0:
        if allowed_dir == 1 and direction < 0:
            return None
        if allowed_dir == -1 and direction > 0:
            return None

    if i >= 51:
        rets = log_ret[i - 50:i]
        if len(rets) > 2 and np.std(rets) > 1e-8:
            ac = np.corrcoef(rets[:-1], rets[1:])[0, 1]
            if np.isnan(ac) or abs(ac) < 0.05:
                return None

    if i >= 20:
        r5 = (prices[i] - prices[i - 5]) / prices[i - 5]
        r10 = (prices[i] - prices[i - 10]) / prices[i - 10]
        r20 = (prices[i] - prices[i - 20]) / prices[i - 20]
        if direction > 0 and not (r5 > 0 or r10 > 0 or r20 > 0):
            return None
        if direction < 0 and not (r5 < 0 or r10 < 0 or r20 < 0):
            return None

    # Signal passed all gates
    agreement = max(bullish, bearish)
    confidence = agreement / len(sel_names)

    # Which signals agree with the direction
    agreeing = [sn for sn, d in zip(sel_names, dirs)
                if np.sign(d) == direction]

    return {
        'symbol': sym,
        'direction': 'LONG' if direction > 0 else 'SHORT',
        'confidence': confidence,
        'agreement': f"{agreement}/{len(sel_names)}",
        'signals_used': agreeing,
        'training_hr': train_hr,
        'training_n': train_total,
        'category': get_category(sym),
        'price': float(prices[-1]),
        'date': dates[-1],
        'generated_at': datetime.now().isoformat(),
    }


def generate_daily_signals(watchlist=None) -> list[dict]:
    """
    Generate predictions for all symbols in the watchlist.

    Returns list of prediction dicts (only symbols where gates pass).
    Most days this returns 0-10 signals out of ~50 symbols. That's correct:
    strict gates = fewer but higher-quality signals.
    """
    import yfinance as yf

    if watchlist is None:
        watchlist = WATCHLIST

    # Clear market data cache for fresh data
    _market_cache.clear()

    logger.info(f"Generating signals for {len(watchlist)} symbols...")

    predictions = []
    errors = []

    for sym in watchlist:
        try:
            df = yf.download(sym, period='500d', interval='1d', progress=False)
            if df.empty or len(df) < 300:
                continue
            if hasattr(df.columns, 'levels') and len(df.columns.levels) > 1:
                df.columns = df.columns.get_level_values(0)

            cat = get_category(sym)
            cfg = CONFIGS[cat]
            pred = generate_signal_for_symbol(sym, df, cfg)

            if pred:
                predictions.append(pred)
                logger.info(f"  {sym}: {pred['direction']} ({pred['confidence']:.0%} conf, "
                            f"train {pred['training_hr']:.0%} on {pred['training_n']} obs)")
            else:
                logger.debug(f"  {sym}: no signal (gates rejected)")

        except Exception as e:
            errors.append((sym, str(e)))
            logger.warning(f"  {sym}: error — {e}")

    logger.info(f"Done. {len(predictions)} signals generated, "
                f"{len(watchlist) - len(predictions) - len(errors)} rejected by gates, "
                f"{len(errors)} errors")

    return predictions


# ── PEAD (Post-Earnings Announcement Drift) ──────────────────────────

def check_earnings_drift(watchlist=None, lookback_days=5) -> list[dict]:
    """
    Check for recent earnings surprises and generate PEAD signals.

    Scans the watchlist for earnings in the last `lookback_days`.
    If a stock had a large surprise (>5%), generates a drift signal
    in the direction of the surprise (beats drift up, misses drift down).

    Bernard & Thomas (1989): 85% of large beats lead to continued drift.
    """
    import yfinance as yf
    from datetime import timedelta

    if watchlist is None:
        watchlist = WATCHLIST

    today = datetime.now()
    cutoff = today - timedelta(days=lookback_days)
    signals = []

    for sym in watchlist:
        try:
            t = yf.Ticker(sym)
            ed = t.earnings_dates
            if ed is None or ed.empty:
                continue

            # Filter to recent earnings
            for idx, row in ed.iterrows():
                earn_date = idx.to_pydatetime()
                if earn_date.tzinfo:
                    earn_date = earn_date.replace(tzinfo=None)

                if earn_date < cutoff or earn_date > today:
                    continue

                surprise = row.get('Surprise(%)')
                if surprise is None or np.isnan(surprise):
                    continue

                if abs(surprise) < 5.0:
                    continue  # only large surprises

                # Get current price
                hist = t.history(period='5d')
                if hist.empty:
                    continue
                price = float(hist['Close'].iloc[-1])

                direction = 'LONG' if surprise > 0 else 'SHORT'
                magnitude = min(abs(surprise) / 20, 2.0)

                signals.append({
                    'symbol': sym,
                    'direction': direction,
                    'confidence': min(0.85, 0.60 + magnitude * 0.1),
                    'agreement': f"PEAD {surprise:+.1f}%",
                    'signals_used': ['pead'],
                    'training_hr': 0.57,  # PEAD backtest: 57.2% on 488 obs
                    'training_n': 488,
                    'category': 'PEAD',
                    'price': price,
                    'date': today.strftime('%Y-%m-%d'),
                    'generated_at': today.isoformat(),
                    'earnings_date': earn_date.strftime('%Y-%m-%d'),
                    'surprise_pct': float(surprise),
                })
                logger.info(f"  PEAD: {sym} {direction} (surprise {surprise:+.1f}%)")

        except Exception as e:
            logger.debug(f"  PEAD skip {sym}: {e}")

    return signals


# ── CLI entry point ───────────────────────────────────────────────────

if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(message)s')
    preds = generate_daily_signals()

    if not preds:
        print("\nNo signals today. All gates rejected.")
    else:
        print(f"\n{'=' * 60}")
        print(f"  DAILY SIGNALS — {datetime.now().strftime('%Y-%m-%d %H:%M')}")
        print(f"  {len(preds)} predictions")
        print(f"{'=' * 60}\n")
        for p in sorted(preds, key=lambda x: -x['confidence']):
            arrow = "^" if p['direction'] == 'LONG' else "v"
            print(f"  {arrow} {p['symbol']:6s} {p['direction']:5s}  "
                  f"conf={p['confidence']:.0%}  agree={p['agreement']}  "
                  f"train_hr={p['training_hr']:.0%} (n={p['training_n']})  "
                  f"[{p['category']}]")
            print(f"          signals: {', '.join(p['signals_used'])}")
