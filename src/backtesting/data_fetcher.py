"""
Multi-Resolution Data Fetcher — pulls from Alpaca + yfinance.

Supports:
- 1m bars from Alpaca (cached, Dec 2025+)
- 1m bars from yfinance (last 30 days, 7-day chunks)
- 2m bars from yfinance (last 60 days)
- 1h bars from yfinance (last 2 years — primary for extended backtests)
- 1d bars from yfinance (decades — for regime analysis)
"""

import os
import json
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple

CACHE_DIR = Path("data/historical_cache")
CACHE_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class Bar:
    """Unified bar representation across all sources."""
    timestamp: str  # ISO format
    open: float
    high: float
    low: float
    close: float
    volume: float

    @property
    def mid(self) -> float:
        return (self.high + self.low) / 2

    def to_dict(self) -> dict:
        return {
            'timestamp': self.timestamp,
            'open': self.open,
            'high': self.high,
            'low': self.low,
            'close': self.close,
            'volume': self.volume,
        }


def _cache_key(symbol: str, start: str, end: str, resolution: str) -> Path:
    """Build a cache file path. Sanitize dates and symbol for filename safety."""
    from src.input_guard import safe_ticker
    safe_start = start.replace(':', '-').replace(' ', '_')
    safe_end = end.replace(':', '-').replace(' ', '_')
    safe_res = resolution.replace('/', '-')
    return CACHE_DIR / f"{safe_ticker(symbol)}_{safe_start}_{safe_end}_{safe_res}.json"


def _load_cache(cache_file: Path) -> Optional[List[Bar]]:
    """Load bars from cache file if it exists."""
    if not cache_file.exists():
        return None
    try:
        with open(cache_file, 'r') as f:
            data = json.load(f)
        return [Bar(**item) for item in data]
    except Exception:
        return None


def _save_cache(cache_file: Path, bars: List[Bar]):
    """Save bars to cache file."""
    try:
        with open(cache_file, 'w') as f:
            json.dump([b.to_dict() for b in bars], f)
    except Exception:
        pass  # Non-critical


def _yf_df_to_bars(df) -> List[Bar]:
    """Convert a yfinance DataFrame to a list of Bar objects.

    yfinance returns a DataFrame with DatetimeIndex (tz-aware).
    Convert timestamps to UTC ISO strings and extract OHLCV.
    """
    bars = []
    if df is None or df.empty:
        return bars

    for idx, row in df.iterrows():
        # Convert tz-aware index to UTC ISO string
        if hasattr(idx, 'tz') and idx.tz is not None:
            ts_str = idx.tz_convert('UTC').isoformat()
        else:
            ts_str = idx.isoformat()

        bars.append(Bar(
            timestamp=ts_str,
            open=float(row['Open']),
            high=float(row['High']),
            low=float(row['Low']),
            close=float(row['Close']),
            volume=float(row['Volume']),
        ))

    return bars


# ── Source-specific fetchers ──────────────────────────────────────


def fetch_1m_alpaca(symbol: str, start: str, end: str) -> List[Bar]:
    """Fetch 1-minute bars from Alpaca API with file caching.

    Returns empty list if ALPACA_API_KEY is not set (no error).
    """
    cache_file = _cache_key(symbol, start, end, '1m_alpaca')
    cached = _load_cache(cache_file)
    if cached is not None:
        return cached

    api_key = os.environ.get("ALPACA_API_KEY", "")
    api_secret = os.environ.get("ALPACA_API_SECRET", "")

    if not api_key:
        return []

    try:
        from alpaca.data.historical import StockHistoricalDataClient
        from alpaca.data.requests import StockBarsRequest
        from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

        client = StockHistoricalDataClient(api_key, api_secret)
        request = StockBarsRequest(
            symbol_or_symbols=symbol.upper(),
            timeframe=TimeFrame(1, TimeFrameUnit.Minute),
            start=datetime.strptime(start, "%Y-%m-%d"),
            end=datetime.strptime(end, "%Y-%m-%d") + timedelta(days=1),
            feed="sip",
        )
        response = client.get_stock_bars(request)
        raw_bars = response[symbol.upper()]

        bars = []
        for bar in raw_bars:
            ts_str = bar.timestamp.isoformat()
            bars.append(Bar(
                timestamp=ts_str,
                open=float(bar.open),
                high=float(bar.high),
                low=float(bar.low),
                close=float(bar.close),
                volume=float(bar.volume),
            ))

        _save_cache(cache_file, bars)
        print(f"  [Alpaca] {len(bars)} 1m bars for {symbol} ({start} to {end})")
        return bars

    except Exception as e:
        print(f"  [Alpaca] Failed to fetch {symbol}: {e}")
        return []


def fetch_1m_yfinance(symbol: str, start: str, end: str) -> List[Bar]:
    """Fetch 1-minute bars from yfinance in 7-day chunks.

    yfinance only allows 1m data for the last 30 days, and each
    request can span at most 7 days.
    """
    cache_file = _cache_key(symbol, start, end, '1m_yf')
    cached = _load_cache(cache_file)
    if cached is not None:
        return cached

    try:
        import yfinance as yf
    except ImportError:
        print("  [yfinance] Not installed. Run: pip install yfinance")
        return []

    start_dt = datetime.strptime(start, "%Y-%m-%d")
    end_dt = datetime.strptime(end, "%Y-%m-%d")

    all_bars = []
    seen_timestamps = set()
    chunk_start = start_dt

    while chunk_start < end_dt:
        chunk_end = min(chunk_start + timedelta(days=7), end_dt)

        try:
            ticker = yf.Ticker(symbol)
            df = ticker.history(
                start=chunk_start.strftime("%Y-%m-%d"),
                end=chunk_end.strftime("%Y-%m-%d"),
                interval='1m',
            )
            chunk_bars = _yf_df_to_bars(df)

            # Dedup by timestamp
            for bar in chunk_bars:
                if bar.timestamp not in seen_timestamps:
                    seen_timestamps.add(bar.timestamp)
                    all_bars.append(bar)

        except Exception as e:
            print(f"  [yfinance] 1m chunk {chunk_start.date()}-{chunk_end.date()} failed: {e}")

        chunk_start = chunk_end

    if all_bars:
        _save_cache(cache_file, all_bars)
        print(f"  [yfinance] {len(all_bars)} 1m bars for {symbol} ({start} to {end})")
    return all_bars


def fetch_2m_yfinance(symbol: str, start: str, end: str) -> List[Bar]:
    """Fetch 2-minute bars from yfinance. Works for last 60 days."""
    cache_file = _cache_key(symbol, start, end, '2m_yf')
    cached = _load_cache(cache_file)
    if cached is not None:
        return cached

    try:
        import yfinance as yf
    except ImportError:
        print("  [yfinance] Not installed. Run: pip install yfinance")
        return []

    try:
        ticker = yf.Ticker(symbol)
        df = ticker.history(start=start, end=end, interval='2m')
        bars = _yf_df_to_bars(df)

        if bars:
            _save_cache(cache_file, bars)
            print(f"  [yfinance] {len(bars)} 2m bars for {symbol} ({start} to {end})")
        return bars

    except Exception as e:
        print(f"  [yfinance] 2m fetch failed for {symbol}: {e}")
        return []


def fetch_hourly_yfinance(symbol: str, start: str, end: str) -> List[Bar]:
    """Fetch hourly bars from yfinance. Works for last 730 days.

    This is the workhorse for extended backtests — 2 years of hourly
    data gives ~3,400 bars per symbol, enough for robust walk-forward.
    """
    cache_file = _cache_key(symbol, start, end, '1h_yf')
    cached = _load_cache(cache_file)
    if cached is not None:
        return cached

    try:
        import yfinance as yf
    except ImportError:
        print("  [yfinance] Not installed. Run: pip install yfinance")
        return []

    try:
        ticker = yf.Ticker(symbol)
        df = ticker.history(start=start, end=end, interval='1h')
        bars = _yf_df_to_bars(df)

        if bars:
            _save_cache(cache_file, bars)
            print(f"  [yfinance] {len(bars)} 1h bars for {symbol} ({start} to {end})")
        return bars

    except Exception as e:
        print(f"  [yfinance] 1h fetch failed for {symbol}: {e}")
        return []


def fetch_daily_yfinance(symbol: str, start: str, end: str) -> List[Bar]:
    """Fetch daily bars from yfinance. Works for decades of data."""
    cache_file = _cache_key(symbol, start, end, '1d_yf')
    cached = _load_cache(cache_file)
    if cached is not None:
        return cached

    try:
        import yfinance as yf
    except ImportError:
        print("  [yfinance] Not installed. Run: pip install yfinance")
        return []

    try:
        ticker = yf.Ticker(symbol)
        df = ticker.history(start=start, end=end, interval='1d')
        bars = _yf_df_to_bars(df)

        if bars:
            _save_cache(cache_file, bars)
            print(f"  [yfinance] {len(bars)} 1d bars for {symbol} ({start} to {end})")
        return bars

    except Exception as e:
        print(f"  [yfinance] 1d fetch failed for {symbol}: {e}")
        return []


# ── Auto-resolution fetcher ──────────────────────────────────────


def fetch_bars(symbol: str, start: str, end: str,
               resolution: str = 'auto') -> List[Bar]:
    """
    Fetch bars from the best available source.

    resolution: '1m', '2m', '1h', '1d', or 'auto'
    'auto' picks the highest resolution available for the date range:
      - Last 7 days with Alpaca key: 1m (Alpaca)
      - Last 30 days: 1m (yfinance chunks)
      - Last 60 days: 2m (yfinance)
      - Last 2 years: 1h (yfinance)
      - Older: 1d (yfinance)

    Always falls back to lower resolution if higher fails.
    """
    # Explicit resolution requested
    if resolution == '1m':
        bars = fetch_1m_alpaca(symbol, start, end)
        if bars:
            return bars
        return fetch_1m_yfinance(symbol, start, end)

    if resolution == '2m':
        return fetch_2m_yfinance(symbol, start, end)

    if resolution == '1h':
        return fetch_hourly_yfinance(symbol, start, end)

    if resolution == '1d':
        return fetch_daily_yfinance(symbol, start, end)

    # Auto resolution
    start_dt = datetime.strptime(start, "%Y-%m-%d")
    now = datetime.now()
    days_ago = (now - start_dt).days

    # Try highest resolution first, fall back on failure
    if days_ago <= 7:
        # Try Alpaca 1m first
        bars = fetch_1m_alpaca(symbol, start, end)
        if bars:
            return bars
        # Fall back to yfinance 1m
        bars = fetch_1m_yfinance(symbol, start, end)
        if bars:
            return bars
        # Fall back to 2m
        bars = fetch_2m_yfinance(symbol, start, end)
        if bars:
            return bars
        # Fall back to hourly
        return fetch_hourly_yfinance(symbol, start, end)

    if days_ago <= 30:
        bars = fetch_1m_yfinance(symbol, start, end)
        if bars:
            return bars
        bars = fetch_2m_yfinance(symbol, start, end)
        if bars:
            return bars
        return fetch_hourly_yfinance(symbol, start, end)

    if days_ago <= 60:
        bars = fetch_2m_yfinance(symbol, start, end)
        if bars:
            return bars
        return fetch_hourly_yfinance(symbol, start, end)

    if days_ago <= 730:
        bars = fetch_hourly_yfinance(symbol, start, end)
        if bars:
            return bars
        return fetch_daily_yfinance(symbol, start, end)

    # Older than 2 years — daily only
    return fetch_daily_yfinance(symbol, start, end)


# ── Multi-symbol fetcher ─────────────────────────────────────────


def fetch_multi_symbol(symbols: List[str], start: str, end: str,
                       resolution: str = 'auto') -> Dict[str, List[Bar]]:
    """Fetch bars for multiple symbols. Returns {symbol: [Bar, ...]}."""
    results = {}
    for sym in symbols:
        results[sym] = fetch_bars(sym, start, end, resolution)
    return results


# ── Signal computation from bars ─────────────────────────────────


def compute_signals_from_bars(
    bars: List[Bar],
    signal_weights: Dict[str, float] = None,
    resolution: str = '1h',
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """
    Compute all signals from a list of bars.

    Instantiates the same 8 signal trackers used in walk_forward.py's
    _replay_window, feeds each bar through them, and collects the
    composite signal and per-signal values.

    At hourly+ resolution, flow-based signals (VPIN, order_flow,
    book_imbalance, microprice) are disabled because they depend on
    sub-minute trade classification that synthetic OHLCV can't provide.
    Synthetic `is_buy = close >= open` is a reasonable proxy for 1-min
    bars but nearly meaningless for an hour of trading. These signals
    emit zeros and get zero weight in calibration.

    Args:
        bars: list of Bar objects
        signal_weights: optional weight overrides for the scorer
        resolution: bar resolution ('1m', '2m', '1h', '1d'). Controls
            which signals are active. Default '1h' (most common case).

    Returns:
        (composite_signals, prices, returns_1bar, per_signal_dict)
    """
    from src.models.vpin import VPINTracker
    from src.models.microprice import MicropriceTracker
    from src.models.book_imbalance import BookImbalanceTracker
    from src.models.order_flow import OrderFlowTracker
    from src.models.vwap import VWAPTracker
    from src.models.mean_reversion import MeanReversionTracker
    from src.models.momentum import MomentumTracker
    from src.models.relative_volume import RelativeVolumeTracker
    from src.models.signal_score import SignalScorer
    from src.models.low_vol_anomaly import LowVolTracker
    from src.models.r_squared_trend import TrendTracker
    from src.models.residual_momentum import ResidualMomentumTracker

    scorer = SignalScorer()
    if signal_weights:
        scorer.set_weights(signal_weights)

    # At hourly+ resolution, flow-based signals are uninformative because
    # synthetic trade classification (is_buy = close >= open) compresses
    # an entire hour of trading into a single boolean. Microprice is even
    # worse: synthetic book uses bid=ask=50, making it just noisy midpoint.
    # Only enable these at sub-5min resolution where the proxy is reasonable.
    flow_signals_active = resolution in ('1m', '2m')

    # Kakushadze daily-scale signals: low_vol, r_squared_trend, residual_momentum.
    # Auto-research across 11 symbols (Mag7 + ETFs) found dropping each one
    # improves HR by +8-10pp at hourly resolution (BH-significant in ALL 11).
    # These signals are designed for daily+ timescales:
    #   - Low vol uses 63-day trailing vol (9 hours at hourly = meaningless)
    #   - R² trend modifier dampens momentum in choppy periods, but those are
    #     exactly when mean reversion works best at hourly
    #   - Residual momentum needs 6-12 month formation on daily bars
    # Only enable at daily resolution where they have statistical support.
    daily_signals_active = resolution in ('1d',)

    # Scale VPIN bucket volume to bar resolution. The default 300 shares
    # is tuned for 1-min bars (~5K volume). At hourly bars (~5M volume),
    # every bar overflows the bucket instantly, making VPIN stuck at 1.0.
    # Use ~1/50th of median bar volume so we get ~50 buckets per bar.
    if bars:
        volumes = [b.volume for b in bars if b.volume > 0]
        median_vol = sorted(volumes)[len(volumes)//2] if volumes else 5000
        bucket_vol = max(300.0, median_vol / 50)
    else:
        bucket_vol = 300.0

    # Fresh trackers (same as walk_forward._replay_window)
    vpin = VPINTracker(bucket_volume=bucket_vol)
    microprice = MicropriceTracker()
    book_imb = BookImbalanceTracker()
    ofi = OrderFlowTracker()
    vwap_tracker = VWAPTracker()
    mr = MeanReversionTracker()
    mom = MomentumTracker()
    rv = RelativeVolumeTracker()
    low_vol = LowVolTracker()
    trend = TrendTracker()
    res_mom = ResidualMomentumTracker(formation=126, regression=252)

    # Fetch SPY bars for residual momentum's market proxy
    spy_prices = {}
    if bars:
        try:
            spy_bars = fetch_bars('SPY', bars[0].timestamp[:10], bars[-1].timestamp[:10],
                                  resolution=resolution)
            spy_prices = {b.timestamp: b.close for b in spy_bars}
        except Exception:
            pass  # residual momentum will just get no market data

    prices_list = []
    composite_list = []
    per_signal: Dict[str, list] = {
        'vpin': [],
        'book_imbalance': [],
        'order_flow': [],
        'microprice': [],
        'momentum': [],
        'mean_reversion': [],
        'vwap': [],
        'relative_volume': [],
        'low_vol': [],
        'r_squared_trend': [],
        'residual_momentum': [],
    }

    # Track day boundaries for session-based trackers (RelativeVolume, VWAP)
    prev_day = None

    for bar in bars:
        mid = bar.mid
        prices_list.append(mid)

        # Detect day boundary — reset session-based trackers
        bar_day = bar.timestamp[:10]  # "2026-03-24" from ISO string
        if prev_day is not None and bar_day != prev_day:
            rv.end_session()
            vwap_tracker = VWAPTracker()  # VWAP resets daily
        prev_day = bar_day

        # Simulate trades from bar OHLCV — same approach as walk_forward
        # Use open→close direction for buy/sell classification
        bar_vol = bar.volume if bar.volume > 0 else 1.0
        is_buy = bar.close >= bar.open

        # Feed synthetic trade to trackers
        vwap_tracker.add_trade(bar.close, bar_vol)
        rv.add_volume(bar_vol)

        # Flow signals (VPIN, OFI, book imbalance, microprice): only feed at
        # sub-5min resolution where the is_buy proxy is reasonable. At hourly+,
        # each bar is one "trade" so VPIN = 1.0 always (100% imbalance),
        # OFI is ±bar_vol (meaningless), and microprice uses synthetic 50/50 book.
        if flow_signals_active:
            vpin.add_trade(bar_vol, is_buy)
            ofi.add_trade(bar_vol, is_buy)

        # Compute metrics
        vwap_r = vwap_tracker.compute(mid)
        mr_r = mr.update(mid)
        mom_r = mom.update(mid)
        rv_r = rv.compute()
        if daily_signals_active:
            lv_r = low_vol.update(mid)
            tr_r = trend.update(mid)
            spy_price = spy_prices.get(bar.timestamp, None)
            rm_r = res_mom.update(mid, market_price=spy_price)

        if flow_signals_active:
            vpin_r = vpin.compute()
            ofi_r = ofi.compute()
            bi_r = book_imb.update([50], [50])
            mp_r = microprice.update(mid - 0.01, mid + 0.01, 50, 50)
        else:
            vpin_r = 0.0
            ofi_r = 0.0
            bi_r = 0.0
            mp_r = 0.0

        # Only include metrics that are actually active. Passing 0.0 for
        # disabled flow signals would make the scorer treat them as real
        # readings (e.g., VPIN=0.0 → "safe to trade" → bullish bias).
        metrics = {}
        if flow_signals_active:
            metrics['vpin'] = vpin_r
            metrics['book_imbalance'] = bi_r
            metrics['order_flow'] = ofi_r
            metrics['microprice'] = mp_r
        metrics['momentum'] = mom_r
        metrics['mean_reversion'] = mr_r
        metrics['vwap'] = vwap_r
        metrics['relative_volume'] = rv_r
        if daily_signals_active:
            metrics['low_vol'] = lv_r
            metrics['r_squared_trend'] = tr_r
            metrics['residual_momentum'] = rm_r

        signal = scorer.compute(metrics)
        composite_list.append(signal.score if hasattr(signal, 'score') else 5.0)

        # Per-signal DIRECTIONAL scores from the scorer (not raw tracker values).
        # The scorer converts raw values to [-1, +1] scores with correct sign
        # for contrarian signals (e.g. OVERSOLD → +0.8, high VPIN → -1.0).
        # Using raw values here corrupted calibration — see p0-investigate-ic-sign-82533.
        contrib_scores = {}
        if hasattr(signal, 'breakdown'):
            for contrib in signal.breakdown:
                # Normalize contribution name to match per_signal keys
                name_key = contrib.name.lower().replace(' ', '_').replace("'s_λ", '_lambda').replace("rel_", "relative_")
                contrib_scores[name_key] = contrib.score

        per_signal['vpin'].append(contrib_scores.get('vpin', 0.0))
        per_signal['book_imbalance'].append(contrib_scores.get('book_imbalance', 0.0))
        per_signal['order_flow'].append(contrib_scores.get('order_flow', 0.0))
        per_signal['microprice'].append(contrib_scores.get('microprice', 0.0))
        per_signal['momentum'].append(contrib_scores.get('momentum', 0.0))
        per_signal['mean_reversion'].append(contrib_scores.get('mean_reversion', 0.0))
        per_signal['vwap'].append(contrib_scores.get('vwap', 0.0))
        per_signal['relative_volume'].append(contrib_scores.get('relative_volume', 0.0))
        if daily_signals_active:
            per_signal['low_vol'].append(contrib_scores.get('vol_anomaly', 0.0))
            if hasattr(tr_r, 'confidence') and hasattr(tr_r, 'direction'):
                r2_dir = 1.0 if tr_r.direction == "UP" else (-1.0 if tr_r.direction == "DOWN" else 0.0)
                per_signal['r_squared_trend'].append(r2_dir * tr_r.confidence)
            else:
                per_signal['r_squared_trend'].append(0.0)
            per_signal['residual_momentum'].append(contrib_scores.get('residual_momentum', 0.0))
        else:
            per_signal['low_vol'].append(0.0)
            per_signal['r_squared_trend'].append(0.0)
            per_signal['residual_momentum'].append(0.0)

    # Convert to arrays
    prices = np.array(prices_list)
    composites = np.array(composite_list)

    # 1-bar returns
    if len(prices) > 1:
        returns_1bar = np.diff(prices) / prices[:-1]
        # Pad with 0 at the start so lengths match
        returns_1bar = np.concatenate([[0.0], returns_1bar])
    else:
        returns_1bar = np.zeros(len(prices))

    per_signal_arrays = {k: np.array(v) for k, v in per_signal.items()}

    return composites, prices, returns_1bar, per_signal_arrays


# ── Mean reversion variant signals ───────────────────────────────


def compute_mr_variants(
    bars: List[Bar],
) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """
    Compute multiple mean reversion variant signals from bar data.

    Returns:
        (prices, returns_1bar, variants_dict)

    variants_dict keys:
    - 'mr_zscore_10':      z-score with 10-bar lookback
    - 'mr_zscore_20':      z-score with 20-bar lookback (default)
    - 'mr_zscore_50':      z-score with 50-bar lookback
    - 'mr_zscore_100':     z-score with 100-bar lookback
    - 'mr_zscore_200':     z-score with 200-bar lookback
    - 'mr_bollinger_20':   Bollinger band position (inverted: +1 = buy)
    - 'mr_bollinger_50':   same with 50-bar lookback
    - 'mr_rsi_14':         RSI-based reversion (RSI<30 → +1, RSI>70 → -1)
    - 'mr_rsi_7':          faster RSI
    - 'mr_percentile_20':  percentile rank in 20-bar window, mapped to [-1,1]
    - 'mr_percentile_50':  percentile rank in 50-bar window
    """
    n = len(bars)
    prices = np.array([b.close for b in bars], dtype=np.float64)

    # 1-bar returns
    if n > 1:
        returns_1bar = np.empty(n, dtype=np.float64)
        returns_1bar[0] = 0.0
        returns_1bar[1:] = np.diff(prices) / prices[:-1]
    else:
        returns_1bar = np.zeros(n, dtype=np.float64)

    variants: Dict[str, np.ndarray] = {}

    # ── Z-score variants ─────────────────────────────────────────
    for lookback in (10, 20, 50, 100, 200):
        key = f'mr_zscore_{lookback}'
        sig = np.zeros(n, dtype=np.float64)
        for i in range(lookback, n):
            window = prices[i - lookback:i + 1]
            mu = np.mean(window)
            std = np.std(window, ddof=1)
            if std > 1e-12:
                z = (prices[i] - mu) / std
                z = np.clip(z, -3.0, 3.0)
                # Invert: negative z (oversold) → positive signal (buy)
                sig[i] = -z / 3.0
        variants[key] = sig

    # ── Bollinger band variants ──────────────────────────────────
    for lookback in (20, 50):
        key = f'mr_bollinger_{lookback}'
        sig = np.zeros(n, dtype=np.float64)
        for i in range(lookback, n):
            window = prices[i - lookback:i + 1]
            mu = np.mean(window)
            std = np.std(window, ddof=1)
            if std > 1e-12:
                # Position within bands: (price - SMA) / (2 * std)
                boll = (prices[i] - mu) / (2.0 * std)
                boll = np.clip(boll, -1.0, 1.0)
                # Invert: at lower band → +1 (buy)
                sig[i] = -boll
        variants[key] = sig

    # ── RSI variants ─────────────────────────────────────────────
    # Compute price changes once
    deltas = np.zeros(n, dtype=np.float64)
    if n > 1:
        deltas[1:] = np.diff(prices)

    for period in (7, 14):
        key = f'mr_rsi_{period}'
        sig = np.zeros(n, dtype=np.float64)

        # Use exponential moving average for RSI (Wilder's method)
        avg_gain = 0.0
        avg_loss = 0.0

        # Seed with simple average over first `period` bars
        if n > period:
            for j in range(1, period + 1):
                d = deltas[j]
                if d > 0:
                    avg_gain += d
                else:
                    avg_loss += abs(d)
            avg_gain /= period
            avg_loss /= period

            if avg_loss > 1e-12:
                rs = avg_gain / avg_loss
                rsi = 100.0 - (100.0 / (1.0 + rs))
            else:
                rsi = 100.0

            # Map RSI to [-1, +1]: RSI<30 → +1 (buy), RSI>70 → -1 (sell)
            sig[period] = _rsi_to_signal(rsi)

            # Continue with smoothed average
            for i in range(period + 1, n):
                d = deltas[i]
                gain = d if d > 0 else 0.0
                loss = abs(d) if d < 0 else 0.0
                avg_gain = (avg_gain * (period - 1) + gain) / period
                avg_loss = (avg_loss * (period - 1) + loss) / period

                if avg_loss > 1e-12:
                    rs = avg_gain / avg_loss
                    rsi = 100.0 - (100.0 / (1.0 + rs))
                else:
                    rsi = 100.0

                sig[i] = _rsi_to_signal(rsi)

        variants[key] = sig

    # ── Percentile rank variants ─────────────────────────────────
    for lookback in (20, 50):
        key = f'mr_percentile_{lookback}'
        sig = np.zeros(n, dtype=np.float64)
        for i in range(lookback, n):
            window = prices[i - lookback:i + 1]
            # Fraction of values <= current price
            rank = np.sum(window <= prices[i]) / len(window)
            # Map [0, 1] → [-1, +1], then invert (low rank = buy)
            sig[i] = -(rank * 2.0 - 1.0)
        variants[key] = sig

    return prices, returns_1bar, variants


def _rsi_to_signal(rsi: float) -> float:
    """Map RSI to mean-reversion signal in [-1, +1].

    RSI < 30 → +1 (oversold, buy)
    RSI > 70 → -1 (overbought, sell)
    Linear interpolation between 30 and 70.
    """
    if rsi <= 30.0:
        return 1.0
    if rsi >= 70.0:
        return -1.0
    # Linear from +1 at RSI=30 to -1 at RSI=70
    return 1.0 - 2.0 * (rsi - 30.0) / 40.0
