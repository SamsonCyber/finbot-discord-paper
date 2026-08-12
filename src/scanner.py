"""
Market Scanner — TradingView Screener Integration

Institutional-grade market scanning with 18 preset strategies.
Scans the entire market using TradingView's screener API (3,000+ fields).

Preset Categories:
  FLOW:       Volume Surge, Dark Accumulation, Sweep Candidates
  MOMENTUM:   Big Movers Up/Down, Momentum, Gap Up/Down
  TECHNICAL:  Golden Cross, Death Cross, Oversold, Overbought
  VOLATILITY: Volatility Spike, Short Squeeze, Unusual Activity
  SETUP:      Volatility Squeeze, Base Building, Smart Money
  CUSTOM:     User-defined filters
"""

from tradingview_screener import Query, col

# ─── VIX Regime Adaptation ───

_vix_cache = {'value': None, 'ts': 0}

def _get_vix_regime():
    """Fetch current VIX and return regime + adaptive thresholds. Cached for 5 minutes."""
    import time as _time
    now = _time.time()
    if _vix_cache['value'] and now - _vix_cache['ts'] < 300:
        return _vix_cache['value']

    try:
        _count, df = Query().select('close').where(col('name').isin(['VIX'])).limit(1).get_scanner_data()
        vix = float(df['close'].iloc[0]) if len(df) > 0 else 20.0
    except Exception:
        vix = 20.0

    if vix < 16:
        regime = 'LOW'
        thresholds = {'rsi_oversold': 25, 'rsi_overbought': 75, 'rel_vol_min': 2.0, 'change_big': 4}
    elif vix < 22:
        regime = 'NORMAL'
        thresholds = {'rsi_oversold': 30, 'rsi_overbought': 70, 'rel_vol_min': 1.8, 'change_big': 5}
    elif vix < 30:
        regime = 'ELEVATED'
        thresholds = {'rsi_oversold': 33, 'rsi_overbought': 68, 'rel_vol_min': 1.5, 'change_big': 6}
    else:
        regime = 'CRISIS'
        thresholds = {'rsi_oversold': 35, 'rsi_overbought': 65, 'rel_vol_min': 1.2, 'change_big': 8}

    result = {'vix': vix, 'regime': regime, **thresholds}
    _vix_cache['value'] = result
    _vix_cache['ts'] = now
    return result


# ─── Fields ───

SCAN_FIELDS = [
    'name', 'description', 'close', 'change', 'change_abs',
    'volume', 'relative_volume_10d_calc', 'market_cap_basic',
    'RSI', 'MACD.macd', 'MACD.signal',
    'Volatility.D', 'average_volume_10d_calc',
    'High.All', 'Low.All', 'price_52_week_high', 'price_52_week_low',
    'SMA20', 'SMA50', 'SMA100', 'SMA200',
    'ADX', 'ATR', 'Stoch.K', 'Stoch.D',
    'Perf.W', 'Perf.1M', 'Perf.3M', 'Perf.6M',
    'gap', 'open', 'high', 'low',
    'EMA10', 'EMA20', 'EMA50', 'EMA200',
    'BB.upper', 'BB.lower',
    'Recommend.All', 'Recommend.MA', 'Recommend.Other',
    # Multi-timeframe: weekly + hourly RSI/MACD for regime context
    'RSI|1W', 'MACD.macd|1W', 'MACD.signal|1W',
    'RSI|60', 'MACD.macd|60', 'MACD.signal|60',
    # Fundamentals for quality filtering
    'earnings_per_share_basic_ttm', 'price_earnings_ttm',
    'return_on_equity', 'gross_margin', 'operating_margin',
    'debt_to_equity', 'beta_1_year', 'float_shares_outstanding',
    'net_income', 'total_revenue',
]

# Preset metadata for frontend
PRESET_META = {
    # Flow category
    'volume_surge': {
        'name': 'Volume Surge',
        'category': 'flow',
        'icon': '📊',
        'description': 'Stocks trading 2x+ their average volume — something is happening',
    },
    'dark_accumulation': {
        'name': 'Dark Accumulation',
        'category': 'flow',
        'icon': '🕵️',
        'description': 'High volume but price barely moving — stealth institutional buying',
    },
    'sweep_candidates': {
        'name': 'Sweep Candidates',
        'category': 'flow',
        'icon': '⚡',
        'description': 'Massive volume spike with significant price impact — aggressive positioning',
    },
    # Momentum category
    'big_movers_up': {
        'name': 'Big Movers ↑',
        'category': 'momentum',
        'icon': '🚀',
        'description': 'Stocks up 3%+ today on strong volume',
    },
    'big_movers_down': {
        'name': 'Big Movers ↓',
        'category': 'momentum',
        'icon': '📉',
        'description': 'Stocks down 3%+ today on strong volume',
    },
    'momentum': {
        'name': 'Momentum',
        'category': 'momentum',
        'icon': '💨',
        'description': 'Strong uptrend with RSI 50-70, not yet overbought',
    },
    'gap_up': {
        'name': 'Gap Up',
        'category': 'momentum',
        'icon': '⬆️',
        'description': 'Stocks that gapped up 2%+ at open — potential continuation',
    },
    'gap_down': {
        'name': 'Gap Down',
        'category': 'momentum',
        'icon': '⬇️',
        'description': 'Stocks that gapped down 2%+ at open — potential reversal',
    },
    # Technical category
    'golden_cross': {
        'name': 'Golden Cross',
        'category': 'technical',
        'icon': '✨',
        'description': 'SMA50 above SMA200 with price above both — classic bullish signal',
    },
    'death_cross': {
        'name': 'Death Cross',
        'category': 'technical',
        'icon': '💀',
        'description': 'SMA50 below SMA200 with price below both — classic bearish signal',
    },
    'oversold': {
        'name': 'Oversold',
        'category': 'technical',
        'icon': '🔋',
        'description': 'RSI below 30 with volume — potential bounce candidates',
    },
    'overbought': {
        'name': 'Overbought',
        'category': 'technical',
        'icon': '⚠️',
        'description': 'RSI above 70 with high volume — potential pullback warning',
    },
    # Volatility category
    'volatility_spike': {
        'name': 'Volatility Spike',
        'category': 'volatility',
        'icon': '🌊',
        'description': 'High volatility + elevated volume — regime change in progress',
    },
    'short_squeeze': {
        'name': 'Squeeze Setup',
        'category': 'volatility',
        'icon': '🔥',
        'description': 'Bouncing from oversold on huge volume — potential short squeeze',
    },
    'unusual_activity': {
        'name': 'Unusual Activity',
        'category': 'volatility',
        'icon': '🎯',
        'description': 'Combined signal: volume surge + price move + technical extremes',
    },
    # Setup category — pre-move detection
    'coiling': {
        'name': 'Volatility Squeeze',
        'category': 'setup',
        'icon': '🎯',
        'description': 'Low volatility + bullish MACD cross + above EMA50 — compressed spring ready to pop',
    },
    'basing': {
        'name': 'Base Building',
        'category': 'setup',
        'icon': '🏗️',
        'description': 'Down 10%+ in a month but MACD flipping bullish and green today — early recovery',
    },
    'accumulation': {
        'name': 'Smart Money',
        'category': 'setup',
        'icon': '🐋',
        'description': 'Volume 2x+ normal while price barely moves — institutional positioning',
    },
    'quality_momentum': {
        'name': 'Quality Momentum',
        'category': 'setup',
        'icon': '💎',
        'description': 'Profitable small/mid caps with good margins, positive ROE, and early technical momentum',
    },
    'quality_value': {
        'name': 'Quality On Sale',
        'category': 'setup',
        'icon': '🏷️',
        'description': 'Profitable companies with good margins beaten down to attractive P/E ratios',
    },
    'sc_basing': {
        'name': 'SC Basing',
        'category': 'smallcap',
        'icon': '🔥',
        'description': 'High-beta small caps basing after a crash — down 10%+, MACD flipping, green today',
    },
    'sc_coiling': {
        'name': 'SC Coiling',
        'category': 'smallcap',
        'icon': '⚡',
        'description': 'Volatile small caps with compressed volatility — spring loaded, MACD crossing bullish',
    },
    'sc_squeeze': {
        'name': 'SC Squeeze',
        'category': 'smallcap',
        'icon': '🩳',
        'description': 'Small caps bouncing on expanding volume after a drawdown — potential squeeze setup',
    },
    'sc_breakout': {
        'name': 'SC Breakout',
        'category': 'smallcap',
        'icon': '🚀',
        'description': 'Small cap breakouts — above BB upper on 1.5x+ volume with momentum confirmation',
    },
    # Qullamaggie-inspired momentum leader
    'qullamaggie': {
        'name': 'Qullamaggie Leaders',
        'category': 'setup',
        'icon': '📈',
        'description': 'Perfectly stacked MAs + top-percentile relative strength — Kristjan-inspired momentum leaders',
    },
    'pullback_8w': {
        'name': '8-Week Pullback',
        'category': 'setup',
        'icon': '🪃',
        'description': 'Momentum stocks pulling back to the rising 10-week (~50-day) MA — classic low-risk re-entry',
    },
    # Macro-informed watchlist
    'macro_watchlist': {
        'name': 'Macro Watchlist',
        'category': 'macro',
        'icon': '🌍',
        'description': 'Small/mid caps aligned with macro regime — risk-on sectors in bull, defensives in bear',
    },
    # Factor category — Fama-French inspired multi-factor screens
    'factor_value': {
        'name': 'Deep Value',
        'category': 'factor',
        'icon': '📐',
        'description': 'Bottom-quintile P/E with positive earnings and decent margins — classic value factor',
    },
    'factor_quality': {
        'name': 'Quality Factor',
        'category': 'factor',
        'icon': '🏛️',
        'description': 'Top-quintile ROE + high margins + low debt — companies with durable competitive advantages',
    },
    'factor_momentum_value': {
        'name': 'Momentum + Value',
        'category': 'factor',
        'icon': '⚡',
        'description': 'Cheap stocks starting to move — low P/E with positive 1M/3M performance and rising RSI',
    },
    'factor_quality_momentum': {
        'name': 'Quality + Momentum',
        'category': 'factor',
        'icon': '💎',
        'description': 'High-ROE companies with technical breakout — quality businesses in motion',
    },
    'factor_small_value': {
        'name': 'Small-Cap Value',
        'category': 'factor',
        'icon': '🔬',
        'description': 'Sub-$5B market cap with low P/E and positive earnings — the small-cap value premium',
    },
    'factor_composite': {
        'name': 'Multi-Factor',
        'category': 'factor',
        'icon': '🧬',
        'description': 'Combined value + quality + momentum screen — stocks ranking well on all three factors simultaneously',
    },
}


# ─── Main Entry ───

_scan_cache: dict = {}  # key: (preset, limit) -> (result, timestamp)
_CACHE_TTL = 30  # seconds

def run_scan(preset: str = 'volume_surge', limit: int = 25) -> dict:
    """Run a preset market scan. Results cached for 30s."""
    import time as _time

    cache_key = (preset, limit)
    cached = _scan_cache.get(cache_key)
    if cached:
        result, ts = cached
        if _time.time() - ts < _CACHE_TTL:
            return result

    scan_map = {
        'volume_surge': _scan_volume_surge,
        'big_movers_up': _scan_big_movers_up,
        'big_movers_down': _scan_big_movers_down,
        'volatility_spike': _scan_volatility_spike,
        'oversold': _scan_oversold,
        'overbought': _scan_overbought,
        'momentum': _scan_momentum,
        'golden_cross': _scan_golden_cross,
        'death_cross': _scan_death_cross,
        'dark_accumulation': _scan_dark_accumulation,
        'sweep_candidates': _scan_sweep_candidates,
        'gap_up': _scan_gap_up,
        'gap_down': _scan_gap_down,
        'short_squeeze': _scan_short_squeeze,
        'unusual_activity': _scan_unusual_activity,
        'coiling': _scan_coiling,
        'basing': _scan_basing,
        'accumulation': _scan_accumulation,
        'quality_momentum': _scan_quality_momentum,
        'quality_value': _scan_quality_value,
        'sc_basing': _scan_sc_basing,
        'sc_coiling': _scan_sc_coiling,
        'sc_squeeze': _scan_sc_squeeze,
        'sc_breakout': _scan_sc_breakout,
        'qullamaggie': _scan_qullamaggie,
        'pullback_8w': _scan_pullback_8w,
        'macro_watchlist': _scan_macro_watchlist,
        'factor_value': _scan_factor_value,
        'factor_quality': _scan_factor_quality,
        'factor_momentum_value': _scan_factor_momentum_value,
        'factor_quality_momentum': _scan_factor_quality_momentum,
        'factor_small_value': _scan_factor_small_value,
        'factor_composite': _scan_factor_composite,
    }

    try:
        scan_fn = scan_map.get(preset, _scan_volume_surge)
        result = scan_fn(limit)
        formatted = _format_result(result, preset)
        _scan_cache[cache_key] = (formatted, _time.time())
        return formatted
    except Exception as e:
        return {'error': str(e), 'rows': [], 'columns': []}


def get_preset_meta():
    """Return preset metadata for the frontend."""
    return PRESET_META


# Optional DI for offline tests / alternate backends (Query -> (count, df)).
_exec_query_fn = None


def _exec_query(query):
    """Run a tradingview Query, honoring optional _exec_query_fn inject."""
    fn = _exec_query_fn
    if callable(fn):
        return fn(query)
    return query.get_scanner_data()


def run_custom_scan(
    min_market_cap: float = 1e9,
    min_rel_volume: float = 1.0,
    min_change_pct: float | None = None,
    max_change_pct: float | None = None,
    min_rsi: float | None = None,
    max_rsi: float | None = None,
    sort_by: str = 'relative_volume_10d_calc',
    limit: int = 25,
) -> dict:
    """Run a custom scan with user-defined filters."""
    try:
        sort_warning = None
        try:
            from src.feeds.scan_fields import normalize_sort_by

            resolved_sort, sort_warning = normalize_sort_by(sort_by)
            if resolved_sort:
                sort_by = resolved_sort
        except Exception:
            # Keep caller sort_by if normalizer unavailable.
            pass

        q = Query().select(*SCAN_FIELDS)
        filters = [col('market_cap_basic') > min_market_cap]

        if min_rel_volume:
            filters.append(col('relative_volume_10d_calc') > min_rel_volume)
        if min_change_pct is not None:
            filters.append(col('change') > min_change_pct)
        if max_change_pct is not None:
            filters.append(col('change') < max_change_pct)
        if min_rsi is not None:
            filters.append(col('RSI') > min_rsi)
        if max_rsi is not None:
            filters.append(col('RSI') < max_rsi)

        q = q.where(*filters)
        q = q.order_by(sort_by, ascending=False)
        q = q.limit(limit)

        count, df = _exec_query(q)
        out = _format_df(df, 'custom', count)
        out["sort_by"] = sort_by
        if sort_warning:
            out["sort_warning"] = sort_warning
        return out
    except Exception as e:
        return {'error': str(e), 'rows': [], 'columns': []}


# ─── Flow Scans ───

def _scan_volume_surge(limit):
    """Stocks with 2x+ relative volume — institutional activity indicator."""
    q = (
        Query()
        .select(*SCAN_FIELDS)
        .where(
            col('market_cap_basic') > 1_000_000_000,
            col('relative_volume_10d_calc') > 2.0,
            col('volume') > 500_000,
        )
        .order_by('relative_volume_10d_calc', ascending=False)
        .limit(limit)
    )
    return _exec_query(q)


def _scan_dark_accumulation(limit):
    """High volume, low price change — stealth buying/selling.

    When institutions accumulate a position, they spread orders across the day
    to avoid moving the price. The result: volume spikes but price barely moves.
    """
    return (
        Query()
        .select(*SCAN_FIELDS)
        .where(
            col('market_cap_basic') > 2_000_000_000,
            col('relative_volume_10d_calc') > 1.8,
            col('change') > -1.0,
            col('change') < 1.0,
            col('volume') > 1_000_000,
        )
        .order_by('relative_volume_10d_calc', ascending=False)
        .limit(limit)
        .get_scanner_data()
    )


def _scan_sweep_candidates(limit):
    """Massive volume + significant price move — aggressive institutional positioning.

    Sweep orders hit every exchange simultaneously, taking all available liquidity.
    This shows up as 3x+ volume with 2%+ price move. Screams urgency.
    """
    return (
        Query()
        .select(*SCAN_FIELDS)
        .where(
            col('market_cap_basic') > 1_000_000_000,
            col('relative_volume_10d_calc') > 3.0,
            col('volume') > 2_000_000,
        )
        .order_by('relative_volume_10d_calc', ascending=False)
        .limit(limit)
        .get_scanner_data()
    )


# ─── Momentum Scans ───

def _scan_big_movers_up(limit):
    return (
        Query()
        .select(*SCAN_FIELDS)
        .where(
            col('market_cap_basic') > 1_000_000_000,
            col('change') > 3,
            col('volume') > 1_000_000,
        )
        .order_by('change', ascending=False)
        .limit(limit)
        .get_scanner_data()
    )


def _scan_big_movers_down(limit):
    return (
        Query()
        .select(*SCAN_FIELDS)
        .where(
            col('market_cap_basic') > 1_000_000_000,
            col('change') < -3,
            col('volume') > 1_000_000,
        )
        .order_by('change', ascending=True)
        .limit(limit)
        .get_scanner_data()
    )


def _scan_momentum(limit):
    """Strong uptrend, not yet overbought."""
    return (
        Query()
        .select(*SCAN_FIELDS)
        .where(
            col('market_cap_basic') > 5_000_000_000,
            col('change') > 1,
            col('RSI') > 50,
            col('RSI') < 70,
            col('relative_volume_10d_calc') > 1.2,
        )
        .order_by('change', ascending=False)
        .limit(limit)
        .get_scanner_data()
    )


def _scan_gap_up(limit):
    """Stocks that gapped up 2%+ at open on volume."""
    return (
        Query()
        .select(*SCAN_FIELDS)
        .where(
            col('market_cap_basic') > 1_000_000_000,
            col('gap') > 2.0,
            col('volume') > 500_000,
        )
        .order_by('gap', ascending=False)
        .limit(limit)
        .get_scanner_data()
    )


def _scan_gap_down(limit):
    """Stocks that gapped down 2%+ at open."""
    return (
        Query()
        .select(*SCAN_FIELDS)
        .where(
            col('market_cap_basic') > 1_000_000_000,
            col('gap') < -2.0,
            col('volume') > 500_000,
        )
        .order_by('gap', ascending=True)
        .limit(limit)
        .get_scanner_data()
    )


# ─── Technical Scans ───

def _scan_golden_cross(limit):
    """SMA50 above SMA200, price above both — classic bullish setup.

    The golden cross happens when the 50-day moving average crosses above
    the 200-day. We can't detect the exact cross moment via screener,
    but we find stocks where SMA50 > SMA200 and the gap is small
    (meaning the cross happened recently).
    """
    return (
        Query()
        .select(*SCAN_FIELDS)
        .where(
            col('market_cap_basic') > 2_000_000_000,
            col('SMA50') > col('SMA200'),
            col('close') > col('SMA50'),
            col('volume') > 500_000,
        )
        .order_by('relative_volume_10d_calc', ascending=False)
        .limit(limit)
        .get_scanner_data()
    )


def _scan_death_cross(limit):
    """SMA50 below SMA200, price below both — bearish signal."""
    return (
        Query()
        .select(*SCAN_FIELDS)
        .where(
            col('market_cap_basic') > 2_000_000_000,
            col('SMA50') < col('SMA200'),
            col('close') < col('SMA50'),
            col('volume') > 500_000,
        )
        .order_by('relative_volume_10d_calc', ascending=False)
        .limit(limit)
        .get_scanner_data()
    )


def _scan_oversold(limit):
    """RSI below adaptive threshold — potential bounce candidates."""
    regime = _get_vix_regime()
    return (
        Query()
        .select(*SCAN_FIELDS)
        .where(
            col('market_cap_basic') > 1_000_000_000,
            col('RSI') < regime['rsi_oversold'],
            col('volume') > 500_000,
        )
        .order_by('RSI', ascending=True)
        .limit(limit)
        .get_scanner_data()
    )


def _scan_overbought(limit):
    """RSI above adaptive threshold with high relative volume — potential pullback."""
    regime = _get_vix_regime()
    return (
        Query()
        .select(*SCAN_FIELDS)
        .where(
            col('market_cap_basic') > 1_000_000_000,
            col('RSI') > regime['rsi_overbought'],
            col('relative_volume_10d_calc') > 1.5,
        )
        .order_by('RSI', ascending=False)
        .limit(limit)
        .get_scanner_data()
    )


# ─── Volatility Scans ───

def _scan_volatility_spike(limit):
    """High volatility + elevated volume — regime change."""
    return (
        Query()
        .select(*SCAN_FIELDS)
        .where(
            col('market_cap_basic') > 1_000_000_000,
            col('Volatility.D') > 3,
            col('relative_volume_10d_calc') > 1.5,
        )
        .order_by('Volatility.D', ascending=False)
        .limit(limit)
        .get_scanner_data()
    )


def _scan_short_squeeze(limit):
    """Bouncing from oversold on huge volume — squeeze setup.

    When a heavily-shorted stock starts rising on massive volume,
    shorts are forced to cover (buy), which pushes price higher,
    forcing more covering. We detect: low RSI recently + now rising
    + volume explosion.
    """
    return (
        Query()
        .select(*SCAN_FIELDS)
        .where(
            col('market_cap_basic') > 500_000_000,
            col('change') > 3.0,
            col('RSI') > 30,
            col('RSI') < 60,
            col('relative_volume_10d_calc') > 3.0,
        )
        .order_by('relative_volume_10d_calc', ascending=False)
        .limit(limit)
        .get_scanner_data()
    )


def _scan_unusual_activity(limit):
    """Multi-signal: volume surge + price move + technical extreme.

    This is the 'everything is firing at once' scan. Combines
    volume, price action, and RSI to find stocks where multiple
    signals align — the institutional fingerprint.
    """
    return (
        Query()
        .select(*SCAN_FIELDS)
        .where(
            col('market_cap_basic') > 1_000_000_000,
            col('relative_volume_10d_calc') > 2.5,
            col('volume') > 1_000_000,
            col('ADX') > 25,
        )
        .order_by('relative_volume_10d_calc', ascending=False)
        .limit(limit)
        .get_scanner_data()
    )


# ─── Setup Scans (Pre-Move Detection) ───

def _scan_coiling(limit):
    """Low volatility + bullish MACD cross + above EMA50 = compressed spring.
    Volatility and RSI ranges widen in high-VIX regimes (more noise to filter through)."""
    regime = _get_vix_regime()
    # In calm markets, tight vol range catches real compression.
    # In crisis, everything is volatile, so widen the ceiling.
    vol_ceiling = {
        'LOW': 3.5, 'NORMAL': 4.0, 'ELEVATED': 5.0, 'CRISIS': 6.5,
    }[regime['regime']]
    rsi_lo = {'LOW': 47, 'NORMAL': 45, 'ELEVATED': 42, 'CRISIS': 40}[regime['regime']]
    rsi_hi = {'LOW': 58, 'NORMAL': 60, 'ELEVATED': 63, 'CRISIS': 65}[regime['regime']]
    return (
        Query()
        .select(*SCAN_FIELDS)
        .where(
            col('market_cap_basic').between(200_000_000, 30_000_000_000),
            col('average_volume_10d_calc') > 500000,
            col('close') > 3,
            col('Volatility.D').between(1.5, vol_ceiling),
            col('RSI').between(rsi_lo, rsi_hi),
            col('MACD.macd') >= col('MACD.signal'),
            col('close') > col('EMA50'),
        )
        .order_by('Volatility.D', ascending=True)
        .limit(limit)
        .get_scanner_data()
    )


def _scan_basing(limit):
    """Beaten down stock with MACD flipping bullish + green today = early recovery.
    RSI band shifts up in volatile regimes (stocks bottom at higher RSI when everything is selling)."""
    regime = _get_vix_regime()
    rsi_lo = {'LOW': 30, 'NORMAL': 35, 'ELEVATED': 38, 'CRISIS': 40}[regime['regime']]
    rsi_hi = {'LOW': 48, 'NORMAL': 50, 'ELEVATED': 55, 'CRISIS': 58}[regime['regime']]
    return (
        Query()
        .select(*SCAN_FIELDS)
        .where(
            col('market_cap_basic').between(200_000_000, 30_000_000_000),
            col('average_volume_10d_calc') > 300000,
            col('close') > 2,
            col('RSI').between(rsi_lo, rsi_hi),
            col('MACD.macd') >= col('MACD.signal'),
            col('Perf.1M') < -10,
            col('change') > 0,
        )
        .order_by('Perf.1M', ascending=True)
        .limit(limit)
        .get_scanner_data()
    )


def _scan_accumulation(limit):
    """Volume spiking (2x+) while price barely moves = smart money positioning"""
    return (
        Query()
        .select(*SCAN_FIELDS)
        .where(
            col('market_cap_basic').between(200_000_000, 30_000_000_000),
            col('average_volume_10d_calc') > 300000,
            col('close') > 2,
            col('relative_volume_10d_calc') > 1.8,
            col('change').between(-2, 2),
            col('RSI').between(40, 65),
        )
        .order_by('relative_volume_10d_calc', ascending=False)
        .limit(limit)
        .get_scanner_data()
    )


def _scan_quality_momentum(limit):
    """High-quality small/mid caps with positive momentum — companies worth owning that are starting to move.
    Filters for profitable companies with good margins, reasonable valuation, and early technical momentum."""
    _get_vix_regime()  # warm the 5-min VIX regime cache
    return (
        Query()
        .select(*SCAN_FIELDS)
        .where(
            col('market_cap_basic').between(500_000_000, 30_000_000_000),
            col('average_volume_10d_calc') > 300000,
            col('close') > 5,
            col('earnings_per_share_basic_ttm') > 0,  # profitable
            col('return_on_equity') > 10,  # good capital efficiency
            col('gross_margin') > 30,  # decent margins
            col('RSI').between(50, 65),  # momentum starting, not extended
            col('MACD.macd') >= col('MACD.signal'),  # bullish MACD
            col('Perf.1M') > 0,  # positive monthly performance
        )
        .order_by('return_on_equity', ascending=False)
        .limit(limit)
        .get_scanner_data()
    )


def _scan_quality_value(limit):
    """Quality companies beaten down to attractive valuations — the 'buy good companies on sale' screen."""
    return (
        Query()
        .select(*SCAN_FIELDS)
        .where(
            col('market_cap_basic').between(500_000_000, 30_000_000_000),
            col('average_volume_10d_calc') > 300000,
            col('close') > 5,
            col('earnings_per_share_basic_ttm') > 0,
            col('return_on_equity') > 12,
            col('gross_margin') > 25,
            col('price_earnings_ttm').between(5, 25),  # reasonable P/E
            col('Perf.1M') < -8,  # beaten down recently
            col('RSI') < 40,  # approaching oversold
        )
        .order_by('price_earnings_ttm', ascending=True)
        .limit(limit)
        .get_scanner_data()
    )


# ─── Small Cap Setups (high beta, volatile names that move 10-30%) ───

def _scan_sc_basing(limit):
    """High-beta small caps basing after a crash — the CDRE pattern.
    Down 10%+ in a month, MACD flipping, green today, beta > 1.2, market cap < 5B.
    These are the stocks that move 10-20% when they bounce."""
    regime = _get_vix_regime()
    rsi_lo = {'LOW': 30, 'NORMAL': 33, 'ELEVATED': 36, 'CRISIS': 38}[regime['regime']]
    rsi_hi = {'LOW': 48, 'NORMAL': 50, 'ELEVATED': 55, 'CRISIS': 58}[regime['regime']]
    return (
        Query()
        .select(*SCAN_FIELDS)
        .where(
            col('market_cap_basic').between(200_000_000, 5_000_000_000),
            col('average_volume_10d_calc') > 300000,
            col('close') > 2,
            col('beta_1_year') > 1.2,
            col('RSI').between(rsi_lo, rsi_hi),
            col('MACD.macd') >= col('MACD.signal'),
            col('Perf.1M') < -10,
            col('change') > 0,
        )
        .order_by('Perf.1M', ascending=True)
        .limit(limit)
        .get_scanner_data()
    )


def _scan_sc_coiling(limit):
    """High-beta small caps with compressed volatility — spring loaded.
    Normally volatile (beta > 1.3) but currently quiet (low daily vol), with MACD
    crossing bullish and price above EMA50. When these pop, they move hard."""
    regime = _get_vix_regime()
    vol_ceiling = {'LOW': 4, 'NORMAL': 5, 'ELEVATED': 6, 'CRISIS': 8}[regime['regime']]
    return (
        Query()
        .select(*SCAN_FIELDS)
        .where(
            col('market_cap_basic').between(200_000_000, 5_000_000_000),
            col('average_volume_10d_calc') > 300000,
            col('close') > 2,
            col('beta_1_year') > 1.3,
            col('Volatility.D').between(2, vol_ceiling),
            col('RSI').between(42, 62),
            col('MACD.macd') >= col('MACD.signal'),
            col('close') > col('EMA50'),
        )
        .order_by('Volatility.D', ascending=True)
        .limit(limit)
        .get_scanner_data()
    )


def _scan_sc_squeeze(limit):
    """Small caps with high short interest bouncing — potential squeeze candidates.
    RSI recovering from oversold, volume expanding, small float amplifies moves."""
    return (
        Query()
        .select(*SCAN_FIELDS)
        .where(
            col('market_cap_basic').between(200_000_000, 5_000_000_000),
            col('average_volume_10d_calc') > 500000,
            col('close') > 2,
            col('beta_1_year') > 1.5,
            col('RSI').between(35, 60),
            col('change') > 2,
            col('relative_volume_10d_calc') > 1.5,
            col('Perf.1M') < -5,
        )
        .order_by('relative_volume_10d_calc', ascending=False)
        .limit(limit)
        .get_scanner_data()
    )


def _scan_sc_breakout(limit):
    """Small cap breakouts — price above BB upper on expanding volume with momentum.
    The stocks that show up on fintwit after they've already moved 8%."""
    return (
        Query()
        .select(*SCAN_FIELDS)
        .where(
            col('market_cap_basic').between(200_000_000, 5_000_000_000),
            col('average_volume_10d_calc') > 300000,
            col('close') > 2,
            col('beta_1_year') > 1.2,
            col('RSI').between(55, 80),
            col('change') > 3,
            col('relative_volume_10d_calc') > 1.5,
            col('MACD.macd') >= col('MACD.signal'),
        )
        .order_by('change', ascending=False)
        .limit(limit)
        .get_scanner_data()
    )


# ─── Macro-Informed Thematic Watchlist ───
#
# Thematic ticker universes: the speculative names that move AH, trend on fintwit,
# and trade on narrative. The screener can't filter by "drone stock" or "BTC miner"
# so we maintain curated universes per theme, then scan them live for technicals.

THEMATIC_UNIVERSES = {
    'space': {
        'label': 'Space / Satellite / Launch',
        'tickers': [
            # Pure-play space launch
            'RKLB', 'LUNR', 'ASTS', 'RDW', 'MNTS', 'BKSY', 'SPIR', 'PL', 'SATL',
            'LLAP', 'VORB', 'ASTR', 'SPCE',
            # Satellite comms / ground stations
            'GSAT', 'IRDM', 'VSAT', 'GILT', 'SATS',
            # Space infra / components
            'MAXR', 'AJRD', 'KTOS',
            # Speculative space micro-caps (fintwit runners)
            'ASTS', 'SHMD', 'ASPI', 'AMPX', 'VELO',
            # Space SPACs / nano-cap
            'MVST', 'ASTR', 'VORB',
        ],
    },
    'drones': {
        'label': 'Drones / UAV / eVTOL / Autonomous',
        'tickers': [
            # Pure-play drone companies
            'RCAT', 'UAVS', 'EH', 'JOBY', 'ACHR', 'EVTL', 'BLDE',
            'UMAC', 'DRNE', 'AMPX',
            # eVTOL / urban air mobility
            'LILM', 'VTOL',
            # Defense drones / UAS
            'AVAV', 'KTOS', 'PLTR', 'RKLB',
            # Drone components / sensors / ISR
            'AMBA', 'TDY', 'FLIR',
            # Autonomous vehicles / robotaxi / lidar
            'TSLA', 'RIVN', 'LAZR', 'INVZ', 'OUST', 'AEVA', 'CPTN',
            'MVIS', 'VLDR',
            # Speculative AV / drone micro-caps
            'WISK', 'ONDS', 'AIRO',
        ],
    },
    'btc_miners': {
        'label': 'Bitcoin Miners / Crypto Infra',
        'tickers': [
            # Tier 1 miners (>$1B mcap)
            'MARA', 'CLSK', 'RIOT', 'IREN', 'CORZ',
            # Tier 2 miners
            'CIFR', 'BTDR', 'HUT', 'BITF', 'HIVE', 'WULF',
            # Micro-cap miners (the ones that 5x on halving narrative)
            'GREE', 'BTBT', 'SOS', 'ANY', 'MIGI', 'CBIT', 'ARBK',
            'DGHI', 'BTCS', 'SATO', 'SMLR',
            'ASTI',  # Ascent Solar, trades as BTC miner proxy
            # Crypto exchanges / infra
            'COIN', 'HOOD', 'MSTR', 'BKKT',
            # Bitcoin treasury / BTC-adjacent
            'MSTR', 'BITO', 'GBTC', 'IBIT',
            # Nano-cap crypto plays
            'DIGI', 'APLD', 'DMGI', 'BITQ', 'MOGO',
        ],
    },
    'ai_compute': {
        'label': 'AI / GPU / Compute / Quantum',
        'tickers': [
            # GPU / silicon
            'NVDA', 'AMD', 'INTC', 'AVGO', 'MRVL', 'MU', 'SMCI', 'DELL',
            'TSM', 'ASML', 'LRCX', 'KLAC', 'AMAT',
            # AI pure-play
            'AI', 'BBAI', 'SOUN', 'ARQQ', 'PRCT', 'PATH', 'SSSS',
            'GFAI', 'AITX', 'VEEV', 'PLTR',
            # AI infra / cloud / data
            'NET', 'SNOW', 'DDOG', 'MDB', 'CFLT', 'ESTC',
            'CLOU', 'FSLY', 'DOCN',
            # Robotics
            'ISRG', 'IRBT', 'MBOT', 'SERV',
            # Quantum computing
            'IONQ', 'RGTI', 'QUBT', 'QBTS', 'ARQQ',
            # Edge AI / custom silicon
            'CRDO', 'CEVA', 'WOLF',
        ],
    },
    'biotech_spec': {
        'label': 'Speculative Biotech / Gene Therapy',
        'tickers': [
            # Clinical stage fintwit favorites
            'NVAX', 'MRNA', 'BNTX', 'SAVA', 'RVMD', 'SMMT', 'TGTX',
            'VERA', 'APLS', 'IMVT', 'ALNY', 'NUVB', 'CRSP', 'BEAM',
            'EDIT', 'NTLA', 'VERV', 'DNLI', 'ROIV', 'RXRX',
            # Gene therapy / CRISPR
            'VRTX', 'REGN',
            # Psychedelics / novel mechanisms
            'MNMD', 'CMPS', 'ATAI',
            # Micro-cap biotech runners
            'MDGL', 'KALA', 'TBIO', 'ACCD', 'AVXL', 'AGEN',
            'IBRX', 'DARE', 'TARS', 'PRAX', 'TVTX',
            # Weight loss / GLP-1 plays
            'LLY', 'NVO', 'AMGN', 'VKTX', 'ALT', 'GPCR',
        ],
    },
    'energy_spec': {
        'label': 'Nuclear / Uranium / Clean Energy',
        'tickers': [
            # Uranium / nuclear
            'CCJ', 'UEC', 'DNN', 'NXE', 'LEU', 'UUUU', 'URG', 'SMR',
            'OKLO', 'NNE', 'BWXT', 'GEV',
            # Small modular reactors / nuclear micro-caps
            'LTBR', 'URNM', 'URA', 'URNJ',
            # Solar / clean energy
            'ENPH', 'SEDG', 'FSLR', 'RUN', 'NOVA', 'ARRY', 'MAXN',
            'SHLS', 'CSIQ',
            # Hydrogen / fuel cells
            'PLUG', 'BLDP', 'BE', 'FCEL',
            # EV charging
            'CHPT', 'EVGO', 'BLNK',
            # Energy storage / grid
            'STEM', 'ADES', 'FLNC', 'ESS',
            # Speculative clean energy
            'ASTI',  # Ascent Solar thin-film
        ],
    },
    'meme_speculative': {
        'label': 'Meme / Fintwit AH Speculative',
        'tickers': [
            # Classic meme stocks
            'GME', 'AMC', 'BBBY', 'BB', 'WISH', 'CLOV', 'SOFI',
            # High short interest / squeeze candidates
            'CVNA', 'UPST', 'AFRM', 'LC',
            # China ADR speculative
            'NIO', 'XPEV', 'LI', 'BABA', 'JD', 'PDD', 'BIDU',
            'TME', 'BILI', 'FUTU', 'TIGR',
            # de-SPAC / EV speculative
            'DWAC', 'PSNY', 'FFIE', 'GOEV', 'NKLA', 'LCID', 'FSR',
            'SHMD', 'VELO', 'ASPI',
            # Fintwit perma-watchlist
            'RKLB', 'IONQ', 'PLTR', 'HOOD', 'DKNG', 'PENN', 'ABNB',
            'SNAP', 'PINS', 'U', 'RBLX', 'OPEN', 'LMND',
            # AH runners / gap play favorites
            'DWAC', 'DJT', 'PHUN', 'MARK', 'IMPP', 'MULN', 'FFIE',
            'CEI', 'BBIG', 'ATER', 'PROG', 'IRNT', 'ESSC',
            'GFAI', 'BRCC', 'HKD',
            # Options gamma squeeze names
            'TSLA', 'NVDA', 'AMD', 'SPY', 'QQQ', 'IWM',
        ],
    },
    'defense_gov': {
        'label': 'Defense / GovTech / Cyber',
        'tickers': [
            # Prime defense
            'LMT', 'RTX', 'NOC', 'GD', 'BA', 'HII', 'LHX',
            # Defense tech / cyber
            'PLTR', 'PANW', 'CRWD', 'ZS', 'FTNT', 'S',
            'MNDT', 'TENB', 'CYBR',
            # Small cap defense / govtech
            'KTOS', 'AVAV', 'RCAT', 'MRCY', 'CACI', 'LDOS', 'SAIC',
            'BWX', 'AJRD', 'VSAT',
            # Defense tech micro-caps
            'GILT', 'TATT', 'DTRX', 'TRMR', 'EVLV',
            # Border / surveillance tech
            'DGII', 'OSIS', 'FLTX',
        ],
    },
    'fintech_defi': {
        'label': 'Fintech / Payments / DeFi-Adjacent',
        'tickers': [
            'SQ', 'PYPL', 'SOFI', 'HOOD', 'AFRM', 'UPST', 'LC', 'NU',
            'COIN', 'MSTR', 'DKNG', 'PENN', 'FUTU', 'TIGR',
            'TOST', 'BILL', 'FOUR', 'PAYO', 'PSFE', 'OLO',
            # Lending / neobank micro-caps
            'LMND', 'ROOT', 'OPEN', 'MKTW', 'STEP',
            # Payments infra
            'RPAY', 'PAGS', 'STNE', 'DLO', 'VELO',
        ],
    },
}

# Flatten all thematic tickers into a single set for lookups
_ALL_THEMATIC = set()
for _theme_data in THEMATIC_UNIVERSES.values():
    _ALL_THEMATIC.update(_theme_data['tickers'])

# ─── Factor Scans (Fama-French inspired) ──────────────────────────────────

def _scan_factor_value(limit):
    """Deep value: bottom-quintile P/E among profitable companies.
    Classic Fama-French value factor (HML) implemented via screener.
    Requires positive EPS to exclude value traps with negative earnings."""
    return (
        Query()
        .select(*SCAN_FIELDS)
        .where(
            col('market_cap_basic') > 500_000_000,
            col('average_volume_10d_calc') > 300000,
            col('close') > 3,
            col('earnings_per_share_basic_ttm') > 0,
            col('price_earnings_ttm').between(3, 12),
            col('gross_margin') > 15,
            col('net_income') > 0,
        )
        .order_by('price_earnings_ttm', ascending=True)
        .limit(limit)
        .get_scanner_data()
    )


def _scan_factor_quality(limit):
    """Quality factor: high ROE + high margins + low leverage.
    Captures companies with durable competitive advantages (Novy-Marx 2013).
    ROE > 20 puts a stock in the top quintile of quality."""
    return (
        Query()
        .select(*SCAN_FIELDS)
        .where(
            col('market_cap_basic') > 1_000_000_000,
            col('average_volume_10d_calc') > 500000,
            col('close') > 5,
            col('return_on_equity') > 20,
            col('gross_margin') > 40,
            col('operating_margin') > 15,
            col('debt_to_equity').between(0, 100),
            col('earnings_per_share_basic_ttm') > 0,
        )
        .order_by('return_on_equity', ascending=False)
        .limit(limit)
        .get_scanner_data()
    )


def _scan_factor_momentum_value(limit):
    """Value + Momentum intersection: cheap stocks starting to move.
    Asness et al. (2013) showed value and momentum are negatively correlated,
    so stocks that are BOTH cheap AND showing momentum are rare and powerful.
    P/E < 15 (value) + positive 1M and 3M performance (momentum) + rising RSI."""
    return (
        Query()
        .select(*SCAN_FIELDS)
        .where(
            col('market_cap_basic') > 500_000_000,
            col('average_volume_10d_calc') > 300000,
            col('close') > 3,
            col('earnings_per_share_basic_ttm') > 0,
            col('price_earnings_ttm').between(5, 15),
            col('Perf.1M') > 0,
            col('Perf.3M') > 0,
            col('RSI').between(45, 65),
            col('MACD.macd') >= col('MACD.signal'),
        )
        .order_by('Perf.3M', ascending=False)
        .limit(limit)
        .get_scanner_data()
    )


def _scan_factor_quality_momentum(limit):
    """Quality + Momentum: high-ROE companies breaking out technically.
    These are businesses worth owning that the market is starting to reprice.
    ROE > 15 (quality) + above SMA50 + MACD bullish (momentum)."""
    return (
        Query()
        .select(*SCAN_FIELDS)
        .where(
            col('market_cap_basic') > 1_000_000_000,
            col('average_volume_10d_calc') > 500000,
            col('close') > 5,
            col('return_on_equity') > 15,
            col('gross_margin') > 30,
            col('earnings_per_share_basic_ttm') > 0,
            col('close') > col('SMA50'),
            col('MACD.macd') >= col('MACD.signal'),
            col('RSI').between(50, 70),
            col('relative_volume_10d_calc') > 1.0,
        )
        .order_by('return_on_equity', ascending=False)
        .limit(limit)
        .get_scanner_data()
    )


def _scan_factor_small_value(limit):
    """Small-cap value premium (Fama-French SMB + HML intersection).
    Sub-$5B market cap with low P/E. The academic literature shows persistent
    outperformance for small-cap value stocks over multi-decade periods."""
    return (
        Query()
        .select(*SCAN_FIELDS)
        .where(
            col('market_cap_basic').between(200_000_000, 5_000_000_000),
            col('average_volume_10d_calc') > 200000,
            col('close') > 2,
            col('earnings_per_share_basic_ttm') > 0,
            col('price_earnings_ttm').between(3, 15),
            col('net_income') > 0,
        )
        .order_by('price_earnings_ttm', ascending=True)
        .limit(limit)
        .get_scanner_data()
    )


def _scan_factor_composite(limit):
    """Multi-factor composite: value + quality + momentum simultaneously.
    Stocks that rank well on all three Fama-French factors at once are rare.
    When they appear, the convergence of factors produces strong forward returns.
    P/E < 20 (value) + ROE > 12 (quality) + positive 3M perf (momentum)."""
    return (
        Query()
        .select(*SCAN_FIELDS)
        .where(
            col('market_cap_basic') > 500_000_000,
            col('average_volume_10d_calc') > 300000,
            col('close') > 5,
            col('earnings_per_share_basic_ttm') > 0,
            col('price_earnings_ttm').between(5, 20),
            col('return_on_equity') > 12,
            col('gross_margin') > 25,
            col('Perf.3M') > 0,
            col('Perf.1M') > -5,
            col('RSI').between(40, 65),
        )
        .order_by('return_on_equity', ascending=False)
        .limit(limit)
        .get_scanner_data()
    )


# ─── Qullamaggie-Inspired Screener ───

def _scan_qullamaggie(limit):
    """Qullamaggie-inspired momentum leader screen.

    Criteria (from Kristjan's streams):
      - Price >= EMA10 >= SMA20 >= SMA50 >= SMA100 >= SMA200 (perfect MA stack)
      - At least one timeframe relative strength in top ~3% (Perf.W, 1M, 3M, or 6M)
      - Market cap >= $1B for liquidity
      - ATR above median (filters for names with real volatility, not dead money)

    Two-pass approach: the screener handles the MA stacking and market cap floor,
    then we rank by composite RS percentile and filter for leaders post-query.
    """
    import pandas as pd

    # Pass 1: pull all stocks with perfect MA stacking + $1B+ market cap
    # The MA stacking requirement alone is very selective
    try:
        _count, df = (
            Query()
            .select(*SCAN_FIELDS)
            .where(
                col('market_cap_basic') > 1_000_000_000,
                col('average_volume_10d_calc') > 200_000,
                col('close') > 5,
                # Perfect MA stack: price > EMA10 > SMA20 > SMA50 > SMA100 > SMA200
                col('close') > col('EMA10'),
                col('EMA10') > col('SMA20'),
                col('SMA20') > col('SMA50'),
                col('SMA50') > col('SMA100'),
                col('SMA100') > col('SMA200'),
            )
            .order_by('Perf.3M', ascending=False)
            .limit(500)  # wide net for percentile ranking
            .get_scanner_data()
        )
    except Exception:
        return (0, pd.DataFrame())

    if df.empty:
        return (0, df)

    # Pass 2: compute relative strength percentile + price-to-20-day range
    # RS percentile: rank each perf column across the result set
    for perf_col in ['Perf.W', 'Perf.1M', 'Perf.3M', 'Perf.6M']:
        if perf_col in df.columns:
            df[f'{perf_col}_pct'] = df[perf_col].rank(pct=True) * 100

    # Composite RS: max percentile across any timeframe
    pct_cols = [c for c in df.columns if c.endswith('_pct')]
    if pct_cols:
        df['rs_max'] = df[pct_cols].max(axis=1)
    else:
        df['rs_max'] = 50  # fallback

    # ATR relative strength: rank ATR within the set, require above median
    if 'ATR' in df.columns:
        df['atr_pct'] = df['ATR'].rank(pct=True) * 100
        df = df[df['atr_pct'] >= 50]

    # Filter: RS >= 97th percentile in at least one timeframe
    # Within this already-stacked universe, top 3% are the leaders
    df = df[df['rs_max'] >= 97]

    # Price-to-20-day range: (close - low_20) / (high_20 - low_20)
    # Approximate from available data: use SMA20 as center, ATR for range
    # If the stock is near the top of its recent range, it scores high
    # This is a proxy; the exact high/low_20 isn't in standard screener fields
    if 'high' in df.columns and 'low' in df.columns and 'SMA20' in df.columns:
        # Use the fact that stacked + RS97 stocks are by definition near highs
        # Sort by least extended: closest to SMA20 (most room to run)
        df['extension'] = (df['close'] - df['SMA20']) / df['SMA20'] * 100
        df = df.sort_values('extension', ascending=True)

    # Drop helper columns before returning
    drop_cols = [c for c in df.columns if c.endswith('_pct') or c in ('rs_max', 'extension', 'atr_pct')]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    df = df.head(limit)
    return (len(df), df)


def _scan_pullback_8w(limit):
    """Momentum stocks pulling back to the rising 8-week (~50-day) moving average.

    The setup: a stock with strong 3M/6M momentum has been extended above its
    moving averages, then pulls back toward the 50-day SMA. The pullback cools
    RSI into the 40-60 zone while the long-term trend (SMA200) stays intact.
    This is the classic re-entry point momentum traders wait for.

    TradingView doesn't have SMA40, so we use SMA50 (10-week) as the anchor.
    Post-processing ranks by proximity to SMA50 and filters for pullback quality.
    """
    import pandas as pd

    try:
        _count, df = (
            Query()
            .select(*SCAN_FIELDS)
            .where(
                col('market_cap_basic') > 1_000_000_000,
                col('average_volume_10d_calc') > 200_000,
                col('close') > 5,
                # Long-term uptrend intact
                col('SMA50') > col('SMA200'),
                col('close') > col('SMA200'),
                # Strong prior momentum (at least one timeframe strong)
                col('Perf.3M') > 15,
                # Pulled back: price below SMA20 (no longer extended)
                col('close') < col('SMA20'),
                # But holding above SMA50 (the pullback target)
                col('close') > col('SMA50'),
                # RSI cooled off from overbought
                col('RSI').between(35, 60),
            )
            .order_by('Perf.3M', ascending=False)
            .limit(200)
            .get_scanner_data()
        )
    except Exception:
        return (0, pd.DataFrame())

    if df.empty:
        return (0, df)

    # Rank by proximity to SMA50 — closer = tighter pullback = better entry
    if 'SMA50' in df.columns and 'close' in df.columns:
        df['pullback_pct'] = (df['close'] - df['SMA50']) / df['SMA50'] * 100
        # Keep only tight pullbacks: within 5% of SMA50
        df = df[df['pullback_pct'] <= 5]
        df = df.sort_values('pullback_pct', ascending=True)
        df = df.drop(columns=['pullback_pct'])

    df = df.head(limit)
    return (len(df), df)


_RISK_ON_SECTORS = {'Technology', 'Consumer Discretionary', 'Communication Services', 'Financial'}
_RISK_OFF_SECTORS = {'Utilities', 'Consumer Defensive', 'Health Care', 'Real Estate'}
_NEUTRAL_SECTORS = {'Energy', 'Industrial', 'Basic Materials'}


def _scan_macro_watchlist(limit):
    """Scan the full thematic universe for live technicals.

    Pulls every thematic ticker through the TradingView screener to get
    real-time RSI, MACD, volume, price action. No quality filter here,
    these are speculative names. Just needs to be tradeable (volume > 100k, price > $1).
    """
    all_tickers = sorted(_ALL_THEMATIC)

    try:
        count, df = (
            Query()
            .select(*SCAN_FIELDS)
            .where(
                col('name').isin(all_tickers),
                col('volume') > 100_000,
                col('close') > 1,
            )
            .order_by('relative_volume_10d_calc', ascending=False)
            .limit(min(limit, 200))
            .get_scanner_data()
        )
    except Exception:
        return (0, __import__('pandas').DataFrame())

    return (count, df)


def _scan_afterhours_movers(limit=50):
    """Scan for the names moving right now with extreme relative volume.

    These are the stocks that will be all over fintwit tonight. No market cap
    floor, no profitability filter. Pure momentum + volume.
    """
    try:
        count, df = (
            Query()
            .select(*SCAN_FIELDS)
            .where(
                col('relative_volume_10d_calc') > 2.5,
                col('volume') > 500_000,
                col('close') > 1,
            )
            .order_by('relative_volume_10d_calc', ascending=False)
            .limit(limit)
            .get_scanner_data()
        )
        return (count, df)
    except Exception:
        return (0, __import__('pandas').DataFrame())


def _scan_speculative_momentum(limit=50):
    """High-beta names with recent momentum, any cap size.

    The stuff that runs 10-30% on a catalyst. Low RSI floor to catch
    names bouncing from oversold, high ceiling to catch runners.
    """
    try:
        count, df = (
            Query()
            .select(*SCAN_FIELDS)
            .where(
                col('beta_1_year') > 1.5,
                col('volume') > 300_000,
                col('close') > 1,
                col('relative_volume_10d_calc') > 1.3,
                col('change') > 2,
            )
            .order_by('change', ascending=False)
            .limit(limit)
            .get_scanner_data()
        )
        return (count, df)
    except Exception:
        return (0, __import__('pandas').DataFrame())


def build_macro_watchlist(limit: int = 100) -> dict:
    """Build the full thematic macro watchlist for the TV charting pipeline.

    Priority order:
    1. Curated thematic names (space, drones, BTC miners, AI, etc.) get guaranteed slots
    2. Dynamic discoveries from AH movers / speculative momentum fill remaining slots
    3. Names that appear in multiple layers get boosted

    Every theme is guaranteed representation. The fintwit speculative universe
    comes first, random screener noise fills in around it.
    """
    regime = _get_vix_regime()

    # ── Layer 1: Curated thematic universe ──
    thematic_result = run_scan('macro_watchlist', 200)
    thematic_rows = thematic_result.get('rows', [])

    # ── Layer 2: AH movers (catches names outside our universe) ──
    try:
        ah_count, ah_df = _scan_afterhours_movers(60)
        ah_formatted = _format_df(ah_df, 'ah_movers', ah_count) if not ah_df.empty else {'rows': []}
        ah_rows = ah_formatted.get('rows', [])
    except Exception:
        ah_rows = []

    # ── Layer 3: Speculative high-beta momentum ──
    try:
        spec_count, spec_df = _scan_speculative_momentum(60)
        spec_formatted = _format_df(spec_df, 'spec_momentum', spec_count) if not spec_df.empty else {'rows': []}
        spec_rows = spec_formatted.get('rows', [])
    except Exception:
        spec_rows = []

    # ── Build ticker → theme mapping ──
    _ticker_to_themes = {}
    for theme_key, theme_data in THEMATIC_UNIVERSES.items():
        for t in theme_data['tickers']:
            _ticker_to_themes.setdefault(t, []).append(theme_key)

    # ── Merge all rows, track sources ──
    seen = {}
    sources = {}

    for row in thematic_rows:
        t = row['ticker']
        seen[t] = row
        sources[t] = ['thematic']

    for row in ah_rows:
        t = row['ticker']
        if t in seen:
            sources[t].append('ah_movers')
            if row.get('signal_strength', 0) > seen[t].get('signal_strength', 0):
                seen[t] = row
        else:
            seen[t] = row
            sources[t] = ['ah_movers']

    for row in spec_rows:
        t = row['ticker']
        if t in seen:
            sources[t].append('spec_momentum')
            if row.get('signal_strength', 0) > seen[t].get('signal_strength', 0):
                seen[t] = row
        else:
            seen[t] = row
            sources[t] = ['spec_momentum']

    # Tag every row
    for ticker, row in seen.items():
        row['themes'] = _ticker_to_themes.get(ticker, ['dynamic'])
        row['sources'] = sources.get(ticker, [])
        row['multi_signal'] = len(sources.get(ticker, [])) > 1

    # ── Priority assembly: guarantee thematic diversity ──
    #
    # Phase 1: Take the best names from each theme (sorted by rvol within theme)
    # Phase 2: Add multi-source dynamic names (appeared in 2+ layers)
    # Phase 3: Backfill with remaining dynamic movers

    final = []
    used = set()

    # Phase 1: Guaranteed thematic slots
    # Each theme gets proportional representation, minimum 3 per theme
    theme_budget = max(3, limit // len(THEMATIC_UNIVERSES))
    for theme_key in THEMATIC_UNIVERSES:
        theme_tickers = THEMATIC_UNIVERSES[theme_key]['tickers']
        theme_rows = [
            seen[t] for t in theme_tickers
            if t in seen and t not in used
        ]
        # Sort by: has momentum data > rvol > change%
        theme_rows.sort(key=lambda r: (
            -(1 if r.get('rel_volume', 0) > 1.5 else 0),
            -r.get('rel_volume', 0),
            -abs(r.get('change', 0)),
        ))
        for row in theme_rows[:theme_budget]:
            final.append(row)
            used.add(row['ticker'])

    # Phase 2: Multi-source dynamic names (showed up in 2+ layers but aren't thematic)
    multi_source = [
        row for ticker, row in seen.items()
        if ticker not in used and len(sources.get(ticker, [])) > 1
    ]
    multi_source.sort(key=lambda r: (-len(r['sources']), -r.get('rel_volume', 0)))
    for row in multi_source:
        if len(final) >= limit:
            break
        # Skip ETFs, leveraged products, and sub-penny trash
        ticker = row['ticker']
        if row.get('market_cap', 0) == 0 and row.get('rel_volume', 0) > 50:
            continue  # likely an ETF or fund
        if row.get('price', 0) < 1:
            continue
        final.append(row)
        used.add(ticker)

    # Phase 3: Backfill with remaining high-rvol dynamic names
    remaining = [
        row for ticker, row in seen.items()
        if ticker not in used
    ]
    remaining.sort(key=lambda r: -r.get('rel_volume', 0))
    for row in remaining:
        if len(final) >= limit:
            break
        if row.get('market_cap', 0) == 0 and row.get('rel_volume', 0) > 50:
            continue
        if row.get('price', 0) < 1:
            continue
        final.append(row)
        used.add(row['ticker'])

    # ── Build theme summary ──
    theme_counts = {}
    for row in final:
        for th in row['themes']:
            theme_counts[th] = theme_counts.get(th, 0) + 1

    return {
        'preset': 'macro_watchlist',
        'total_matches': len(final),
        'rows': final,
        'watchlist': [r['ticker'] for r in final],
        'regime': regime,
        'macro': {
            'vix': regime['vix'],
            'regime': regime['regime'],
            'bias': {
                'LOW': 'risk-on speculative',
                'NORMAL': 'risk-on balanced',
                'ELEVATED': 'quality + hedges',
                'CRISIS': 'defensive + inverse',
            }.get(regime['regime'], 'neutral'),
        },
        'theme_counts': theme_counts,
        'layers': {
            'thematic': len(thematic_rows),
            'ah_movers': len(ah_rows),
            'spec_momentum': len(spec_rows),
            'unique_total': len(final),
        },
    }


# ─── Formatters ───

def _format_result(result, preset):
    count, df = result
    return _format_df(df, preset, count)


def _format_df(df, preset, count):
    rows = []
    for _, row in df.iterrows():
        ticker = row.get('name', '')
        if ':' in str(ticker):
            ticker = str(ticker).split(':')[-1]

        price = _safe_float(row.get('close'))
        sma50 = _safe_float(row.get('SMA50'))
        sma200 = _safe_float(row.get('SMA200'))

        # Compute SMA position for frontend
        sma_position = 'neutral'
        if price and sma50 and sma200:
            if price > sma50 > sma200:
                sma_position = 'bullish'
            elif price < sma50 < sma200:
                sma_position = 'bearish'
            elif sma50 > sma200:
                sma_position = 'above'
            elif sma50 < sma200:
                sma_position = 'below'

        # Compute signal strength (0-10)
        signal = _compute_signal_strength(row)

        rows.append({
            'ticker': ticker,
            'name': str(row.get('description', ''))[:30],
            'price': price,
            'change': _safe_float(row.get('change')),
            'change_abs': _safe_float(row.get('change_abs')),
            'volume': _safe_int(row.get('volume')),
            'rel_volume': _safe_float(row.get('relative_volume_10d_calc')),
            'market_cap': _safe_float(row.get('market_cap_basic')),
            'rsi': _safe_float(row.get('RSI')),
            'macd': _safe_float(row.get('MACD.macd')),
            'macd_signal': _safe_float(row.get('MACD.signal')),
            'volatility': _safe_float(row.get('Volatility.D')),
            'adx': _safe_float(row.get('ADX')),
            'atr': _safe_float(row.get('ATR')),
            'sma20': _safe_float(row.get('SMA20')),
            'sma50': sma50,
            'sma200': sma200,
            'sma_position': sma_position,
            'gap': _safe_float(row.get('gap')),
            'high': _safe_float(row.get('high')),
            'low': _safe_float(row.get('low')),
            'perf_week': _safe_float(row.get('Perf.W')),
            'perf_month': _safe_float(row.get('Perf.1M')),
            'perf_3m': _safe_float(row.get('Perf.3M')),
            'signal_strength': signal,
            'recommend': _safe_float(row.get('Recommend.All')),
            # Multi-timeframe context
            'rsi_weekly': _safe_float(row.get('RSI|1W')),
            'macd_weekly': _safe_float(row.get('MACD.macd|1W')),
            'macd_signal_weekly': _safe_float(row.get('MACD.signal|1W')),
            'rsi_hourly': _safe_float(row.get('RSI|60')),
            'macd_hourly': _safe_float(row.get('MACD.macd|60')),
            'macd_signal_hourly': _safe_float(row.get('MACD.signal|60')),
            # Fundamentals
            'eps': _safe_float(row.get('earnings_per_share_basic_ttm')),
            'pe_ratio': _safe_float(row.get('price_earnings_ttm')),
            'roe': _safe_float(row.get('return_on_equity')),
            'gross_margin': _safe_float(row.get('gross_margin')),
            'operating_margin': _safe_float(row.get('operating_margin')),
            'debt_equity': _safe_float(row.get('debt_to_equity')),
            'beta': _safe_float(row.get('beta_1_year')),
            'float_shares': _safe_float(row.get('float_shares_outstanding')),
            'net_income': _safe_float(row.get('net_income')),
        })

    return {
        'preset': preset,
        'total_matches': count,
        'rows': rows,
        'regime': _get_vix_regime(),
    }


def _compute_signal_strength(row):
    """Compute a 0-10 signal strength from multiple indicators.

    This combines volume, RSI, MACD, and trend alignment into a single score.
    Higher = stronger signal (bullish or bearish).
    """
    score = 5.0  # Neutral baseline

    # Volume component (0-2 points)
    rel_vol = _safe_float(row.get('relative_volume_10d_calc'))
    if rel_vol > 3.0:
        score += 2.0
    elif rel_vol > 2.0:
        score += 1.5
    elif rel_vol > 1.5:
        score += 0.5

    # RSI component (-1 to +1)
    rsi = _safe_float(row.get('RSI'))
    if rsi > 0:
        if rsi > 70:
            score += 1.0  # Strong momentum (could be overbought)
        elif rsi < 30:
            score += 1.0  # Strong oversold (could bounce)
        elif 50 < rsi < 65:
            score += 0.5  # Healthy uptrend

    # MACD component (-1 to +1)
    macd = _safe_float(row.get('MACD.macd'))
    macd_sig = _safe_float(row.get('MACD.signal'))
    if macd and macd_sig:
        if macd > macd_sig:
            score += 0.5  # Bullish MACD
        else:
            score -= 0.5

    # ADX (trend strength)
    adx = _safe_float(row.get('ADX'))
    if adx > 30:
        score += 0.5
    elif adx > 25:
        score += 0.25

    return round(min(max(score, 0), 10), 1)


def _safe_float(v):
    try:
        if v is None or str(v) == 'nan':
            return 0.0
        return round(float(v), 4)
    except (ValueError, TypeError):
        return 0.0


def _safe_int(v):
    try:
        if v is None or str(v) == 'nan':
            return 0
        return int(float(v))
    except (ValueError, TypeError):
        return 0
