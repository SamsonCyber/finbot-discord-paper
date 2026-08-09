"""
Scanner Post-Processing — correlation dedup and benchmark-relative performance.

Applied after scanning, before alerting. Removes redundant correlated picks
and normalizes returns against IWM (small cap benchmark).

Usage:
    from src.feeds.scanner_postprocess import dedup_correlated, add_relative_performance

    rows = dedup_correlated(scan_rows)        # groups by sector, flags clusters
    rows = add_relative_performance(scan_rows) # adds iwm_relative_change field
"""
from collections import defaultdict
from typing import Optional

from tradingview_screener import Query, col


# Sector mapping via TradingView screener field
# We'll fetch sector info for each ticker in the scan results


def _fetch_sectors(tickers: list) -> dict:
    """Fetch sector classification for a list of tickers."""
    if not tickers:
        return {}
    try:
        count, df = (
            Query()
            .select('name', 'sector')
            .where(col('name').isin(tickers))
            .limit(len(tickers))
            .get_scanner_data()
        )
        return dict(zip(df['name'], df['sector']))
    except Exception:
        return {}


def _fetch_iwm_change() -> Optional[float]:
    """Fetch IWM (Russell 2000 ETF) daily change %."""
    try:
        count, df = (
            Query()
            .select('name', 'change')
            .where(col('name').isin(['IWM']))
            .limit(1)
            .get_scanner_data()
        )
        if len(df) > 0:
            return float(df['change'].iloc[0])
    except Exception:
        pass
    return None


def dedup_correlated(scan_rows: list, max_per_sector: int = 3) -> list:
    """
    Group scan results by sector. If more than max_per_sector hits come from
    the same sector, keep only the strongest signals and tag the rest.

    Adds to each row:
        sector: str (sector name)
        sector_cluster: bool (True if part of a >3 cluster)
        sector_count: int (how many from this sector)

    Returns rows sorted: non-clustered first, then clustered (lowest priority).
    """
    tickers = [r.get('ticker', '') for r in scan_rows if r.get('ticker')]
    sectors = _fetch_sectors(tickers)

    # Tag each row with its sector
    sector_counts = defaultdict(int)
    for row in scan_rows:
        ticker = row.get('ticker', '')
        sector = sectors.get(ticker, 'Unknown')
        row['sector'] = sector
        sector_counts[sector] += 1

    # Mark clusters
    for row in scan_rows:
        sector = row.get('sector', 'Unknown')
        count = sector_counts[sector]
        row['sector_count'] = count
        row['sector_cluster'] = count > max_per_sector

    # Sort: non-clustered first, then by signal_strength descending
    scan_rows.sort(key=lambda r: (
        r.get('sector_cluster', False),
        -r.get('signal_strength', 0),
    ))

    # Add cluster warning to first item of each cluster
    seen_sectors = set()
    for row in scan_rows:
        sector = row.get('sector', 'Unknown')
        if row.get('sector_cluster') and sector not in seen_sectors:
            row['cluster_warning'] = f"{sector}: {sector_counts[sector]} hits — this is a sector play, not {sector_counts[sector]} independent ideas"
            seen_sectors.add(sector)

    return scan_rows


def add_relative_performance(scan_rows: list) -> list:
    """
    Add IWM-relative performance to each scan result.

    A stock up 2% on a day IWM is up 3% is actually underperforming by 1%.

    Adds to each row:
        iwm_change: float (IWM % change today)
        relative_change: float (stock change - IWM change)
        outperforming: bool (relative_change > 0)
    """
    iwm_change = _fetch_iwm_change()

    if iwm_change is None:
        # Can't compute relative, just pass through
        for row in scan_rows:
            row['iwm_change'] = None
            row['relative_change'] = None
            row['outperforming'] = None
        return scan_rows

    for row in scan_rows:
        stock_change = row.get('change', 0) or 0
        relative = stock_change - iwm_change
        row['iwm_change'] = round(iwm_change, 2)
        row['relative_change'] = round(relative, 2)
        row['outperforming'] = relative > 0

    return scan_rows


def add_position_sizing(scan_rows: list) -> list:
    """
    Add Kelly-criterion-based position sizing suggestion based on backtest stats.

    Half-Kelly = (hit_rate * avg_win - (1 - hit_rate) * avg_loss) / avg_win / 2

    Expects rows to have hr_10d, pf_10d from the validator.

    Adds to each row:
        suggested_size: str ('FULL', 'HALF', 'QUARTER', 'SKIP')
        kelly_fraction: float (0-1)
    """
    for row in scan_rows:
        hr = row.get('hr_10d', 50) / 100  # convert to decimal
        pf = row.get('pf_10d', 1.0)
        verdict = row.get('verdict', 'UNVALIDATED')

        if verdict == 'TRAP' or hr == 0:
            row['suggested_size'] = 'SKIP'
            row['kelly_fraction'] = 0
            continue

        if verdict == 'UNVALIDATED':
            row['suggested_size'] = 'QUARTER'
            row['kelly_fraction'] = 0.05
            continue

        # Half-Kelly approximation
        # kelly = (p * b - q) / b where p = win rate, b = win/loss ratio, q = 1-p
        if pf > 0 and hr > 0:
            b = pf  # profit factor approximates win/loss ratio
            q = 1 - hr
            kelly = (hr * b - q) / b
            half_kelly = max(0, kelly / 2)
        else:
            half_kelly = 0

        row['kelly_fraction'] = round(half_kelly, 3)

        if half_kelly > 0.15:
            row['suggested_size'] = 'FULL'
        elif half_kelly > 0.08:
            row['suggested_size'] = 'HALF'
        elif half_kelly > 0.03:
            row['suggested_size'] = 'QUARTER'
        else:
            row['suggested_size'] = 'SKIP'

    return scan_rows


def detect_lead_lag(scan_rows: list) -> list:
    """
    Detect if a flagged stock is a follower vs. a leader.

    If stock X in sector Y flagged as breakout/momentum, and another stock
    in sector Y already moved 3%+ in the last 1-3 days, X is likely a follower.
    Followers have worse hit rates because the edge is partially priced.

    Adds to each row:
        is_follower: bool
        lead_ticker: str (the stock that moved first, if follower)
        lead_lag_note: str
    """
    # Group by sector
    sectors = {}
    for row in scan_rows:
        sector = row.get('sector', 'Unknown')
        if sector not in sectors:
            sectors[sector] = []
        sectors[sector].append(row)

    for row in scan_rows:
        sector = row.get('sector', 'Unknown')
        peers = sectors.get(sector, [])

        # Check if any peer in the same sector had a bigger move this week
        row_change = abs(row.get('change', 0) or 0)
        row_perf_week = abs(row.get('perf_week', 0) or 0)

        leader = None
        for peer in peers:
            if peer.get('ticker') == row.get('ticker'):
                continue
            peer_perf_week = abs(peer.get('perf_week', 0) or 0)
            peer_change = abs(peer.get('change', 0) or 0)

            # Only flag as follower if peer moved 3x more AND > 10% weekly
            # Previous 1.5x/5% was too strict in broad market moves
            if peer_perf_week > row_perf_week * 3.0 and peer_perf_week > 10:
                leader = peer
                break

        if leader:
            row['is_follower'] = True
            row['lead_ticker'] = leader.get('ticker', '')
            row['lead_lag_note'] = f"Following {leader['ticker']} ({leader.get('perf_week', 0):+.1f}% this week)"
        else:
            row['is_follower'] = False
            row['lead_ticker'] = None
            row['lead_lag_note'] = ''

    return scan_rows


def add_entry_timing(scan_rows: list) -> list:
    """
    Use multi-TF RSI data to suggest entry timing.

    If daily RSI says "oversold" but 1H RSI is at 55+, the bounce already started.
    If 1H RSI is still < 25, the flush isn't done.

    Adds to each row:
        entry_timing: str ('EARLY' | 'IDEAL' | 'LATE' | 'WAIT')
        timing_note: str
    """
    for row in scan_rows:
        rsi_d = row.get('rsi', 50) or 50
        rsi_h = row.get('rsi_hourly', 0) or 0
        rsi_w = row.get('rsi_weekly', 0) or 0
        change = row.get('change', 0) or 0
        setup = row.get('setup', '') if 'setup' in row else ''

        # No hourly data available
        if not rsi_h:
            row['entry_timing'] = 'UNKNOWN'
            row['timing_note'] = 'No intraday data'
            continue

        # Oversold setups
        if rsi_d < 35:
            if rsi_h < 25:
                row['entry_timing'] = 'WAIT'
                row['timing_note'] = f'1H RSI {rsi_h:.0f} still flushing, wait for stabilization'
            elif rsi_h < 40:
                row['entry_timing'] = 'EARLY'
                row['timing_note'] = f'1H RSI {rsi_h:.0f} stabilizing, early entry possible'
            elif rsi_h < 55:
                row['entry_timing'] = 'IDEAL'
                row['timing_note'] = f'1H RSI {rsi_h:.0f} recovering while daily still oversold'
            else:
                row['entry_timing'] = 'LATE'
                row['timing_note'] = f'1H RSI {rsi_h:.0f} already bounced, missed the bottom'

        # Breakout/momentum setups
        elif rsi_d > 55:
            if rsi_h > 75:
                row['entry_timing'] = 'LATE'
                row['timing_note'] = f'1H RSI {rsi_h:.0f} overextended, wait for pullback'
            elif rsi_h > 55:
                row['entry_timing'] = 'IDEAL'
                row['timing_note'] = f'1H RSI {rsi_h:.0f} confirms daily momentum'
            else:
                row['entry_timing'] = 'EARLY'
                row['timing_note'] = f'1H RSI {rsi_h:.0f} lagging daily, intraday pullback in progress'

        # Coiling/neutral setups
        else:
            if abs(rsi_h - rsi_d) < 5:
                row['entry_timing'] = 'IDEAL'
                row['timing_note'] = f'1H and daily aligned at RSI ~{rsi_d:.0f}'
            else:
                row['entry_timing'] = 'EARLY'
                row['timing_note'] = f'1H RSI {rsi_h:.0f} diverging from daily {rsi_d:.0f}'

    return scan_rows


def add_convergence_score(scan_rows: list, all_screen_results: dict = None) -> list:
    """
    Count how many screens each ticker triggered, including near-misses.

    A near-miss is when a stock almost triggered a screen (e.g., RSI at 31 just missed
    the oversold threshold of 30). Near-misses count as 0.5 toward the convergence score.

    Args:
        scan_rows: the current screen's results
        all_screen_results: dict of {screen_name: [rows]} from all screens run this cycle
    """
    if not all_screen_results:
        for row in scan_rows:
            row['convergence_score'] = 1
            row['convergence_screens'] = []
            row['near_miss_screens'] = []
        return scan_rows

    # Build ticker -> screens mapping (exact hits)
    ticker_screens = {}
    ticker_rows = {}  # keep best row per ticker
    for screen_name, rows in all_screen_results.items():
        for r in rows:
            ticker = r.get('ticker', '')
            if not ticker:
                continue
            if ticker not in ticker_screens:
                ticker_screens[ticker] = set()
                ticker_rows[ticker] = r
            ticker_screens[ticker].add(screen_name)
            if r.get('signal_strength', 0) > ticker_rows[ticker].get('signal_strength', 0):
                ticker_rows[ticker] = r

    # Check near-misses for tickers that hit at least one screen
    for ticker in list(ticker_screens.keys()):
        r = ticker_rows.get(ticker, {})
        rsi = r.get('rsi', 50) or 50
        rel_vol = r.get('rel_volume', 1) or 1
        change = r.get('change', 0) or 0
        near_misses = []

        # Near-miss oversold: RSI 30-35 (missed the <30 cutoff)
        if 'oversold' not in ticker_screens[ticker] and 30 <= rsi <= 35:
            near_misses.append('oversold')
        # Near-miss overbought: RSI 65-70
        if 'overbought' not in ticker_screens[ticker] and 65 <= rsi <= 70:
            near_misses.append('overbought')
        # Near-miss breakout: change 1-3% (missed >3%)
        if 'breakout' not in ticker_screens[ticker] and 1 < change < 3 and rel_vol > 1.3:
            near_misses.append('breakout')
        # Near-miss momentum: RSI 45-48 (missed 48-65 band)
        if 'momentum' not in ticker_screens[ticker] and 45 <= rsi <= 48:
            near_misses.append('momentum')

        if near_misses:
            if ticker not in ticker_screens:
                ticker_screens[ticker] = set()
            # Store near misses separately
            ticker_rows[ticker]['_near_misses'] = near_misses

    for row in scan_rows:
        ticker = row.get('ticker', '')
        screens = ticker_screens.get(ticker, set())
        near_misses = ticker_rows.get(ticker, {}).get('_near_misses', [])
        row['convergence_score'] = len(screens) + len(near_misses) * 0.5
        row['convergence_screens'] = sorted(screens)
        row['near_miss_screens'] = near_misses

    scan_rows.sort(key=lambda r: (-r.get('convergence_score', 0), -r.get('signal_strength', 0)))
    return scan_rows


def compute_smart_score(scan_rows: list) -> list:
    """
    Compute a composite smart score (0-100) that combines all pipeline signals
    into one ranking number. Higher = more actionable.

    Weights:
    - Backtest edge (verdict + hit rate): 30%
    - Walk-forward consistency: 20%
    - Convergence: 15%
    - Entry timing: 10%
    - Relative performance (vs IWM): 10%
    - Not a follower: 10%
    - Fundamental quality: 5%
    """
    for row in scan_rows:
        score = 0

        # Backtest edge (30 pts)
        verdict = row.get('verdict', 'UNVALIDATED')
        if verdict == 'EDGE':
            hr_10d = row.get('hr_10d', 50)
            score += min(30, 15 + (hr_10d - 50) * 0.3)  # 50% HR = 15pts, 70% HR = 21pts, 90% HR = 27pts
        elif verdict == 'NEUTRAL':
            score += 10
        elif verdict == 'TRAP':
            score += 0
        else:
            score += 5  # unvalidated gets small baseline

        # Walk-forward consistency (20 pts)
        wf_con = row.get('wf_consistency', 0)
        score += wf_con * 0.2  # 100% consistency = 20pts, 50% = 10pts

        # Convergence (15 pts)
        conv = row.get('convergence_score', 1)
        score += min(15, conv * 5)  # 1 screen = 5pts, 3 screens = 15pts

        # Entry timing (10 pts)
        timing = row.get('entry_timing', 'UNKNOWN')
        timing_pts = {'IDEAL': 10, 'EARLY': 7, 'LATE': 3, 'WAIT': 1, 'UNKNOWN': 5}
        score += timing_pts.get(timing, 5)

        # Relative performance (10 pts)
        outperforming = row.get('outperforming')
        if outperforming is True:
            rel_change = row.get('relative_change', 0) or 0
            score += min(10, 5 + rel_change)
        elif outperforming is False:
            score += 2
        else:
            score += 5  # no data

        # Not a follower (10 pts)
        if not row.get('is_follower', False):
            score += 10

        # Fundamental quality (5 pts)
        roe = row.get('roe', 0) or 0
        gm = row.get('gross_margin', 0) or 0
        eps = row.get('eps', 0) or 0
        if eps > 0 and roe > 10 and gm > 30:
            score += 5  # profitable, good ROE, decent margins
        elif eps > 0:
            score += 2  # at least profitable

        row['smart_score'] = round(min(100, max(0, score)), 1)

    # Sort by smart score descending
    scan_rows.sort(key=lambda r: -r.get('smart_score', 0))
    return scan_rows
