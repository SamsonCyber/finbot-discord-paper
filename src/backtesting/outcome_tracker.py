"""
Outcome Tracker — logs scanner picks and measures actual results.

Tracks every EDGE/NEUTRAL/TRAP verdict from the setup validator,
then retrospectively checks forward returns to build a live scorecard.

Storage: JSON lines file at data/scanner_outcomes.jsonl
Each line is one tracked setup with eventual outcome filled in.

Usage:
    from src.backtesting.outcome_tracker import log_setup, check_outcomes, get_scorecard

    # When scanner flags a setup:
    log_setup('EXEL', 'coiling', 43.57, 'EDGE', '20d: 60.2% HR')

    # Periodic check (run daily after close):
    updated = check_outcomes()  # fills in actual returns for matured setups

    # Get current performance:
    scorecard = get_scorecard()
    # Returns: {'total': 50, 'edge_accuracy': 68.5, 'trap_accuracy': 82.0, ...}
"""
import json
import os
from datetime import datetime, timedelta
from pathlib import Path

import yfinance as yf

OUTCOMES_FILE = Path(__file__).parent.parent.parent / 'data' / 'scanner_outcomes.jsonl'
HORIZONS = [5, 10, 20]


def log_setup(
    ticker: str,
    setup_type: str,
    entry_price: float,
    verdict: str,
    summary: str,
    regime: str = None,
    signal_strength: float = None,
):
    """Log a new scanner setup for future outcome tracking."""
    OUTCOMES_FILE.parent.mkdir(parents=True, exist_ok=True)

    entry = {
        'ticker': ticker,
        'setup_type': setup_type,
        'entry_price': entry_price,
        'entry_date': datetime.now().strftime('%Y-%m-%d'),
        'entry_timestamp': datetime.now().isoformat(),
        'verdict': verdict,
        'summary': summary,
        'regime': regime,
        'signal_strength': signal_strength,
        'outcomes': {},  # filled in later by check_outcomes()
        'status': 'OPEN',  # OPEN -> MATURED
    }

    with open(OUTCOMES_FILE, 'a') as f:
        f.write(json.dumps(entry) + '\n')


def check_outcomes() -> dict:
    """
    Check all OPEN setups and fill in actual forward returns for matured ones.
    Returns summary of what was updated.
    """
    if not OUTCOMES_FILE.exists():
        return {'checked': 0, 'updated': 0}

    lines = OUTCOMES_FILE.read_text().strip().split('\n')
    entries = [json.loads(line) for line in lines if line.strip()]

    updated_count = 0
    today = datetime.now().date()

    for entry in entries:
        if entry['status'] != 'OPEN':
            continue

        entry_date = datetime.strptime(entry['entry_date'], '%Y-%m-%d').date()
        days_elapsed = (today - entry_date).days

        # Skip if not enough time has passed for any horizon
        if days_elapsed < min(HORIZONS):
            continue

        ticker = entry['ticker']
        entry_price = entry['entry_price']

        try:
            start = entry_date - timedelta(days=1)
            end = entry_date + timedelta(days=max(HORIZONS) + 5)
            df = yf.download(ticker, start=start, end=end, progress=False)
            if df.empty:
                continue
            if hasattr(df.columns, 'levels'):
                df.columns = df.columns.get_level_values(0)
        except Exception:
            continue

        outcomes = {}
        all_matured = True

        for horizon in HORIZONS:
            if days_elapsed >= horizon:
                target_date = entry_date + timedelta(days=horizon)
                # Find closest trading day
                future_bars = df[df.index.date >= target_date]
                if len(future_bars) > 0:
                    exit_price = float(future_bars['Close'].iloc[0])
                    ret = (exit_price / entry_price - 1) * 100
                    outcomes[f'{horizon}d'] = {
                        'return_pct': round(ret, 2),
                        'exit_price': round(exit_price, 2),
                        'hit': ret > 0,
                        'exit_date': future_bars.index[0].strftime('%Y-%m-%d'),
                    }
                else:
                    all_matured = False
            else:
                all_matured = False

        if outcomes:
            entry['outcomes'] = outcomes
            updated_count += 1

        if all_matured:
            entry['status'] = 'MATURED'

    # Write back
    with open(OUTCOMES_FILE, 'w') as f:
        for entry in entries:
            f.write(json.dumps(entry) + '\n')

    return {'checked': len(entries), 'updated': updated_count}


def get_scorecard(days: int = 90) -> dict:
    """
    Get scanner performance scorecard for the last N days.

    Returns:
        total_setups, by_verdict breakdown, by_setup_type breakdown,
        overall accuracy at each horizon, best/worst performing setups
    """
    if not OUTCOMES_FILE.exists():
        return {'total': 0, 'message': 'No tracked setups yet'}

    lines = OUTCOMES_FILE.read_text().strip().split('\n')
    entries = [json.loads(line) for line in lines if line.strip()]

    cutoff = (datetime.now() - timedelta(days=days)).strftime('%Y-%m-%d')
    recent = [e for e in entries if e['entry_date'] >= cutoff]

    if not recent:
        return {'total': 0, 'message': f'No setups in last {days} days'}

    matured = [e for e in recent if e['status'] == 'MATURED']

    # By verdict
    verdict_stats = {}
    for verdict in ['EDGE', 'NEUTRAL', 'TRAP']:
        v_entries = [e for e in matured if e['verdict'] == verdict]
        if not v_entries:
            continue
        stats = {'count': len(v_entries)}
        for horizon in HORIZONS:
            key = f'{horizon}d'
            hits = [e for e in v_entries if e['outcomes'].get(key, {}).get('hit', False)]
            returns = [e['outcomes'][key]['return_pct'] for e in v_entries if key in e['outcomes']]
            stats[f'hr_{key}'] = round(len(hits) / len(v_entries) * 100, 1) if v_entries else 0
            stats[f'avg_{key}'] = round(sum(returns) / len(returns), 2) if returns else 0
        verdict_stats[verdict] = stats

    # By setup type
    setup_stats = {}
    for entry in matured:
        st = entry['setup_type']
        if st not in setup_stats:
            setup_stats[st] = {'count': 0, 'hits_10d': 0, 'total_return_10d': 0}
        setup_stats[st]['count'] += 1
        outcome_10d = entry['outcomes'].get('10d', {})
        if outcome_10d.get('hit'):
            setup_stats[st]['hits_10d'] += 1
        setup_stats[st]['total_return_10d'] += outcome_10d.get('return_pct', 0)

    for st, stats in setup_stats.items():
        stats['hr_10d'] = round(stats['hits_10d'] / stats['count'] * 100, 1) if stats['count'] > 0 else 0
        stats['avg_10d'] = round(stats['total_return_10d'] / stats['count'], 2) if stats['count'] > 0 else 0

    return {
        'period_days': days,
        'total_setups': len(recent),
        'matured': len(matured),
        'open': len(recent) - len(matured),
        'by_verdict': verdict_stats,
        'by_setup_type': setup_stats,
    }


def get_recent_picks(n: int = 10) -> list:
    """Get the N most recent tracked setups with their outcomes."""
    if not OUTCOMES_FILE.exists():
        return []

    lines = OUTCOMES_FILE.read_text().strip().split('\n')
    entries = [json.loads(line) for line in lines if line.strip()]

    # Sort by entry date descending
    entries.sort(key=lambda e: e['entry_timestamp'], reverse=True)
    return entries[:n]
