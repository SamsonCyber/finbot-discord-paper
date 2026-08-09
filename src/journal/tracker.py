"""
Trade Journal Tracker — Record predictions, check outcomes, track accuracy.

Users log a directional prediction (LONG/SHORT) on a ticker.
After the calibrated horizon elapses, the system checks the actual return.
Builds a personal track record showing what works for each user.
"""

import json
import time
import os
from pathlib import Path
from typing import List, Dict, Optional
from dataclasses import dataclass, field, asdict


DATA_DIR = Path("data/journal")


@dataclass
class Prediction:
    """A single directional prediction."""
    id: str
    user_id: int
    ticker: str
    direction: str            # LONG or SHORT
    entry_price: float
    signal_state: Dict        # signal readings at time of prediction
    horizon_minutes: int      # minutes until outcome check
    timestamp: str            # ISO format
    status: str = "open"      # open, resolved
    exit_price: Optional[float] = None
    actual_return: Optional[float] = None
    outcome: Optional[str] = None     # correct, wrong
    post_mortem: Optional[str] = None


@dataclass
class TrackRecord:
    """User's prediction accuracy stats."""
    total: int = 0
    resolved: int = 0
    correct: int = 0
    wrong: int = 0
    win_rate: float = 0.0
    avg_return: float = 0.0
    best_ticker: str = ""
    worst_ticker: str = ""
    best_signal: str = ""


def _journal_path(user_id: int) -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    return DATA_DIR / f"user_{user_id}.json"


def _load_predictions(user_id: int) -> List[dict]:
    path = _journal_path(user_id)
    if path.exists():
        try:
            return json.loads(path.read_text())
        except Exception:
            pass
    return []


def _save_predictions(user_id: int, predictions: List[dict]):
    path = _journal_path(user_id)
    path.write_text(json.dumps(predictions, indent=2))


def record_prediction(user_id: int, ticker: str, direction: str,
                     entry_price: float, signal_state: Dict,
                     horizon_minutes: int = 20) -> Prediction:
    """
    Record a new prediction.
    """
    pred = Prediction(
        id=f"pred_{int(time.time())}_{ticker}",
        user_id=user_id,
        ticker=ticker.upper(),
        direction=direction.upper(),
        entry_price=entry_price,
        signal_state=signal_state,
        horizon_minutes=horizon_minutes,
        timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ"),
    )

    preds = _load_predictions(user_id)
    preds.append(asdict(pred))
    _save_predictions(user_id, preds)

    return pred


def resolve_predictions(user_id: int) -> int:
    """
    Check all open predictions whose horizon has elapsed.
    Fetches current price and marks as resolved.
    Returns number of predictions resolved.
    """
    preds = _load_predictions(user_id)
    resolved_count = 0

    for p in preds:
        if p['status'] != 'open':
            continue

        # Check if horizon has elapsed
        from datetime import datetime, timedelta
        try:
            pred_time = datetime.strptime(p['timestamp'], "%Y-%m-%dT%H:%M:%SZ")
        except ValueError:
            continue

        horizon = timedelta(minutes=p.get('horizon_minutes', 20))
        if datetime.utcnow() < pred_time + horizon:
            continue  # not yet

        # Fetch current price
        try:
            import yfinance as yf
            ticker = yf.Ticker(p['ticker'])
            hist = ticker.history(period='1d')
            if hist.empty:
                continue
            current_price = float(hist['Close'].iloc[-1])
        except Exception:
            continue

        entry = p['entry_price']
        if entry <= 0:
            continue

        actual_return = (current_price - entry) / entry

        # Determine if prediction was correct
        if p['direction'] == 'LONG':
            correct = actual_return > 0
        else:
            correct = actual_return < 0

        p['exit_price'] = round(current_price, 2)
        p['actual_return'] = round(actual_return, 6)
        p['outcome'] = 'correct' if correct else 'wrong'
        p['status'] = 'resolved'
        resolved_count += 1

    _save_predictions(user_id, preds)
    return resolved_count


def get_predictions(user_id: int) -> List[dict]:
    """Get all predictions for a user."""
    return _load_predictions(user_id)


def get_track_record(user_id: int) -> TrackRecord:
    """Compute accuracy stats for a user."""
    preds = _load_predictions(user_id)
    resolved = [p for p in preds if p['status'] == 'resolved']

    if not resolved:
        return TrackRecord(total=len(preds))

    correct = [p for p in resolved if p['outcome'] == 'correct']
    wrong = [p for p in resolved if p['outcome'] == 'wrong']

    returns = [p.get('actual_return', 0) for p in resolved if p.get('actual_return') is not None]
    avg_return = sum(returns) / len(returns) if returns else 0

    # Best/worst ticker
    ticker_stats: Dict[str, list] = {}
    for p in resolved:
        t = p['ticker']
        ticker_stats.setdefault(t, []).append(1 if p['outcome'] == 'correct' else 0)

    best_ticker = ""
    worst_ticker = ""
    if ticker_stats:
        best_ticker = max(ticker_stats, key=lambda t: sum(ticker_stats[t]) / len(ticker_stats[t]))
        worst_ticker = min(ticker_stats, key=lambda t: sum(ticker_stats[t]) / len(ticker_stats[t]))

    # Best signal (which signal score range had best outcomes)
    best_signal = ""
    high_signal = [p for p in correct if p.get('signal_state', {}).get('signal_score', 5) >= 7]
    low_signal = [p for p in correct if p.get('signal_state', {}).get('signal_score', 5) <= 3]
    if len(high_signal) > len(low_signal):
        best_signal = "STRONG signals (7+)"
    elif low_signal:
        best_signal = "EXTREME signals (3-)"

    return TrackRecord(
        total=len(preds),
        resolved=len(resolved),
        correct=len(correct),
        wrong=len(wrong),
        win_rate=len(correct) / len(resolved) if resolved else 0,
        avg_return=avg_return,
        best_ticker=best_ticker,
        worst_ticker=worst_ticker,
        best_signal=best_signal,
    )
