"""
Earnings Swarm Prediction — Group predictions on earnings outcomes.

Users submit beat/miss/inline predictions with confidence.
The system aggregates using confidence-weighted voting.
After earnings, scores predictions and updates track records.

Price outlook combines three layers:
1. Swarm predictions (group consensus on beat/miss)
2. Historical reactions (how the stock moved around past earnings)
3. Technical analysis (momentum, z-score, VPIN, order flow)
→ Produces a single BULLISH / BEARISH / NEUTRAL price direction prediction
"""

import json
import time
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional
from dataclasses import dataclass, field, asdict

DATA_DIR = Path("data/earnings_predictions")
DATA_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class EarningsPrediction:
    """A single user's earnings prediction."""
    user_id: int
    username: str
    call: str           # beat, miss, inline
    confidence: float   # 0.0 - 1.0
    timestamp: str
    scored: bool = False
    correct: bool = False


@dataclass
class EarningsConsensus:
    """Aggregated group prediction for an earnings event."""
    ticker: str
    earnings_date: str
    total_predictions: int
    beat_count: int
    miss_count: int
    inline_count: int
    consensus_call: str      # majority vote weighted by confidence
    consensus_confidence: float
    agreement: float         # 0-1 how much the group agrees
    predictions: List[Dict]


def _event_path(ticker: str, date: str) -> Path:
    from src.input_guard import safe_ticker
    return DATA_DIR / f"{safe_ticker(ticker)}_{date}.json"


def _load_event(ticker: str, date: str) -> List[dict]:
    path = _event_path(ticker, date)
    if path.exists():
        try:
            return json.loads(path.read_text())
        except Exception:
            pass
    return []


def _save_event(ticker: str, date: str, predictions: List[dict]):
    path = _event_path(ticker, date)
    path.write_text(json.dumps(predictions, indent=2))


def submit_prediction(ticker: str, earnings_date: str,
                     user_id: int, username: str,
                     call: str, confidence: float) -> EarningsPrediction:
    """Submit or update a prediction for an earnings event."""
    call = call.lower()
    if call not in ('beat', 'miss', 'inline'):
        raise ValueError("Call must be beat, miss, or inline")
    confidence = max(0.0, min(1.0, confidence))

    pred = EarningsPrediction(
        user_id=user_id,
        username=username,
        call=call,
        confidence=confidence,
        timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ"),
    )

    preds = _load_event(ticker, earnings_date)

    # Replace existing prediction from same user
    preds = [p for p in preds if p.get('user_id') != user_id]
    preds.append(asdict(pred))
    _save_event(ticker, earnings_date, preds)

    return pred


def get_consensus(ticker: str, earnings_date: str) -> EarningsConsensus:
    """Aggregate all predictions into a consensus."""
    preds = _load_event(ticker, earnings_date)

    if not preds:
        return EarningsConsensus(
            ticker=ticker, earnings_date=earnings_date,
            total_predictions=0, beat_count=0, miss_count=0, inline_count=0,
            consensus_call='none', consensus_confidence=0,
            agreement=0, predictions=[],
        )

    beat = [p for p in preds if p.get('call') == 'beat']
    miss = [p for p in preds if p.get('call') == 'miss']
    inline = [p for p in preds if p.get('call') == 'inline']

    # Confidence-weighted vote
    beat_weight = sum(p.get('confidence', 0.5) for p in beat)
    miss_weight = sum(p.get('confidence', 0.5) for p in miss)
    inline_weight = sum(p.get('confidence', 0.5) for p in inline)
    total_weight = beat_weight + miss_weight + inline_weight

    if total_weight < 0.01:
        consensus_call = 'none'
        consensus_conf = 0
    else:
        weights = {'beat': beat_weight, 'miss': miss_weight, 'inline': inline_weight}
        consensus_call = max(weights, key=weights.get)
        consensus_conf = weights[consensus_call] / total_weight

    # Agreement: how concentrated are the votes
    n = len(preds)
    if n <= 1:
        agreement = 1.0
    else:
        max_count = max(len(beat), len(miss), len(inline))
        agreement = max_count / n

    return EarningsConsensus(
        ticker=ticker,
        earnings_date=earnings_date,
        total_predictions=n,
        beat_count=len(beat),
        miss_count=len(miss),
        inline_count=len(inline),
        consensus_call=consensus_call,
        consensus_confidence=round(consensus_conf, 3),
        agreement=round(agreement, 3),
        predictions=[{
            'username': p.get('username', '?'),
            'call': p.get('call'),
            'confidence': p.get('confidence', 0.5),
            'correct': p.get('correct', None),
        } for p in preds],
    )


def score_predictions(ticker: str, earnings_date: str,
                     actual_result: str) -> int:
    """
    Score all predictions for an earnings event.
    actual_result: 'beat', 'miss', or 'inline'
    Returns number of predictions scored.
    """
    actual = actual_result.lower()
    preds = _load_event(ticker, earnings_date)
    scored = 0

    for p in preds:
        if not p.get('scored'):
            p['scored'] = True
            p['correct'] = p.get('call') == actual
            scored += 1

    _save_event(ticker, earnings_date, preds)
    return scored


def get_historical_accuracy(ticker: str) -> Dict:
    """
    Look at past earnings predictions for this ticker.
    Returns stats on group accuracy.
    """
    results = []
    for f in sorted(DATA_DIR.glob(f"{ticker.upper()}_*.json")):
        preds = json.loads(f.read_text())
        scored = [p for p in preds if p.get('scored')]
        if scored:
            correct = sum(1 for p in scored if p.get('correct'))
            results.append({
                'date': f.stem.split('_', 1)[1],
                'total': len(scored),
                'correct': correct,
                'accuracy': correct / len(scored),
            })

    return {
        'ticker': ticker,
        'events_scored': len(results),
        'overall_accuracy': sum(r['accuracy'] for r in results) / len(results) if results else 0,
        'history': results,
    }


# ═══════════════════════════════════════════════════════════════
# Price Outlook — combines swarm + historical + technicals
# ═══════════════════════════════════════════════════════════════

@dataclass
class PriceOutlook:
    """Combined price direction prediction for an earnings event."""
    ticker: str
    earnings_date: str
    direction: str            # BULLISH, BEARISH, NEUTRAL
    confidence: float         # 0-1
    score: float              # -1 to +1 (negative=bearish, positive=bullish)

    # Layer 1: Swarm
    swarm_direction: str      # what the group thinks
    swarm_weight: float       # how much weight this layer gets
    swarm_detail: str

    # Layer 2: Historical reactions
    historical_direction: str
    historical_weight: float
    historical_detail: str
    avg_post_earnings_move: float  # average % move after past earnings

    # Layer 3: Technicals
    technical_direction: str
    technical_weight: float
    technical_detail: str
    technical_signals: Dict

    # Meta
    reasoning: str


def get_price_outlook(ticker: str, earnings_date: str) -> PriceOutlook:
    """
    Generate a BULLISH/BEARISH/NEUTRAL price outlook by combining:
    1. Swarm consensus (group predictions)
    2. Historical earnings reactions
    3. Current technical/quant signals
    """
    ticker = ticker.upper()

    # ─── Layer 1: Swarm Consensus ───
    swarm_score = 0.0
    swarm_detail = "No predictions yet"
    swarm_weight = 0.3  # 30% weight

    consensus = get_consensus(ticker, earnings_date)
    if consensus.total_predictions > 0:
        if consensus.consensus_call == 'beat':
            swarm_score = consensus.consensus_confidence * consensus.agreement
            swarm_detail = f"{consensus.beat_count} say beat, {consensus.miss_count} miss, {consensus.inline_count} inline (agreement: {consensus.agreement:.0%})"
        elif consensus.consensus_call == 'miss':
            swarm_score = -consensus.consensus_confidence * consensus.agreement
            swarm_detail = f"{consensus.miss_count} say miss, {consensus.beat_count} beat, {consensus.inline_count} inline (agreement: {consensus.agreement:.0%})"
        else:
            swarm_score = 0.0
            swarm_detail = f"Group expects in-line ({consensus.agreement:.0%} agreement)"

        # Scale weight by number of predictions (more predictions = more reliable)
        swarm_weight = min(0.4, 0.2 + consensus.total_predictions * 0.05)
    else:
        swarm_weight = 0.0

    swarm_direction = 'BULLISH' if swarm_score > 0.1 else 'BEARISH' if swarm_score < -0.1 else 'NEUTRAL'

    # ─── Layer 2: Historical Earnings Reactions ───
    hist_score = 0.0
    hist_detail = "No historical data"
    hist_weight = 0.3
    avg_move = 0.0

    try:
        import yfinance as yf
        t = yf.Ticker(ticker)
        hist = t.history(period="2y")

        if not hist.empty and len(hist) > 60:
            # Get earnings dates from yfinance
            try:
                earnings_dates = t.get_earnings_dates(limit=12)
                if earnings_dates is not None and len(earnings_dates) > 0:
                    moves = []
                    for ed in earnings_dates.index:
                        ed_date = ed.date() if hasattr(ed, 'date') else ed
                        # Find price before and after earnings
                        mask_before = hist.index.date <= ed_date
                        mask_after = hist.index.date > ed_date
                        if mask_before.any() and mask_after.any():
                            pre = float(hist.loc[mask_before, 'Close'].iloc[-1])
                            # Get next 1-3 days after
                            post_prices = hist.loc[mask_after, 'Close'].iloc[:3]
                            if len(post_prices) > 0:
                                post = float(post_prices.iloc[-1])
                                move = (post - pre) / pre * 100
                                moves.append(move)

                    if moves:
                        avg_move = np.mean(moves)
                        positive_pct = sum(1 for m in moves if m > 0) / len(moves)

                        if positive_pct > 0.65:
                            hist_score = 0.5 * positive_pct
                            hist_detail = f"Stock rose after {positive_pct:.0%} of last {len(moves)} earnings (avg move: {avg_move:+.1f}%)"
                        elif positive_pct < 0.35:
                            hist_score = -0.5 * (1 - positive_pct)
                            hist_detail = f"Stock fell after {1-positive_pct:.0%} of last {len(moves)} earnings (avg move: {avg_move:+.1f}%)"
                        else:
                            hist_score = 0.0
                            hist_detail = f"Mixed reactions: rose {positive_pct:.0%} of last {len(moves)} earnings (avg: {avg_move:+.1f}%)"
            except Exception:
                pass

            # If no earnings dates, use general recent momentum as proxy
            if hist_detail == "No historical data":
                recent = hist['Close'].iloc[-20:]
                if len(recent) >= 20:
                    ret_20d = (float(recent.iloc[-1]) / float(recent.iloc[0]) - 1) * 100
                    if abs(ret_20d) > 3:
                        hist_score = 0.2 if ret_20d > 0 else -0.2
                        hist_detail = f"20-day return: {ret_20d:+.1f}%"
                    else:
                        hist_detail = f"20-day return: {ret_20d:+.1f}% (flat)"
    except Exception:
        hist_weight = 0.0

    hist_direction = 'BULLISH' if hist_score > 0.1 else 'BEARISH' if hist_score < -0.1 else 'NEUTRAL'

    # ─── Layer 3: Technical Analysis ───
    tech_score = 0.0
    tech_detail = "No signal data"
    tech_weight = 0.4  # 40% weight — heaviest because it's our validated edge
    tech_signals = {}

    try:
        import yfinance as yf
        t = yf.Ticker(ticker)
        hist = t.history(period="3mo", interval="1d")

        if not hist.empty and len(hist) > 20:
            closes = hist['Close'].values
            volumes = hist['Volume'].values

            # Momentum (ROC composite)
            roc_5 = (closes[-1] / closes[-5] - 1) if len(closes) >= 5 else 0
            roc_20 = (closes[-1] / closes[-20] - 1) if len(closes) >= 20 else 0
            momentum = roc_5 * 0.6 + roc_20 * 0.4
            tech_signals['momentum'] = round(momentum * 100, 2)

            # Z-score (mean reversion)
            if len(closes) >= 20:
                mean_20 = np.mean(closes[-20:])
                std_20 = np.std(closes[-20:])
                z_score = (closes[-1] - mean_20) / std_20 if std_20 > 0 else 0
                tech_signals['z_score'] = round(z_score, 2)
            else:
                z_score = 0

            # RSI
            if len(closes) >= 15:
                deltas = np.diff(closes[-15:])
                gains = np.mean(deltas[deltas > 0]) if any(deltas > 0) else 0
                losses = abs(np.mean(deltas[deltas < 0])) if any(deltas < 0) else 0.01
                rs = gains / losses
                rsi = 100 - (100 / (1 + rs))
                tech_signals['rsi'] = round(rsi, 1)
            else:
                rsi = 50

            # Volume trend
            if len(volumes) >= 10:
                vol_ratio = np.mean(volumes[-5:]) / np.mean(volumes[-20:]) if np.mean(volumes[-20:]) > 0 else 1
                tech_signals['volume_ratio'] = round(vol_ratio, 2)
            else:
                vol_ratio = 1.0

            # VWAP position
            if len(closes) >= 5:
                vwap = np.average(closes[-20:], weights=volumes[-20:]) if len(volumes) >= 20 else np.mean(closes[-5:])
                above_vwap = closes[-1] > vwap
                tech_signals['above_vwap'] = above_vwap
                tech_signals['vwap'] = round(vwap, 2)

            # Combine technicals into a score
            # Momentum signal (our strongest validated signal for intraday, but
            # for multi-day earnings outlook, positive momentum = bullish)
            if momentum > 0.02:
                tech_score += 0.3
            elif momentum < -0.02:
                tech_score -= 0.3

            # Z-score: extreme oversold before earnings = bullish snap-back potential
            if z_score < -1.5:
                tech_score += 0.25
            elif z_score > 1.5:
                tech_score -= 0.15  # overbought into earnings = risky

            # RSI
            if rsi < 30:
                tech_score += 0.2
            elif rsi > 70:
                tech_score -= 0.15

            # Volume expansion = conviction
            if vol_ratio > 1.5:
                tech_score *= 1.2  # amplify existing signal

            # VWAP
            if above_vwap:
                tech_score += 0.1
            else:
                tech_score -= 0.1

            tech_score = max(-1, min(1, tech_score))

            # Build detail string
            parts = []
            if abs(momentum) > 0.01:
                parts.append(f"Momentum {'positive' if momentum > 0 else 'negative'} ({momentum*100:+.1f}%)")
            if abs(z_score) > 1:
                parts.append(f"Z-score {z_score:+.1f} ({'oversold' if z_score < 0 else 'overbought'})")
            if rsi < 35 or rsi > 65:
                parts.append(f"RSI {rsi:.0f}")
            if vol_ratio > 1.3 or vol_ratio < 0.7:
                parts.append(f"Volume {vol_ratio:.1f}x avg")
            tech_detail = ". ".join(parts) if parts else "Neutral technicals"

    except Exception as e:
        tech_weight = 0.1
        tech_detail = "Limited technical data"

    tech_direction = 'BULLISH' if tech_score > 0.15 else 'BEARISH' if tech_score < -0.15 else 'NEUTRAL'

    # ─── Combine All Three Layers ───
    total_weight = swarm_weight + hist_weight + tech_weight
    if total_weight < 0.01:
        combined = 0.0
    else:
        combined = (
            swarm_score * swarm_weight +
            hist_score * hist_weight +
            tech_score * tech_weight
        ) / total_weight

    combined = max(-1, min(1, combined))

    # Final direction
    if combined > 0.15:
        direction = 'BULLISH'
    elif combined < -0.15:
        direction = 'BEARISH'
    else:
        direction = 'NEUTRAL'

    confidence = min(1.0, abs(combined) * 1.5)

    # Build reasoning
    layers = []
    if swarm_weight > 0:
        layers.append(f"Swarm ({swarm_direction.lower()}, {swarm_weight:.0%} weight)")
    layers.append(f"Historical ({hist_direction.lower()}, {hist_weight:.0%} weight)")
    layers.append(f"Technicals ({tech_direction.lower()}, {tech_weight:.0%} weight)")
    reasoning = f"Price outlook: {direction} ({confidence:.0%} confidence). Driven by: {', '.join(layers)}."

    return PriceOutlook(
        ticker=ticker,
        earnings_date=earnings_date,
        direction=direction,
        confidence=round(confidence, 3),
        score=round(combined, 4),
        swarm_direction=swarm_direction,
        swarm_weight=round(swarm_weight, 3),
        swarm_detail=swarm_detail,
        historical_direction=hist_direction,
        historical_weight=round(hist_weight, 3),
        historical_detail=hist_detail,
        avg_post_earnings_move=round(avg_move, 2),
        technical_direction=tech_direction,
        technical_weight=round(tech_weight, 3),
        technical_detail=tech_detail,
        technical_signals=tech_signals,
        reasoning=reasoning,
    )
