"""
Post-Mortem Analysis — AI-generated analysis of prediction outcomes.

After a prediction resolves, generates a brief analysis:
- Was the signal right?
- What drove the move?
- What should the user learn?
"""

from typing import Dict, Optional
from src.agents.llm_client import get_llm_client


def generate_post_mortem(prediction: Dict) -> str:
    """
    Generate an AI post-mortem for a resolved prediction.
    Falls back to template if no LLM available.
    """
    if prediction.get('status') != 'resolved':
        return "Prediction still open."

    ticker = prediction.get('ticker', '?')
    direction = prediction.get('direction', '?')
    entry = prediction.get('entry_price', 0)
    exit_p = prediction.get('exit_price', 0)
    ret = prediction.get('actual_return', 0)
    outcome = prediction.get('outcome', '?')
    signal = prediction.get('signal_state', {})

    # Try LLM
    llm = get_llm_client()
    if llm.available:
        system = (
            "You are a trading coach analyzing a prediction outcome. "
            "Be concise (2-3 sentences). State whether the signal was right, "
            "what likely drove the move, and one actionable takeaway."
        )
        user = (
            f"Ticker: {ticker}\n"
            f"Direction: {direction}\n"
            f"Entry: ${entry:.2f}, Exit: ${exit_p:.2f}, Return: {ret*100:+.2f}%\n"
            f"Outcome: {outcome}\n"
            f"Signal state at entry: {', '.join(f'{k}={v}' for k, v in signal.items())}"
        )
        result = llm.chat(system, user, temperature=0.3, max_tokens=200)
        if result:
            return result

    # Template fallback
    ret_pct = ret * 100
    if outcome == 'correct':
        msg = f"Your {direction} call on {ticker} was correct. "
        msg += f"Price moved {ret_pct:+.2f}% from ${entry:.2f} to ${exit_p:.2f}. "
        score = signal.get('signal_score', 5)
        if isinstance(score, (int, float)):
            if score >= 7:
                msg += "The composite signal score was strong (7+), confirming the direction."
            elif score <= 3:
                msg += "The composite signal was bearish, supporting your short."
            else:
                msg += "The signal was neutral — your read of the situation added value beyond the composite."
    else:
        msg = f"Your {direction} call on {ticker} was wrong. "
        msg += f"Price moved {ret_pct:+.2f}% against you (${entry:.2f} to ${exit_p:.2f}). "
        vpin = signal.get('vpin', 0)
        if isinstance(vpin, (int, float)) and vpin > 0.5:
            msg += "VPIN was elevated — informed flow may have been working against you."
        else:
            msg += "Review what changed after entry — the signal may have been right but the timing was off."

    return msg
