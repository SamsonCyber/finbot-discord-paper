"""
Trade Plan Calculator — ATR-based entry/stop/target with position sizing.

When confidence is high or confluence fires, this produces the "if you
were going to trade this, here's the math" output. Not a recommendation.

Uses 1.5x ATR for stop distance, 2:1 reward-risk for target.
"""

from math import floor, sqrt

DEFAULT_CAPITAL = 25_000


def estimate_atr(price: float, volatility: float = 0) -> float:
    """Estimate ATR from volatility or fallback to 2% of price.

    Args:
        price: Current price of the asset.
        volatility: Annualized volatility (e.g. 0.35 for 35%). Optional.

    Returns:
        Estimated ATR value.
    """
    if volatility > 0:
        daily_vol = volatility / sqrt(252)
        return round(daily_vol * price * 1.5, 2)
    return round(price * 0.02, 2)


def compute_trade_plan(
    ticker: str,
    direction: str,
    entry_price: float,
    atr: float = 0,
    volatility: float = 0,
) -> dict:
    """Compute an ATR-based trade plan with position sizing.

    Args:
        ticker: Symbol (e.g. "AAPL").
        direction: "LONG" or "SHORT".
        entry_price: Planned entry price.
        atr: Average True Range. If 0, estimated from volatility or price.
        volatility: Annualized volatility, used if atr is 0.

    Returns:
        Dict with entry, stop, target, sizing, and risk info.
    """
    direction = direction.upper()
    if atr <= 0:
        atr = estimate_atr(entry_price, volatility)

    if direction == "LONG":
        stop = round(entry_price - 1.5 * atr, 2)
        target = round(entry_price + 3.0 * atr, 2)
    else:
        stop = round(entry_price + 1.5 * atr, 2)
        target = round(entry_price - 3.0 * atr, 2)

    risk_per_share = round(abs(entry_price - stop), 2)
    reward_per_share = round(abs(target - entry_price), 2)

    if risk_per_share > 0:
        suggested_shares = floor(DEFAULT_CAPITAL * 0.01 / risk_per_share)
    else:
        suggested_shares = 0

    risk_dollars = round(risk_per_share * suggested_shares, 2)

    return {
        "ticker": ticker,
        "direction": direction,
        "entry": round(entry_price, 2),
        "stop": stop,
        "target": target,
        "risk_per_share": risk_per_share,
        "reward_per_share": reward_per_share,
        "rr_ratio": "2.0:1",
        "suggested_shares": suggested_shares,
        "risk_dollars": risk_dollars,
        "capital_assumed": DEFAULT_CAPITAL,
    }


def format_trade_plan(plan: dict) -> str:
    """Format a trade plan dict into a human-readable string for Discord embeds.

    Args:
        plan: Dict returned by compute_trade_plan().

    Returns:
        Multi-line formatted string.
    """
    direction = plan["direction"]
    ticker = plan["ticker"]
    entry = plan["entry"]
    stop = plan["stop"]
    target = plan["target"]

    stop_diff = round(stop - entry, 2)
    target_diff = round(target - entry, 2)

    stop_sign = "+" if stop_diff >= 0 else "-"
    target_sign = "+" if target_diff >= 0 else "-"

    return (
        f"{direction} ${ticker} @ ${entry:,.2f}\n"
        f"Stop: ${stop:,.2f} ({stop_sign}${abs(stop_diff):,.2f})\n"
        f"Target: ${target:,.2f} ({target_sign}${abs(target_diff):,.2f})\n"
        f"R:R: {plan['rr_ratio']}\n"
        f"Size: {plan['suggested_shares']} shares "
        f"(${plan['risk_dollars']:,.0f} risk at 1%)"
    )
