"""
Plain English text templates for the guidance layer.

All user-facing copy lives here — separated from scoring logic so you can
tune the language without touching `guidance.py` or `confidence.py`.

Each signal maps to:
  - A human-friendly name (no jargon)
  - Per-state explanations (what it means + why you should care)
  - A tooltip (one-liner for MetricsBar hover)
  - A "watch for" hint (what would change the verdict)
"""

# ── Human-Friendly Signal Names ──────────────────────────────────────────

SIGNAL_NAMES: dict[str, str] = {
    "VPIN":               "Smart Money Activity",
    "Order Flow":         "Buy/Sell Pressure",
    "Book Imbalance":     "Order Book Pressure",
    "Dark Pool":          "Institutional Activity",
    "GEX Regime":         "Market Stability",
    "Market Stability":   "Market Stability",
    "IV Regime":          "Expected Volatility",
    "Expected Volatility":"Expected Volatility",
    "Put/Call Ratio":     "Hedging Sentiment",
    "Hedging Sentiment":  "Hedging Sentiment",
    "VWAP Position":      "Fair Value Position",
    "Momentum":           "Price Momentum",
    "Mean Reversion":     "Price Stretch",
    "Hawkes Clustering":  "Trade Clustering",
    "RV/IV Spread":       "Volatility Value",
    "Kyle's Lambda":      "Order Size Impact",
    "Relative Volume":    "Trading Activity",
    "VIX Regime":         "Market Fear Level",
}


# ── Per-Signal Explanations ──────────────────────────────────────────────
# Keys match the 'signal' field returned by each _score_* function in
# confidence.py.  Values are (verdict_emoji, verdict_word, explanation).

SIGNAL_EXPLANATIONS: dict[str, dict[str, tuple[str, str, str]]] = {
    "VPIN": {
        "SAFE":     ("green",  "Safe",    "Market is calm — no informed traders detected. Safe to trade."),
        "NORMAL":   ("neutral","Normal",  "Typical level of smart money activity. Nothing unusual."),
        "ELEVATED": ("yellow", "Caution", "Some smart money activity detected. Be cautious with large orders."),
        "HIGH":     ("red",    "Warning", "Smart money is active — they may know something. Reduce position size."),
        "TOXIC":    ("red",    "Danger",  "Smart money is very active. They likely know something the market hasn't priced in yet."),
        "NO_DATA":  ("neutral","Unknown", "No smart money data available yet."),
    },
    "Order Flow": {
        "ACCUMULATING":  ("green",  "Buying",  "Institutions are buying — strong demand is building."),
        "BUY_PRESSURE":  ("green",  "Mild Buy","Moderate buying pressure. Buyers have a slight edge."),
        "BALANCED":      ("neutral","Balanced","Equal buying and selling — no clear direction from order flow."),
        "SELL_PRESSURE": ("yellow", "Mild Sell","Moderate selling pressure. Sellers have a slight edge."),
        "DISTRIBUTING":  ("red",    "Selling", "Institutions are selling — supply is overwhelming demand."),
        "NO_DATA":       ("neutral","Unknown", "No order flow data available yet."),
    },
    "Book Imbalance": {
        "STRONG BUY PRESSURE":  ("green",  "Strong Buy", "Order book is heavily buy-sided. Big buyers are stacking bids."),
        "BUY PRESSURE":         ("green",  "Buy",        "More buy orders than sell orders. Mild upward pressure."),
        "BALANCED":             ("neutral","Balanced",   "Order book is evenly matched — no clear pressure."),
        "SELL PRESSURE":        ("yellow", "Sell",       "More sell orders than buy orders. Mild downward pressure."),
        "STRONG SELL PRESSURE": ("red",    "Strong Sell","Order book is heavily sell-sided. Big sellers are stacking asks."),
        "NEUTRAL":              ("neutral","Balanced",   "Order book is evenly matched."),
    },
    "Dark Pool": {
        "BULLISH":          ("green",  "Bullish", "Large institutional buys detected off-exchange. Big money is accumulating."),
        "SLIGHTLY_BULLISH": ("green",  "Mild Buy","Some institutional buying in dark pools. Positive sign."),
        "NEUTRAL":          ("neutral","Quiet",   "No significant dark pool activity. Institutions are on the sideline."),
        "SLIGHTLY_BEARISH": ("yellow", "Mild Sell","Some institutional selling in dark pools. Worth watching."),
        "BEARISH":          ("red",    "Bearish", "Large institutional sells detected off-exchange. Big money is exiting."),
        "NO_DATA":          ("neutral","Unknown", "No dark pool data available."),
    },
    "GEX Regime": {
        "STRONG_POSITIVE": ("green",  "Very Stable", "Big players are cushioning dips. Price tends to snap back — good environment for holding shares."),
        "POSITIVE":        ("green",  "Stable",      "Big players are buying dips and selling rips. Calm, range-bound market — dips tend to bounce."),
        "SLIGHTLY_NEGATIVE":("yellow","Mild Volatile","Big players are starting to amplify moves. Volatility may increase — tighten your stops."),
        "NEGATIVE":        ("red",    "Volatile",    "Big players are amplifying moves — expect bigger swings in both directions. Use tighter stops and smaller positions."),
        "NO_DATA":         ("neutral","Unknown",     "No market stability data available."),
    },
    "IV Regime": {
        "LOW":       ("green",  "Calm",     "Market expects small moves ahead — low expected volatility. Calm conditions for holding shares."),
        "BELOW_AVG": ("green",  "Fair",     "Expected volatility is below average. Normal, calm conditions."),
        "ABOVE_AVG": ("yellow", "Elevated", "Market expects bigger-than-usual moves ahead. Consider tighter stops."),
        "HIGH":      ("red",    "High",     "Market expects large moves — high uncertainty. The stock could swing significantly in either direction."),
        "NO_DATA":   ("neutral","Unknown",  "No expected volatility data available."),
    },
    "Expected Volatility": {
        "LOW":       ("green",  "Calm",     "Market expects small moves ahead — low expected volatility. Calm conditions for holding shares."),
        "BELOW_AVG": ("green",  "Fair",     "Expected volatility is below average. Normal, calm conditions."),
        "ABOVE_AVG": ("yellow", "Elevated", "Market expects bigger-than-usual moves ahead. Consider tighter stops."),
        "HIGH":      ("red",    "High",     "Market expects large moves — high uncertainty. The stock could swing significantly in either direction."),
        "NO_DATA":   ("neutral","Unknown",  "No expected volatility data available."),
    },
    "Put/Call Ratio": {
        "CONTRARIAN_BULLISH":  ("green",  "Heavy Fear", "Heavy hedging activity — traders are very scared. Historically, this extreme fear leads to bounces."),
        "NORMAL":              ("neutral","Normal",     "Hedging levels are normal. No extreme fear or complacency."),
        "SLIGHT_COMPLACENCY":  ("yellow", "Complacent", "Very little hedging — traders are getting complacent. Mild warning sign for shareholders."),
        "CONTRARIAN_BEARISH":  ("red",    "No Hedging", "Almost nobody is protecting their positions. Extreme complacency often precedes drops."),
        "NO_DATA":             ("neutral","Unknown",    "No hedging sentiment data available."),
    },
    "Hedging Sentiment": {
        "CONTRARIAN_BULLISH":  ("green",  "Heavy Fear", "Heavy hedging activity — traders are very scared. Historically, this extreme fear leads to bounces."),
        "NORMAL":              ("neutral","Normal",     "Hedging levels are normal. No extreme fear or complacency."),
        "SLIGHT_COMPLACENCY":  ("yellow", "Complacent", "Very little hedging — traders are getting complacent. Mild warning sign for shareholders."),
        "CONTRARIAN_BEARISH":  ("red",    "No Hedging", "Almost nobody is protecting their positions. Extreme complacency often precedes drops."),
        "NO_DATA":             ("neutral","Unknown",    "No hedging sentiment data available."),
    },
    "VWAP Position": {
        "ABOVE":          ("green",  "Above Fair", "Price is above the institutional benchmark (VWAP). Buyers are in control."),
        "SLIGHTLY_ABOVE": ("green",  "Near Fair",  "Price is near and slightly above fair value. Healthy positioning."),
        "SLIGHTLY_BELOW": ("yellow", "Near Fair",  "Price is near but slightly below fair value. Watch for support."),
        "BELOW":          ("red",    "Below Fair", "Price is below the institutional benchmark. Sellers have pushed it down."),
        "NO_DATA":        ("neutral","Unknown",    "No VWAP data available."),
    },
    "Momentum": {
        "STRONG_UP": ("green",  "Strong Up", "Price is accelerating higher. Trend is strong — ride it."),
        "MILD_UP":   ("green",  "Mild Up",   "Gentle upward momentum. Positive but not aggressive."),
        "MILD_DOWN": ("yellow", "Mild Down", "Gentle downward drift. Not alarming but watch for acceleration."),
        "STRONG_DOWN":("red",   "Strong Down","Price is falling fast. Don't try to catch a falling knife."),
        "NO_DATA":   ("neutral","Flat",       "No clear momentum signal."),
    },
    "Mean Reversion": {
        "OVERSOLD":          ("green",  "Oversold",  "Price has dropped far below average — may snap back. Potential buy opportunity."),
        "MILDLY_OVERSOLD":   ("green",  "Dipped",    "Price is below average but not extreme. Watch for a bounce."),
        "FAIR_VALUE":        ("neutral","Fair",      "Price is near its average. No stretch in either direction."),
        "MILDLY_OVERBOUGHT": ("yellow", "Extended",  "Price is above average. Consider taking some profit."),
        "OVERBOUGHT":        ("red",    "Stretched", "Price has run far above average — like a stretched rubber band. Snap-back risk is high."),
        "NO_DATA":           ("neutral","Unknown",   "No mean reversion data."),
    },
    "Hawkes Clustering": {
        "HOT - REACTIVE":   ("red",    "Hot",    "Orders are clustering rapidly — market is reactive. Momentum moves get amplified."),
        "ACTIVE":           ("yellow", "Active", "Above-average trade clustering. Market is responsive to order flow."),
        "NORMAL":           ("neutral","Normal", "Typical trade clustering. Nothing unusual."),
        "CALM - EXOGENOUS": ("green",  "Calm",   "Orders are arriving independently — no herding behavior. Calm market."),
        "UNKNOWN":          ("neutral","Unknown","No clustering data available."),
    },
    "RV/IV Spread": {
        "OPTIONS CHEAP":     ("green",  "Calm",      "Market expects less movement than the stock has actually been making. Moves may surprise to the upside."),
        "SLIGHTLY CHEAP":    ("green",  "Fair",      "Expected and actual volatility are roughly aligned. Normal conditions."),
        "FAIR":              ("neutral","Fair",      "Expected movement matches actual movement. No mismatch."),
        "SLIGHTLY EXPENSIVE":("yellow", "Nervous",   "Market expects bigger moves than have been happening. Traders are nervous but the stock has been calm."),
        "OPTIONS EXPENSIVE": ("red",    "High Fear", "Market is pricing in much bigger moves than reality. Fear is elevated — could mean a big move is coming."),
        "NEUTRAL":           ("neutral","Fair",      "Expected and actual volatility are aligned."),
    },
    "Kyle's Lambda": {
        "VERY_LIQUID": ("green",  "Deep Market", "Very liquid — your order won't move the price at all. Safe to trade full size."),
        "LIQUID":      ("green",  "Liquid",      "Good liquidity. Normal-sized orders won't impact price."),
        "NORMAL":      ("neutral","Normal",      "Average liquidity. Standard-sized orders are fine."),
        "THIN":        ("yellow", "Thin",        "Market is thin — larger orders will push the price. Consider splitting your order."),
        "ILLIQUID":    ("red",    "Illiquid",    "Very thin market. Even modest orders will move the price significantly. Trade small."),
        "NO_DATA":     ("neutral","Unknown",     "No liquidity data available."),
    },
    "Relative Volume": {
        "EXTREME": ("yellow", "Extreme",  "Volume is 3x+ normal — something big is happening. Confirms other signals."),
        "HIGH":    ("yellow", "High",     "Volume is 2-3x normal. Above-average interest from traders."),
        "NORMAL":  ("neutral","Normal",   "Volume is in normal range. Business as usual."),
        "BELOW_AVG":("neutral","Low",     "Volume is below average. Fewer traders active than usual."),
        "DEAD":    ("red",    "Dead",     "Very low volume — market is asleep. Signals are less reliable in thin conditions."),
        "NO_DATA": ("neutral","Unknown",  "No volume data available."),
    },
    "VIX Regime": {
        "CRISIS_CONTRARIAN_BUY": ("green",  "Extreme Fear",  "Market is panicking (VIX > 40). Historically, buying during extreme fear produces excellent returns."),
        "SPIKE_CONTRARIAN_BUY":  ("green",  "High Fear",     "Significant fear in the market (VIX > 30). Often a contrarian buy signal — the crowd is scared."),
        "HIGH":                  ("red",    "Elevated Fear", "Market is nervous (VIX 25-30). Expect bigger swings and wider spreads."),
        "ELEVATED":              ("yellow", "Caution",       "Above-average fear (VIX 18-25). Market is on edge — trade smaller."),
        "NORMAL":                ("neutral","Normal",        "Market fear is normal (VIX 12-18). Standard conditions."),
        "CALM_COMPLACENCY":      ("yellow", "Complacent",    "Market is very calm (VIX < 12). Low fear can breed complacency — surprises hit harder."),
        "NO_DATA":               ("neutral","Unknown",       "No VIX data available."),
    },
}


# ── Headline Templates ───────────────────────────────────────────────────
# (headline_type, context) → (emoji, headline_text)
# headline_type is determined by the guidance engine based on overall assessment.

HEADLINES: dict[tuple[str, str], tuple[str, str]] = {
    # Entry context — "Should I buy?"
    ("positive", "entry"):  ("check", "GOOD TIME TO ENTER"),
    ("caution",  "entry"):  ("warning", "PROCEED WITH CAUTION"),
    ("danger",   "entry"):  ("stop", "STAY OUT — HIGH RISK"),
    ("neutral",  "entry"):  ("wait", "NO CLEAR SIGNAL — WAIT"),

    # Position context — "Should I hold?"
    ("positive", "position"): ("check", "HOLD — CONDITIONS FAVORABLE"),
    ("caution",  "position"): ("warning", "TIGHTEN STOPS"),
    ("danger",   "position"): ("stop", "CONSIDER EXITING"),
    ("neutral",  "position"): ("wait", "HOLD — WATCH FOR CHANGES"),

    # Risk context — "Is this too dangerous?"
    ("positive", "risk"):  ("check", "LOW RISK — SAFE TO TRADE"),
    ("caution",  "risk"):  ("warning", "MODERATE RISK — TRADE SMALLER"),
    ("danger",   "risk"):  ("stop", "HIGH RISK — ONLY RISK MONEY YOU CAN LOSE"),
    ("neutral",  "risk"):  ("wait", "NORMAL RISK LEVELS"),
}


# ── Metric Tooltips for MetricsBar ───────────────────────────────────────
# Short one-liners shown on hover. Format: (metric_label) → tooltip_text
# These are static education — they explain WHAT the metric is, not the
# current value. The current-value interpretation comes from SIGNAL_EXPLANATIONS.

METRIC_TOOLTIPS: dict[str, str] = {
    "VPIN":      "Measures smart money activity. Low = safe, High = insiders may be trading.",
    "Imbalance": "Order book buy/sell ratio. >60% = buyers dominating, <40% = sellers dominating.",
    "OFI":       "Tracks whether institutions are buying (accumulating) or selling (distributing).",
    "Momentum":  "Price direction and speed. Strong Up = accelerating higher, Strong Down = falling fast.",
    "Z-Score":   "How far price has stretched from average. >2 = overbought, <-2 = oversold.",
    "GEX":       "Gamma exposure — are market makers stabilizing (positive) or amplifying (negative) moves?",
    "Rel Vol":   "Current volume vs average. 2x+ means something is happening.",
    "Delta":     "Cumulative buy vs sell volume. Positive = more buying, negative = more selling.",
}


# ── Size Guidance Templates ──────────────────────────────────────────────

SIZE_GUIDANCE: dict[str, str] = {
    "VERY_LIQUID": "Your order won't move the price. Safe to buy full size.",
    "LIQUID":      "Your order should fill cleanly with minimal price impact.",
    "NORMAL":      "Standard liquidity. Normal-sized orders are fine.",
    "THIN":        "Market is thin. Consider splitting your order into smaller pieces.",
    "ILLIQUID":    "Very thin market — your order will move the price. Trade small or use limit orders.",
    "NO_DATA":     "No liquidity data available. Use limit orders to be safe.",
}


# ── Risk Level Descriptions ──────────────────────────────────────────────

RISK_DESCRIPTIONS: dict[str, str] = {
    "LOW":      "Market is calm. Standard position sizes are fine.",
    "MODERATE": "Normal market conditions. Standard caution applies.",
    "HIGH":     "Elevated risk — smart money is active or liquidity is thin. Reduce position size.",
    "EXTREME":  "Very dangerous conditions. Only trade with money you can afford to lose entirely.",
}
