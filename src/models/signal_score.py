"""
Composite Signal Score — "Should I Buy?"

Combines all 17 metrics into a single 0-10 score with direction.
Each metric contributes a weighted sub-score.

    0-3:  BEARISH  — strong sell signals
    3-4:  SLIGHTLY BEARISH
    4-6:  NEUTRAL  — no clear edge
    6-7:  SLIGHTLY BULLISH
    7-10: BULLISH  — strong buy signals

The breakdown shows which metrics are contributing bullish vs bearish
signals, so the user can see WHY the score is what it is.
"""

import math
from collections import deque
from dataclasses import dataclass
from typing import Final


@dataclass
class MetricContribution:
    name: str
    value: str          # display value
    score: float        # -1 to +1 contribution
    weight: float       # how much this metric matters
    icon: str           # "bullish" / "bearish" / "neutral" / "warning"
    explanation: str    # one-line explanation


@dataclass
class CompositeSignal:
    score: float                            # 0-10
    direction: str                          # "BULLISH" / "BEARISH" / "NEUTRAL"
    confidence: str                         # "HIGH" / "MEDIUM" / "LOW"
    breakdown: list[MetricContribution]     # per-metric details
    top_bullish: list[str]                  # top 3 bullish factors
    top_bearish: list[str]                  # top 3 bearish factors
    signal_agreement: bool = True           # Agent0 S1: momentum+VWAP+anti-MR agree


class SignalScorer:
    """
    Weights reflect academic evidence and practical signal strength.
    Higher weight = more predictive power for short-term direction.

    Weights can be updated by the auto-research optimizer based on
    measured out-of-sample predictive accuracy.
    """

    DEFAULT_WEIGHTS: Final[dict[str, float]] = {
        'book_imbalance': 0.12,    # strongest short-term predictor
        'order_flow': 0.10,        # cumulative delta, very strong
        'vpin': 0.10,              # flow toxicity, proven
        'microprice': 0.08,        # fair value signal
        'gex': 0.08,               # regime indicator
        'kyle_lambda': 0.06,       # information content
        'momentum': 0.06,          # proven risk premium
        'mean_reversion': 0.05,    # proven risk premium (contrarian)
        'value_factor': 0.05,      # B/P value signal (Kakushadze 3.3, hedges momentum)
        'vwap': 0.04,              # institutional benchmark
        'iv_analysis': 0.03,       # options pricing signal
        'iv_change': 0.03,         # call/put IV divergence (Kakushadze 3.5)
        'low_vol': 0.03,           # low vol anomaly (Kakushadze 3.4)
        'relative_volume': 0.03,   # activity context
        'put_call_ratio': 0.02,    # crude sentiment
        'dark_pool': 0.02,         # institutional detection
        'social_volume': 0.02,     # social sentiment confirmation
        'earnings_momentum': 0.04, # PEAD — post-earnings drift (Ball & Brown 1968)
        'residual_momentum': 0.03, # Fama-French residual momentum (Kakushadze 3.7)
        'ma_crossover': 0.01,      # dual-MA trend regime signal
        'transformer': 0.05,       # continuous transformer candle pattern signal (R7-R10)
    }

    def __init__(self, symbol: str = "", user_id: int = None):
        self.WEIGHTS = dict(self.DEFAULT_WEIGHTS)
        self._symbol = symbol.upper()
        self._user_id = user_id
        self._strategy = 'composite'
        self._filters = {}
        # Signal gain — amplifies raw_score before mapping to 0-10.
        # Default 1.0 for full metric set. Set higher (e.g. 2.5) when
        # only a subset of metrics are active (bar mode) to restore
        # the full score range. Clamped to [-1,+1] after amplification.
        self.signal_gain = 1.0

        # E5: Z-score normalization of composite (universal winner, +IC in 11/11 symbols).
        # Normalizes raw_score by its own rolling mean/std, converting absolute
        # signal level to "how unusual is this reading relative to recent history."
        # This adapts to changing signal regimes automatically.
        self._raw_score_history: deque = deque(maxlen=100)

        # Auto-load research-optimized weights if available
        # Per-user weights take priority (handled inside get_weights)
        if self._symbol:
            try:
                from src.backtesting.optimized_weights import get_filters, get_strategy, get_weights
                optimized = get_weights(self._symbol, user_id=user_id)
                if optimized:
                    self.set_weights(optimized)
                self._strategy = get_strategy(self._symbol)
                self._filters = get_filters(self._symbol)
            except Exception:
                pass  # Fall back to defaults

    def set_weights(self, new_weights: dict[str, float]):
        """Update signal weights (called by auto-research optimizer)."""
        # Only update keys that exist in DEFAULT_WEIGHTS
        for k in self.DEFAULT_WEIGHTS:
            if k in new_weights:
                self.WEIGHTS[k] = max(0.0, new_weights[k])
        # Re-normalize to sum to 1.0
        total = sum(self.WEIGHTS.values())
        if total > 0:
            self.WEIGHTS = {k: v / total for k, v in self.WEIGHTS.items()}

    def get_weights(self) -> dict[str, float]:
        """Get current weights."""
        return dict(self.WEIGHTS)

    def compute(self, metrics: dict) -> CompositeSignal:
        """
        Compute composite signal from all metric readings.

        Args:
            metrics: dict mapping metric name to its reading object
        """
        contributions = []
        total_weighted = 0.0
        total_weight = 0.0

        def _w(name: str) -> float:
            """Get weight for a metric, defaulting to 0 if missing."""
            return self.WEIGHTS.get(name, 0.0)

        # --- VPIN ---
        if 'vpin' in metrics and _w('vpin') > 0:
            vpin = metrics['vpin']
            vpin_val = vpin.vpin if hasattr(vpin, 'vpin') else vpin
            if isinstance(vpin_val, (int, float)):
                if vpin_val < 0.3:
                    score = 0.5  # safe to trade
                    icon = "bullish"
                    expl = f"Low toxicity ({vpin_val:.2f}) — safe to trade"
                elif vpin_val > 0.65:
                    score = -1.0  # dangerous
                    icon = "bearish"
                    expl = f"HIGH toxicity ({vpin_val:.2f}) — informed flow detected"
                else:
                    score = 0.0
                    icon = "neutral"
                    expl = f"Moderate toxicity ({vpin_val:.2f})"
                contributions.append(MetricContribution("VPIN", f"{vpin_val:.3f}", score, _w('vpin'), icon, expl))
                total_weighted += score * _w('vpin')
                total_weight += _w('vpin')

        # --- Book Imbalance ---
        if 'book_imbalance' in metrics:
            bi = metrics['book_imbalance']
            if isinstance(bi, (int, float)):
                # Raw numeric: -1 to +1 directional score
                score = max(-1.0, min(1.0, float(bi)))
                val = (score + 1) / 2  # for display
            else:
                val = bi.smoothed if hasattr(bi, 'smoothed') else 0.5
                score = (val - 0.5) * 2  # map 0-1 to -1..+1
            icon = "bullish" if score > 0.2 else "bearish" if score < -0.2 else "neutral"
            expl = f"{'Buy' if score > 0 else 'Sell'} pressure at {val:.0%}"
            contributions.append(MetricContribution("Book Imbalance", f"{val:.2f}", score, _w('book_imbalance'), icon, expl))
            total_weighted += score * _w('book_imbalance')
            total_weight += _w('book_imbalance')

        # --- Order Flow ---
        if 'order_flow' in metrics:
            ofi = metrics['order_flow']
            if isinstance(ofi, (int, float)):
                # Raw numeric: positive = accumulating, negative = distributing
                score = max(-1.0, min(1.0, float(ofi) / 5.0))  # normalize ±5 → ±1
                trend = "ACCUMULATING" if score > 0.2 else "DISTRIBUTING" if score < -0.2 else "BALANCED"
            else:
                trend = ofi.trend if hasattr(ofi, 'trend') else "BALANCED"
                if trend == "ACCUMULATING":
                    score = 0.8
                elif trend == "DISTRIBUTING":
                    score = -0.8
                else:
                    score = 0.0
            icon = "bullish" if score > 0.2 else "bearish" if score < -0.2 else "neutral"
            expl = f"Flow: {trend.lower()}"
            contributions.append(MetricContribution("Order Flow", trend, score, _w('order_flow'), icon, expl))
            total_weighted += score * _w('order_flow')
            total_weight += _w('order_flow')

        # --- Microprice ---
        if 'microprice' in metrics:
            mp = metrics['microprice']
            if isinstance(mp, (int, float)):
                # Raw numeric: -1 to +1 directional
                score = max(-1.0, min(1.0, float(mp)))
                sig = "BULLISH" if score > 0.15 else "BEARISH" if score < -0.15 else "NEUTRAL"
            else:
                sig = mp.signal if hasattr(mp, 'signal') else "NEUTRAL"
                score = 0.6 if sig == "BULLISH" else -0.6 if sig == "BEARISH" else 0.0
            icon = "bullish" if sig == "BULLISH" else "bearish" if sig == "BEARISH" else "neutral"
            expl = f"Fair value {sig.lower()}"
            contributions.append(MetricContribution("Microprice", sig, score, _w('microprice'), icon, expl))
            total_weighted += score * _w('microprice')
            total_weight += _w('microprice')

        # --- GEX (Market Stability) ---
        if 'gex' in metrics:
            gex = metrics['gex']
            if isinstance(gex, (int, float)):
                # Raw numeric: positive = stable, negative = volatile
                score = max(-0.5, min(0.5, float(gex)))
                regime = "POSITIVE" if score > 0 else "NEGATIVE"
            else:
                regime = gex.regime if hasattr(gex, 'regime') else "POSITIVE"
                if regime == "POSITIVE":
                    score = 0.3  # low vol, safer
                else:
                    score = -0.3  # volatile
            icon = "bullish" if score > 0 else "warning"
            expl = "Stable — cushioning dips" if score > 0 else "Volatile — amplifying moves"
            contributions.append(MetricContribution("Market Stability", regime, score, _w('gex'), icon, expl))
            total_weighted += score * _w('gex')
            total_weight += _w('gex')

        # --- Kyle's Lambda ---
        if 'kyle_lambda' in metrics:
            kl = metrics['kyle_lambda']
            lam = kl.lam if hasattr(kl, 'lam') else kl
            if isinstance(lam, (int, float)):
                if lam > 0.005:
                    score = -0.7
                    icon = "bearish"
                    expl = f"High impact ({lam:.4f}) — informed trading"
                elif lam < 0.001:
                    score = 0.3
                    icon = "bullish"
                    expl = f"Low impact ({lam:.4f}) — liquid"
                else:
                    score = 0.0
                    icon = "neutral"
                    expl = f"Normal impact ({lam:.4f})"
                contributions.append(MetricContribution("Market Depth", f"{lam:.4f}", score, _w('kyle_lambda'), icon, expl))
                total_weighted += score * _w('kyle_lambda')
                total_weight += _w('kyle_lambda')

        # --- Momentum ---
        if 'momentum' in metrics:
            mom = metrics['momentum']
            if isinstance(mom, (int, float)):
                # Raw numeric: -1 to +1 directional
                score = max(-1.0, min(1.0, float(mom)))
                sig = "STRONG_UP" if score > 0.7 else "UP" if score > 0.2 else "STRONG_DOWN" if score < -0.7 else "DOWN" if score < -0.2 else "FLAT"
            else:
                sig = mom.signal if hasattr(mom, 'signal') else "FLAT"
                score_map = {"STRONG_UP": 1.0, "UP": 0.5, "FLAT": 0.0, "DOWN": -0.5, "STRONG_DOWN": -1.0}
                score = score_map.get(sig, 0.0)
            # R² Trend Filter (Kakushadze 4.3): scale momentum by trend purity
            r2_mult = 1.0
            if 'r_squared_trend' in metrics:
                r2t = metrics['r_squared_trend']
                r2_conf = r2t.confidence if hasattr(r2t, 'confidence') else 0.5
                # High R² amplifies momentum (clean trend), low R² dampens it
                r2_mult = 0.3 + 0.7 * r2_conf  # range: 0.3x to 1.0x
                r2_label = f" [R²={r2t.r_squared:.2f}]" if hasattr(r2t, 'r_squared') else ""
            else:
                r2_label = ""
            score *= r2_mult

            icon = "bullish" if score > 0 else "bearish" if score < 0 else "neutral"
            expl = f"Momentum: {sig.lower().replace('_', ' ')}{r2_label}"
            contributions.append(MetricContribution("Momentum", sig, score, _w('momentum'), icon, expl))
            total_weighted += score * _w('momentum')
            total_weight += _w('momentum')

        # --- Mean Reversion ---
        if 'mean_reversion' in metrics:
            mr = metrics['mean_reversion']
            if isinstance(mr, (int, float)):
                # Raw numeric: -1 to +1 (positive = oversold/buy, negative = overbought/sell)
                score = max(-1.0, min(1.0, float(mr)))
                sig = "OVERSOLD" if score > 0.5 else "SLIGHTLY_LOW" if score > 0.15 else "OVERBOUGHT" if score < -0.5 else "SLIGHTLY_HIGH" if score < -0.15 else "NEUTRAL"
            else:
                sig = mr.signal if hasattr(mr, 'signal') else "NEUTRAL"
                # Contrarian: overbought = sell, oversold = buy
                score_map = {"OVERBOUGHT": -0.8, "SLIGHTLY_HIGH": -0.3, "NEUTRAL": 0.0,
                             "SLIGHTLY_LOW": 0.3, "OVERSOLD": 0.8}
                score = score_map.get(sig, 0.0)
            icon = "bullish" if score > 0 else "bearish" if score < 0 else "neutral"
            expl = f"Z-score: {sig.lower().replace('_', ' ')}"
            contributions.append(MetricContribution("Mean Reversion", sig, score, _w('mean_reversion'), icon, expl))
            total_weighted += score * _w('mean_reversion')
            total_weight += _w('mean_reversion')

        # --- VWAP ---
        if 'vwap' in metrics:
            vw = metrics['vwap']
            if isinstance(vw, (int, float)):
                # Raw numeric: -1 to +1 (positive = above VWAP)
                score = max(-1.0, min(1.0, float(vw)))
                pos = "ABOVE" if score > 0.15 else "BELOW" if score < -0.15 else "AT"
            else:
                pos = vw.price_vs_vwap if hasattr(vw, 'price_vs_vwap') else "AT"
                score = 0.5 if pos == "ABOVE" else -0.5 if pos == "BELOW" else 0.0
            icon = "bullish" if pos == "ABOVE" else "bearish" if pos == "BELOW" else "neutral"
            expl = f"Price {pos.lower()} VWAP"
            contributions.append(MetricContribution("VWAP", pos, score, _w('vwap'), icon, expl))
            total_weighted += score * _w('vwap')
            total_weight += _w('vwap')

        # --- IV Analysis (Expected Volatility) ---
        if 'iv_analysis' in metrics:
            iv = metrics['iv_analysis']
            regime = iv.iv_regime if hasattr(iv, 'iv_regime') else "NORMAL"
            if regime == "CHEAP":
                score = 0.4
                icon = "bullish"
                expl = "Low expected volatility — market expects calm, good for holding"
            elif regime == "EXPENSIVE":
                score = -0.2
                icon = "warning"
                expl = "High expected volatility — market expects big moves, use caution"
            else:
                score = 0.0
                icon = "neutral"
                expl = "Normal expected volatility"
            contributions.append(MetricContribution("Expected Volatility", regime, score, _w('iv_analysis'), icon, expl))
            total_weighted += score * _w('iv_analysis')
            total_weight += _w('iv_analysis')

        # --- Relative Volume ---
        if 'relative_volume' in metrics:
            rv = metrics['relative_volume']
            rel = float(rv) if isinstance(rv, (int, float)) else (rv.relative_volume if hasattr(rv, 'relative_volume') else 1.0)
            if rel > 2.0:
                score = 0.3  # activity = conviction
                icon = "bullish"
                expl = f"Volume {rel:.1f}x average — high activity"
            elif rel < 0.5:
                score = -0.3
                icon = "warning"
                expl = f"Volume {rel:.1f}x average — dead market"
            else:
                score = 0.0
                icon = "neutral"
                expl = f"Volume {rel:.1f}x average"
            contributions.append(MetricContribution("Rel Volume", f"{rel:.1f}x", score, _w('relative_volume'), icon, expl))
            total_weighted += score * _w('relative_volume')
            total_weight += _w('relative_volume')

        # --- Put/Call Ratio (Hedging Sentiment) ---
        if 'put_call_ratio' in metrics:
            pc = metrics['put_call_ratio']
            sig = pc.signal if hasattr(pc, 'signal') else "NEUTRAL"
            ratio = pc.ratio if hasattr(pc, 'ratio') else 0.8
            score_map = {"CONTRARIAN_BULL": 0.5, "CONTRARIAN_BEAR": -0.5, "NEUTRAL": 0.0}
            score = score_map.get(sig, 0.0)
            icon = "bullish" if sig == "CONTRARIAN_BULL" else "bearish" if sig == "CONTRARIAN_BEAR" else "neutral"
            if sig == "CONTRARIAN_BULL":
                expl = "Heavy hedging (fear) — historically leads to bounces"
            elif sig == "CONTRARIAN_BEAR":
                expl = "Almost no hedging (complacency) — drops often follow"
            else:
                expl = "Normal hedging levels — no extreme sentiment"
            contributions.append(MetricContribution("Hedging Sentiment", f"{ratio:.2f}", score, _w('put_call_ratio'), icon, expl))
            total_weighted += score * _w('put_call_ratio')
            total_weight += _w('put_call_ratio')

        # --- Dark Pool ---
        if 'dark_pool' in metrics:
            dp = metrics['dark_pool']
            side = dp.dominant_side if hasattr(dp, 'dominant_side') else "MIXED"
            alert = dp.alert if hasattr(dp, 'alert') else False
            if alert and side == "BUY":
                score = 0.6
                icon = "bullish"
                expl = "Institutional buying detected"
            elif alert and side == "SELL":
                score = -0.6
                icon = "bearish"
                expl = "Institutional selling detected"
            else:
                score = 0.0
                icon = "neutral"
                expl = "No unusual prints"
            contributions.append(MetricContribution("Dark Pool", side, score, _w('dark_pool'), icon, expl))
            total_weighted += score * _w('dark_pool')
            total_weight += _w('dark_pool')

        # --- Social Volume ---
        if 'social_volume' in metrics:
            sv = metrics['social_volume']
            # Pre-scored -1 to +1: negative = bearish sentiment, positive = bullish
            score = max(-1.0, min(1.0, float(sv)))
            if abs(score) < 0.1:
                icon = "neutral"
                expl = "Social volume normal"
            elif score > 0:
                icon = "bullish"
                expl = f"Bullish social volume ({score:+.1f})"
            else:
                icon = "bearish"
                expl = f"Bearish social volume ({score:+.1f})"
            contributions.append(MetricContribution("Social Volume", f"{score:+.2f}", score, _w('social_volume'), icon, expl))
            total_weighted += score * _w('social_volume')
            total_weight += _w('social_volume')

        # --- Earnings Momentum (PEAD) ---
        if 'earnings_momentum' in metrics and _w('earnings_momentum') > 0:
            em = metrics['earnings_momentum']
            if isinstance(em, (int, float)):
                score = max(-1.0, min(1.0, float(em)))
                sig = "STRONG_BUY" if score > 0.5 else "BUY" if score > 0.1 else "STRONG_SELL" if score < -0.5 else "SELL" if score < -0.1 else "NO_SIGNAL"
            else:
                sig = em.signal if hasattr(em, 'signal') else "NO_SIGNAL"
                score_map = {"STRONG_BUY": 1.0, "BUY": 0.5, "NO_SIGNAL": 0.0, "SELL": -0.5, "STRONG_SELL": -1.0}
                score = score_map.get(sig, 0.0)
            if sig != "NO_SIGNAL":
                icon = "bullish" if score > 0 else "bearish"
                surprise = f" ({em.surprise_pct:+.1f}%)" if hasattr(em, 'surprise_pct') and em.surprise_pct != 0 else ""
                expl = f"Post-earnings drift: {sig.lower().replace('_', ' ')}{surprise}"
                contributions.append(MetricContribution("Earnings Drift", sig, score, _w('earnings_momentum'), icon, expl))
                total_weighted += score * _w('earnings_momentum')
                total_weight += _w('earnings_momentum')

        # --- Residual Momentum (Kakushadze 3.7, Fama-French) ---
        if 'residual_momentum' in metrics and _w('residual_momentum') > 0:
            rm = metrics['residual_momentum']
            if isinstance(rm, (int, float)):
                score = max(-1.0, min(1.0, float(rm)))
                sig = "STRONG_UP" if score > 0.7 else "UP" if score > 0.2 else "STRONG_DOWN" if score < -0.7 else "DOWN" if score < -0.2 else "FLAT"
            else:
                sig = rm.signal if hasattr(rm, 'signal') else "FLAT"
                score = rm.score if hasattr(rm, 'score') else 0.0
            icon = "bullish" if score > 0 else "bearish" if score < 0 else "neutral"
            beta_str = f" (β={rm.beta:.2f})" if hasattr(rm, 'beta') else ""
            alpha_str = f", α={rm.alpha:+.1%}" if hasattr(rm, 'alpha') and rm.alpha != 0 else ""
            expl = f"Residual momentum: {sig.lower().replace('_', ' ')}{beta_str}{alpha_str}"
            contributions.append(MetricContribution("Residual Momentum", sig, score, _w('residual_momentum'), icon, expl))
            total_weighted += score * _w('residual_momentum')
            total_weight += _w('residual_momentum')

        # --- MA Crossover ---
        if 'ma_crossover' in metrics and _w('ma_crossover') > 0:
            mac = metrics['ma_crossover']
            if isinstance(mac, (int, float)):
                score = max(-1.0, min(1.0, float(mac)))
                sig = "BUY" if score > 0.2 else "SELL" if score < -0.2 else "HOLD"
            else:
                sig = mac.signal if hasattr(mac, 'signal') else "HOLD"
                cross = mac.crossover_type if hasattr(mac, 'crossover_type') else "NONE"
                score_map = {"BUY": 0.6, "HOLD": 0.0, "SELL": -0.6}
                score = score_map.get(sig, 0.0)
                # Boost score on fresh crossover (within last 3 bars)
                if hasattr(mac, 'bars_since_cross') and mac.bars_since_cross <= 3 and cross != "NONE":
                    score *= 1.5
                    score = max(-1.0, min(1.0, score))
            icon = "bullish" if score > 0 else "bearish" if score < 0 else "neutral"
            cross_label = ""
            if hasattr(mac, 'crossover_type') and mac.crossover_type != "NONE":
                cross_label = f" ({mac.crossover_type.lower().replace('_', ' ')})"
            expl = f"MA crossover: {sig.lower()}{cross_label}"
            contributions.append(MetricContribution("MA Crossover", sig, score, _w('ma_crossover'), icon, expl))
            total_weighted += score * _w('ma_crossover')
            total_weight += _w('ma_crossover')

        # --- Value Factor (Kakushadze 3.3) ---
        if 'value_factor' in metrics and _w('value_factor') > 0:
            vf = metrics['value_factor']
            if isinstance(vf, (int, float)):
                score = max(-1.0, min(1.0, float(vf)))
                sig = "DEEP_VALUE" if score > 0.7 else "VALUE" if score > 0.2 else "VERY_EXPENSIVE" if score < -0.7 else "EXPENSIVE" if score < -0.2 else "NEUTRAL"
            else:
                sig = vf.signal if hasattr(vf, 'signal') else "NEUTRAL"
                score = vf.score if hasattr(vf, 'score') else 0.0
            if sig != "NEUTRAL":
                icon = "bullish" if score > 0 else "bearish"
                bp = f" (B/P={vf.book_to_price:.2f})" if hasattr(vf, 'book_to_price') and vf.book_to_price > 0 else ""
                expl = f"Value: {sig.lower().replace('_', ' ')}{bp}"
                contributions.append(MetricContribution("Value Factor", sig, score, _w('value_factor'), icon, expl))
                total_weighted += score * _w('value_factor')
                total_weight += _w('value_factor')

        # --- IV Change (Kakushadze 3.5) ---
        if 'iv_change' in metrics and _w('iv_change') > 0:
            ivc = metrics['iv_change']
            if isinstance(ivc, (int, float)):
                score = max(-1.0, min(1.0, float(ivc)))
                sig = "IV_BULLISH" if score > 0.2 else "IV_BEARISH" if score < -0.2 else "NEUTRAL"
            else:
                sig = ivc.iv_change_signal if hasattr(ivc, 'iv_change_signal') else "NEUTRAL"
                score = ivc.iv_change_score if hasattr(ivc, 'iv_change_score') else 0.0
            if sig != "NEUTRAL":
                icon = "bullish" if score > 0 else "bearish"
                expl = f"IV change: {'call IV rising' if score > 0 else 'put IV rising'}"
                contributions.append(MetricContribution("IV Change", sig, score, _w('iv_change'), icon, expl))
                total_weighted += score * _w('iv_change')
                total_weight += _w('iv_change')

        # --- Low Vol Anomaly (Kakushadze 3.4) ---
        if 'low_vol' in metrics and _w('low_vol') > 0:
            lv = metrics['low_vol']
            if isinstance(lv, (int, float)):
                score = max(-1.0, min(1.0, float(lv)))
                sig = "LOW_VOL_BUY" if score > 0.2 else "HIGH_VOL_SELL" if score < -0.2 else "MODERATE"
            else:
                sig = lv.signal if hasattr(lv, 'signal') else "MODERATE"
                score = lv.score if hasattr(lv, 'score') else 0.0
            if sig != "MODERATE":
                regime = f" ({lv.regime})" if hasattr(lv, 'regime') else ""
                icon = "bullish" if score > 0 else "bearish"
                expl = f"Vol anomaly: {'low vol regime — outperformance expected' if score > 0 else 'high vol regime — underperformance expected'}{regime}"
                contributions.append(MetricContribution("Vol Anomaly", sig, score, _w('low_vol'), icon, expl))
                total_weighted += score * _w('low_vol')
                total_weight += _w('low_vol')

        # --- Transformer Pattern Signal (R7-R10) ---
        if 'transformer' in metrics and _w('transformer') > 0:
            tf = metrics['transformer']
            if isinstance(tf, (int, float)):
                score = max(-1.0, min(1.0, float(tf)))
            else:
                score = tf.reading() if hasattr(tf, 'reading') else 0.0
                score = max(-1.0, min(1.0, score))
            if abs(score) > 0.05:
                icon = "bullish" if score > 0.15 else "bearish" if score < -0.15 else "neutral"
                direction = "bullish" if score > 0 else "bearish"
                expl = f"Transformer pattern: {direction} ({score:+.2f})"
                contributions.append(MetricContribution("Transformer", f"{score:+.2f}", score, _w('transformer'), icon, expl))
                total_weighted += score * _w('transformer')
                total_weight += _w('transformer')

        # --- Compute final score ---
        if total_weight > 0:
            raw_score = total_weighted / total_weight  # -1 to +1
        else:
            raw_score = 0.0

        # Guard against NaN/Inf propagation
        if math.isnan(raw_score) or math.isinf(raw_score):
            raw_score = 0.0

        # --- VIX regime adjustment ---
        # VIX modifies confidence in directional signals:
        # - High VIX (>20): reduce overall signal trust (noisy environment)
        # - VIX spike (>30): boost mean reversion (panic reversion is strong)
        # - Low VIX (<15): boost mean reversion (range-bound trading)
        vix = metrics.get('vix_current', None)
        if vix is None:
            # Try extracting from object if passed as an object
            vix_obj = metrics.get('vix', None)
            if vix_obj is not None and isinstance(vix_obj, (int, float)):
                vix = float(vix_obj)
        if isinstance(vix, (int, float)) and vix > 0:
            vix_adjustment = 0.0
            if vix > 30:
                # Extreme VIX — dampen raw score toward neutral, but boost
                # mean reversion contrarian signal (panic snap-back)
                vix_adjustment = -raw_score * 0.15  # pull 15% toward neutral
                # Add contrarian buy bias — historically profitable
                vix_adjustment += 0.08
                vix_note = f"VIX spike ({vix:.1f}) — contrarian buy bias +0.08, dampen -15%"
            elif vix > 20:
                # Elevated VIX — reduce confidence in all signals
                vix_adjustment = -raw_score * 0.10  # pull 10% toward neutral
                vix_note = f"Elevated VIX ({vix:.1f}) — signal confidence reduced 10%"
            elif vix < 15:
                # Calm VIX — mean reversion works better in range-bound markets
                # Slight boost to existing direction (trending is cleaner)
                vix_adjustment = raw_score * 0.05   # amplify 5%
                vix_note = f"Low VIX ({vix:.1f}) — calm market, signal boost +5%"
            else:
                vix_note = f"Normal VIX ({vix:.1f}) — no adjustment"

            raw_score += vix_adjustment
            # Clamp back to -1..+1
            raw_score = max(-1.0, min(1.0, raw_score))

            if vix_adjustment != 0.0:
                icon = "warning" if vix > 20 else "bullish" if vix < 15 else "neutral"
                contributions.append(MetricContribution(
                    "VIX Regime", f"{vix:.1f}", round(vix_adjustment, 3),
                    0.0, icon, vix_note,
                ))

        # Apply signal gain (compensates for fewer active metrics in bar mode)
        raw_score = raw_score * self.signal_gain
        raw_score = max(-1.0, min(1.0, raw_score))

        # E5: Z-score normalization of composite signal.
        # Research finding: BH-significant in ALL 11 tested symbols (Mag7 + ETFs),
        # avg +11.2pp HR improvement, positive IC in all 11. The strongest
        # universal improvement that also improves rank correlation.
        # Converts raw_score to "how many stdevs from recent mean" — adapts
        # to regime changes automatically.
        self._raw_score_history.append(raw_score)
        if len(self._raw_score_history) >= 20:
            import numpy as np
            hist = np.array(self._raw_score_history)
            mu = np.mean(hist)
            sigma = np.std(hist)
            if sigma > 1e-8:
                z = (raw_score - mu) / sigma
                # Clip to ±3 and rescale to ±1
                raw_score = max(-1.0, min(1.0, z / 3.0))

        # Map -1..+1 to 0..10
        final_score = (raw_score + 1) * 5
        final_score = max(0, min(10, final_score))

        # Direction
        if final_score >= 7:
            direction = "BULLISH"
        elif final_score >= 6:
            direction = "SLIGHTLY_BULLISH"
        elif final_score <= 3:
            direction = "BEARISH"
        elif final_score <= 4:
            direction = "SLIGHTLY_BEARISH"
        else:
            direction = "NEUTRAL"

        # Confidence based on agreement
        bullish_count = sum(1 for c in contributions if c.score > 0.1)
        bearish_count = sum(1 for c in contributions if c.score < -0.1)
        agreement = abs(bullish_count - bearish_count) / max(len(contributions), 1)
        confidence = "HIGH" if agreement > 0.6 else "MEDIUM" if agreement > 0.3 else "LOW"

        # E4: Strong-signals-only conviction filter (universal winner, 11/11 symbols).
        # Research finding: avg +11.9pp HR improvement. When signals disagree
        # (LOW confidence), aggressively pull toward neutral — don't trade noise.
        # This is always active, not gated behind a filter flag, because it
        # survived BH correction across all 11 tested symbols.
        if confidence == "LOW":
            final_score = final_score * 0.3 + 5.0 * 0.7  # blend 70% toward neutral
        elif self._filters.get('strong_signals_only') and confidence == "MEDIUM":
            # Optional stricter mode: also dampen medium-confidence signals
            final_score = final_score * 0.7 + 5.0 * 0.3

        if self._filters.get('require_agreement'):
            # G0/G1: Check if key signals agree — if not, dampen
            mr_score = next((c.score for c in contributions if c.name == "Mean Reversion"), 0)
            vwap_score = next((c.score for c in contributions if c.name == "VWAP"), 0)
            ofi_score = next((c.score for c in contributions if c.name == "Order Flow"), 0)
            # If MR and (VWAP or OFI) disagree on direction, pull toward neutral
            if mr_score != 0 and ((vwap_score != 0 and mr_score * vwap_score < 0) or
                                   (ofi_score != 0 and mr_score * ofi_score < 0)):
                final_score = final_score * 0.5 + 5.0 * 0.5  # 50% dampen on disagreement

        # Agent0 S1: Three-signal directional agreement gate.
        # Research finding: 71.5% HR OOS when momentum, VWAP, and
        # anti-mean-reversion all agree on direction. 49.8% when they
        # disagree. Walk-forward validated on 19 windows, no lookahead.
        # At hourly resolution, MR is adversarial (IC = -0.34), so we
        # invert it: agreement means momentum, VWAP, and (-MR) share sign.
        # When signals disagree, pull aggressively toward neutral (5.0).
        mom_score = next((c.score for c in contributions if c.name == "Momentum"), 0)
        vwap_s = next((c.score for c in contributions if c.name == "VWAP"), 0)
        mr_s = next((c.score for c in contributions if c.name == "Mean Reversion"), 0)
        anti_mr = -mr_s  # invert: MR is adversarial at hourly

        active_signals = [s for s in (mom_score, vwap_s, anti_mr) if abs(s) > 0.01]
        if len(active_signals) >= 2:
            signs = [s > 0 for s in active_signals]
            signals_agree = all(signs) or not any(signs)  # all same direction
            if not signals_agree:
                # Disagreement: pull 80% toward neutral
                final_score = final_score * 0.2 + 5.0 * 0.8

        # Top factors
        sorted_bull = sorted([c for c in contributions if c.score > 0], key=lambda c: c.score * c.weight, reverse=True)
        sorted_bear = sorted([c for c in contributions if c.score < 0], key=lambda c: c.score * c.weight)
        top_bullish = [c.explanation for c in sorted_bull[:3]]
        top_bearish = [c.explanation for c in sorted_bear[:3]]

        return CompositeSignal(
            score=round(final_score, 1),
            direction=direction,
            confidence=confidence,
            breakdown=contributions,
            top_bullish=top_bullish,
            top_bearish=top_bearish,
            signal_agreement=signals_agree if len(active_signals) >= 2 else True,
        )
