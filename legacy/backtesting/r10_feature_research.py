"""
R10: Auto-research — which features stacked on candle shape maximize
continuous transformer hit rate?

Hypothesis-driven loop:
1. Define 24 feature-stacking hypotheses (technical, volatility, volume,
   cross-timeframe, microstructure proxies)
2. For each hypothesis: train continuous transformer with base 7D features
   + hypothesis features, walk-forward eval
3. Permutation test for statistical significance
4. BH correction across all hypotheses
5. Greedy forward selection of winners
6. Report ceiling with optimal feature stack

Symbols: SPY, QQQ, NVDA, AMZN (best performers from R9)
Horizon: 5-bar (sweet spot from R9)
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from src.models.token_chart import paa_smooth, extract_features_extended
from src.models.token_transformer import TransformerBlock


# ── Feature Extractors ────────────────────────────────────────────

def compute_rsi(closes: np.ndarray, period: int = 14) -> np.ndarray:
    """Relative Strength Index, normalized to [-1, 1]."""
    delta = np.diff(closes, prepend=closes[0])
    gain = np.where(delta > 0, delta, 0.0)
    loss = np.where(delta < 0, -delta, 0.0)

    avg_gain = np.full_like(closes, np.nan)
    avg_loss = np.full_like(closes, np.nan)

    if len(closes) < period + 1:
        return np.full_like(closes, np.nan)

    avg_gain[period] = np.mean(gain[1:period + 1])
    avg_loss[period] = np.mean(loss[1:period + 1])

    for i in range(period + 1, len(closes)):
        avg_gain[i] = (avg_gain[i - 1] * (period - 1) + gain[i]) / period
        avg_loss[i] = (avg_loss[i - 1] * (period - 1) + loss[i]) / period

    rs = np.where(avg_loss > 0, avg_gain / (avg_loss + 1e-10), 100.0)
    rsi = 100 - (100 / (1 + rs))
    return (rsi - 50) / 50  # normalize to [-1, 1]


def compute_macd_features(closes: np.ndarray) -> np.ndarray:
    """MACD line and signal line as normalized features. Returns (n, 2)."""
    def ema(data, span):
        alpha = 2.0 / (span + 1)
        out = np.full_like(data, np.nan)
        out[span - 1] = np.mean(data[:span])
        for i in range(span, len(data)):
            out[i] = alpha * data[i] + (1 - alpha) * out[i - 1]
        return out

    ema12 = ema(closes, 12)
    ema26 = ema(closes, 26)
    macd_line = ema12 - ema26

    # Normalize by ATR-like measure
    tr = np.abs(np.diff(closes, prepend=closes[0]))
    atr14 = np.convolve(tr, np.ones(14) / 14, mode='same')
    atr14[atr14 < 1e-10] = 1e-10

    macd_norm = macd_line / atr14

    # Signal line (9-period EMA of MACD)
    signal = ema(np.nan_to_num(macd_norm, 0), 9)
    histogram = macd_norm - signal

    result = np.column_stack([macd_norm, histogram])
    return result


def compute_bollinger_position(closes: np.ndarray, period: int = 20) -> np.ndarray:
    """Where price sits within Bollinger Bands, [-1, 1]."""
    result = np.full_like(closes, np.nan)
    for i in range(period - 1, len(closes)):
        window = closes[i - period + 1:i + 1]
        mu = np.mean(window)
        sigma = np.std(window)
        if sigma > 1e-10:
            result[i] = (closes[i] - mu) / (2 * sigma)  # [-1, 1] range roughly
    return np.clip(result, -2, 2)


def compute_volatility_features(closes: np.ndarray, highs: np.ndarray, lows: np.ndarray) -> np.ndarray:
    """Volatility regime features. Returns (n, 3): realized_vol, vol_of_vol, vol_regime."""
    log_ret = np.log(closes[1:] / closes[:-1])
    log_ret = np.concatenate([[0], log_ret])

    # Realized vol (20-bar rolling)
    rvol = np.full_like(closes, np.nan)
    for i in range(19, len(closes)):
        rvol[i] = np.std(log_ret[i - 19:i + 1]) * np.sqrt(252 * 7)  # annualized

    # Vol of vol (20-bar rolling std of rvol)
    vov = np.full_like(closes, np.nan)
    for i in range(38, len(closes)):
        window = rvol[i - 19:i + 1]
        if not np.any(np.isnan(window)):
            vov[i] = np.std(window)

    # Garman-Klass volatility (better than close-to-close)
    gk = np.full_like(closes, np.nan)
    hl = np.log(highs / (lows + 1e-10))
    co = np.log(closes / (closes + 1e-10))
    for i in range(19, len(closes)):
        gk[i] = np.sqrt(np.mean(0.5 * hl[i - 19:i + 1] ** 2 - (2 * np.log(2) - 1) * co[i - 19:i + 1] ** 2))

    # Normalize
    rvol_norm = (rvol - np.nanmean(rvol)) / (np.nanstd(rvol) + 1e-8)
    vov_norm = (vov - np.nanmean(vov)) / (np.nanstd(vov) + 1e-8)
    gk_norm = (gk - np.nanmean(gk)) / (np.nanstd(gk) + 1e-8)

    return np.column_stack([rvol_norm, vov_norm, gk_norm])


def compute_volume_features(volumes: np.ndarray) -> np.ndarray:
    """Volume regime features. Returns (n, 3): rel_vol, vol_trend, vol_burst."""
    # Relative volume (vs 20-bar SMA)
    sma20 = np.convolve(volumes, np.ones(20) / 20, mode='same')
    sma20[sma20 < 1] = 1
    rel_vol = np.log(volumes / sma20 + 1e-10)

    # Volume trend (slope of 10-bar OLS on log volume)
    log_vol = np.log(volumes + 1)
    vol_trend = np.full_like(volumes, np.nan)
    for i in range(9, len(volumes)):
        y = log_vol[i - 9:i + 1]
        x = np.arange(10, dtype=float)
        slope = (np.mean(x * y) - np.mean(x) * np.mean(y)) / (np.var(x) + 1e-10)
        vol_trend[i] = slope

    # Volume burst (current vs max in last 20 bars)
    vol_burst = np.full_like(volumes, np.nan)
    for i in range(19, len(volumes)):
        mx = np.max(volumes[i - 19:i + 1])
        vol_burst[i] = volumes[i] / (mx + 1e-10)

    return np.column_stack([rel_vol, vol_trend, vol_burst])


def compute_momentum_features(closes: np.ndarray) -> np.ndarray:
    """Multi-timeframe momentum. Returns (n, 4): mom_5, mom_10, mom_20, mom_roc."""
    def mom(period):
        m = np.full_like(closes, np.nan)
        for i in range(period, len(closes)):
            m[i] = (closes[i] / closes[i - period]) - 1
        return m

    m5 = mom(5)
    m10 = mom(10)
    m20 = mom(20)

    # Rate of change of momentum (acceleration)
    roc = np.full_like(closes, np.nan)
    for i in range(6, len(closes)):
        if not np.isnan(m5[i]) and not np.isnan(m5[i - 1]):
            roc[i] = m5[i] - m5[i - 1]

    return np.column_stack([m5, m10, m20, roc])


def compute_mean_reversion_features(closes: np.ndarray) -> np.ndarray:
    """Mean reversion signals. Returns (n, 2): z_score_20, z_score_50."""
    def z_score(period):
        z = np.full_like(closes, np.nan)
        for i in range(period - 1, len(closes)):
            window = closes[i - period + 1:i + 1]
            mu = np.mean(window)
            sigma = np.std(window)
            if sigma > 1e-10:
                z[i] = (closes[i] - mu) / sigma
        return z

    return np.column_stack([z_score(20), z_score(50)])


def compute_cross_timeframe(closes: np.ndarray) -> np.ndarray:
    """Cross-timeframe signals. Returns (n, 3): ema_cross, trend_strength, price_position."""
    def ema(data, span):
        alpha = 2.0 / (span + 1)
        out = np.full_like(data, np.nan, dtype=float)
        out[span - 1] = np.mean(data[:span])
        for i in range(span, len(data)):
            out[i] = alpha * data[i] + (1 - alpha) * out[i - 1]
        return out

    ema8 = ema(closes, 8)
    ema21 = ema(closes, 21)
    ema50 = ema(closes, 50)

    # EMA cross signal (8 vs 21, normalized)
    atr = np.abs(np.diff(closes, prepend=closes[0]))
    atr14 = np.convolve(atr, np.ones(14) / 14, mode='same')
    atr14[atr14 < 1e-10] = 1e-10

    ema_cross = (ema8 - ema21) / atr14

    # Trend strength: how aligned are all 3 EMAs?
    trend_str = np.full_like(closes, np.nan)
    for i in range(49, len(closes)):
        if not any(np.isnan([ema8[i], ema21[i], ema50[i]])):
            # Correlation of EMA levels with their ordering
            vals = [ema50[i], ema21[i], ema8[i]]
            ranks = np.argsort(np.argsort(vals)).astype(float)
            # Spearman with [0,1,2]
            trend_str[i] = np.corrcoef(ranks, [0, 1, 2])[0, 1]

    # Price position relative to EMA stack
    price_pos = (closes - ema21) / atr14

    return np.column_stack([ema_cross, trend_str, price_pos])


def compute_microstructure_proxy(opens: np.ndarray, highs: np.ndarray, lows: np.ndarray,
                                  closes: np.ndarray, volumes: np.ndarray) -> np.ndarray:
    """Proxy microstructure features from OHLCV. Returns (n, 3): spread_proxy, toxicity_proxy, information_ratio."""
    # Corwin-Schultz spread estimator (from high-low)
    spread = np.full(len(closes), np.nan)
    for i in range(1, len(closes)):
        hi = max(highs[i], highs[i - 1])
        lo = min(lows[i], lows[i - 1])
        beta = (np.log(highs[i] / lows[i])) ** 2 + (np.log(highs[i - 1] / lows[i - 1])) ** 2
        gamma = (np.log(hi / lo)) ** 2
        alpha_val = (np.sqrt(2 * beta) - np.sqrt(beta)) / (3 - 2 * np.sqrt(2)) - np.sqrt(gamma / (3 - 2 * np.sqrt(2)))
        spread[i] = 2 * (np.exp(max(alpha_val, 0)) - 1) / (1 + np.exp(max(alpha_val, 0)))

    # Toxicity proxy: absolute return / volume (Kyle's lambda proxy)
    abs_ret = np.abs(np.diff(closes, prepend=closes[0]))
    vol_safe = volumes.copy()
    vol_safe[vol_safe < 1] = 1
    toxicity = abs_ret / np.sqrt(vol_safe)

    # Information ratio: signed return * volume (informed trading proxy)
    signed_ret = np.diff(closes, prepend=closes[0])
    info_ratio = signed_ret * np.sqrt(vol_safe)

    # Normalize
    for arr in [spread, toxicity, info_ratio]:
        valid = ~np.isnan(arr)
        if np.sum(valid) > 1:
            mu, sigma = np.mean(arr[valid]), np.std(arr[valid]) + 1e-8
            arr[valid] = (arr[valid] - mu) / sigma

    return np.column_stack([spread, toxicity, info_ratio])


# ── Batch 2 Helper Functions ──────────────────────────────────────

def _interaction_macd_vol(o, h, l, c, v):
    """MACD features + their interaction with volatility regime."""
    macd = compute_macd_features(c)
    vol = compute_volatility_features(c, h, l)
    # Cross-product: MACD_line * realized_vol, histogram * vol_of_vol
    interact1 = (macd[:, 0] * vol[:, 0]).reshape(-1, 1)
    interact2 = (macd[:, 1] * vol[:, 1]).reshape(-1, 1)
    return np.column_stack([macd, vol, interact1, interact2])


def _interaction_boll_volume(o, h, l, c, v):
    """Bollinger position + its interaction with volume burst."""
    boll = compute_bollinger_position(c).reshape(-1, 1)
    volf = compute_volume_features(v)
    # Bollinger * volume_burst: extreme position + extreme volume = signal
    interact = (boll[:, 0] * volf[:, 2]).reshape(-1, 1)
    return np.column_stack([boll, volf, interact])


def _interaction_mom_vol(o, h, l, c, v):
    """Short momentum * volatility regime interaction."""
    mom = compute_momentum_features(c)
    vol = compute_volatility_features(c, h, l)
    # mom_5 * realized_vol: strong moves in high-vol regime
    interact = (mom[:, 0] * vol[:, 0]).reshape(-1, 1)
    return np.column_stack([mom, vol, interact])


def _compute_trend_position(closes: np.ndarray, period: int) -> np.ndarray:
    """Binary trend position: +1 if close > SMA(period), -1 if below. Returns (n, 1)."""
    sma = np.full_like(closes, np.nan)
    for i in range(period - 1, len(closes)):
        sma[i] = np.mean(closes[i - period + 1:i + 1])
    position = np.where(np.isnan(sma), np.nan, np.where(closes > sma, 1.0, -1.0))
    return position.reshape(-1, 1)


def _compute_trend_strength(closes: np.ndarray, period: int) -> np.ndarray:
    """Distance from SMA as ATR-normalized continuous feature. Returns (n, 1)."""
    sma = np.full_like(closes, np.nan)
    for i in range(period - 1, len(closes)):
        sma[i] = np.mean(closes[i - period + 1:i + 1])
    tr = np.abs(np.diff(closes, prepend=closes[0]))
    atr14 = np.convolve(tr, np.ones(14) / 14, mode='same')
    atr14[atr14 < 1e-10] = 1e-10
    strength = (closes - sma) / atr14
    return strength.reshape(-1, 1)


def _compute_sma_slope(closes: np.ndarray, period: int, lookback: int = 5) -> np.ndarray:
    """Slope of SMA over last `lookback` bars, ATR-normalized. Returns (n, 1)."""
    sma = np.full_like(closes, np.nan)
    for i in range(period - 1, len(closes)):
        sma[i] = np.mean(closes[i - period + 1:i + 1])
    slope = np.full_like(closes, np.nan)
    for i in range(lookback, len(closes)):
        if not np.isnan(sma[i]) and not np.isnan(sma[i - lookback]):
            slope[i] = sma[i] - sma[i - lookback]
    tr = np.abs(np.diff(closes, prepend=closes[0]))
    atr14 = np.convolve(tr, np.ones(14) / 14, mode='same')
    atr14[atr14 < 1e-10] = 1e-10
    slope = slope / atr14
    return slope.reshape(-1, 1)


def _compute_full_regime(closes: np.ndarray) -> np.ndarray:
    """Full regime context: trend position (20+50), trend strength (50), SMA slope (50).
    Returns (n, 4). This is what Section 15's 69-71% accuracy approach uses."""
    return np.column_stack([
        _compute_trend_position(closes, 20),
        _compute_trend_position(closes, 50),
        _compute_trend_strength(closes, 50),
        _compute_sma_slope(closes, 50),
    ])


def _compute_downtrend_mask(closes: np.ndarray, period: int = 50) -> np.ndarray:
    """Boolean mask: True where close < SMA(period). For regime-filtered training."""
    sma = np.full_like(closes, np.nan)
    for i in range(period - 1, len(closes)):
        sma[i] = np.mean(closes[i - period + 1:i + 1])
    return (~np.isnan(sma)) & (closes < sma)


def _lagged_features(feats: np.ndarray, lags: list) -> np.ndarray:
    """Stack original features with lagged versions."""
    parts = [feats]
    for lag in lags:
        lagged = np.full_like(feats, np.nan)
        lagged[lag:] = feats[:-lag] if lag > 0 else feats
        parts.append(lagged)
    return np.column_stack(parts)


def _feature_derivative(feats: np.ndarray) -> np.ndarray:
    """First difference (rate of change) of feature columns."""
    deriv = np.full_like(feats, np.nan)
    deriv[1:] = feats[1:] - feats[:-1]
    return deriv


# ── Hypothesis Definitions ─────────────────────────────────────────

HYPOTHESES = [
    # A: Individual feature groups
    {"id": "A1", "name": "RSI(14)", "category": "indicator",
     "fn": lambda o, h, l, c, v: compute_rsi(c, 14).reshape(-1, 1)},

    {"id": "A2", "name": "MACD + histogram", "category": "indicator",
     "fn": lambda o, h, l, c, v: compute_macd_features(c)},

    {"id": "A3", "name": "Bollinger position", "category": "indicator",
     "fn": lambda o, h, l, c, v: compute_bollinger_position(c).reshape(-1, 1)},

    {"id": "A4", "name": "RSI + MACD + Bollinger", "category": "indicator_stack",
     "fn": lambda o, h, l, c, v: np.column_stack([
         compute_rsi(c, 14), compute_macd_features(c), compute_bollinger_position(c)])},

    # B: Volatility features
    {"id": "B1", "name": "Volatility regime (3D)", "category": "volatility",
     "fn": lambda o, h, l, c, v: compute_volatility_features(c, h, l)},

    {"id": "B2", "name": "Volatility + indicators", "category": "vol_indicator",
     "fn": lambda o, h, l, c, v: np.column_stack([
         compute_volatility_features(c, h, l), compute_rsi(c, 14)])},

    # C: Volume features
    {"id": "C1", "name": "Volume regime (3D)", "category": "volume",
     "fn": lambda o, h, l, c, v: compute_volume_features(v)},

    {"id": "C2", "name": "Volume + volatility", "category": "vol_volume",
     "fn": lambda o, h, l, c, v: np.column_stack([
         compute_volume_features(v), compute_volatility_features(c, h, l)])},

    # D: Momentum features
    {"id": "D1", "name": "Multi-TF momentum (4D)", "category": "momentum",
     "fn": lambda o, h, l, c, v: compute_momentum_features(c)},

    {"id": "D2", "name": "Momentum + mean reversion", "category": "mom_mr",
     "fn": lambda o, h, l, c, v: np.column_stack([
         compute_momentum_features(c), compute_mean_reversion_features(c)])},

    # E: Mean reversion
    {"id": "E1", "name": "Z-scores (20, 50)", "category": "mean_reversion",
     "fn": lambda o, h, l, c, v: compute_mean_reversion_features(c)},

    # F: Cross-timeframe
    {"id": "F1", "name": "Cross-TF EMA signals (3D)", "category": "cross_tf",
     "fn": lambda o, h, l, c, v: compute_cross_timeframe(c)},

    {"id": "F2", "name": "Cross-TF + momentum", "category": "cross_tf_mom",
     "fn": lambda o, h, l, c, v: np.column_stack([
         compute_cross_timeframe(c), compute_momentum_features(c)])},

    # G: Microstructure proxies
    {"id": "G1", "name": "Microstructure proxy (3D)", "category": "microstructure",
     "fn": lambda o, h, l, c, v: compute_microstructure_proxy(o, h, l, c, v)},

    {"id": "G2", "name": "Microstructure + volume", "category": "micro_vol",
     "fn": lambda o, h, l, c, v: np.column_stack([
         compute_microstructure_proxy(o, h, l, c, v), compute_volume_features(v)])},

    # H: Kitchen sink combos
    {"id": "H1", "name": "Indicators + volatility + volume", "category": "triple_stack",
     "fn": lambda o, h, l, c, v: np.column_stack([
         compute_rsi(c, 14), compute_macd_features(c), compute_bollinger_position(c),
         compute_volatility_features(c, h, l), compute_volume_features(v)])},

    {"id": "H2", "name": "Momentum + cross-TF + microstructure", "category": "triple_stack",
     "fn": lambda o, h, l, c, v: np.column_stack([
         compute_momentum_features(c), compute_cross_timeframe(c),
         compute_microstructure_proxy(o, h, l, c, v)])},

    {"id": "H3", "name": "ALL features (kitchen sink)", "category": "kitchen_sink",
     "fn": lambda o, h, l, c, v: np.column_stack([
         compute_rsi(c, 14), compute_macd_features(c), compute_bollinger_position(c),
         compute_volatility_features(c, h, l), compute_volume_features(v),
         compute_momentum_features(c), compute_mean_reversion_features(c),
         compute_cross_timeframe(c), compute_microstructure_proxy(o, h, l, c, v)])},

    # I: Minimal but targeted
    {"id": "I1", "name": "RSI + rel_volume only", "category": "minimal",
     "fn": lambda o, h, l, c, v: np.column_stack([
         compute_rsi(c, 14), np.log(v / (np.convolve(v, np.ones(20)/20, mode='same') + 1))])},

    {"id": "I2", "name": "Bollinger + realized vol", "category": "minimal",
     "fn": lambda o, h, l, c, v: np.column_stack([
         compute_bollinger_position(c), compute_volatility_features(c, h, l)[:, 0]])},

    {"id": "I3", "name": "Z-score + toxicity proxy", "category": "minimal",
     "fn": lambda o, h, l, c, v: np.column_stack([
         compute_mean_reversion_features(c)[:, 0],
         compute_microstructure_proxy(o, h, l, c, v)[:, 1]])},

    # J: Ablations (remove features from base 7D)
    {"id": "J1", "name": "Base 7D - volume features", "category": "ablation",
     "fn": None, "ablate": [4]},  # remove log_rel_volume from base

    {"id": "J2", "name": "Base 7D - gap features", "category": "ablation",
     "fn": None, "ablate": [5]},  # remove gap_ratio from base

    {"id": "J3", "name": "Base 5D (body + wicks + ATR only)", "category": "ablation",
     "fn": None, "ablate": [4, 5, 6]},  # only body, upper_wick, lower_wick, atr_norm

    # ══════════════════════════════════════════════════════════════════
    # BATCH 2: Hypotheses informed by Batch 1 results (2026-03-28)
    #
    # Key findings from Batch 1:
    #   - A2 (MACD) and C2 (vol+volume) tied at +1.8% h3, p=0.065
    #   - Different mechanisms: momentum vs regime classification
    #   - AAPL h3 lifted +9.6pp by C2; AMZN by F1; MSFT by A3
    #   - Kitchen sink (H3) didn't outperform targeted combos
    #   - h1 is noise; h3 is minimum viable horizon
    # ══════════════════════════════════════════════════════════════════

    # K: Winner stacking — combine Batch 1's top performers
    {"id": "K1", "name": "MACD + vol+volume (A2+C2)", "category": "winner_stack",
     "fn": lambda o, h, l, c, v: np.column_stack([
         compute_macd_features(c),
         compute_volume_features(v),
         compute_volatility_features(c, h, l)])},

    {"id": "K2", "name": "MACD + Bollinger (A2+A3)", "category": "winner_stack",
     "fn": lambda o, h, l, c, v: np.column_stack([
         compute_macd_features(c),
         compute_bollinger_position(c)])},

    {"id": "K3", "name": "MACD + cross-TF EMA (A2+F1)", "category": "winner_stack",
     "fn": lambda o, h, l, c, v: np.column_stack([
         compute_macd_features(c),
         compute_cross_timeframe(c)])},

    {"id": "K4", "name": "Vol+volume + Bollinger (C2+A3)", "category": "winner_stack",
     "fn": lambda o, h, l, c, v: np.column_stack([
         compute_volume_features(v),
         compute_volatility_features(c, h, l),
         compute_bollinger_position(c)])},

    {"id": "K5", "name": "Top 3: MACD+vol+volume+Bollinger", "category": "winner_stack",
     "fn": lambda o, h, l, c, v: np.column_stack([
         compute_macd_features(c),
         compute_volume_features(v),
         compute_volatility_features(c, h, l),
         compute_bollinger_position(c)])},

    # L: Interaction features — nonlinear combos of winners
    {"id": "L1", "name": "MACD * vol_regime interaction", "category": "interaction",
     "fn": lambda o, h, l, c, v: _interaction_macd_vol(o, h, l, c, v)},

    {"id": "L2", "name": "Bollinger * volume_burst interaction", "category": "interaction",
     "fn": lambda o, h, l, c, v: _interaction_boll_volume(o, h, l, c, v)},

    {"id": "L3", "name": "Momentum * volatility regime", "category": "interaction",
     "fn": lambda o, h, l, c, v: _interaction_mom_vol(o, h, l, c, v)},

    # M: Lagged features — does yesterday's signal predict today?
    {"id": "M1", "name": "MACD lagged (1,2,3 bars)", "category": "lagged",
     "fn": lambda o, h, l, c, v: _lagged_features(compute_macd_features(c), [1, 2, 3])},

    {"id": "M2", "name": "Volume regime lagged (1,2,3 bars)", "category": "lagged",
     "fn": lambda o, h, l, c, v: _lagged_features(compute_volume_features(v), [1, 2, 3])},

    {"id": "M3", "name": "Volatility lagged (1,2,3 bars)", "category": "lagged",
     "fn": lambda o, h, l, c, v: _lagged_features(
         compute_volatility_features(c, h, l), [1, 2, 3])},

    # N: Rate-of-change of features — is signal accelerating?
    {"id": "N1", "name": "MACD delta (1st derivative)", "category": "derivative",
     "fn": lambda o, h, l, c, v: _feature_derivative(compute_macd_features(c))},

    {"id": "N2", "name": "Vol regime delta (1st derivative)", "category": "derivative",
     "fn": lambda o, h, l, c, v: _feature_derivative(
         compute_volatility_features(c, h, l))},

    {"id": "N3", "name": "MACD + its derivative (signal + momentum)", "category": "derivative",
     "fn": lambda o, h, l, c, v: np.column_stack([
         compute_macd_features(c),
         _feature_derivative(compute_macd_features(c))])},

    # O: Regime-conditioned winners
    {"id": "O1", "name": "MACD + vol_of_vol (high vol detection)", "category": "regime_cond",
     "fn": lambda o, h, l, c, v: np.column_stack([
         compute_macd_features(c),
         compute_volatility_features(c, h, l)[:, 1:2]])},  # vol-of-vol only

    {"id": "O2", "name": "Bollinger + Garman-Klass vol", "category": "regime_cond",
     "fn": lambda o, h, l, c, v: np.column_stack([
         compute_bollinger_position(c),
         compute_volatility_features(c, h, l)[:, 2:3]])},  # GK vol only

    # P: Selective ablation of winners (which component carries the signal?)
    {"id": "P1", "name": "MACD line only (no histogram)", "category": "ablation_winner",
     "fn": lambda o, h, l, c, v: compute_macd_features(c)[:, 0:1]},

    {"id": "P2", "name": "MACD histogram only (no line)", "category": "ablation_winner",
     "fn": lambda o, h, l, c, v: compute_macd_features(c)[:, 1:2]},

    {"id": "P3", "name": "Realized vol only (from B1)", "category": "ablation_winner",
     "fn": lambda o, h, l, c, v: compute_volatility_features(c, h, l)[:, 0:1]},

    {"id": "P4", "name": "Relative volume only (from C1)", "category": "ablation_winner",
     "fn": lambda o, h, l, c, v: compute_volume_features(v)[:, 0:1]},

    {"id": "P5", "name": "Volume burst only (from C1)", "category": "ablation_winner",
     "fn": lambda o, h, l, c, v: compute_volume_features(v)[:, 2:3]},

    # ── BATCH 3: Regime-gated & longer-horizon hypotheses ─────────
    # Motivated by Section 15 finding: MR + downtrend = 69-71% at h=20.
    # The transformer at h=3 peaks at 52.5%. These hypotheses test whether
    # adding regime context and trend information closes the gap.

    # Q: K5 + trend regime features (give the transformer what Section 15 uses)
    {"id": "Q1", "name": "K5 + SMA50 trend position", "category": "regime_enhanced",
     "fn": lambda o, h, l, c, v: np.column_stack([
         compute_macd_features(c),
         compute_volume_features(v),
         compute_volatility_features(c, h, l),
         compute_bollinger_position(c),
         _compute_trend_position(c, 50)])},

    {"id": "Q2", "name": "K5 + SMA20 trend position", "category": "regime_enhanced",
     "fn": lambda o, h, l, c, v: np.column_stack([
         compute_macd_features(c),
         compute_volume_features(v),
         compute_volatility_features(c, h, l),
         compute_bollinger_position(c),
         _compute_trend_position(c, 20)])},

    {"id": "Q3", "name": "K5 + dual trend (SMA20+SMA50)", "category": "regime_enhanced",
     "fn": lambda o, h, l, c, v: np.column_stack([
         compute_macd_features(c),
         compute_volume_features(v),
         compute_volatility_features(c, h, l),
         compute_bollinger_position(c),
         _compute_trend_position(c, 20),
         _compute_trend_position(c, 50)])},

    {"id": "Q4", "name": "K5 + trend strength (dist from SMA50)", "category": "regime_enhanced",
     "fn": lambda o, h, l, c, v: np.column_stack([
         compute_macd_features(c),
         compute_volume_features(v),
         compute_volatility_features(c, h, l),
         compute_bollinger_position(c),
         _compute_trend_strength(c, 50)])},

    {"id": "Q5", "name": "K5 + full regime (trend+strength+slope)", "category": "regime_enhanced",
     "fn": lambda o, h, l, c, v: np.column_stack([
         compute_macd_features(c),
         compute_volume_features(v),
         compute_volatility_features(c, h, l),
         compute_bollinger_position(c),
         _compute_full_regime(c)])},

    # R: Standalone regime features (test if trend alone beats K5)
    {"id": "R1", "name": "SMA50 trend + Bollinger (Section 15 combo)", "category": "regime_standalone",
     "fn": lambda o, h, l, c, v: np.column_stack([
         _compute_trend_position(c, 50),
         _compute_trend_strength(c, 50),
         compute_bollinger_position(c)])},

    {"id": "R2", "name": "Dual trend + Bollinger + z-score", "category": "regime_standalone",
     "fn": lambda o, h, l, c, v: np.column_stack([
         _compute_trend_position(c, 20),
         _compute_trend_position(c, 50),
         _compute_trend_strength(c, 50),
         compute_bollinger_position(c),
         compute_mean_reversion_features(c)])},

    {"id": "R3", "name": "Full regime (no K5 features)", "category": "regime_standalone",
     "fn": lambda o, h, l, c, v: _compute_full_regime(c)},

    {"id": "R4", "name": "Trend + MR + vol regime", "category": "regime_standalone",
     "fn": lambda o, h, l, c, v: np.column_stack([
         _compute_full_regime(c),
         compute_mean_reversion_features(c),
         compute_volatility_features(c, h, l)])},

    # S: Downtrend-only training (regime-filtered, marked for special handling)
    {"id": "S1", "name": "K5 features, downtrend-only train (SMA50)", "category": "regime_filtered",
     "fn": lambda o, h, l, c, v: np.column_stack([
         compute_macd_features(c),
         compute_volume_features(v),
         compute_volatility_features(c, h, l),
         compute_bollinger_position(c)]),
     "regime_filter": "downtrend_sma50"},

    {"id": "S2", "name": "K5 + trend, downtrend-only train (SMA50)", "category": "regime_filtered",
     "fn": lambda o, h, l, c, v: np.column_stack([
         compute_macd_features(c),
         compute_volume_features(v),
         compute_volatility_features(c, h, l),
         compute_bollinger_position(c),
         _compute_trend_position(c, 50),
         _compute_trend_strength(c, 50)]),
     "regime_filter": "downtrend_sma50"},

    {"id": "S3", "name": "Bollinger + z-score, downtrend-only (SMA50)", "category": "regime_filtered",
     "fn": lambda o, h, l, c, v: np.column_stack([
         compute_bollinger_position(c),
         compute_mean_reversion_features(c)]),
     "regime_filter": "downtrend_sma50"},

    {"id": "S4", "name": "Base 7D only, downtrend-only train (SMA50)", "category": "regime_filtered",
     "fn": None,  # base features only, no extras
     "regime_filter": "downtrend_sma50"},
]


# ── Model (reuse from R9 with variable feature count) ─────────────

class FlexContinuousTransformer(nn.Module):
    """Same as ContinuousTransformer but accepts variable n_features."""

    def __init__(self, n_features, context_len=64, n_layers=4, n_heads=4,
                 d_model=128, d_ff=512, dropout=0.1, horizons=(1, 3, 5, 8)):
        super().__init__()
        self.context_len = context_len
        self.d_model = d_model
        self.horizons = horizons

        self.input_proj = nn.Linear(n_features, d_model)
        self.pos_emb = nn.Embedding(context_len, d_model)
        self.drop = nn.Dropout(dropout)

        self.layers = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)

        self.horizon_heads = nn.ModuleDict({
            f"h{h}": nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.GELU(),
                nn.Linear(d_model // 2, 3),
            ) for h in horizons
        })
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, x):
        B, T, _ = x.shape
        pos = torch.arange(T, device=x.device).unsqueeze(0)
        h = self.input_proj(x) + self.pos_emb(pos)
        h = self.drop(h)
        mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
        for layer in self.layers:
            h = layer(h, mask)
        h = self.ln_f(h)
        return {name: head(h[:, -1, :]) for name, head in self.horizon_heads.items()}

    def param_count(self):
        return sum(p.numel() for p in self.parameters())


# ── Training & Eval ────────────────────────────────────────────────

class FeatureDataset(Dataset):
    def __init__(self, features, closes, valid_indices, context_len=64, horizon=5):
        self.features = torch.tensor(features, dtype=torch.float32)
        self.closes = closes
        self.valid_indices = valid_indices
        self.context_len = context_len
        self.horizon = horizon

    def __len__(self):
        return max(0, len(self.features) - self.context_len - self.horizon)

    def __getitem__(self, idx):
        x = self.features[idx:idx + self.context_len]
        orig_idx = self.valid_indices[idx + self.context_len - 1]
        fwd_idx = orig_idx + self.horizon

        if fwd_idx >= len(self.closes):
            label = 1  # neutral
        else:
            ret = self.closes[fwd_idx] - self.closes[orig_idx]
            label = 2 if ret > 0 else (0 if ret < 0 else 1)

        return x, torch.tensor(label, dtype=torch.long)


def train_and_eval(
    train_feats, train_closes, train_valid_idx,
    test_feats, test_closes, test_valid_idx,
    n_features, horizon=5, context_len=64,
    n_epochs=30, d_model=128, n_layers=4, dropout=0.1,
    device="cuda",
):
    """Train one model, evaluate walk-forward. Returns hit_rate and n_predictions."""
    # Train
    dataset = FeatureDataset(train_feats, train_closes, train_valid_idx, context_len, horizon)
    if len(dataset) < 64:
        return 0.0, 0

    loader = DataLoader(dataset, batch_size=64, shuffle=True, drop_last=True)

    model = FlexContinuousTransformer(
        n_features=n_features, context_len=context_len,
        n_layers=n_layers, d_model=d_model, d_ff=d_model * 4,
        dropout=dropout, horizons=(horizon,),
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)

    model.train()
    for epoch in range(n_epochs):
        for x, labels in loader:
            x, labels = x.to(device), labels.to(device)
            logits = model(x)
            loss = F.cross_entropy(logits[f"h{horizon}"], labels)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

    # Eval
    model.eval()
    h_key = f"h{horizon}"
    hits = []

    for i in range(context_len, len(test_feats) - horizon):
        orig_idx = test_valid_idx[i]
        fwd_idx = orig_idx + horizon
        if fwd_idx >= len(test_closes):
            continue

        actual_ret = test_closes[fwd_idx] - test_closes[orig_idx]
        actual = 1 if actual_ret > 0 else (-1 if actual_ret < 0 else 0)

        window = test_feats[i - context_len:i]
        if np.any(np.isnan(window)):
            continue

        x = torch.tensor(window, dtype=torch.float32).unsqueeze(0).to(device)
        with torch.no_grad():
            logits = model(x)
            probs = F.softmax(logits[h_key], dim=-1).cpu().numpy()[0]

        pred_class = int(np.argmax(probs))
        if pred_class == 2:
            pred = 1
        elif pred_class == 0:
            pred = -1
        else:
            continue  # skip neutral predictions

        hits.append(1 if pred == actual else 0)

    hr = float(np.mean(hits)) if hits else 0.0
    return hr, len(hits)


# ── Main Research Loop ─────────────────────────────────────────────

def run_feature_research(
    symbols=None,
    period="2y",
    interval="1h",
    horizon=5,
    paa_window=2,
    n_epochs=30,
    train_frac=0.7,
    n_permutations=20,
):
    if symbols is None:
        symbols = ["SPY", "QQQ", "NVDA", "AMZN"]

    import yfinance as yf

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"\n{'=' * 80}")
    print(f"R10: FEATURE STACKING AUTO-RESEARCH")
    print(f"Symbols: {', '.join(symbols)} | {period} {interval} | Horizon: {horizon}-bar")
    print(f"Hypotheses: {len(HYPOTHESES)} | Permutations: {n_permutations}")
    print(f"{'=' * 80}\n")

    # ── Fetch data ────────────────────────────────────────────────
    all_data = {}
    for sym in symbols:
        try:
            hist = yf.Ticker(sym).history(period=period, interval=interval)
            if not hist.empty and len(hist) > 100:
                all_data[sym] = {
                    "opens": hist["Open"].values.astype(float),
                    "highs": hist["High"].values.astype(float),
                    "lows": hist["Low"].values.astype(float),
                    "closes": hist["Close"].values.astype(float),
                    "volumes": hist["Volume"].values.astype(float),
                    "n": len(hist),
                }
                print(f"  {sym}: {len(hist)} bars")
        except Exception as e:
            print(f"  {sym}: SKIP ({e})")

    if paa_window >= 2:
        for sym, d in all_data.items():
            d["opens"], d["highs"], d["lows"], d["closes"], d["volumes"] = paa_smooth(
                d["opens"], d["highs"], d["lows"], d["closes"], d["volumes"], paa_window
            )
            d["n"] = len(d["opens"])

    # ── Extract base features (7D) ────────────────────────────────
    for sym, d in all_data.items():
        d["base_features"] = extract_features_extended(
            d["opens"], d["highs"], d["lows"], d["closes"], d["volumes"]
        )

    # ── Baseline: 7D features only ────────────────────────────────
    print(f"\n--- BASELINE: 7D candle features ---")
    baseline_hrs = {}
    for sym, d in all_data.items():
        feats = d["base_features"]
        valid_mask = ~np.any(np.isnan(feats), axis=1)
        valid_idx = np.where(valid_mask)[0]
        valid_feats = feats[valid_mask]

        split = int(len(valid_feats) * train_frac)
        train_f = valid_feats[:split]
        test_f = valid_feats[split:]
        train_vi = valid_idx[:split]
        test_vi = valid_idx[split:]

        # Normalize on train
        mu = np.mean(train_f, axis=0)
        std = np.std(train_f, axis=0) + 1e-8
        train_f = (train_f - mu) / std
        test_f = (test_f - mu) / std

        torch.manual_seed(42)
        hr, n = train_and_eval(train_f, d["closes"], train_vi, test_f, d["closes"], test_vi,
                               n_features=7, horizon=horizon, n_epochs=n_epochs, device=device)
        baseline_hrs[sym] = hr
        print(f"  {sym}: HR={hr:.1%} (n={n})")

    avg_baseline = np.mean(list(baseline_hrs.values()))
    print(f"  AVG BASELINE: {avg_baseline:.1%}")

    # ── Test each hypothesis ──────────────────────────────────────
    print(f"\n{'=' * 80}")
    print(f"HYPOTHESIS TESTING ({len(HYPOTHESES)} hypotheses)")
    print(f"{'=' * 80}")

    results = []

    for hyp in HYPOTHESES:
        t0 = time.time()
        hyp_hrs = {}
        hyp_ns = {}

        for sym, d in all_data.items():
            base = d["base_features"].copy()

            if hyp.get("ablate"):
                # Remove columns from base features
                keep_cols = [i for i in range(base.shape[1]) if i not in hyp["ablate"]]
                feats = base[:, keep_cols]
            elif hyp["fn"] is not None:
                extra = hyp["fn"](d["opens"], d["highs"], d["lows"], d["closes"], d["volumes"])
                feats = np.column_stack([base, extra])
            else:
                feats = base

            n_feat = feats.shape[1]
            valid_mask = ~np.any(np.isnan(feats), axis=1)
            valid_idx = np.where(valid_mask)[0]
            valid_feats = feats[valid_mask]

            if len(valid_feats) < 200:
                hyp_hrs[sym] = 0.0
                hyp_ns[sym] = 0
                continue

            split = int(len(valid_feats) * train_frac)
            train_f = valid_feats[:split]
            test_f = valid_feats[split:]
            train_vi = valid_idx[:split]
            test_vi = valid_idx[split:]

            mu = np.mean(train_f, axis=0)
            std = np.std(train_f, axis=0) + 1e-8
            train_f = (train_f - mu) / std
            test_f = (test_f - mu) / std

            torch.manual_seed(42)
            hr, n = train_and_eval(train_f, d["closes"], train_vi, test_f, d["closes"], test_vi,
                                   n_features=n_feat, horizon=horizon, n_epochs=n_epochs, device=device)
            hyp_hrs[sym] = hr
            hyp_ns[sym] = n

        avg_hr = np.mean(list(hyp_hrs.values())) if hyp_hrs else 0
        delta = avg_hr - avg_baseline
        elapsed = time.time() - t0

        # Permutation test: shuffle returns and recompute
        perm_deltas = []
        if n_permutations > 0 and delta > 0:
            for perm in range(n_permutations):
                perm_hrs_list = []
                for sym, d in all_data.items():
                    base = d["base_features"].copy()

                    if hyp.get("ablate"):
                        keep_cols = [i for i in range(base.shape[1]) if i not in hyp["ablate"]]
                        feats = base[:, keep_cols]
                    elif hyp["fn"] is not None:
                        extra = hyp["fn"](d["opens"], d["highs"], d["lows"], d["closes"], d["volumes"])
                        feats = np.column_stack([base, extra])
                    else:
                        feats = base

                    n_feat = feats.shape[1]
                    valid_mask = ~np.any(np.isnan(feats), axis=1)
                    valid_idx = np.where(valid_mask)[0]
                    valid_feats = feats[valid_mask]

                    if len(valid_feats) < 200:
                        continue

                    split = int(len(valid_feats) * train_frac)

                    # Shuffle closes to break signal-return relationship
                    shuffled_closes = d["closes"].copy()
                    np.random.seed(perm * 100 + 7)
                    # Shuffle returns, not prices (preserve distribution)
                    rets = np.diff(shuffled_closes)
                    np.random.shuffle(rets)
                    shuffled_closes[1:] = shuffled_closes[0] + np.cumsum(rets)

                    train_f = valid_feats[:split]
                    test_f = valid_feats[split:]
                    train_vi = valid_idx[:split]
                    test_vi = valid_idx[split:]

                    mu = np.mean(train_f, axis=0)
                    std = np.std(train_f, axis=0) + 1e-8
                    train_f = (train_f - mu) / std
                    test_f = (test_f - mu) / std

                    torch.manual_seed(42 + perm)
                    phr, _ = train_and_eval(train_f, shuffled_closes, train_vi, test_f, shuffled_closes, test_vi,
                                            n_features=n_feat, horizon=horizon, n_epochs=n_epochs, device=device)
                    perm_hrs_list.append(phr)

                if perm_hrs_list:
                    perm_avg = np.mean(perm_hrs_list)
                    perm_deltas.append(perm_avg - avg_baseline)

        # p-value: fraction of permutations that beat observed delta
        if perm_deltas:
            p_value = (np.sum(np.array(perm_deltas) >= delta) + 1) / (len(perm_deltas) + 1)
        else:
            p_value = 1.0 if delta <= 0 else 0.5  # no test run

        n_feat_str = f"{feats.shape[1]}D" if 'feats' in dir() else "?"
        marker = "***" if delta > 0.02 and p_value < 0.1 else ("**" if delta > 0.01 else "")

        per_sym = " | ".join(f"{s}={hyp_hrs.get(s, 0):.1%}" for s in symbols if s in all_data)
        print(f"  {hyp['id']:>3} {hyp['name']:<40} | avg={avg_hr:.1%} delta={delta:+.1%} p={p_value:.3f} | {per_sym} | {elapsed:.0f}s {marker}")

        results.append({
            "id": hyp["id"],
            "name": hyp["name"],
            "category": hyp["category"],
            "avg_hr": avg_hr,
            "delta_hr": delta,
            "p_value": p_value,
            "per_symbol": hyp_hrs,
            "n_features": feats.shape[1] if 'feats' in dir() else 0,
        })

    # ── BH correction ─────────────────────────────────────────────
    print(f"\n{'=' * 80}")
    print("BENJAMINI-HOCHBERG CORRECTION")
    print(f"{'=' * 80}")

    # Sort by p-value
    positive = [r for r in results if r["delta_hr"] > 0]
    positive.sort(key=lambda r: r["p_value"])

    m = len(positive)
    alpha = 0.10  # FDR threshold
    bh_survivors = []

    for i, r in enumerate(positive):
        bh_threshold = alpha * (i + 1) / m if m > 0 else 0
        if r["p_value"] <= bh_threshold:
            bh_survivors.append(r)
            print(f"  PASS: {r['id']} {r['name']:<40} p={r['p_value']:.3f} <= {bh_threshold:.3f} | delta={r['delta_hr']:+.1%}")
        else:
            print(f"  fail: {r['id']} {r['name']:<40} p={r['p_value']:.3f} > {bh_threshold:.3f}")

    # ── Final ranking ─────────────────────────────────────────────
    print(f"\n{'=' * 80}")
    print("FINAL RANKING (all hypotheses by delta HR)")
    print(f"{'=' * 80}")

    results.sort(key=lambda r: r["delta_hr"], reverse=True)
    for i, r in enumerate(results[:10]):
        bh = "BH" if r in bh_survivors else "  "
        print(f"  {i+1:>2}. [{bh}] {r['id']:>3} {r['name']:<40} | avg={r['avg_hr']:.1%} delta={r['delta_hr']:+.1%} p={r['p_value']:.3f} | {r['n_features']}D")

    print(f"\n  Baseline avg HR: {avg_baseline:.1%}")
    if results:
        print(f"  Best hypothesis: {results[0]['name']} = {results[0]['avg_hr']:.1%} ({results[0]['delta_hr']:+.1%})")
    print(f"  BH survivors: {len(bh_survivors)}/{len(HYPOTHESES)}")
    print(f"{'=' * 80}")

    # Save results
    import json
    out_path = Path("data/research/r10_feature_research.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({
            "baseline_avg_hr": avg_baseline,
            "baseline_per_symbol": baseline_hrs,
            "results": results,
            "bh_survivors": [r["id"] for r in bh_survivors],
            "config": {
                "symbols": symbols, "horizon": horizon, "n_epochs": n_epochs,
                "n_permutations": n_permutations, "train_frac": train_frac,
            },
        }, f, indent=2, default=str)
    print(f"\nSaved to {out_path}")

    return results


if __name__ == "__main__":
    run_feature_research()
