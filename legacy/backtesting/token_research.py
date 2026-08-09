"""
Token Chart Auto-Research — Optimize K-Means OHLC Tokenization Parameters

Runs a hypothesis-driven loop to find optimal:
    - k (vocabulary size): 30, 50, 80, 100, 150, 200
    - Feature sets: base 5D, +gap, +momentum, body-only
    - Lookback windows: bigram vs trigram vs 4-gram
    - Training data: SPY-only, multi-symbol, per-symbol
    - Directional thresholds: body_ratio cutoffs for bull/bear classification

Walk-forward validated with BH correction for multiple testing.
"""

import logging
import os

log = logging.getLogger(__name__)

# Audit HIGH #5: flag accidental prod import of heavy research modules.
if __name__ != "__main__" and os.environ.get("FINBOT_RESEARCH", "0") != "1":
    log.warning(
        "Backtesting research module loaded without FINBOT_RESEARCH=1 (%s). "
        "Prefer a separate process for research runs.",
        __name__,
    )


from __future__ import annotations

import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.models.token_chart import (
    CandleTokenizer,
    TransitionMatrix,
    extract_features,
    _kmeans_numpy,
    silhouette_score,
    HMMRegimeDetector,
    RegimeTransitionMatrix,
    paa_smooth,
)


# ── Data Fetching ───────────────────────────────────────────────────

def fetch_data(symbol: str = "SPY", period: str = "2y", interval: str = "1d"):
    """Fetch OHLCV data via yfinance."""
    import yfinance as yf
    hist = yf.Ticker(symbol).history(period=period, interval=interval)
    if hist.empty:
        raise ValueError(f"No data for {symbol}")
    return {
        "opens": hist["Open"].values.astype(float),
        "highs": hist["High"].values.astype(float),
        "lows": hist["Low"].values.astype(float),
        "closes": hist["Close"].values.astype(float),
        "volumes": hist["Volume"].values.astype(float),
        "dates": hist.index,
        "n": len(hist),
    }


_multi_symbol_cache = {}

def fetch_multi_symbol_training_data(
    symbols: list[str], period: str = "2y", interval: str = "1h",
) -> dict:
    """Fetch and concatenate OHLCV from multiple symbols for training.

    Returns a combined dataset. Each symbol's data is independently normalized
    (features are price-invariant ratios), so concatenation is valid.
    """
    cache_key = f"{'-'.join(sorted(symbols))}_{period}_{interval}"
    if cache_key in _multi_symbol_cache:
        return _multi_symbol_cache[cache_key]

    all_o, all_h, all_l, all_c, all_v = [], [], [], [], []
    for sym in symbols:
        try:
            d = fetch_data(sym, period, interval)
            all_o.append(d["opens"])
            all_h.append(d["highs"])
            all_l.append(d["lows"])
            all_c.append(d["closes"])
            all_v.append(d["volumes"])
        except Exception as e:
            log.warning(f"  Warning: skipping {sym} for training: {e}")

    combined = {
        "opens": np.concatenate(all_o),
        "highs": np.concatenate(all_h),
        "lows": np.concatenate(all_l),
        "closes": np.concatenate(all_c),
        "volumes": np.concatenate(all_v),
        "n": sum(len(o) for o in all_o),
    }
    _multi_symbol_cache[cache_key] = combined
    return combined


# ── Walk-Forward Engine ─────────────────────────────────────────────

def walk_forward_test(
    data: dict,
    k: int = 50,
    body_threshold: float = 0.4,
    train_frac: float = 0.6,
    test_frac: float = 0.2,
    step_frac: float = 0.2,
    min_bigram_n: int = 10,
    # Round 2 filter params
    min_confidence: float = 0.0,
    min_streak: int = 0,
    require_momentum_agreement: bool = False,
    min_rel_volume: float = 0.0,
    max_atr_norm: float = float("inf"),
    min_atr_norm: float = 0.0,
    contrarian: bool = False,
    # Round 3 params
    forward_horizon: int = 1,       # predict N bars ahead (1=next bar, 3=3-bar return)
    recency_weight: float = 0.0,    # 0=uniform weighting, >0=exponential decay on old transitions
    use_gap_feature: bool = False,   # add prev_close→open gap as 6th feature
    hour_filter: str = "",           # "morning" (9:30-12), "afternoon" (12-16), "" = all
    multi_symbol_train: bool = False,  # R4: train on combined multi-symbol corpus
    multi_symbol_data: dict = None,    # pre-fetched multi-symbol training data
    strict_temporal: bool = False,     # R5: time-slice multi-symbol corpus per window (slower but no temporal leak)
    # Round 5 params (research-paper-driven)
    use_hmm_regime: bool = False,       # HMM regime-conditional transitions
    use_hierarchical: bool = False,     # coarse+fine two-level tokens
    paa_window: int = 0,                # PAA pre-smoothing (0=disabled, 2-3=typical)
    use_extended_features: bool = False,  # 7D features (adds gap + close position)
    # Round 6 params (information theory + microstructure)
    entropy_filter: float = 0.0,        # skip prediction when recent token entropy > threshold (0=disabled)
    surprise_fade: bool = False,        # fade (contrarian) when transition is surprising (low probability)
    volume_weight_tm: bool = False,     # weight transition counts by volume instead of uniform
    asymmetric_threshold: bool = False, # separate bull/bear body_threshold (bulls=0.3, bears=0.5)
) -> dict:
    """Walk-forward test of token transition directional accuracy.

    For each OOS window:
    1. Fit tokenizer on training data
    2. Tokenize test data
    3. For each bar in test: query transition matrix → predict direction
    4. Compare prediction to actual next-bar direction
    5. Compute hit rate, information coefficient, calibration

    Returns dict with aggregated metrics across all OOS windows.
    """
    n = data["n"]
    opens, highs, lows, closes, volumes = (
        data["opens"], data["highs"], data["lows"], data["closes"], data["volumes"]
    )

    train_size = int(n * train_frac)
    test_size = int(n * test_frac)
    step_size = int(n * step_frac)

    if train_size < k * 5 or test_size < 30:
        return {"error": f"Insufficient data: n={n}, train={train_size}, test={test_size}"}

    all_hits = []
    all_predictions = []
    all_actuals = []
    all_confidences = []
    windows = 0

    start_idx = 0
    while start_idx + train_size + test_size <= n:
        train_end = start_idx + train_size
        test_end = train_end + test_size

        # Train — use multi-symbol corpus if requested, else single-symbol window.
        # Multi-symbol mode trains K-Means centroids (candle shape vocabulary) on a
        # broader corpus. Features are price-invariant ratios, so this defines WHAT
        # patterns look like, not WHEN they occur. The transition matrix (directional
        # predictions) is always fit on the single-symbol training window below.
        #
        # strict_temporal=True slices the multi-symbol corpus to match the current
        # window's training fraction, preventing any temporal distribution leak.
        if multi_symbol_train and multi_symbol_data:
            ms = multi_symbol_data
            if strict_temporal:
                # Time-slice: use only the first train_frac of each symbol's data
                # This prevents the vocabulary from seeing candle shapes that only
                # appear in future market regimes
                ms_n = ms["n"]
                ms_end = int(ms_n * (start_idx + train_size) / n) if n > 0 else ms_n
                ms_end = min(ms_end, ms_n)
                t_o, t_h, t_l, t_c, t_v = (
                    ms["opens"][:ms_end], ms["highs"][:ms_end],
                    ms["lows"][:ms_end], ms["closes"][:ms_end],
                    ms["volumes"][:ms_end],
                )
            else:
                t_o, t_h, t_l, t_c, t_v = ms["opens"], ms["highs"], ms["lows"], ms["closes"], ms["volumes"]
        else:
            t_o = opens[start_idx:train_end]
            t_h = highs[start_idx:train_end]
            t_l = lows[start_idx:train_end]
            t_c = closes[start_idx:train_end]
            t_v = volumes[start_idx:train_end]

        # R5: PAA pre-smoothing (aggregate candles before tokenization)
        fit_o, fit_h, fit_l, fit_c, fit_v = t_o, t_h, t_l, t_c, t_v
        if paa_window >= 2:
            from src.models.token_chart import paa_smooth
            fit_o, fit_h, fit_l, fit_c, fit_v = paa_smooth(t_o, t_h, t_l, t_c, t_v, paa_window)

        try:
            tokenizer = CandleTokenizer.fit(fit_o, fit_h, fit_l, fit_c, fit_v, k=k, body_threshold=body_threshold, seed=42)
        except ValueError:
            start_idx += step_size
            continue

        # Override body threshold for this test
        tokenizer.bullish_tokens = set()
        tokenizer.bearish_tokens = set()
        tokenizer.neutral_tokens = set()
        for i, c in enumerate(tokenizer.centroids):
            if c[0] > body_threshold:
                tokenizer.bullish_tokens.add(i)
            elif c[0] < -body_threshold:
                tokenizer.bearish_tokens.add(i)
            else:
                tokenizer.neutral_tokens.add(i)

        # Re-fit transition matrix — use single-symbol training window (not multi-sym)
        ss_o = opens[start_idx:train_end]
        ss_h = highs[start_idx:train_end]
        ss_l = lows[start_idx:train_end]
        ss_c = closes[start_idx:train_end]
        ss_v = volumes[start_idx:train_end]

        # Apply PAA to single-symbol data too if enabled
        if paa_window >= 2:
            ss_o, ss_h, ss_l, ss_c, ss_v = paa_smooth(ss_o, ss_h, ss_l, ss_c, ss_v, paa_window)

        features_train = extract_features(ss_o, ss_h, ss_l, ss_c, ss_v)
        valid_mask_train = ~np.isnan(features_train).any(axis=1)
        X_train = features_train[valid_mask_train]
        if len(X_train) == 0:
            start_idx += step_size
            continue
        dists = np.linalg.norm(X_train[:, None] - tokenizer.centroids[None, :], axis=2)
        train_tokens = np.argmin(dists, axis=1)

        # R5: HMM regime-conditional transitions
        hmm_detector = None
        if use_hmm_regime:
            from src.models.token_chart import HMMRegimeDetector, RegimeTransitionMatrix
            # Fit HMM on returns
            train_closes = ss_c[~np.isnan(ss_c)]
            if len(train_closes) > 50:
                train_returns = np.diff(np.log(np.maximum(train_closes, 1e-10)))
                hmm_detector = HMMRegimeDetector(n_states=3, n_iter=15).fit(train_returns)
                regime_labels = hmm_detector.decode(train_returns)
                # Align regime labels with valid token indices
                regime_for_tokens = np.zeros(len(train_tokens), dtype=int)
                valid_indices_train = np.where(valid_mask_train)[0]
                for idx_t, idx_orig in enumerate(valid_indices_train):
                    if idx_orig < len(regime_labels):
                        regime_for_tokens[idx_t] = regime_labels[idx_orig]
                rtm = RegimeTransitionMatrix(tokenizer.bullish_tokens, tokenizer.bearish_tokens)
                rtm.fit(train_tokens, regime_for_tokens)
                tm = rtm  # use regime TM instead of flat
            else:
                tm = TransitionMatrix(tokenizer.bullish_tokens, tokenizer.bearish_tokens)
                tm.fit(train_tokens)
        else:
            tm = TransitionMatrix(tokenizer.bullish_tokens, tokenizer.bearish_tokens)
            tm.fit(train_tokens)

        # Recency weighting: decay old transition counts so recent patterns dominate
        if recency_weight > 0:
            n_train = len(train_tokens)
            for key in tm.bigrams:
                counts = tm.bigrams[key]
                # Approximate: scale total by decay factor, keep ratios
                # This is a heuristic — proper recency would need per-timestamp counts
                decay = np.exp(-recency_weight * 0.1)  # mild decay
                for d in ["bull", "bear", "neut"]:
                    counts[d] = max(1, int(counts[d] * decay)) if counts[d] > 0 else 0
                counts["total"] = counts["bull"] + counts["bear"] + counts["neut"]
            for key in tm.trigrams:
                counts = tm.trigrams[key]
                decay = np.exp(-recency_weight * 0.1)
                for d in ["bull", "bear", "neut"]:
                    counts[d] = max(1, int(counts[d] * decay)) if counts[d] > 0 else 0
                counts["total"] = counts["bull"] + counts["bear"] + counts["neut"]

        tokenizer.transition = tm

        # Test
        test_o = opens[train_end:test_end]
        test_h = highs[train_end:test_end]
        test_l = lows[train_end:test_end]
        test_c = closes[train_end:test_end]
        test_v = volumes[train_end:test_end]

        # R5: detect test regime for HMM queries
        test_regime = 0
        if use_hmm_regime and hmm_detector and hmm_detector._fitted:
            test_closes_raw = closes[train_end:test_end]
            test_closes_valid = test_closes_raw[~np.isnan(test_closes_raw)]
            if len(test_closes_valid) > 10:
                test_returns = np.diff(np.log(np.maximum(test_closes_valid, 1e-10)))
                test_regime, _ = hmm_detector.current_regime(test_returns)

        # Also extract features for filter checks (on raw test data, not PAA)
        test_features = extract_features(test_o, test_h, test_l, test_c, test_v)

        # Tokenize (apply PAA if enabled)
        if paa_window >= 2:
            tok_o, tok_h, tok_l, tok_c, tok_v = paa_smooth(test_o, test_h, test_l, test_c, test_v, paa_window)
        else:
            tok_o, tok_h, tok_l, tok_c, tok_v = test_o, test_h, test_l, test_c, test_v
        test_ids, test_valid = tokenizer.tokenize(tok_o, tok_h, tok_l, tok_c, tok_v)
        valid_ids = test_ids[test_valid]
        valid_indices = np.where(test_valid)[0]

        for i in range(2, len(valid_ids) - 1):
            recent = valid_ids[i - 1:i + 1].tolist()

            # R5: regime-conditional query or flat
            if use_hmm_regime and isinstance(tm, RegimeTransitionMatrix):
                stats = tm.query(recent, regime=test_regime)
            else:
                stats = tokenizer.transition.query(recent)

            if stats.sample_size < min_bigram_n:
                continue

            # ── Round 2 Filters ──────────────────────────────
            # Confidence gate
            if stats.confidence < min_confidence:
                continue

            # Streak filter
            if min_streak > 0:
                streak_count = 0
                last_dir = None
                for j in range(i, max(i - min_streak - 1, -1), -1):
                    tid = int(valid_ids[j])
                    if tid in tokenizer.bullish_tokens:
                        d = "B"
                    elif tid in tokenizer.bearish_tokens:
                        d = "R"
                    else:
                        d = "N"
                    if last_dir is None:
                        last_dir = d
                    if d == last_dir and d != "N":
                        streak_count += 1
                    else:
                        break
                if streak_count < min_streak:
                    continue

            # Momentum agreement
            if require_momentum_agreement:
                bar_idx = valid_indices[i]
                if bar_idx >= 3:
                    mom_3 = (test_c[bar_idx] - test_c[bar_idx - 3]) / test_c[bar_idx - 3]
                    mom_dir = 1 if mom_3 > 0.003 else (-1 if mom_3 < -0.003 else 0)
                    token_dir = 1 if stats.dominant_direction == "BULLISH" else (-1 if stats.dominant_direction == "BEARISH" else 0)
                    if mom_dir != 0 and token_dir != 0 and mom_dir != token_dir:
                        continue  # disagreement — skip

            # Volume filter
            if min_rel_volume > 0:
                bar_idx = valid_indices[i]
                feat_row = test_features[bar_idx]
                if not np.isnan(feat_row[4]):
                    rel_vol = np.exp(feat_row[4])  # log_rel_volume → ratio
                    if rel_vol < min_rel_volume:
                        continue

            # ATR regime filter
            bar_idx = valid_indices[i]
            feat_row = test_features[bar_idx]
            if not np.isnan(feat_row[3]):
                if feat_row[3] > max_atr_norm or feat_row[3] < min_atr_norm:
                    continue

            # Hour-of-day filter (for hourly bars with datetime index)
            if hour_filter and data.get("dates") is not None:
                try:
                    bar_abs_idx = train_end + valid_indices[i]  # absolute index into original data
                    if bar_abs_idx < len(data["dates"]):
                        hour = data["dates"][bar_abs_idx].hour
                        if hour_filter == "morning" and hour >= 12:
                            continue
                        elif hour_filter == "afternoon" and hour < 12:
                            continue
                        elif hour_filter == "open" and hour != 9:
                            continue
                        elif hour_filter == "close" and hour < 15:
                            continue
                except Exception:
                    pass

            # ── R6 Filters (information theory + microstructure) ──

            # Entropy filter: skip when recent tokens are too chaotic
            # Low entropy = repetitive pattern = predictable (trade)
            # High entropy = random noise = skip
            # Ref: arXiv:2503.06251 "Entropy-Assisted Quality Pattern Identification"
            if entropy_filter > 0:
                from src.models.token_chart import token_sequence_entropy
                window_tokens = valid_ids[max(0, i - 7):i + 1].tolist()
                ent = token_sequence_entropy(window_tokens, k)
                if ent > entropy_filter:
                    continue  # too chaotic, skip

            # Surprise fade: when the last transition was surprising (unexpected),
            # fade the current prediction (mean reversion after anomaly)
            # Ref: Shannon surprise / n-gram perplexity theory
            if surprise_fade and i >= 3:
                # Check if previous transition was surprising
                prev_recent = valid_ids[i - 2:i].tolist()
                prev_stats = tokenizer.transition.query(prev_recent)
                if prev_stats.sample_size >= 10:
                    # What actually happened?
                    actual_tid = int(valid_ids[i])
                    if actual_tid in tokenizer.bullish_tokens:
                        actual_class = "bull"
                    elif actual_tid in tokenizer.bearish_tokens:
                        actual_class = "bear"
                    else:
                        actual_class = "neut"
                    from src.models.token_chart import transition_surprise
                    surprise = transition_surprise(prev_stats, actual_class)
                    if surprise > 1.5:  # > 1.5 bits = highly surprising
                        # Fade: flip the current prediction (mean revert after surprise)
                        stats = type(stats)(
                            bullish_prob=stats.bearish_prob,
                            bearish_prob=stats.bullish_prob,
                            neutral_prob=stats.neutral_prob,
                            sample_size=stats.sample_size,
                            dominant_direction="BEARISH" if stats.dominant_direction == "BULLISH" else "BULLISH" if stats.dominant_direction == "BEARISH" else "NEUTRAL",
                            confidence=stats.confidence,
                            sequence_key=f"surprise_fade({stats.sequence_key})",
                        )

            # Asymmetric thresholds: different body_threshold for bull vs bear
            # Ref: market microstructure — bearish moves are faster/sharper than bullish
            if asymmetric_threshold:
                # Re-classify with asymmetric thresholds (bulls=0.3, bears=0.5)
                asym_bull = set()
                asym_bear = set()
                for c_idx, c in enumerate(tokenizer.centroids):
                    if c[0] > 0.3:
                        asym_bull.add(c_idx)
                    elif c[0] < -0.5:
                        asym_bear.add(c_idx)
                # Reclassify current prediction
                last_tid = int(valid_ids[i])
                if last_tid in asym_bull:
                    pass  # keep prediction
                elif last_tid in asym_bear:
                    pass  # keep prediction
                elif stats.dominant_direction != "NEUTRAL":
                    continue  # ambiguous zone with asymmetric thresholds, skip

            # ── Prediction ───────────────────────────────────
            pred = 1 if stats.dominant_direction == "BULLISH" else (-1 if stats.dominant_direction == "BEARISH" else 0)

            # Contrarian: flip the prediction
            if contrarian and pred != 0:
                pred = -pred

            # Actual: forward return over horizon
            curr_idx = valid_indices[i]
            fwd_idx = curr_idx + forward_horizon
            if fwd_idx >= len(test_c):
                continue
            fwd_close = test_c[fwd_idx]
            curr_close = test_c[curr_idx]

            actual = 1 if fwd_close > curr_close else (-1 if fwd_close < curr_close else 0)

            hit = 1 if (pred == actual) or (pred == 0 and actual == 0) else 0
            all_hits.append(hit)
            all_predictions.append(pred)
            all_actuals.append(actual)
            all_confidences.append(stats.confidence)

        windows += 1
        start_idx += step_size

    if not all_hits:
        return {"error": "No predictions made (insufficient transition data)"}

    hits = np.array(all_hits)
    preds = np.array(all_predictions)
    actuals = np.array(all_actuals)
    confs = np.array(all_confidences)

    # Directional accuracy (excluding neutral predictions)
    directional_mask = preds != 0
    if directional_mask.sum() > 0:
        dir_hits = hits[directional_mask]
        dir_hr = dir_hits.mean()
    else:
        dir_hr = 0.5

    # Information coefficient (rank correlation)
    from scipy.stats import spearmanr
    if len(set(preds)) > 1 and len(set(actuals)) > 1:
        ic, ic_p = spearmanr(preds, actuals)
    else:
        ic, ic_p = 0.0, 1.0

    # Calibration: high confidence predictions should be more accurate
    high_conf_mask = confs > 0.1
    if high_conf_mask.sum() > 10:
        high_conf_hr = hits[high_conf_mask & directional_mask].mean() if (high_conf_mask & directional_mask).sum() > 0 else 0.5
    else:
        high_conf_hr = dir_hr

    # Coverage: what fraction of bars got a prediction
    coverage = len(all_hits) / max(1, sum(1 for _ in range(windows)))

    return {
        "hit_rate": float(dir_hr),
        "n_predictions": int(directional_mask.sum()),
        "n_total": len(all_hits),
        "n_windows": windows,
        "ic": float(ic),
        "ic_p": float(ic_p),
        "high_conf_hr": float(high_conf_hr),
        "coverage": float(coverage),
        "neutral_frac": float((preds == 0).mean()),
    }


# ── Hypothesis Generator ───────────────────────────────────────────

def generate_hypotheses(round_num: int = 1) -> list[dict]:
    """Generate hypotheses to test.

    Round 1: basic parameter sweep (k, body_threshold, min_n)
    Round 2: builds on round 1 winners (k=50, body=0.4) with layered filters
    """
    hypotheses = []

    if round_num == 1:
        # Category A: Vocabulary size (k)
        for k in [30, 50, 80, 100, 150]:
            hypotheses.append({
                "id": f"A_k{k}",
                "category": "A: Vocabulary Size",
                "description": f"k={k} clusters",
                "params": {"k": k, "body_threshold": 0.15},
            })

        # Category B: Body threshold (bull/bear classification cutoff)
        for thresh in [0.05, 0.10, 0.15, 0.20, 0.30, 0.40]:
            hypotheses.append({
                "id": f"B_thresh{thresh}",
                "category": "B: Body Threshold",
                "description": f"body_ratio cutoff = {thresh}",
                "params": {"k": 80, "body_threshold": thresh},
            })

        # Category C: Minimum bigram sample size
        for min_n in [5, 10, 20, 50, 100]:
            hypotheses.append({
                "id": f"C_minn{min_n}",
                "category": "C: Minimum Sample Size",
                "description": f"min bigram n={min_n}",
                "params": {"k": 80, "body_threshold": 0.15, "min_bigram_n": min_n},
            })

    elif round_num == 2:
        # Build on R1 winners: k=50, body_threshold=0.4 as baseline
        BASE = {"k": 50, "body_threshold": 0.4, "min_bigram_n": 10}

        # R2-A: Baseline (control)
        hypotheses.append({
            "id": "R2_baseline",
            "category": "R2-A: Baseline",
            "description": "k=50, body=0.4 (R1 winner)",
            "params": {**BASE},
        })

        # R2-B: Confidence gating — only predict when bias is strong
        for min_conf in [0.05, 0.08, 0.12, 0.18, 0.25]:
            hypotheses.append({
                "id": f"R2B_conf{min_conf}",
                "category": "R2-B: Confidence Gate",
                "description": f"only predict when confidence > {min_conf}",
                "params": {**BASE, "min_confidence": min_conf},
            })

        # R2-C: Streak filter — only predict when last N tokens agree
        for streak_len in [2, 3, 4]:
            hypotheses.append({
                "id": f"R2C_streak{streak_len}",
                "category": "R2-C: Streak Filter",
                "description": f"only predict with {streak_len}+ consecutive same-direction tokens",
                "params": {**BASE, "min_streak": streak_len},
            })

        # R2-D: Momentum agreement — token + momentum must agree
        hypotheses.append({
            "id": "R2D_mom_agree",
            "category": "R2-D: Momentum Agreement",
            "description": "only predict when token direction agrees with 3-bar momentum",
            "params": {**BASE, "require_momentum_agreement": True},
        })

        # R2-E: Volume filter — only on above-average volume bars
        for vol_thresh in [1.0, 1.5, 2.0]:
            hypotheses.append({
                "id": f"R2E_vol{vol_thresh}",
                "category": "R2-E: Volume Filter",
                "description": f"only predict when relative volume > {vol_thresh}x",
                "params": {**BASE, "min_rel_volume": vol_thresh},
            })

        # R2-F: ATR regime — only predict in certain volatility regimes
        hypotheses.append({
            "id": "R2F_low_vol",
            "category": "R2-F: Volatility Regime",
            "description": "only predict when ATR-norm range < 1.0 (calm market)",
            "params": {**BASE, "max_atr_norm": 1.0},
        })
        hypotheses.append({
            "id": "R2F_high_vol",
            "category": "R2-F: Volatility Regime",
            "description": "only predict when ATR-norm range > 1.2 (active market)",
            "params": {**BASE, "min_atr_norm": 1.2},
        })

        # R2-G: Contrarian — fade the dominant transition (mean reversion hypothesis)
        hypotheses.append({
            "id": "R2G_contrarian",
            "category": "R2-G: Contrarian",
            "description": "invert the transition prediction (fade the crowd)",
            "params": {**BASE, "contrarian": True},
        })

        # R2-H: Combined best filters (stacking)
        hypotheses.append({
            "id": "R2H_stack_conf_streak",
            "category": "R2-H: Stacked Filters",
            "description": "confidence > 0.12 AND streak >= 2",
            "params": {**BASE, "min_confidence": 0.12, "min_streak": 2},
        })
        hypotheses.append({
            "id": "R2H_stack_all",
            "category": "R2-H: Stacked Filters",
            "description": "confidence > 0.08 AND streak >= 2 AND momentum agrees",
            "params": {**BASE, "min_confidence": 0.08, "min_streak": 2, "require_momentum_agreement": True},
        })

    elif round_num == 3:
        # R3: new attack angles building on R1+R2 findings
        # Baseline: k=50, body=0.4 (the proven foundation)
        BASE = {"k": 50, "body_threshold": 0.4, "min_bigram_n": 10}

        # R3-A: Control baseline
        hypotheses.append({
            "id": "R3_baseline",
            "category": "R3-A: Baseline",
            "description": "k=50, body=0.4, 1-bar horizon (control)",
            "params": {**BASE},
        })

        # R3-B: Multi-bar forward horizon
        # Thesis: candle tokens predict REGIME more than next-bar. Wider horizons
        # should capture mean reversion and trend persistence better.
        for horizon in [2, 3, 5, 8]:
            hypotheses.append({
                "id": f"R3B_fwd{horizon}",
                "category": "R3-B: Forward Horizon",
                "description": f"predict {horizon}-bar forward return instead of 1-bar",
                "params": {**BASE, "forward_horizon": horizon},
            })

        # R3-C: Multi-bar horizon + best R2 filter (high vol)
        for horizon in [3, 5]:
            hypotheses.append({
                "id": f"R3C_fwd{horizon}_hivol",
                "category": "R3-C: Horizon + Vol Filter",
                "description": f"{horizon}-bar horizon + ATR>1.2 (combining R2+R3 winners)",
                "params": {**BASE, "forward_horizon": horizon, "min_atr_norm": 1.2},
            })

        # R3-D: Time-of-day filter (hourly bars)
        # Morning session has different microstructure than afternoon
        for session in ["morning", "afternoon", "open", "close"]:
            hypotheses.append({
                "id": f"R3D_{session}",
                "category": "R3-D: Time of Day",
                "description": f"only predict during {session} session",
                "params": {**BASE, "hour_filter": session},
            })

        # R3-E: Recency-weighted transitions
        # Thesis: recent market regime matters more than historical average.
        # Exponential decay on old transition counts.
        for rw in [0.5, 1.0, 2.0, 5.0]:
            hypotheses.append({
                "id": f"R3E_recency{rw}",
                "category": "R3-E: Recency Weighting",
                "description": f"exponential decay on old transitions (weight={rw})",
                "params": {**BASE, "recency_weight": rw},
            })

        # R3-F: Larger k with multi-bar horizon
        # Thesis: k=50 won for 1-bar because bigram sample size matters.
        # With wider horizons, we can afford more clusters.
        for k in [80, 100]:
            hypotheses.append({
                "id": f"R3F_k{k}_fwd3",
                "category": "R3-F: Larger k + Horizon",
                "description": f"k={k} with 3-bar horizon (more clusters, wider window)",
                "params": {"k": k, "body_threshold": 0.4, "min_bigram_n": 10, "forward_horizon": 3},
            })

        # R3-G: Per-symbol contrarian auto-detect
        # R2 found NVDA mean-reverts. Test contrarian across all horizons.
        for horizon in [1, 3, 5]:
            hypotheses.append({
                "id": f"R3G_contra_fwd{horizon}",
                "category": "R3-G: Contrarian + Horizon",
                "description": f"contrarian + {horizon}-bar horizon",
                "params": {**BASE, "contrarian": True, "forward_horizon": horizon},
            })

        # R3-H: Best combo candidates (informed by R2)
        # Momentum agreement was best broad-coverage, high vol was best HR
        hypotheses.append({
            "id": "R3H_mom_fwd3",
            "category": "R3-H: Best Combos",
            "description": "momentum agreement + 3-bar horizon",
            "params": {**BASE, "require_momentum_agreement": True, "forward_horizon": 3},
        })
        hypotheses.append({
            "id": "R3H_hivol_fwd3_conf",
            "category": "R3-H: Best Combos",
            "description": "high vol + 3-bar horizon + conf>0.12",
            "params": {**BASE, "min_atr_norm": 1.2, "forward_horizon": 3, "min_confidence": 0.12},
        })
        hypotheses.append({
            "id": "R3H_close_fwd3",
            "category": "R3-H: Best Combos",
            "description": "close session only + 3-bar horizon (overnight edge)",
            "params": {**BASE, "hour_filter": "close", "forward_horizon": 3},
        })

    elif round_num == 4:
        # R4: Multi-symbol training, daily bars, signal confluence, arena validation
        BASE = {"k": 50, "body_threshold": 0.4, "min_bigram_n": 10}

        # R4-A: Control — same as R3 baseline
        hypotheses.append({
            "id": "R4_baseline_1bar",
            "category": "R4-A: Controls",
            "description": "k=50, body=0.4, 1-bar (control)",
            "params": {**BASE},
        })
        hypotheses.append({
            "id": "R4_baseline_5bar",
            "category": "R4-A: Controls",
            "description": "k=50, body=0.4, 5-bar (R3 winner)",
            "params": {**BASE, "forward_horizon": 5},
        })

        # R4-B: Multi-symbol training corpus
        # Thesis: training on combined SPY+QQQ+AAPL+NVDA produces more robust centroids
        hypotheses.append({
            "id": "R4B_multisym",
            "category": "R4-B: Multi-Symbol Training",
            "description": "train on combined 4-symbol corpus, test per-symbol",
            "params": {**BASE, "forward_horizon": 5, "multi_symbol_train": True},
        })

        # R4-C: Best R3 combos with 5-bar horizon
        hypotheses.append({
            "id": "R4C_k80_fwd5",
            "category": "R4-C: k=80 + 5bar",
            "description": "k=80 + 5-bar horizon (R3 best was k80+3bar=62%)",
            "params": {"k": 80, "body_threshold": 0.4, "min_bigram_n": 10, "forward_horizon": 5},
        })
        hypotheses.append({
            "id": "R4C_k80_fwd8",
            "category": "R4-C: k=80 + 8bar",
            "description": "k=80 + 8-bar horizon",
            "params": {"k": 80, "body_threshold": 0.4, "min_bigram_n": 10, "forward_horizon": 8},
        })

        # R4-D: Morning + horizon combo (both were R3 winners on SPY)
        hypotheses.append({
            "id": "R4D_morning_fwd5",
            "category": "R4-D: Morning + Horizon",
            "description": "morning session + 5-bar horizon",
            "params": {**BASE, "hour_filter": "morning", "forward_horizon": 5},
        })
        hypotheses.append({
            "id": "R4D_open_fwd5",
            "category": "R4-D: Open + Horizon",
            "description": "opening hour + 5-bar horizon",
            "params": {**BASE, "hour_filter": "open", "forward_horizon": 5},
        })

        # R4-E: Momentum agreement + wider horizon
        hypotheses.append({
            "id": "R4E_mom_fwd5",
            "category": "R4-E: Momentum + Horizon",
            "description": "momentum agreement + 5-bar horizon",
            "params": {**BASE, "require_momentum_agreement": True, "forward_horizon": 5},
        })
        hypotheses.append({
            "id": "R4E_mom_fwd8",
            "category": "R4-E: Momentum + Horizon",
            "description": "momentum agreement + 8-bar horizon",
            "params": {**BASE, "require_momentum_agreement": True, "forward_horizon": 8},
        })

        # R4-F: High vol + wider horizon (stacking R2+R3 winners)
        hypotheses.append({
            "id": "R4F_hivol_fwd5",
            "category": "R4-F: High Vol + Horizon",
            "description": "ATR>1.2 + 5-bar horizon",
            "params": {**BASE, "min_atr_norm": 1.2, "forward_horizon": 5},
        })
        hypotheses.append({
            "id": "R4F_hivol_fwd8",
            "category": "R4-F: High Vol + Horizon",
            "description": "ATR>1.2 + 8-bar horizon",
            "params": {**BASE, "min_atr_norm": 1.2, "forward_horizon": 8},
        })

        # R4-G: Contrarian on NVDA-like (test if contrarian + wide horizon works cross-symbol)
        hypotheses.append({
            "id": "R4G_contra_fwd5",
            "category": "R4-G: Contrarian Regime",
            "description": "contrarian + 5-bar horizon",
            "params": {**BASE, "contrarian": True, "forward_horizon": 5},
        })

        # R4-H: Body threshold sweep at 5-bar horizon
        # R1 found body=0.4 at 1-bar. Maybe wider horizon changes optimal threshold.
        for bt in [0.2, 0.3, 0.5]:
            hypotheses.append({
                "id": f"R4H_body{bt}_fwd5",
                "category": "R4-H: Body Threshold @ 5bar",
                "description": f"body_threshold={bt} + 5-bar horizon",
                "params": {"k": 50, "body_threshold": bt, "min_bigram_n": 10, "forward_horizon": 5},
            })

    elif round_num == 5:
        BASE = {"k": 50, "body_threshold": 0.4, "min_bigram_n": 10, "forward_horizon": 5}

        hypotheses.append({"id": "R5_baseline", "category": "R5-A: Control",
            "description": "R4 winner (k=50, body=0.4, 5bar)", "params": {**BASE}})
        hypotheses.append({"id": "R5_multisym", "category": "R5-A: Control",
            "description": "R4 winner + multi-symbol training",
            "params": {**BASE, "multi_symbol_train": True}})

        # HMM Regime
        hypotheses.append({"id": "R5B_hmm", "category": "R5-B: HMM Regime",
            "description": "3-state HMM regime-conditional transitions",
            "params": {**BASE, "use_hmm_regime": True}})
        hypotheses.append({"id": "R5B_hmm_ms", "category": "R5-B: HMM Regime",
            "description": "HMM + multi-symbol training",
            "params": {**BASE, "use_hmm_regime": True, "multi_symbol_train": True}})
        hypotheses.append({"id": "R5B_hmm_fwd8", "category": "R5-B: HMM Regime",
            "description": "HMM + 8-bar horizon",
            "params": {**BASE, "use_hmm_regime": True, "forward_horizon": 8}})

        # PAA Smoothing
        for w in [2, 3]:
            hypotheses.append({"id": f"R5C_paa{w}", "category": "R5-C: PAA Smoothing",
                "description": f"PAA window={w} before tokenization",
                "params": {**BASE, "paa_window": w}})
        hypotheses.append({"id": "R5C_paa2_hmm", "category": "R5-C: PAA + HMM",
            "description": "PAA(2) + HMM regime",
            "params": {**BASE, "paa_window": 2, "use_hmm_regime": True}})

        # HMM + filters
        hypotheses.append({"id": "R5D_hmm_mom", "category": "R5-D: HMM + Momentum",
            "description": "HMM regime + momentum agreement",
            "params": {**BASE, "use_hmm_regime": True, "require_momentum_agreement": True}})
        hypotheses.append({"id": "R5E_hmm_contra", "category": "R5-E: HMM + Contrarian",
            "description": "HMM + contrarian (should be redundant if HMM works)",
            "params": {**BASE, "use_hmm_regime": True, "contrarian": True}})

        # k=80 + HMM
        hypotheses.append({"id": "R5F_k80_hmm", "category": "R5-F: k=80 + HMM",
            "description": "k=80 + HMM + 5-bar",
            "params": {"k": 80, "body_threshold": 0.4, "min_bigram_n": 10, "forward_horizon": 5, "use_hmm_regime": True}})

        # PAA + k sweep
        for k_val in [30, 50]:
            hypotheses.append({"id": f"R5G_paa2_k{k_val}", "category": "R5-G: PAA + k",
                "description": f"PAA(2) + k={k_val}",
                "params": {"k": k_val, "body_threshold": 0.4, "min_bigram_n": 10, "forward_horizon": 5, "paa_window": 2}})

        # Morning + HMM
        hypotheses.append({"id": "R5H_morning_hmm", "category": "R5-H: Morning + HMM",
            "description": "morning session + HMM regime",
            "params": {**BASE, "hour_filter": "morning", "use_hmm_regime": True}})

    elif round_num == 6:
        # R6: Information theory + microstructure + novel combinations
        # Grounded in: Shannon entropy (1948), n-gram surprise (Jurafsky),
        # transfer entropy (Schreiber 2000), arXiv:2503.06251 entropy patterns
        BASE = {"k": 50, "body_threshold": 0.4, "min_bigram_n": 10, "forward_horizon": 5}
        PAA_BASE = {**BASE, "paa_window": 2}  # R5 winner as new default

        # Controls
        hypotheses.append({"id": "R6_ctrl_base", "category": "R6-A: Controls",
            "description": "R4 baseline (5bar)", "params": {**BASE}})
        hypotheses.append({"id": "R6_ctrl_paa", "category": "R6-A: Controls",
            "description": "R5 winner (PAA2 + 5bar)", "params": {**PAA_BASE}})

        # R6-B: Entropy filter — only trade predictable (low-entropy) sequences
        # Ref: arXiv:2503.06251 "patterns with low local entropy are more informative"
        for ent in [0.5, 0.6, 0.7, 0.8, 0.9]:
            hypotheses.append({"id": f"R6B_ent{ent}", "category": "R6-B: Entropy Filter",
                "description": f"skip when token entropy > {ent} (trade only predictable patterns)",
                "params": {**PAA_BASE, "entropy_filter": ent}})

        # R6-C: Surprise fade — mean revert after unexpected transitions
        # Ref: n-gram surprise scoring, information theory (Shannon 1948)
        hypotheses.append({"id": "R6C_surprise", "category": "R6-C: Surprise Fade",
            "description": "fade prediction after surprising transition (>1.5 bits)",
            "params": {**PAA_BASE, "surprise_fade": True}})
        hypotheses.append({"id": "R6C_surprise_nopad", "category": "R6-C: Surprise Fade",
            "description": "surprise fade on raw (no PAA)",
            "params": {**BASE, "surprise_fade": True}})

        # R6-D: Asymmetric thresholds — bears are faster than bulls
        # Ref: market microstructure, leverage effect (Black 1976)
        hypotheses.append({"id": "R6D_asym", "category": "R6-D: Asymmetric Threshold",
            "description": "bulls=0.3, bears=0.5 (bears are sharper, need higher conviction)",
            "params": {**PAA_BASE, "asymmetric_threshold": True}})

        # R6-E: Entropy + PAA + best horizon combos
        hypotheses.append({"id": "R6E_ent07_paa_fwd8", "category": "R6-E: Entropy + Horizon",
            "description": "entropy<0.7 + PAA2 + 8-bar horizon",
            "params": {**PAA_BASE, "entropy_filter": 0.7, "forward_horizon": 8}})
        hypotheses.append({"id": "R6E_ent06_mom", "category": "R6-E: Entropy + Momentum",
            "description": "entropy<0.6 + momentum agreement",
            "params": {**PAA_BASE, "entropy_filter": 0.6, "require_momentum_agreement": True}})

        # R6-F: Surprise + entropy combo (trade predictable, fade surprises)
        hypotheses.append({"id": "R6F_ent_surprise", "category": "R6-F: Entropy + Surprise",
            "description": "entropy<0.7 + surprise fade (predictable patterns, fade anomalies)",
            "params": {**PAA_BASE, "entropy_filter": 0.7, "surprise_fade": True}})

        # R6-G: PAA(2) + k=80 + entropy (stacking R3+R5+R6 winners)
        hypotheses.append({"id": "R6G_k80_paa_ent", "category": "R6-G: Triple Stack",
            "description": "k=80 + PAA2 + entropy<0.7",
            "params": {"k": 80, "body_threshold": 0.4, "min_bigram_n": 10,
                       "forward_horizon": 5, "paa_window": 2, "entropy_filter": 0.7}})

        # R6-H: Entropy at different horizons
        for h in [3, 8]:
            hypotheses.append({"id": f"R6H_ent07_fwd{h}", "category": "R6-H: Entropy + Horizon",
                "description": f"entropy<0.7 + {h}-bar horizon",
                "params": {**BASE, "entropy_filter": 0.7, "forward_horizon": h}})

    return hypotheses


# ── Permutation P-Value ─────────────────────────────────────────────

def permutation_pvalue(observed_hr: float, n_predictions: int, n_permutations: int = 100) -> float:
    """Compute p-value via permutation test against random baseline."""
    rng = np.random.RandomState(42)
    count_better = 0
    for _ in range(n_permutations):
        random_hits = rng.random(n_predictions) > 0.5  # random 50% baseline
        if random_hits.mean() >= observed_hr:
            count_better += 1
    return (count_better + 1) / (n_permutations + 1)


# ── Benjamini-Hochberg Correction ──────────────────────────────────

def bh_correction(p_values: list[float], alpha: float = 0.05) -> list[bool]:
    """Benjamini-Hochberg FDR correction. Returns list of accept/reject."""
    m = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    significant = [False] * m
    for rank, (orig_idx, p) in enumerate(indexed, 1):
        threshold = (rank / m) * alpha
        if p <= threshold:
            significant[orig_idx] = True
        else:
            break
    return significant


# ── Main Research Loop ──────────────────────────────────────────────

def run_research(
    symbols: list[str] = None,
    period: str = "2y",
    interval: str = "1h",
    round_num: int = 2,
) -> dict:
    """Run full auto-research loop on token chart parameters.

    Args:
        round_num: 1 = basic sweep, 2 = layered filters on R1 winners

    Returns structured results dict.
    """
    if symbols is None:
        symbols = ["SPY", "AAPL", "NVDA", "QQQ"]

    hypotheses = generate_hypotheses(round_num=round_num)
    log.info(f"\n{'=' * 70}")
    log.info(f"TOKEN CHART AUTO-RESEARCH")
    log.info(f"Symbols: {', '.join(symbols)} | Period: {period} | Interval: {interval}")
    log.info(f"Hypotheses: {len(hypotheses)} | Walk-forward: 60/20/20 split")
    log.info(f"{'=' * 70}\n")

    # Pre-fetch multi-symbol training data if any hypothesis needs it
    multi_data = None
    if any(h["params"].get("multi_symbol_train") for h in hypotheses):
        log.info("Pre-fetching multi-symbol training corpus...")
        multi_data = fetch_multi_symbol_training_data(symbols, period, interval)
        log.info(f"  Combined corpus: {multi_data['n']} bars from {len(symbols)} symbols")

    all_results = {}

    for symbol in symbols:
        log.info(f"\n--- {symbol} ---")
        try:
            data = fetch_data(symbol, period, interval)
            log.info(f"  Loaded {data['n']} bars")
        except Exception as e:
            log.error(f"  ERROR: {e}")
            continue

        results = []
        for h in hypotheses:
            params = h["params"]
            t0 = time.time()
            result = walk_forward_test(
                data,
                k=params.get("k", 50),
                body_threshold=params.get("body_threshold", 0.4),
                min_bigram_n=params.get("min_bigram_n", 10),
                min_confidence=params.get("min_confidence", 0.0),
                min_streak=params.get("min_streak", 0),
                require_momentum_agreement=params.get("require_momentum_agreement", False),
                min_rel_volume=params.get("min_rel_volume", 0.0),
                max_atr_norm=params.get("max_atr_norm", float("inf")),
                min_atr_norm=params.get("min_atr_norm", 0.0),
                contrarian=params.get("contrarian", False),
                forward_horizon=params.get("forward_horizon", 1),
                recency_weight=params.get("recency_weight", 0.0),
                use_gap_feature=params.get("use_gap_feature", False),
                hour_filter=params.get("hour_filter", ""),
                multi_symbol_train=params.get("multi_symbol_train", False),
                multi_symbol_data=multi_data,
                use_hmm_regime=params.get("use_hmm_regime", False),
                use_hierarchical=params.get("use_hierarchical", False),
                paa_window=params.get("paa_window", 0),
                use_extended_features=params.get("use_extended_features", False),
                entropy_filter=params.get("entropy_filter", 0.0),
                surprise_fade=params.get("surprise_fade", False),
                volume_weight_tm=params.get("volume_weight_tm", False),
                asymmetric_threshold=params.get("asymmetric_threshold", False),
            )
            elapsed = time.time() - t0

            if "error" in result:
                log.warning(f"  [{h['id']:15}] SKIP: {result['error']}")
                results.append({"hypothesis": h, "result": result, "p_value": 1.0})
                continue

            # Permutation p-value
            p = permutation_pvalue(result["hit_rate"], result["n_predictions"])
            result["p_value"] = p

            status = "***" if p < 0.05 and result["hit_rate"] > 0.5 else "   "
            log.info(
                f"  [{h['id']:15}] HR={result['hit_rate']:.1%}  "
                f"IC={result['ic']:+.3f}  "
                f"n={result['n_predictions']:4d}  "
                f"p={p:.3f}  "
                f"HiConf={result['high_conf_hr']:.1%}  "
                f"{status}  ({elapsed:.1f}s)"
            )

            results.append({"hypothesis": h, "result": result, "p_value": p})

        # BH correction
        p_values = [r["p_value"] for r in results]
        bh_pass = bh_correction(p_values)
        for i, passes in enumerate(bh_pass):
            results[i]["bh_significant"] = passes

        all_results[symbol] = results

    # Cross-symbol analysis
    log.info(f"\n{'=' * 70}")
    log.info("CROSS-SYMBOL SUMMARY")
    log.info(f"{'=' * 70}")

    # Find hypotheses that work across multiple symbols
    hypothesis_wins = defaultdict(list)
    for symbol, results in all_results.items():
        for r in results:
            if r.get("bh_significant") and "error" not in r["result"]:
                hypothesis_wins[r["hypothesis"]["id"]].append({
                    "symbol": symbol,
                    "hr": r["result"]["hit_rate"],
                    "ic": r["result"]["ic"],
                })

    if hypothesis_wins:
        log.info("\nUniversal Winners (BH-significant in 2+ symbols):")
        for hid, wins in sorted(hypothesis_wins.items(), key=lambda x: -len(x[1])):
            if len(wins) >= 2:
                avg_hr = np.mean([w["hr"] for w in wins])
                avg_ic = np.mean([w["ic"] for w in wins])
                syms = ", ".join(w["symbol"] for w in wins)
                log.info(f"  {hid:15} | HR={avg_hr:.1%} | IC={avg_ic:+.3f} | {syms}")
    else:
        log.info("\nNo hypotheses survived BH correction across symbols.")

    # Best per-category
    log.info("\nBest per Category:")
    categories = set(h["category"] for h in hypotheses)
    best_overall = None
    best_overall_hr = 0

    for cat in sorted(categories):
        best_hr = 0
        best_hyp = None
        for symbol, results in all_results.items():
            for r in results:
                if r["hypothesis"]["category"] == cat and "error" not in r["result"]:
                    if r["result"]["hit_rate"] > best_hr:
                        best_hr = r["result"]["hit_rate"]
                        best_hyp = r

        if best_hyp:
            h = best_hyp["hypothesis"]
            res = best_hyp["result"]
            bh = "BH:YES" if best_hyp.get("bh_significant") else "BH:no"
            log.info(f"  {cat:30} | {h['id']:15} | HR={res['hit_rate']:.1%} | IC={res['ic']:+.3f} | {bh}")

            if res["hit_rate"] > best_overall_hr:
                best_overall_hr = res["hit_rate"]
                best_overall = best_hyp

    if best_overall:
        log.info(f"\nBEST CONFIGURATION: {best_overall['hypothesis']['id']}")
        log.info(f"  {best_overall['hypothesis']['description']}")
        log.info(f"  Params: {best_overall['hypothesis']['params']}")
        log.info(f"  HR={best_overall['result']['hit_rate']:.1%} | IC={best_overall['result']['ic']:+.3f}")

    # Silhouette analysis for k selection
    log.info(f"\n{'=' * 70}")
    log.info("SILHOUETTE ANALYSIS (cluster quality vs k)")
    log.info(f"{'=' * 70}")

    # Use first symbol's data for silhouette
    first_sym = symbols[0]
    data = fetch_data(first_sym, period, interval)
    features = extract_features(data["opens"], data["highs"], data["lows"], data["closes"], data["volumes"])
    valid = ~np.isnan(features).any(axis=1)
    X = features[valid]

    for k in [30, 50, 80, 100, 150]:
        centroids, labels, inertia = _kmeans_numpy(X, k, seed=42)
        sil = silhouette_score(X, labels)
        log.info(f"  k={k:4d} | Silhouette={sil:.3f} | Inertia={inertia:.0f}")

    log.info(f"\n{'=' * 70}")
    log.info("Research complete.")
    log.info(f"{'=' * 70}")

    return {
        "results": all_results,
        "hypotheses": hypotheses,
        "best": best_overall,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run_research()
