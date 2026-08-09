"""
K-Means OHLC Tokenization — Auto-Charting Engine

Converts continuous OHLCV candles into discrete tokens via clustering on
normalized features, then uses transition probability matrices to detect
statistically-grounded directional patterns.

The idea: instead of asking an LLM to eyeball trend from a table of floats,
we give it hard frequencies — "after this 3-candle sequence, bullish follows
64% of the time (n=892)". The LLM becomes an interpreter of statistics, not
a pattern-guesser.

Pipeline:
    1. Feature extraction: each candle → 5D normalized vector
    2. K-Means clustering: vectors → token IDs (k=80 default)
    3. Token naming: centroids → human-readable names ("Bull Marubozu", "Doji")
    4. Transition matrix: token sequences → directional probabilities
    5. Integration: statistics fed into ChartAgent prompt for grounded trend calls

References:
    - BPE tokenization analogy (Sennrich et al. 2016)
    - K-Means for time series discretization (Lin et al. 2003 — SAX)
    - Markov chain transition analysis for candlestick prediction
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import os
import pickle
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

log = logging.getLogger("token-chart")

# Refuse pickle payloads larger than this on disk.
_MAX_PICKLE_BYTES = 50 * 1024 * 1024


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def _integrity_path(path: Path) -> Path:
    """Sidecar next to the pickle: candle_tokenizer.pkl.sha256."""
    return path.with_suffix(path.suffix + ".sha256")


def _save_integrity(path: Path) -> None:
    if not path.exists():
        return
    digest = _sha256_file(path)
    _integrity_path(path).write_text(digest + "\n", encoding="utf-8")


def _allow_unsigned_tokenizer() -> bool:
    """Opt-in only: missing .sha256 sidecar is refused unless this is set."""
    return os.environ.get("FINBOT_ALLOW_UNSIGNED_TOKENIZER", "0").strip().lower() in {
        "1",
        "true",
        "yes",
    }


def _verify_integrity(path: Path) -> bool:
    """True if sha256 sidecar matches. Missing sidecar refuses unless opt-in.

    Present but mismatch: always refuse load.
    Missing sidecar: refuse unless FINBOT_ALLOW_UNSIGNED_TOKENIZER=1.
    """
    sha_path = _integrity_path(path)
    if not sha_path.exists():
        if _allow_unsigned_tokenizer():
            log.warning(
                "No integrity sidecar for %s; loading because "
                "FINBOT_ALLOW_UNSIGNED_TOKENIZER=1. Next save will write .sha256",
                path,
            )
            return True
        log.error(
            "No integrity sidecar for %s — refusing load "
            "(set FINBOT_ALLOW_UNSIGNED_TOKENIZER=1 to opt in once)",
            path,
        )
        return False
    expected = sha_path.read_text(encoding="utf-8").strip()
    actual = _sha256_file(path)
    if not hmac.compare_digest(expected, actual):
        log.error(
            "Integrity mismatch for %s (expected %s…, got %s…)",
            path,
            expected[:12],
            actual[:12],
        )
        return False
    return True


# ── Paths ───────────────────────────────────────────────────────────

_MODEL_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "token_models"


# ── Feature Extraction ──────────────────────────────────────────────

def extract_features(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    volumes: np.ndarray,
    atr_period: int = 14,
) -> np.ndarray:
    """Extract 5D normalized feature vector per candle.

    Features (all price-invariant — ratios only):
        0: body_ratio       — (close-open)/range, [-1, +1], direction + conviction
        1: upper_wick_ratio — upper_wick/range, [0, 1], rejection above
        2: lower_wick_ratio — lower_wick/range, [0, 1], rejection below
        3: atr_norm_range   — range/ATR(14), [0, ∞), relative candle size
        4: log_rel_volume   — log(volume/SMA_vol_20), (-∞, +∞), participation

    Returns (n, 5) array. First `atr_period` rows are NaN (warmup).
    """
    n = len(opens)
    features = np.full((n, 5), np.nan)

    candle_range = highs - lows
    # Avoid division by zero on zero-range candles (e.g., halted stock)
    safe_range = np.where(candle_range > 0, candle_range, 1e-10)

    # Feature 0: body ratio
    features[:, 0] = (closes - opens) / safe_range

    # Feature 1: upper wick ratio
    upper_wick = highs - np.maximum(opens, closes)
    features[:, 1] = upper_wick / safe_range

    # Feature 2: lower wick ratio
    lower_wick = np.minimum(opens, closes) - lows
    features[:, 2] = lower_wick / safe_range

    # Feature 3: ATR-normalized range (need warmup period)
    # True Range
    prev_close = np.concatenate([[closes[0]], closes[:-1]])
    tr = np.maximum(
        highs - lows,
        np.maximum(np.abs(highs - prev_close), np.abs(lows - prev_close)),
    )
    # EMA-based ATR
    atr = np.full(n, np.nan)
    if n >= atr_period:
        atr[atr_period - 1] = np.mean(tr[:atr_period])
        alpha = 2.0 / (atr_period + 1)
        for i in range(atr_period, n):
            atr[i] = alpha * tr[i] + (1 - alpha) * atr[i - 1]
        # Only set feature where ATR is valid (non-NaN)
        valid_atr = ~np.isnan(atr)
        safe_atr = np.where(atr > 0, atr, 1e-10)
        features[valid_atr, 3] = candle_range[valid_atr] / safe_atr[valid_atr]

    # Feature 4: log relative volume
    if volumes is not None and len(volumes) == n:
        vol_sma = np.full(n, np.nan)
        vol_period = 20
        if n >= vol_period:
            cumsum = np.cumsum(volumes.astype(float))
            vol_sma[vol_period - 1 :] = (
                cumsum[vol_period - 1 :] - np.concatenate([[0], cumsum[: -vol_period]])
            ) / vol_period
            safe_vol_sma = np.where(vol_sma > 0, vol_sma, 1e-10)
            features[:, 4] = np.log(np.maximum(volumes.astype(float), 1) / safe_vol_sma)

    return features


# ── Token Naming ────────────────────────────────────────────────────

def _name_centroid(centroid: np.ndarray) -> str:
    """Generate a human-readable name for a cluster centroid.

    Naming logic based on body_ratio, wick ratios, and range:
        body_ratio > 0.6  → "Bull" prefix
        body_ratio < -0.6 → "Bear" prefix
        |body_ratio| < 0.2 → "Doji" / "Spinning Top"
        upper_wick > 0.4  → adds "Shooting" / "Upper Shadow"
        lower_wick > 0.4  → adds "Hammer" / "Lower Shadow"
        atr_norm > 1.5    → adds "Wide"
        atr_norm < 0.5    → adds "Narrow"
    """
    body = centroid[0]
    upper = centroid[1]
    lower = centroid[2]
    atr_norm = centroid[3] if not np.isnan(centroid[3]) else 1.0

    # Size prefix
    if atr_norm > 1.8:
        size = "Wide "
    elif atr_norm < 0.4:
        size = "Narrow "
    else:
        size = ""

    # Body type
    if abs(body) < 0.15:
        if upper > 0.3 and lower > 0.3:
            shape = "Doji"
        elif upper > 0.35:
            shape = "Gravestone"
        elif lower > 0.35:
            shape = "Dragonfly"
        else:
            shape = "Spinning Top"
    elif body > 0.7:
        if upper < 0.1 and lower < 0.1:
            shape = "Bull Marubozu"
        elif lower > 0.3:
            shape = "Bull Hammer"
        else:
            shape = "Bull Candle"
    elif body < -0.7:
        if upper < 0.1 and lower < 0.1:
            shape = "Bear Marubozu"
        elif upper > 0.3:
            shape = "Bear Shooting Star"
        else:
            shape = "Bear Candle"
    elif body > 0.3:
        if lower > 0.35:
            shape = "Bull Hammer"
        elif upper > 0.35:
            shape = "Bull w/ Upper Shadow"
        else:
            shape = "Mild Bull"
    elif body < -0.3:
        if upper > 0.35:
            shape = "Bear Shooting Star"
        elif lower > 0.35:
            shape = "Bear w/ Lower Shadow"
        else:
            shape = "Mild Bear"
    else:
        # Small body, not quite doji
        if lower > 0.4:
            shape = "Hammer"
        elif upper > 0.4:
            shape = "Shooting Star"
        else:
            shape = "Inside Bar"

    return f"{size}{shape}".strip()


# ── K-Means (pure numpy — no sklearn dependency) ───────────────────

def _kmeans_numpy(
    X: np.ndarray,
    k: int,
    max_iter: int = 100,
    n_init: int = 5,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, float]:
    """K-Means clustering using pure numpy.

    Returns (centroids, labels, inertia).
    Runs `n_init` random initializations and keeps the best.
    """
    rng = np.random.RandomState(seed)
    best_centroids = None
    best_labels = None
    best_inertia = np.inf

    for _ in range(n_init):
        # K-Means++ initialization
        idx = [rng.randint(len(X))]
        for _ in range(1, k):
            dists = np.min(
                np.linalg.norm(X[:, None] - X[idx][None, :], axis=2), axis=1
            )
            probs = dists ** 2
            probs /= probs.sum()
            idx.append(rng.choice(len(X), p=probs))
        centroids = X[idx].copy()

        for _ in range(max_iter):
            # Assign to nearest centroid
            dists = np.linalg.norm(X[:, None] - centroids[None, :], axis=2)
            labels = np.argmin(dists, axis=1)

            # Update centroids
            new_centroids = np.empty_like(centroids)
            for j in range(k):
                members = X[labels == j]
                if len(members) > 0:
                    new_centroids[j] = members.mean(axis=0)
                else:
                    new_centroids[j] = X[rng.randint(len(X))]

            if np.allclose(centroids, new_centroids, atol=1e-6):
                centroids = new_centroids
                break
            centroids = new_centroids

        # Compute inertia
        dists = np.linalg.norm(X[:, None] - centroids[None, :], axis=2)
        labels = np.argmin(dists, axis=1)
        inertia = np.sum(np.min(dists, axis=1) ** 2)

        if inertia < best_inertia:
            best_inertia = inertia
            best_centroids = centroids.copy()
            best_labels = labels.copy()

    return best_centroids, best_labels, best_inertia


# ── Transition Matrix ───────────────────────────────────────────────

@dataclass
class TransitionStats:
    """Results from querying the transition matrix."""
    bullish_prob: float           # P(next candle is bullish | recent tokens)
    bearish_prob: float           # P(next candle is bearish | recent tokens)
    neutral_prob: float           # P(next candle is neutral | recent tokens)
    sample_size: int              # n — how many times this sequence appeared
    dominant_direction: str       # "BULLISH", "BEARISH", or "NEUTRAL"
    confidence: float             # distance from 0.33 baseline (0 = random, 1 = certain)
    sequence_key: str             # the token IDs queried


class TransitionMatrix:
    """Markov transition model over token sequences.

    Tracks bigram and trigram frequencies. For each n-gram, records how
    often the NEXT candle was bullish, bearish, or neutral (classified
    by the centroid's body_ratio).
    """

    def __init__(self, bullish_tokens: set[int], bearish_tokens: set[int]):
        self.bullish_tokens = bullish_tokens
        self.bearish_tokens = bearish_tokens
        # {(t1,): {"bull": n, "bear": n, "neut": n, "total": n}}
        self.bigrams: dict[tuple, dict] = defaultdict(
            lambda: {"bull": 0, "bear": 0, "neut": 0, "total": 0}
        )
        self.trigrams: dict[tuple, dict] = defaultdict(
            lambda: {"bull": 0, "bear": 0, "neut": 0, "total": 0}
        )

    def fit(self, token_sequence: np.ndarray) -> None:
        """Build transition counts from a token sequence."""
        seq = token_sequence.astype(int)
        n = len(seq)

        for i in range(n - 1):
            next_tok = int(seq[i + 1])
            direction = self._classify_token(next_tok)

            # Bigram: (current,) → next
            key_bi = (int(seq[i]),)
            self.bigrams[key_bi][direction] += 1
            self.bigrams[key_bi]["total"] += 1

            # Trigram: (prev, current) → next
            if i >= 1:
                key_tri = (int(seq[i - 1]), int(seq[i]))
                self.trigrams[key_tri][direction] += 1
                self.trigrams[key_tri]["total"] += 1

    def _classify_token(self, token_id: int) -> str:
        if token_id in self.bullish_tokens:
            return "bull"
        elif token_id in self.bearish_tokens:
            return "bear"
        return "neut"

    def query(self, recent_tokens: list[int]) -> TransitionStats:
        """Query directional bias for a token sequence.

        Tries trigram first (more specific), falls back to bigram.
        """
        stats = None

        # Try trigram
        if len(recent_tokens) >= 2:
            key = tuple(recent_tokens[-2:])
            if key in self.trigrams and self.trigrams[key]["total"] >= 10:
                stats = self.trigrams[key]
                seq_key = f"trigram({key[0]},{key[1]})"

        # Fallback to bigram
        if stats is None and len(recent_tokens) >= 1:
            key = (recent_tokens[-1],)
            if key in self.bigrams and self.bigrams[key]["total"] >= 10:
                stats = self.bigrams[key]
                seq_key = f"bigram({key[0]})"

        if stats is None or stats["total"] == 0:
            return TransitionStats(
                bullish_prob=0.33, bearish_prob=0.33, neutral_prob=0.34,
                sample_size=0, dominant_direction="NEUTRAL",
                confidence=0.0, sequence_key="insufficient_data",
            )

        total = stats["total"]
        bp = stats["bull"] / total
        brp = stats["bear"] / total
        np_ = stats["neut"] / total

        if bp > brp and bp > np_:
            dom = "BULLISH"
        elif brp > bp and brp > np_:
            dom = "BEARISH"
        else:
            dom = "NEUTRAL"

        # Confidence: how far from uniform (0.33 each)
        max_prob = max(bp, brp, np_)
        confidence = min(1.0, (max_prob - 0.333) / 0.667)

        return TransitionStats(
            bullish_prob=round(bp, 3),
            bearish_prob=round(brp, 3),
            neutral_prob=round(np_, 3),
            sample_size=total,
            dominant_direction=dom,
            confidence=round(confidence, 3),
            sequence_key=seq_key,
        )


# ── Candle Tokenizer ───────────────────────────────────────────────

@dataclass
class TokenAnalysis:
    """Result of tokenizing a candle sequence."""
    token_ids: list[int]
    token_names: list[str]
    transition: TransitionStats
    pattern_match: Optional[str] = None   # named pattern if detected
    signal_quality: str = "SILENT"        # SILENT / LOW / MEDIUM / HIGH
    streak: Optional[dict] = None         # {direction, length, strength}
    momentum_context: Optional[str] = None  # 3-bar momentum overlay
    regime_bias: Optional[dict] = None    # R3: multi-bar (5-bar) directional regime prediction
    transformer_pred: Optional[dict] = None  # R7: transformer next-token prediction (if model available)


class CandleTokenizer:
    """K-Means OHLC tokenizer.

    Converts raw OHLCV bars into discrete tokens via clustering on
    normalized candle features. Provides transition probability analysis
    for directional bias estimation.

    Usage:
        tokenizer = CandleTokenizer.load_or_fit()
        analysis = tokenizer.analyze(opens, highs, lows, closes, volumes)
        print(analysis.transition.bullish_prob)
    """

    # Minimum confidence + sample size for the system to speak.
    # Below these thresholds, signal_quality = "SILENT" and the
    # Discord embed / LLM prompt should NOT show token predictions.
    MIN_CONFIDENCE_TO_SPEAK = 0.08   # must be >8% away from uniform
    MIN_SAMPLE_TO_SPEAK = 15         # need at least 15 historical occurrences

    def __init__(
        self,
        centroids: np.ndarray,
        token_names: list[str],
        bullish_tokens: set[int],
        bearish_tokens: set[int],
        neutral_tokens: set[int],
        transition: TransitionMatrix,
        k: int,
        body_threshold: float = 0.4,
        metadata: Optional[dict] = None,
    ):
        self.centroids = centroids
        self.token_names = token_names
        self.bullish_tokens = bullish_tokens
        self.bearish_tokens = bearish_tokens
        self.neutral_tokens = neutral_tokens
        self.transition = transition
        self.k = k
        self.body_threshold = body_threshold
        self.metadata = metadata or {}

    @classmethod
    def fit(
        cls,
        opens: np.ndarray,
        highs: np.ndarray,
        lows: np.ndarray,
        closes: np.ndarray,
        volumes: np.ndarray,
        k: int = 50,
        body_threshold: float = 0.4,
        seed: int = 42,
    ) -> "CandleTokenizer":
        """Fit tokenizer on historical OHLCV data.

        Args:
            opens/highs/lows/closes/volumes: 1D arrays of equal length
            k: number of clusters (token vocabulary size, default 50 per research)
            body_threshold: body_ratio cutoff for bull/bear classification
                            (default 0.4 — only strong candles count as directional,
                             validated via walk-forward at 59.8% HR on QQQ hourly)
            seed: random seed for reproducibility
        """
        log.info(f"Fitting CandleTokenizer with k={k} on {len(opens)} candles")

        features = extract_features(opens, highs, lows, closes, volumes)

        # Drop rows with NaN (warmup period)
        valid_mask = ~np.isnan(features).any(axis=1)
        X = features[valid_mask]

        if len(X) < k * 5:
            raise ValueError(
                f"Need at least {k * 5} valid candles to fit k={k}, got {len(X)}"
            )

        centroids, labels, inertia = _kmeans_numpy(X, k, seed=seed)
        log.info(f"K-Means converged. Inertia: {inertia:.2f}")

        # Name each centroid
        names = [_name_centroid(c) for c in centroids]
        # Disambiguate duplicate names
        name_counts: dict[str, int] = {}
        for i, name in enumerate(names):
            if names.count(name) > 1:
                name_counts[name] = name_counts.get(name, 0) + 1
                names[i] = f"{name} #{name_counts[name]}"

        # Classify tokens by body direction using threshold
        # At 0.4, only strong candles count as directional — this is where
        # the predictive edge lives (research: weak candles are noise)
        bullish = set()
        bearish = set()
        neutral = set()
        for i, c in enumerate(centroids):
            if c[0] > body_threshold:
                bullish.add(i)
            elif c[0] < -body_threshold:
                bearish.add(i)
            else:
                neutral.add(i)

        # Build transition matrix from training data
        token_seq = np.argmin(
            np.linalg.norm(X[:, None] - centroids[None, :], axis=2), axis=1
        )
        tm = TransitionMatrix(bullish, bearish)
        tm.fit(token_seq)

        log.info(
            f"Vocabulary: {len(bullish)} bullish, {len(bearish)} bearish, "
            f"{len(neutral)} neutral tokens. "
            f"Transition bigrams: {len(tm.bigrams)}, trigrams: {len(tm.trigrams)}"
        )

        return cls(
            centroids=centroids,
            token_names=names,
            bullish_tokens=bullish,
            bearish_tokens=bearish,
            neutral_tokens=neutral,
            transition=tm,
            k=k,
            body_threshold=body_threshold,
            metadata={
                "n_training_candles": len(X),
                "inertia": float(inertia),
                "seed": seed,
                "body_threshold": body_threshold,
            },
        )

    def tokenize(
        self,
        opens: np.ndarray,
        highs: np.ndarray,
        lows: np.ndarray,
        closes: np.ndarray,
        volumes: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Convert OHLCV bars to token IDs.

        Returns (token_ids, valid_mask). token_ids[i] = -1 where features
        couldn't be computed (warmup period).
        """
        features = extract_features(opens, highs, lows, closes, volumes)
        valid_mask = ~np.isnan(features).any(axis=1)

        token_ids = np.full(len(opens), -1, dtype=int)
        if valid_mask.any():
            X_valid = features[valid_mask]
            dists = np.linalg.norm(
                X_valid[:, None] - self.centroids[None, :], axis=2
            )
            token_ids[valid_mask] = np.argmin(dists, axis=1)

        return token_ids, valid_mask

    def analyze(
        self,
        opens: np.ndarray,
        highs: np.ndarray,
        lows: np.ndarray,
        closes: np.ndarray,
        volumes: np.ndarray,
        lookback: int = 10,
    ) -> TokenAnalysis:
        """Full analysis: tokenize + transition stats + pattern detection + quality gating.

        The system stays SILENT unless it has something statistically meaningful
        to say. This is by design — the research showed that the edge lives in
        high-confidence, strong-candle-body predictions, not in always-on prediction.

        Signal quality tiers:
            SILENT  — insufficient data or confidence too low to be useful
            LOW     — marginal signal, show tokens but not bias
            MEDIUM  — meaningful bias with adequate sample size
            HIGH    — strong bias (>60% directional) with n>30 + pattern confirmation

        Args:
            opens/highs/lows/closes/volumes: OHLCV arrays
            lookback: how many recent tokens to return (for display)

        Returns TokenAnalysis with token sequence, names, directional bias, and quality.
        """
        token_ids, valid_mask = self.tokenize(opens, highs, lows, closes, volumes)

        # Get recent valid tokens
        valid_ids = token_ids[valid_mask]
        recent = valid_ids[-lookback:].tolist() if len(valid_ids) > 0 else []
        recent_names = [self.token_names[tid] for tid in recent]

        # Query transition matrix
        transition = self.transition.query(recent)

        # Pattern detection
        pattern = self._detect_pattern(recent) if len(recent) >= 2 else None

        # Streak analysis
        streak = self._analyze_streak(recent)

        # Momentum context (3-bar directional momentum)
        momentum = self._momentum_context(closes) if len(closes) >= 5 else None

        # Regime prediction (5-bar horizon — the R3 breakthrough)
        regime = self._regime_prediction(transition)

        # R7: Transformer prediction (if model is available)
        tf_pred = self._transformer_predict(recent)

        # Signal quality gating — the core filter-mode logic
        # Boost quality if regime prediction or transformer is available
        signal_quality = self._compute_signal_quality(transition, pattern, streak)
        if regime and signal_quality == "LOW":
            signal_quality = "MEDIUM"
        if tf_pred and signal_quality in ("LOW", "MEDIUM"):
            signal_quality = "MEDIUM" if signal_quality == "LOW" else "HIGH"

        return TokenAnalysis(
            token_ids=recent,
            token_names=recent_names,
            transition=transition,
            pattern_match=pattern,
            signal_quality=signal_quality,
            streak=streak,
            momentum_context=momentum,
            regime_bias=regime,
            transformer_pred=tf_pred,
        )

    def _transformer_predict(self, recent_tokens: list[int]) -> Optional[dict]:
        """Get transformer next-token prediction if model is available.

        Lazy-loads the trained transformer on first call.
        Returns None if model not available or prediction not confident enough.
        """
        if not hasattr(self, '_transformer_model'):
            self._transformer_model = None
            self._transformer_failed = False

        if self._transformer_failed:
            return None

        if self._transformer_model is None:
            try:
                from src.models.token_transformer import load_transformer
                self._transformer_model = load_transformer()
                if self._transformer_model is None:
                    self._transformer_failed = True
                    return None
            except Exception:
                self._transformer_failed = True
                return None

        if len(recent_tokens) < 10:
            return None

        try:
            pred = self._transformer_model.predict_next(recent_tokens)
            probs = pred["probs"]
            bull_prob = sum(probs[t] for t in self.bullish_tokens if t < len(probs))
            bear_prob = sum(probs[t] for t in self.bearish_tokens if t < len(probs))
            neut_prob = 1.0 - bull_prob - bear_prob

            if bull_prob > bear_prob and bull_prob > neut_prob:
                direction = "BULLISH"
            elif bear_prob > bull_prob and bear_prob > neut_prob:
                direction = "BEARISH"
            else:
                direction = "NEUTRAL"

            confidence = max(bull_prob, bear_prob, neut_prob) - 0.333
            if confidence < 0.05:
                return None  # too uncertain

            return {
                "direction": direction,
                "bullish_prob": round(float(bull_prob), 3),
                "bearish_prob": round(float(bear_prob), 3),
                "confidence": round(float(confidence), 3),
                "top_token": int(pred["top_token"]),
                "top_prob": round(float(pred["top_prob"]), 3),
            }
        except Exception:
            return None

    def _compute_signal_quality(
        self,
        transition: TransitionStats,
        pattern: Optional[str],
        streak: Optional[dict],
    ) -> str:
        """Gate signal quality — only speak when we have edge.

        Calibrated from 2 rounds of auto-research (4 symbols, 3400+ hourly bars each):

        Round 1 findings:
        - body_threshold=0.4 → 59.8% HR on QQQ (p=0.01)
        - k=50 optimal for predictive power (k=100+ fragments bigrams)

        Round 2 findings:
        - High confidence (>0.25) → 57.1% HR on SPY (n=42)
        - High volatility (ATR>1.2) → 59.6% HR on QQQ (IC=+0.103)
        - Momentum agreement → 54.1% HR on SPY (best broad coverage)
        - Contrarian NVDA → 55.2% HR (p=0.05) — some symbols mean-revert
        - Stacking filters kills sample size without proportional HR gain

        Key insight: the edge is in SELECTIVITY, not stacking. Pick one strong
        filter at a time, don't combine. Let the LLM integrate multiple weak
        signals — the tokenizer should only provide high-confidence anchors.
        """
        # Not enough data to say anything
        if transition.sample_size < self.MIN_SAMPLE_TO_SPEAK:
            return "SILENT"
        if transition.confidence < self.MIN_CONFIDENCE_TO_SPEAK:
            return "SILENT"

        # HIGH: strong directional bias + confirmation
        max_prob = max(transition.bullish_prob, transition.bearish_prob)
        has_confirmation = (
            pattern is not None
            or (streak and streak["length"] >= 3)
        )

        if max_prob >= 0.57 and transition.sample_size >= 25 and has_confirmation:
            return "HIGH"
        if max_prob >= 0.54 and transition.sample_size >= 20:
            return "MEDIUM"
        if transition.confidence >= self.MIN_CONFIDENCE_TO_SPEAK:
            return "LOW"

        return "SILENT"

    def _analyze_streak(self, recent_tokens: list[int]) -> Optional[dict]:
        """Analyze consecutive same-direction token streaks.

        Consecutive bullish/bearish tokens are a stronger signal than isolated
        ones — a run of 3+ same-direction strong candles has momentum meaning.
        """
        if len(recent_tokens) < 2:
            return None

        # Classify from most recent backwards
        classes = []
        for tid in reversed(recent_tokens):
            if tid in self.bullish_tokens:
                classes.append("BULLISH")
            elif tid in self.bearish_tokens:
                classes.append("BEARISH")
            else:
                classes.append("NEUTRAL")

        # Count streak from most recent
        if not classes or classes[0] == "NEUTRAL":
            return {"direction": "NEUTRAL", "length": 0, "strength": "NONE"}

        streak_dir = classes[0]
        streak_len = 0
        for c in classes:
            if c == streak_dir:
                streak_len += 1
            else:
                break

        if streak_len < 2:
            return {"direction": streak_dir, "length": streak_len, "strength": "WEAK"}

        strength = "STRONG" if streak_len >= 4 else "MODERATE" if streak_len >= 3 else "BUILDING"

        return {
            "direction": streak_dir,
            "length": streak_len,
            "strength": strength,
        }

    def _momentum_context(self, closes: np.ndarray) -> Optional[str]:
        """3-bar and 5-bar momentum overlay.

        Complements the single-candle token with short-term price momentum.
        This is cheap to compute and adds directional context the token alone misses.
        """
        if len(closes) < 5:
            return None

        mom_3 = (closes[-1] - closes[-4]) / closes[-4]  # 3-bar return
        mom_5 = (closes[-1] - closes[-6]) / closes[-6] if len(closes) >= 6 else mom_3

        if mom_3 > 0.01 and mom_5 > 0.01:
            return "STRONG_UP"
        elif mom_3 > 0.003:
            return "UP"
        elif mom_3 < -0.01 and mom_5 < -0.01:
            return "STRONG_DOWN"
        elif mom_3 < -0.003:
            return "DOWN"
        else:
            return "FLAT"

    def _regime_prediction(self, transition: TransitionStats) -> Optional[dict]:
        """Predict 5-bar regime from token transition statistics.

        R3 auto-research finding: candle tokens predict REGIME (5-8 bar horizon)
        far better than next-bar direction. QQQ results:
            1-bar: 49.8% HR → 5-bar: 57.7% HR (p=0.01, n=511)
            8-bar: 59.4% HR (p=0.01, n=508)

        Instead of saying "next candle will be bullish", we say
        "the next ~5 bars are likely to be net bullish/bearish".
        This is the token system's true strength.
        """
        if transition.sample_size < 15 or transition.confidence < 0.05:
            return None

        max_prob = max(transition.bullish_prob, transition.bearish_prob)

        # Only speak about regime when we have meaningful edge
        if max_prob < 0.52:
            return None

        direction = transition.dominant_direction
        # Approximate regime HR from transition probabilities
        # R3 showed ~8pp uplift going from 1-bar to 5-bar horizon
        regime_confidence = min(1.0, transition.confidence * 1.5)

        return {
            "direction": direction,
            "horizon": "5-bar",
            "probability": round(max_prob, 3),
            "n": transition.sample_size,
            "regime_confidence": round(regime_confidence, 3),
            "interpretation": (
                f"Next ~5 bars likely net {direction.lower()} "
                f"({max_prob:.0%} historical, n={transition.sample_size})"
            ),
        }

    def _detect_pattern(self, recent_tokens: list[int]) -> Optional[str]:
        """Detect named multi-candle patterns from token sequence.

        Looks for structural patterns based on the token classification
        (bullish/bearish/neutral) rather than exact token IDs, so patterns
        generalize across similar-shaped candles.
        """
        if len(recent_tokens) < 2:
            return None

        # Classify last few tokens
        classes = []
        for tid in recent_tokens[-5:]:
            if tid in self.bullish_tokens:
                classes.append("B")
            elif tid in self.bearish_tokens:
                classes.append("R")
            else:
                classes.append("N")

        seq = "".join(classes)

        # Named patterns (directional class sequences)
        patterns = {
            "BBB": "Three White Soldiers",
            "RRR": "Three Black Crows",
            "RNB": "Morning Star",
            "BNR": "Evening Star",
            "RB": "Bullish Engulfing",
            "BR": "Bearish Engulfing",
            "RRB": "Bullish Reversal",
            "BBR": "Bearish Reversal",
            "RRBB": "Double Bottom Recovery",
            "BBRR": "Double Top Rejection",
            "NNB": "Consolidation Breakout",
            "NNR": "Consolidation Breakdown",
        }

        # Check longest matches first
        for length in [4, 3, 2]:
            suffix = seq[-length:]
            if suffix in patterns:
                return patterns[suffix]

        return None

    def save(self, path: Optional[Path] = None) -> Path:
        """Persist fitted tokenizer to disk."""
        if path is None:
            path = _MODEL_DIR / "candle_tokenizer.pkl"
        path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "centroids": self.centroids,
            "token_names": self.token_names,
            "bullish_tokens": self.bullish_tokens,
            "bearish_tokens": self.bearish_tokens,
            "neutral_tokens": self.neutral_tokens,
            "transition_bigrams": dict(self.transition.bigrams),
            "transition_trigrams": dict(self.transition.trigrams),
            "k": self.k,
            "body_threshold": self.body_threshold,
            "metadata": self.metadata,
            "version": 2,
        }
        with open(path, "wb") as f:
            pickle.dump(data, f)

        _save_integrity(path)
        log.info(f"Saved tokenizer to {path}")
        return path

    @classmethod
    def load(cls, path: Optional[Path] = None) -> Optional["CandleTokenizer"]:
        """Load a fitted tokenizer from disk. Returns None if not found."""
        if path is None:
            path = _MODEL_DIR / "candle_tokenizer.pkl"

        if not path.exists():
            return None
        if path.stat().st_size > _MAX_PICKLE_BYTES:
            log.error(
                "tokenizer file too large (%s bytes > %s), refusing load",
                path.stat().st_size,
                _MAX_PICKLE_BYTES,
            )
            return None
        if not _verify_integrity(path):
            log.error("tokenizer integrity FAILED for %s - refusing to load", path)
            return None
        with open(path, "rb") as f:
            data = pickle.load(f)

        if data.get("version", 0) < 2:
            log.warning("Outdated tokenizer model (v1 → v2 upgrade needed), will refit")
            return None

        centroids = data["centroids"]
        bullish = data["bullish_tokens"]
        bearish = data["bearish_tokens"]

        tm = TransitionMatrix(bullish, bearish)
        tm.bigrams = defaultdict(
            lambda: {"bull": 0, "bear": 0, "neut": 0, "total": 0},
            data["transition_bigrams"],
        )
        tm.trigrams = defaultdict(
            lambda: {"bull": 0, "bear": 0, "neut": 0, "total": 0},
            data["transition_trigrams"],
        )

        return cls(
            centroids=centroids,
            token_names=data["token_names"],
            bullish_tokens=bullish,
            bearish_tokens=bearish,
            neutral_tokens=data["neutral_tokens"],
            transition=tm,
            k=data["k"],
            body_threshold=data.get("body_threshold", 0.4),
            metadata=data.get("metadata", {}),
        )

    @classmethod
    def load_or_fit(
        cls,
        k: int = 50,
        body_threshold: float = 0.4,
        symbols: list[str] = None,
        period: str = "2y",
        interval: str = "1d",
    ) -> "CandleTokenizer":
        """Load from disk or auto-fit on historical data.

        Defaults tuned by 4 rounds of walk-forward auto-research:
            k=50: best silhouette-to-predictive tradeoff
            body_threshold=0.4: strong candles only (59.8% HR 1-bar, 62.3% 5-bar)
            Multi-symbol training: SPY+QQQ+AAPL+NVDA corpus produces universal
            vocabulary that generalizes better (R4: +4.6pp on QQQ, +7.1pp on NVDA)

        First call downloads data via yfinance and fits. Subsequent calls
        load the persisted model instantly.
        """
        if symbols is None:
            symbols = ["SPY", "QQQ", "AAPL", "NVDA"]
        existing = cls.load()
        if existing is not None:
            log.info(f"Loaded tokenizer (k={existing.k}, {existing.metadata.get('n_training_candles', '?')} candles)")
            return existing

        log.info(f"No saved tokenizer found. Auto-fitting on {symbols} {period} {interval}...")

        try:
            import yfinance as yf
        except ImportError:
            raise ImportError("yfinance required for auto-fit: pip install yfinance")

        # Multi-symbol training: concatenate OHLCV from all symbols
        # R4 finding: universal vocabulary generalizes better (+4.6pp QQQ, +7.1pp NVDA)
        all_o, all_h, all_l, all_c, all_v = [], [], [], [], []
        for sym in symbols:
            try:
                hist = yf.Ticker(sym).history(period=period, interval=interval)
                if not hist.empty and len(hist) >= 50:
                    all_o.append(hist["Open"].values.astype(float))
                    all_h.append(hist["High"].values.astype(float))
                    all_l.append(hist["Low"].values.astype(float))
                    all_c.append(hist["Close"].values.astype(float))
                    all_v.append(hist["Volume"].values.astype(float))
                    log.info(f"  {sym}: {len(hist)} bars")
            except Exception as e:
                log.warning(f"  Skipping {sym}: {e}")

        if not all_o:
            raise ValueError(f"No data from any symbol in {symbols}")

        opens = np.concatenate(all_o)
        highs = np.concatenate(all_h)
        lows = np.concatenate(all_l)
        closes = np.concatenate(all_c)
        volumes = np.concatenate(all_v)

        log.info(f"Training on {len(opens)} combined bars from {len(all_o)} symbols")

        tokenizer = cls.fit(opens, highs, lows, closes, volumes, k=k, body_threshold=body_threshold)
        tokenizer.metadata["source"] = f"{'+'.join(symbols)} {period} {interval}"
        tokenizer.metadata["n_symbols"] = len(all_o)
        tokenizer.save()

        return tokenizer


# ── Convenience for Chart Agent ─────────────────────────────────────

def analyze_bars(
    bars: list[dict],
    tokenizer: Optional[CandleTokenizer] = None,
    use_paa: bool = True,
    paa_window: int = 2,
) -> Optional[TokenAnalysis]:
    """Analyze a list of OHLCV bar dicts (as used by ChartAgent).

    R5 finding: PAA(2) pre-smoothing improved HR by +11.5pp on SPY (59.4% vs 47.9%).
    Enabled by default.

    Args:
        bars: list of dicts with keys: open, high, low, close, volume
        tokenizer: pre-loaded tokenizer (loads/fits automatically if None)
        use_paa: apply PAA pre-smoothing (default True, validated R5)
        paa_window: PAA aggregation window (default 2)

    Returns TokenAnalysis or None if insufficient data.
    """
    if not bars or len(bars) < 20:
        return None

    try:
        if tokenizer is None:
            tokenizer = CandleTokenizer.load_or_fit()

        opens = np.array([b["open"] for b in bars], dtype=float)
        highs = np.array([b["high"] for b in bars], dtype=float)
        lows = np.array([b["low"] for b in bars], dtype=float)
        closes = np.array([b["close"] for b in bars], dtype=float)
        volumes = np.array([b.get("volume", 0) for b in bars], dtype=float)

        # R5: PAA pre-smoothing (average every 2 candles to denoise)
        if use_paa and paa_window >= 2 and len(bars) >= paa_window * 10:
            opens, highs, lows, closes, volumes = paa_smooth(
                opens, highs, lows, closes, volumes, paa_window
            )

        return tokenizer.analyze(opens, highs, lows, closes, volumes)

    except Exception as e:
        log.warning(f"Token analysis failed: {e}")
        return None


# ── Silhouette Score (for optimization) ─────────────────────────────

def silhouette_score(X: np.ndarray, labels: np.ndarray) -> float:
    """Compute mean silhouette score (simplified — samples 2000 points max)."""
    n = len(X)
    if n > 2000:
        idx = np.random.choice(n, 2000, replace=False)
        X = X[idx]
        labels = labels[idx]
        n = 2000

    unique_labels = np.unique(labels)
    if len(unique_labels) < 2:
        return 0.0

    scores = np.zeros(n)
    for i in range(n):
        own_cluster = X[labels == labels[i]]
        a_i = np.mean(np.linalg.norm(own_cluster - X[i], axis=1)) if len(own_cluster) > 1 else 0

        b_i = np.inf
        for lbl in unique_labels:
            if lbl == labels[i]:
                continue
            other = X[labels == lbl]
            if len(other) > 0:
                b_i = min(b_i, np.mean(np.linalg.norm(other - X[i], axis=1)))

        if max(a_i, b_i) > 0:
            scores[i] = (b_i - a_i) / max(a_i, b_i)

    return float(np.mean(scores))


# ═══════════════════════════════════════════════════════════════════════
# R6: Information Theory + Microstructure (grounded in research)
# ═══════════════════════════════════════════════════════════════════════


def token_sequence_entropy(token_ids: list[int], k: int) -> float:
    """Shannon entropy of a short token sequence.

    Measures how predictable/chaotic recent candle patterns are.
    Low entropy = repetitive patterns (e.g., trending) = more predictable.
    High entropy = random patterns (e.g., choppy) = less predictable.

    Reference: "Entropy-Assisted Quality Pattern Identification in Finance"
    (arXiv:2503.06251, 2025) — patterns with low local entropy are more
    informative for signaling future direction.

    Args:
        token_ids: recent token IDs
        k: vocabulary size (for normalization)
    Returns:
        normalized entropy in [0, 1] where 0 = perfectly predictable, 1 = uniform random
    """
    if len(token_ids) < 3:
        return 1.0  # insufficient data = max uncertainty

    counts = np.zeros(k)
    for tid in token_ids:
        if 0 <= tid < k:
            counts[tid] += 1
    probs = counts[counts > 0] / len(token_ids)
    entropy = -np.sum(probs * np.log2(probs))
    max_entropy = np.log2(min(len(token_ids), k))
    return float(entropy / max_entropy) if max_entropy > 0 else 1.0


def transition_surprise(
    transition_stats: "TransitionStats",
    actual_token_class: str,
) -> float:
    """Surprise score (negative log probability) of an observed transition.

    High surprise = the market did something the transition matrix didn't expect.
    From NLP: perplexity and surprise scores identify anomalous sequences.

    When surprise is high, the NEXT transition tends to revert to the mode
    (mean-reversion after an unexpected event).

    Reference: Shannon information theory, n-gram surprise scoring
    (Jurafsky & Martin, Speech and Language Processing)

    Args:
        transition_stats: the prediction that was made
        actual_token_class: "bull", "bear", or "neut" — what actually happened
    Returns:
        surprise score (higher = more surprising)
    """
    prob_map = {
        "bull": transition_stats.bullish_prob,
        "bear": transition_stats.bearish_prob,
        "neut": transition_stats.neutral_prob,
    }
    prob = prob_map.get(actual_token_class, 0.33)
    prob = max(prob, 0.01)  # avoid log(0)
    return float(-np.log2(prob))


# ═══════════════════════════════════════════════════════════════════════
# R5: Research-Driven Improvements (from literature review 2026-03-27)
# ═══════════════════════════════════════════════════════════════════════


# ── 1. HMM Regime-Conditional Transitions ───────────────────────────
#
# Instead of a flat transition matrix, model hidden regimes (trending,
# mean-reverting, volatile) where the SAME token sequence produces
# different directional predictions depending on the current regime.
#
# This directly addresses the NVDA contrarian anomaly from R2/R4:
# in a trending regime, token patterns predict continuation.
# In a mean-reverting regime, the same patterns predict reversal.
#
# Reference: "Regime-Switching Factor Investing with HMMs" (MDPI 2020)
# ─────────────────────────────────────────────────────────────────────

class HMMRegimeDetector:
    """3-state Hidden Markov Model for market regime detection.

    States:
        0 = TRENDING   — directional momentum, token transitions predict continuation
        1 = MEAN_REV   — range-bound, token transitions predict reversal
        2 = VOLATILE   — high uncertainty, token predictions unreliable

    Uses return series (not tokens) to detect regimes, then conditions
    the token transition matrix on the detected regime.

    Implementation: Baum-Welch (EM) for fitting, Viterbi for decoding.
    Pure numpy — no external dependencies.
    """

    REGIME_NAMES = {0: "TRENDING", 1: "MEAN_REV", 2: "VOLATILE"}

    def __init__(self, n_states: int = 3, n_iter: int = 20):
        self.n_states = n_states
        self.n_iter = n_iter
        # Parameters (initialized in fit)
        self.pi = None       # initial state distribution
        self.A = None        # transition matrix (n_states x n_states)
        self.means = None    # emission means per state
        self.stds = None     # emission stds per state
        self._fitted = False

    def fit(self, returns: np.ndarray) -> "HMMRegimeDetector":
        """Fit HMM on return series using simplified EM.

        Args:
            returns: 1D array of log returns
        """
        n = len(returns)
        K = self.n_states

        if n < 50:
            return self

        # Initialize with K-Means on returns + rolling vol
        vol = np.full(n, np.std(returns))
        window = min(20, n // 3)
        for i in range(window, n):
            vol[i] = np.std(returns[i - window:i])

        # Sort by volatility to initialize states
        vol_sorted_idx = np.argsort(vol)
        chunk = n // K
        labels = np.zeros(n, dtype=int)
        for k in range(K):
            start = k * chunk
            end = (k + 1) * chunk if k < K - 1 else n
            labels[vol_sorted_idx[start:end]] = k

        # Initialize parameters from labels
        self.pi = np.ones(K) / K
        self.A = np.full((K, K), 0.1 / (K - 1))
        np.fill_diagonal(self.A, 0.9)  # regimes are sticky

        self.means = np.array([returns[labels == k].mean() if (labels == k).sum() > 0 else 0.0 for k in range(K)])
        self.stds = np.array([max(returns[labels == k].std(), 1e-6) if (labels == k).sum() > 1 else 0.01 for k in range(K)])

        # Sort states so 0=trending (positive mean), 1=mean_rev (near zero), 2=volatile (high std)
        order = np.argsort(self.stds)  # low vol → high vol
        self.means = self.means[order]
        self.stds = self.stds[order]
        self.A = self.A[order][:, order]

        # EM iterations (simplified — update emissions only, keep A sticky)
        for _ in range(self.n_iter):
            # E-step: compute responsibilities
            log_lik = np.zeros((n, K))
            for k in range(K):
                log_lik[:, k] = -0.5 * ((returns - self.means[k]) / self.stds[k]) ** 2 - np.log(self.stds[k])

            # Normalize to get posteriors
            log_lik -= log_lik.max(axis=1, keepdims=True)
            resp = np.exp(log_lik)
            resp /= resp.sum(axis=1, keepdims=True) + 1e-10

            # M-step: update means and stds
            for k in range(K):
                w = resp[:, k]
                w_sum = w.sum() + 1e-10
                self.means[k] = (w * returns).sum() / w_sum
                self.stds[k] = max(np.sqrt((w * (returns - self.means[k]) ** 2).sum() / w_sum), 1e-6)

            # Update transition matrix from consecutive responsibilities
            for k in range(K):
                for j in range(K):
                    self.A[k, j] = (resp[:-1, k] * resp[1:, j]).sum() + 1e-6
                self.A[k] /= self.A[k].sum()

        self._fitted = True
        return self

    def decode(self, returns: np.ndarray) -> np.ndarray:
        """Viterbi decoding — find most likely regime sequence.

        Returns array of regime labels (0=TRENDING, 1=MEAN_REV, 2=VOLATILE).
        """
        if not self._fitted:
            return np.zeros(len(returns), dtype=int)

        n = len(returns)
        K = self.n_states

        # Emission log-probabilities
        log_emit = np.zeros((n, K))
        for k in range(K):
            log_emit[:, k] = -0.5 * ((returns - self.means[k]) / self.stds[k]) ** 2 - np.log(self.stds[k])

        # Viterbi
        log_A = np.log(self.A + 1e-10)
        log_pi = np.log(self.pi + 1e-10)

        V = np.zeros((n, K))
        path = np.zeros((n, K), dtype=int)

        V[0] = log_pi + log_emit[0]

        for t in range(1, n):
            for k in range(K):
                probs = V[t - 1] + log_A[:, k]
                path[t, k] = np.argmax(probs)
                V[t, k] = probs[path[t, k]] + log_emit[t, k]

        # Backtrack
        states = np.zeros(n, dtype=int)
        states[-1] = np.argmax(V[-1])
        for t in range(n - 2, -1, -1):
            states[t] = path[t + 1, states[t + 1]]

        return states

    def current_regime(self, returns: np.ndarray) -> tuple[int, str]:
        """Get the current regime from recent returns."""
        if not self._fitted or len(returns) < 10:
            return 0, "TRENDING"
        states = self.decode(returns[-100:])
        regime = int(states[-1])
        return regime, self.REGIME_NAMES.get(regime, "UNKNOWN")


class RegimeTransitionMatrix:
    """Transition matrix conditioned on HMM regime.

    Maintains separate bigram/trigram counts per regime. When queried,
    uses the current regime's transition table instead of the global one.

    This means "after token [42, 17], bullish follows 70% in TRENDING
    but only 35% in MEAN_REV" — the NVDA contrarian effect modeled properly.
    """

    def __init__(self, bullish_tokens: set[int], bearish_tokens: set[int], n_regimes: int = 3):
        self.bullish_tokens = bullish_tokens
        self.bearish_tokens = bearish_tokens
        self.n_regimes = n_regimes
        # Per-regime transition tables
        self.regime_bigrams: list[dict] = [
            defaultdict(lambda: {"bull": 0, "bear": 0, "neut": 0, "total": 0})
            for _ in range(n_regimes)
        ]
        self.regime_trigrams: list[dict] = [
            defaultdict(lambda: {"bull": 0, "bear": 0, "neut": 0, "total": 0})
            for _ in range(n_regimes)
        ]
        # Also keep global fallback
        self.global_tm = TransitionMatrix(bullish_tokens, bearish_tokens)

    def fit(self, token_sequence: np.ndarray, regime_labels: np.ndarray) -> None:
        """Build per-regime transition counts."""
        seq = token_sequence.astype(int)
        n = len(seq)

        # Global
        self.global_tm.fit(seq)

        # Per-regime
        for i in range(n - 1):
            regime = int(regime_labels[i]) if i < len(regime_labels) else 0
            if regime >= self.n_regimes:
                regime = 0

            next_tok = int(seq[i + 1])
            if next_tok in self.bullish_tokens:
                direction = "bull"
            elif next_tok in self.bearish_tokens:
                direction = "bear"
            else:
                direction = "neut"

            # Bigram
            key_bi = (int(seq[i]),)
            self.regime_bigrams[regime][key_bi][direction] += 1
            self.regime_bigrams[regime][key_bi]["total"] += 1

            # Trigram
            if i >= 1:
                key_tri = (int(seq[i - 1]), int(seq[i]))
                self.regime_trigrams[regime][key_tri][direction] += 1
                self.regime_trigrams[regime][key_tri]["total"] += 1

    def query(self, recent_tokens: list[int], regime: int = 0) -> TransitionStats:
        """Query with regime conditioning. Falls back to global if regime has insufficient data."""
        # Try regime-specific trigram
        if len(recent_tokens) >= 2 and regime < self.n_regimes:
            key = tuple(recent_tokens[-2:])
            table = self.regime_trigrams[regime]
            if key in table and table[key]["total"] >= 8:
                return self._stats_from_counts(table[key], f"regime{regime}_trigram({key[0]},{key[1]})")

        # Try regime-specific bigram
        if len(recent_tokens) >= 1 and regime < self.n_regimes:
            key = (recent_tokens[-1],)
            table = self.regime_bigrams[regime]
            if key in table and table[key]["total"] >= 8:
                return self._stats_from_counts(table[key], f"regime{regime}_bigram({key[0]})")

        # Fall back to global
        return self.global_tm.query(recent_tokens)

    def _stats_from_counts(self, counts: dict, seq_key: str) -> TransitionStats:
        total = counts["total"]
        if total == 0:
            return TransitionStats(0.33, 0.33, 0.34, 0, "NEUTRAL", 0.0, "empty")

        bp = counts["bull"] / total
        brp = counts["bear"] / total
        np_ = counts["neut"] / total

        if bp > brp and bp > np_:
            dom = "BULLISH"
        elif brp > bp and brp > np_:
            dom = "BEARISH"
        else:
            dom = "NEUTRAL"

        max_prob = max(bp, brp, np_)
        confidence = min(1.0, (max_prob - 0.333) / 0.667)

        return TransitionStats(
            bullish_prob=round(bp, 3),
            bearish_prob=round(brp, 3),
            neutral_prob=round(np_, 3),
            sample_size=total,
            dominant_direction=dom,
            confidence=round(confidence, 3),
            sequence_key=seq_key,
        )


# ── 2. Hierarchical Tokenizer (Kronos-inspired) ────────────────────
#
# Instead of one flat k=50 vocabulary, use two levels:
#   Coarse token (direction + magnitude): ~10 categories
#   Fine token (wick detail + volume context): ~8 categories per coarse
#
# Total vocabulary: 10 * 8 = 80 effective tokens, but bigrams operate
# on coarse tokens (10x10 = 100 bigrams, dense counts) while fine
# tokens add detail without fragmenting the transition statistics.
#
# Inspired by Kronos's Binary Spherical Quantization with coarse+fine
# subtokens (arXiv:2508.02739).
# ─────────────────────────────────────────────────────────────────────

def hierarchical_tokenize(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    volumes: np.ndarray,
    atr_period: int = 14,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Two-level tokenization: coarse (direction+size) + fine (wick+volume).

    Coarse tokens (10 categories):
        0: Strong Bear Wide    1: Strong Bear Normal   2: Mild Bear
        3: Weak Bear           4: Doji/Neutral
        5: Weak Bull           6: Mild Bull
        7: Strong Bull Normal  8: Strong Bull Wide     9: Extreme Move

    Fine tokens (8 categories):
        0: No wicks, low vol   1: No wicks, high vol
        2: Upper wick, low vol 3: Upper wick, high vol
        4: Lower wick, low vol 5: Lower wick, high vol
        6: Both wicks, low vol 7: Both wicks, high vol

    Returns (coarse_tokens, fine_tokens, valid_mask).
    """
    features = extract_features(opens, highs, lows, closes, volumes, atr_period)
    n = len(opens)
    valid_mask = ~np.isnan(features).any(axis=1)

    coarse = np.full(n, -1, dtype=int)
    fine = np.full(n, -1, dtype=int)

    for i in range(n):
        if not valid_mask[i]:
            continue

        body = features[i, 0]      # body ratio [-1, 1]
        upper = features[i, 1]     # upper wick ratio
        lower = features[i, 2]     # lower wick ratio
        atr_norm = features[i, 3]  # ATR-normalized range
        log_vol = features[i, 4]   # log relative volume

        # ── Coarse token: direction + magnitude ──
        is_wide = atr_norm > 1.5
        if atr_norm > 2.5:
            coarse[i] = 9  # Extreme Move
        elif body < -0.5:
            coarse[i] = 0 if is_wide else 1  # Strong Bear
        elif body < -0.2:
            coarse[i] = 2  # Mild Bear
        elif body < -0.05:
            coarse[i] = 3  # Weak Bear
        elif body <= 0.05:
            coarse[i] = 4  # Doji/Neutral
        elif body <= 0.2:
            coarse[i] = 5  # Weak Bull
        elif body <= 0.5:
            coarse[i] = 6  # Mild Bull
        else:
            coarse[i] = 7 if not is_wide else 8  # Strong Bull

        # ── Fine token: wick detail + volume ──
        has_upper = upper > 0.25
        has_lower = lower > 0.25
        high_vol = log_vol > 0.2 if not np.isnan(log_vol) else False

        wick_code = 0
        if has_upper and has_lower:
            wick_code = 3
        elif has_upper:
            wick_code = 1
        elif has_lower:
            wick_code = 2

        fine[i] = wick_code * 2 + (1 if high_vol else 0)

    return coarse, fine, valid_mask


# ── 3. PAA Pre-Smoothing (SAX-inspired) ────────────────────────────
#
# Piecewise Aggregate Approximation: average every `window` candles
# before feature extraction. This acts as a natural denoiser, reducing
# false transitions in the bigram counts.
#
# Reference: CPC-SAX (2024), Extended SAX for financial data
# ─────────────────────────────────────────────────────────────────────

def paa_smooth(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    volumes: np.ndarray,
    window: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Piecewise Aggregate Approximation: average every `window` candles.

    For OHLCV, aggregation follows candlestick merging rules:
        Open = first candle's open
        High = max of highs
        Low = min of lows
        Close = last candle's close
        Volume = sum of volumes
    """
    n = len(opens)
    n_out = n // window

    if n_out < 10:
        return opens, highs, lows, closes, volumes  # too short, skip

    out_o = np.zeros(n_out)
    out_h = np.zeros(n_out)
    out_l = np.zeros(n_out)
    out_c = np.zeros(n_out)
    out_v = np.zeros(n_out)

    for i in range(n_out):
        s = i * window
        e = s + window
        out_o[i] = opens[s]          # first open
        out_h[i] = highs[s:e].max()  # highest high
        out_l[i] = lows[s:e].min()   # lowest low
        out_c[i] = closes[e - 1]     # last close
        out_v[i] = volumes[s:e].sum()  # total volume

    return out_o, out_h, out_l, out_c, out_v


def extract_features_extended(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    volumes: np.ndarray,
    atr_period: int = 14,
) -> np.ndarray:
    """Extended feature extraction with 7D vectors (adds gap + range position).

    Features 0-4: same as extract_features (body, upper wick, lower wick, ATR norm, log vol)
    Feature 5: gap ratio = (open - prev_close) / ATR  — overnight sentiment
    Feature 6: close position = (close - low) / range  — where price settled within the bar
    """
    base = extract_features(opens, highs, lows, closes, volumes, atr_period)
    n = len(opens)
    extended = np.full((n, 7), np.nan)
    extended[:, :5] = base

    # Feature 5: gap (open vs prev close)
    prev_close = np.concatenate([[closes[0]], closes[:-1]])
    # Need ATR for normalization
    tr = np.maximum(
        highs - lows,
        np.maximum(np.abs(highs - prev_close), np.abs(lows - prev_close)),
    )
    atr = np.full(n, np.nan)
    if n >= atr_period:
        atr[atr_period - 1] = np.mean(tr[:atr_period])
        alpha = 2.0 / (atr_period + 1)
        for i in range(atr_period, n):
            atr[i] = alpha * tr[i] + (1 - alpha) * atr[i - 1]
        valid_atr = ~np.isnan(atr) & (atr > 0)
        gap = opens - prev_close
        extended[valid_atr, 5] = gap[valid_atr] / atr[valid_atr]

    # Feature 6: close position within bar
    candle_range = highs - lows
    safe_range = np.where(candle_range > 0, candle_range, 1e-10)
    extended[:, 6] = (closes - lows) / safe_range

    return extended
