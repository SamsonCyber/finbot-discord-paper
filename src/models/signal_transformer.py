"""
Transformer-based signal for the SignalScorer pipeline.

Loads a trained continuous transformer model and provides a directional
score (-1 to +1) from recent candle history. Integrates into the existing
SignalScorer.compute() flow alongside VPIN, momentum, etc.

The model runs inference on the last 64 bars of OHLCV data, outputting a
3-class probability (bearish/neutral/bullish). The score is:
    score = P(bull) - P(bear)    range [-1, +1]

Usage in engine.py:
    from src.models.signal_transformer import TransformerSignal
    tf_signal = TransformerSignal.load("data/token_models/continuous_best.pt")
    # On each tick:
    tf_signal.update(open, high, low, close, volume)
    reading = tf_signal.reading()  # float in [-1, +1]
    # Pass to scorer:
    metrics['transformer'] = reading
"""

from __future__ import annotations

import logging
from pathlib import Path
from collections import deque
from typing import Optional

import numpy as np

log = logging.getLogger("transformer-signal")

try:
    import torch
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

_MODEL_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "token_models"


class TransformerSignal:
    """Live signal provider wrapping a trained continuous transformer.

    Maintains a rolling window of OHLCV bars, extracts 7D features
    on each update, and runs inference to produce a directional score.
    """

    def __init__(self, model=None, context_len: int = 64,
                 feat_mean: np.ndarray = None, feat_std: np.ndarray = None,
                 horizon: int = 5, confidence_threshold: float = 0.0):
        self._model = model
        self._context_len = context_len
        self._horizon = horizon
        self._conf_threshold = confidence_threshold

        self._feat_mean = feat_mean
        self._feat_std = feat_std

        # Rolling OHLCV buffers
        buf_size = context_len + 60  # extra for ATR warmup
        self._opens = deque(maxlen=buf_size)
        self._highs = deque(maxlen=buf_size)
        self._lows = deque(maxlen=buf_size)
        self._closes = deque(maxlen=buf_size)
        self._volumes = deque(maxlen=buf_size)

        self._last_score = 0.0
        self._last_confidence = 0.0
        self._last_probs = [0.333, 0.334, 0.333]
        self._ready = False
        self._device = "cpu"

        if model is not None and HAS_TORCH:
            self._device = next(model.parameters()).device.type

    @classmethod
    def load(cls, path: str = None, horizon: int = 5,
             confidence_threshold: float = 0.0) -> "TransformerSignal":
        """Load a saved model + normalization stats."""
        if not HAS_TORCH:
            log.warning("PyTorch not available, transformer signal disabled")
            return cls()

        if path is None:
            path = _MODEL_DIR / "continuous_best.pt"
        path = Path(path)

        if not path.exists():
            log.warning(f"Model not found at {path}, transformer signal disabled")
            return cls()

        # weights_only=True blocks arbitrary pickle gadgets (nn.Module RCE).
        # Checkpoints must be state_dict + scalar metadata, not a full Module.
        try:
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        except Exception as e:
            log.error(
                "Refusing unsafe/incompatible transformer checkpoint at %s: %s: %s",
                path,
                type(e).__name__,
                e,
            )
            return cls()

        if not isinstance(checkpoint, dict):
            log.error("Transformer checkpoint is not a dict at %s — disabled", path)
            return cls()

        # Prefer explicit state_dict rebuild. Legacy full-model pickles are rejected
        # by weights_only and never reach here.
        state = checkpoint.get("model_state_dict") or checkpoint.get("state_dict")
        model = None
        if state is not None and isinstance(state, dict):
            try:
                from src.backtesting.continuous_transformer import ContinuousTransformer

                model = ContinuousTransformer(
                    n_features=int(checkpoint.get("n_features", 7)),
                    context_len=int(checkpoint.get("context_len", 64)),
                    n_layers=int(checkpoint.get("n_layers", 4)),
                    n_heads=int(checkpoint.get("n_heads", 4)),
                    d_model=int(checkpoint.get("d_model", 128)),
                    d_ff=int(checkpoint.get("d_ff", 512)),
                )
                model.load_state_dict(state)
            except Exception as e:
                log.error(
                    "Failed to rebuild transformer from state_dict: %s: %s",
                    type(e).__name__,
                    e,
                )
                return cls()
        else:
            log.error(
                "Checkpoint at %s has no model_state_dict/state_dict — "
                "full Module pickles are no longer loaded",
                path,
            )
            return cls()

        model.eval()

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = model.to(device)

        return cls(
            model=model,
            context_len=checkpoint.get("context_len", 64),
            feat_mean=np.array(checkpoint.get("feat_mean", np.zeros(7))),
            feat_std=np.array(checkpoint.get("feat_std", np.ones(7))),
            horizon=horizon,
            confidence_threshold=confidence_threshold,
        )

    def update(self, open_: float, high: float, low: float, close: float, volume: float):
        """Feed one new bar. Call once per bar (not per tick)."""
        self._opens.append(open_)
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        self._volumes.append(volume)

        if len(self._closes) >= self._context_len + 20:  # need warmup for ATR
            self._ready = True
            self._run_inference()

    def _run_inference(self):
        """Extract features from buffer and run model."""
        if self._model is None or not HAS_TORCH:
            return

        from src.models.token_chart import extract_features_extended

        o = np.array(self._opens)
        h = np.array(self._highs)
        l = np.array(self._lows)
        c = np.array(self._closes)
        v = np.array(self._volumes)

        features = extract_features_extended(o, h, l, c, v)

        # Get valid (non-NaN) features
        valid_mask = ~np.any(np.isnan(features), axis=1)
        valid_feats = features[valid_mask]

        if len(valid_feats) < self._context_len:
            return

        # Normalize and take last context_len
        window = valid_feats[-self._context_len:]
        if self._feat_mean is not None:
            window = (window - self._feat_mean) / self._feat_std

        x = torch.tensor(window, dtype=torch.float32).unsqueeze(0)
        if self._device == "cuda":
            x = x.to("cuda")

        with torch.no_grad():
            output = self._model(x)

            # Handle both dict output (multi-horizon) and tensor output
            if isinstance(output, dict):
                key = f"h{self._horizon}"
                logits = output.get(key, list(output.values())[0])
            else:
                logits = output

            probs = F.softmax(logits, dim=-1).cpu().numpy()[0]

        # probs: [P(bear), P(neutral), P(bull)]
        self._last_probs = probs.tolist()

        p_bear, p_neutral, p_bull = probs
        raw_score = float(p_bull - p_bear)  # [-1, +1]
        confidence = float(max(probs) - 1/3)

        if confidence < self._conf_threshold:
            self._last_score = 0.0
        else:
            self._last_score = raw_score

        self._last_confidence = confidence

    def reading(self) -> float:
        """Current directional score in [-1, +1]. 0 = neutral/not ready."""
        return self._last_score

    @property
    def confidence(self) -> float:
        return self._last_confidence

    @property
    def probs(self) -> list:
        return self._last_probs

    @property
    def ready(self) -> bool:
        return self._ready

    def state_dict(self) -> dict:
        """For serialization / display."""
        return {
            "score": self._last_score,
            "confidence": self._last_confidence,
            "probs": {"bear": self._last_probs[0], "neutral": self._last_probs[1],
                      "bull": self._last_probs[2]},
            "ready": self._ready,
            "horizon": self._horizon,
            "bars_buffered": len(self._closes),
            "context_len": self._context_len,
        }


def save_for_integration(model, feat_mean, feat_std, context_len=64, path=None):
    """Save a trained model in the format TransformerSignal.load() expects."""
    if path is None:
        path = _MODEL_DIR / "continuous_best.pt"
    Path(path).parent.mkdir(parents=True, exist_ok=True)

    torch.save({
        "model": model,
        "context_len": context_len,
        "feat_mean": feat_mean.tolist() if hasattr(feat_mean, 'tolist') else feat_mean,
        "feat_std": feat_std.tolist() if hasattr(feat_std, 'tolist') else feat_std,
    }, path)
    log.info(f"Saved transformer signal model to {path}")
