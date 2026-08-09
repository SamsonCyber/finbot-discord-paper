"""
TimesFM Signal — Google's time series foundation model as a directional signal.

Feeds daily close prices to TimesFM 2.5 (200M params), gets a point forecast
and quantile bands for the specified horizon. Returns:
  - direction: +1 (predicted up) / -1 (predicted down)
  - magnitude: predicted return (can be used for conviction weighting)
  - confidence: derived from quantile spread (narrow = high confidence)

Runs on CPU, ~1s per forecast. Supports batching for walk-forward efficiency.
"""

from __future__ import annotations

import logging
import numpy as np
from typing import Optional

log = logging.getLogger(__name__)

# Lazy-loaded singleton to avoid slow import on module load
_model = None
_compiled = False


def _get_model():
    """Lazy-load TimesFM model on first use."""
    global _model, _compiled
    if _model is not None:
        return _model

    import torch
    import timesfm

    torch.set_float32_matmul_precision("high")
    log.info("Loading TimesFM 2.5 200M...")
    _model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
        "google/timesfm-2.5-200m-pytorch"
    )
    _model.compile(timesfm.ForecastConfig(
        max_context=1024,
        max_horizon=256,
        normalize_inputs=True,
        use_continuous_quantile_head=True,
        force_flip_invariance=True,
        fix_quantile_crossing=True,
    ))
    _compiled = True
    log.info("TimesFM loaded and compiled.")
    return _model


def forecast_direction(
    closes: np.ndarray,
    horizon: int = 10,
    context_len: int = 200,
) -> dict:
    """
    Predict direction and magnitude for a single price series.

    Args:
        closes: Array of daily close prices (most recent last).
        horizon: Number of bars to forecast ahead.
        context_len: How many recent bars to feed as context.

    Returns dict with:
        direction: +1 or -1
        predicted_return: float (e.g., +0.032 = +3.2%)
        confidence: 0.0-1.0 (derived from quantile spread)
        q10_return: 10th percentile return
        q90_return: 90th percentile return
        point_forecast: array of predicted prices
    """
    model = _get_model()

    # Trim to context_len
    context = closes[-context_len:].astype(float)
    last_price = context[-1]

    point, quantile = model.forecast(horizon=horizon, inputs=[context])

    # Point forecast at the horizon endpoint
    predicted_price = float(point[0][-1])
    predicted_return = (predicted_price - last_price) / last_price

    # Quantile bands at horizon endpoint
    # quantile shape: (1, horizon, num_quantiles)
    # quantiles are typically [0.1, 0.2, ..., 0.9]
    q_at_horizon = quantile[0][-1]  # shape: (num_quantiles,)
    q10_price = float(q_at_horizon[0])   # 10th percentile
    q90_price = float(q_at_horizon[-1])  # 90th percentile
    q10_return = (q10_price - last_price) / last_price
    q90_return = (q90_price - last_price) / last_price

    # Direction
    direction = 1 if predicted_return > 0 else -1

    # Confidence from quantile spread:
    # If both q10 and q90 agree on direction, high confidence.
    # If they straddle zero, low confidence.
    spread = q90_return - q10_return
    if spread < 1e-6:
        confidence = 0.5
    else:
        # How far is the point forecast from zero relative to the spread?
        # confidence = 1.0 means point forecast is at the edge of the band
        confidence = min(1.0, abs(predicted_return) / (spread / 2))

    return {
        "direction": direction,
        "predicted_return": predicted_return,
        "confidence": confidence,
        "q10_return": q10_return,
        "q90_return": q90_return,
        "point_forecast": point[0].tolist(),
    }


def forecast_batch(
    price_series_list: list[np.ndarray],
    horizon: int = 10,
    context_len: int = 200,
) -> list[dict]:
    """
    Batch forecast for multiple price series (much faster than looping).

    Args:
        price_series_list: List of close price arrays.
        horizon: Bars ahead to forecast.
        context_len: Context window per series.

    Returns list of dicts (same format as forecast_direction).
    """
    model = _get_model()

    contexts = [s[-context_len:].astype(float) for s in price_series_list]
    point, quantile = model.forecast(horizon=horizon, inputs=contexts)

    results = []
    for i, context in enumerate(contexts):
        last_price = context[-1]
        predicted_price = float(point[i][-1])
        predicted_return = (predicted_price - last_price) / last_price

        q_at_horizon = quantile[i][-1]
        q10_price = float(q_at_horizon[0])
        q90_price = float(q_at_horizon[-1])
        q10_return = (q10_price - last_price) / last_price
        q90_return = (q90_price - last_price) / last_price

        direction = 1 if predicted_return > 0 else -1
        spread = q90_return - q10_return
        if spread < 1e-6:
            confidence = 0.5
        else:
            confidence = min(1.0, abs(predicted_return) / (spread / 2))

        results.append({
            "direction": direction,
            "predicted_return": predicted_return,
            "confidence": confidence,
            "q10_return": q10_return,
            "q90_return": q90_return,
            "point_forecast": point[i].tolist(),
        })

    return results


def compute_signal_array(
    closes: np.ndarray,
    horizon: int = 10,
    context_len: int = 200,
    step: int = 1,
) -> np.ndarray:
    """
    Compute TimesFM directional signal for every bar in a price series.

    For walk-forward backtesting: at each bar i (where i >= context_len),
    forecast horizon bars ahead and record the predicted direction * confidence.

    Args:
        closes: Full price series.
        horizon: Forecast horizon in bars.
        context_len: Context window.
        step: Compute signal every N bars (1 = every bar, 5 = every 5th).

    Returns:
        signal: Array of length len(closes), where signal[i] is the
                predicted direction at bar i (-1 to +1, 0 where not computed).
    """
    model = _get_model()
    n = len(closes)
    signal = np.zeros(n)

    if n < context_len + horizon:
        return signal

    # Collect all contexts for batch inference
    indices = list(range(context_len, n - horizon, step))
    if not indices:
        return signal

    contexts = [closes[i - context_len:i].astype(float) for i in indices]

    # Batch forecast
    point, quantile = model.forecast(horizon=horizon, inputs=contexts)

    for batch_idx, i in enumerate(indices):
        last_price = contexts[batch_idx][-1]
        predicted_price = float(point[batch_idx][-1])
        predicted_return = (predicted_price - last_price) / last_price

        q_at_horizon = quantile[batch_idx][-1]
        q10_return = (float(q_at_horizon[0]) - last_price) / last_price
        q90_return = (float(q_at_horizon[-1]) - last_price) / last_price

        spread = q90_return - q10_return
        if spread < 1e-6:
            confidence = 0.5
        else:
            confidence = min(1.0, abs(predicted_return) / (spread / 2))

        # Signal = direction * confidence (range: -1 to +1)
        direction = 1.0 if predicted_return > 0 else -1.0
        signal[i] = direction * confidence

    return signal
