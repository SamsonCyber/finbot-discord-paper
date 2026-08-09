"""Guard: matplotlib chart path requires src.models.series_math."""

from __future__ import annotations

import numpy as np


def test_series_math_importable_and_rsi():
    from src.models.series_math import ema, rs_ratio, rsi_series

    closes = np.linspace(10.0, 20.0, 40)
    out = rsi_series(closes, period=14)
    assert out.shape == closes.shape
    assert 0.0 <= float(out[-1]) <= 100.0
    e = ema(closes, 5)
    assert e.shape == closes.shape
    r = rs_ratio([1.0, 2.0], [0.0, 1.0])
    assert float(r[0]) == 100.0
    assert abs(float(r[1]) - 2.0) < 1e-9


def test_chart_image_rsi_imports_series_math():
    """chart_image must resolve series_math (CT regression: missing module → empty PNG)."""
    from src.analysis import chart_image

    assert hasattr(chart_image, "_rsi") or hasattr(chart_image, "render_simple_chart")
    # Force the import path chart_image uses
    from src.models.series_math import rsi_series as shared

    closes = np.array([1.0, 1.1, 1.05, 1.2, 1.15, 1.3] * 5, dtype=float)
    a = shared(closes, 5)
    assert len(a) == len(closes)
