"""Pure-layer test: compute_correlation_matrix_from_prices must be I/O-free
and produce deterministic output from in-memory price data."""
from __future__ import annotations

import numpy as np

from src.models.correlation_engine import compute_correlation_matrix_from_prices


def _mk(n: int, base: float, drift: float, seed: int) -> tuple[list[float], list[str]]:
    rng = np.random.default_rng(seed)
    closes = [base]
    for _ in range(n - 1):
        closes.append(closes[-1] * (1 + drift + rng.normal(0, 0.01)))
    dates = [f"2026-{i % 12 + 1:02d}-{i % 28 + 1:02d}" for i in range(n)]
    return closes, dates


def test_pure_no_io():
    a = _mk(60, 100.0, 0.001, 1)
    b = _mk(60, 50.0, 0.002, 2)
    c = _mk(60, 200.0, -0.001, 3)
    res = compute_correlation_matrix_from_prices({"AAPL": a, "MSFT": b, "NVDA": c})
    assert res["symbols"] == ["AAPL", "MSFT", "NVDA"]
    assert res["days"] == 60
    assert "matrix" in res and "regime" in res and "pairs" in res
    assert res["method"] == "ewm"
    assert all(-1.0 <= v <= 1.0 for row in res["matrix"].values() for v in row.values())


def test_requires_two_valid():
    try:
        compute_correlation_matrix_from_prices({"ONLY": _mk(60, 10, 0, 1)})
        raise AssertionError("should have raised")
    except ValueError as e:
        assert "2 symbols" in str(e)


def test_deterministic():
    a1 = compute_correlation_matrix_from_prices({"A": _mk(60, 100, 0.01, 5), "B": _mk(60, 90, 0.01, 6)})
    a2 = compute_correlation_matrix_from_prices({"A": _mk(60, 100, 0.01, 5), "B": _mk(60, 90, 0.01, 6)})
    assert a1 == a2
