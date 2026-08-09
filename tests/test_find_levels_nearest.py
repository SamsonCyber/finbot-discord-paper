"""Nearest-first support/resistance — no range-extreme false 'nearest'."""

from __future__ import annotations

import numpy as np

from src.analysis.toolkit import _find_levels, normalize_sr_levels, rank_levels_nearest


def test_resistance_is_nearest_above_not_window_high():
    # Stair of swing highs: 60, 70, 90, 120 with current at 58
    highs = np.array(
        [50, 55, 60, 58, 55, 62, 70, 65, 60, 75, 90, 80, 70, 100, 120, 110, 58],
        dtype=float,
    )
    levels = _find_levels(highs, kind="resistance", current=58.0, n_levels=3)
    assert levels, "expected at least one resistance"
    assert levels[0] < 80, f"nearest resistance should be local, got {levels}"
    assert levels[0] > 58, f"resistance must be above price, got {levels[0]}"
    # Sorted nearest-first
    assert levels == sorted(levels)
    # Must not lead with the range extreme when closer swings exist
    assert levels[0] != 120.0


def test_support_is_nearest_below_not_window_low():
    lows = np.array(
        [40, 45, 50, 48, 52, 55, 53, 56, 54, 58, 57, 59],
        dtype=float,
    )
    levels = _find_levels(lows, kind="support", current=58.0, n_levels=3)
    assert levels, "expected support"
    assert levels[0] < 58.0
    # Nearest first = highest among supports below price
    assert levels == sorted(levels, reverse=True)
    # Should prefer recent structure near 50s over the absolute floor
    assert levels[0] > 45.0


def test_no_opposite_side_levels():
    prices = np.array([10, 12, 11, 13, 12, 14, 13, 15, 14, 16], dtype=float)
    supports = _find_levels(prices, kind="support", current=14.0)
    resists = _find_levels(prices, kind="resistance", current=14.0)
    assert all(s < 14.0 for s in supports)
    assert all(r > 14.0 for r in resists)


def test_prefers_local_band_over_far_extreme():
    # Many local highs near 65-75, one spike at 130
    highs = []
    for base in (65, 70, 72, 68, 74):
        highs.extend([60, base, 61])
    highs.extend([80, 130, 90, 58])
    levels = _find_levels(np.array(highs, dtype=float), kind="resistance", current=58.0)
    assert levels[0] < 90, f"local band should win over 130, got {levels}"


def test_far_level_only_when_nothing_nearer():
    # Only extremes exist above price
    highs = np.array([50, 55, 58, 56, 100, 95, 110, 105, 58], dtype=float)
    levels = _find_levels(
        highs,
        kind="resistance",
        current=58.0,
        prefer_within_pct=0.20,  # 20% band ends at ~70; only far remains
        hard_max_pct=0.50,
        n_levels=2,
    )
    # Still returns nearest available above (even if far)
    assert levels
    assert levels[0] > 58.0
    assert levels == sorted(levels)


def test_normalize_sr_levels_all_tickers_shape():
    # Deliberately unsorted range extremes as if from old math
    s, r = normalize_sr_levels(
        [36.08, 53.33, 55.0, 90.0],
        [133.86, 118.74, 64.63, 74.61],
        58.29,
        n_levels=3,
    )
    assert s[0] == 55.0
    assert all(x < 58.29 for x in s)
    assert r[0] == 64.63
    assert all(x > 58.29 for x in r)
    assert r[0] < 100  # not the 118 peak first


def test_rank_levels_nearest_public():
    out = rank_levels_nearest(
        [133.86, 64.63, 118.74, 74.61],
        current=58.0,
        side="resistance",
        n_levels=3,
    )
    assert out[0] == 64.63
