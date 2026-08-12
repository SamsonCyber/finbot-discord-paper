"""Prod-path smoke: optional live TV host; always assert wiring when offline.

When RAVEN_PROD_TV=1 (or host is healthy), drives shipped _request_tv_chart_sync
and requires source=tv + real image bytes. Default CI: host-down is skip, not pass
with fake data.
"""

from __future__ import annotations

import os

import pytest

from src.analysis.chart_service import _request_tv_chart_sync, chart_service_health
from src.discord.config import _DEFAULT_TV_PRIMARY


def test_default_primary_points_at_desktop_tv():
    assert "192.168.1.247" in _DEFAULT_TV_PRIMARY
    assert _DEFAULT_TV_PRIMARY.rstrip("/").endswith(":8765")


def test_live_tv_request_returns_tv_source_or_skip():
    """Real entry point; skip only if host down and prod flag unset."""
    os.environ.setdefault("RAVEN_CHART_REMOTE", "1")
    os.environ.setdefault("RAVEN_CHART_SERVICE_URL", _DEFAULT_TV_PRIMARY)
    force = os.environ.get("RAVEN_PROD_TV", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )

    health = chart_service_health()
    if not health.get("ok"):
        if force:
            pytest.fail(f"RAVEN_PROD_TV=1 but host unhealthy: {health}")
        pytest.skip(f"TV host unavailable: {health.get('error') or health}")

    res = _request_tv_chart_sync("AAPL", "D", mode="snapshot")
    assert res.ok, res.error
    assert res.source == "tv", res
    assert res.bytes_ is not None and len(res.bytes_) >= 8_000
    assert res.source != "matplotlib"
    assert not getattr(res, "is_fallback", False)
