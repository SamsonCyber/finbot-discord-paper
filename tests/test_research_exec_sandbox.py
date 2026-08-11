"""Research exec sandbox lived with quarantined backtesting.

Skip entire module: agent0_research is under legacy/backtesting.
"""
import pytest

pytest.skip(
    "src.backtesting quarantined to legacy/; research-exec tests not on agent surface",
    allow_module_level=True,
)
