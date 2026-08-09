"""Tool registry package (split from tools.py monolith).

Public API preserved:
  from src.agent.tools import ToolRegistry, _truncate, _wrap, _err, _now_iso
"""

from __future__ import annotations

from .common import (
    _err,
    _now_iso,
    _scalar_excerpt,
    _slim_value_dict,
    _truncate,
    _truncate_deep_research_payload,
    _wrap,
)
from .registry import ToolRegistry

__all__ = [
    "ToolRegistry",
    "_err",
    "_now_iso",
    "_scalar_excerpt",
    "_slim_value_dict",
    "_truncate",
    "_truncate_deep_research_payload",
    "_wrap",
]
