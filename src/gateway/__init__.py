"""agent gateway - Hermes-inspired inbound control plane.

Discord WebSocket events only. No polling. No Grok until authorized turn.
"""

from .events import MessageEvent, PipelineResult
from .metrics import Metrics
from .pipeline import InboundPipeline

__all__ = ["InboundPipeline", "MessageEvent", "Metrics", "PipelineResult"]
