"""
agent research agent - Grok-backed stock DM chatbot.

Public surface:
    ResearchAgent - multi-turn tool-using agent
    GrokClient - xAI SuperGrok OAuth / API client
    ToolRegistry - Raven stock research tools
"""

from .grok_client import GrokClient
from .loop import ResearchAgent
from .tools import ToolRegistry

try:
    from .factory import REQUIRED_SKILL_TOOLS, build_research_agent
except Exception:  # pragma: no cover
    build_research_agent = None  # type: ignore
    REQUIRED_SKILL_TOOLS = ()  # type: ignore

__all__ = [
    "REQUIRED_SKILL_TOOLS",
    "GrokClient",
    "ResearchAgent",
    "ToolRegistry",
    "build_research_agent",
]
