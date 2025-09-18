"""Centralized tool registry for capability-based selection.

This registry composes LangChain tools based on enabled integrations
and provides a stable place to fetch tools for agents or capabilities.
"""

from __future__ import annotations

from typing import Dict, List

from langchain_core.tools import BaseTool

from app.config import settings
from app.logging import get_logger
from . import (
    get_jira_tools,
    get_confluence_tools,
    get_google_tools,
    get_linearb_tools,
)

logger = get_logger(__name__)


class ToolRegistry:
    """Registry to retrieve tools by capability or agent name."""

    def __init__(self) -> None:
        self._cache: Dict[str, List[BaseTool]] = {}

    def get_tools(self, capability: str) -> List[BaseTool]:
        """Return tools for a capability (e.g., 'retrieval', 'jira', 'general')."""
        key = f"capability:{capability}"
        if key in self._cache:
            return self._cache[key]

        tools: List[BaseTool] = []

        if capability == "retrieval":
            tools.extend(get_confluence_tools())
            tools.extend(get_google_tools())
        elif capability == "jira":
            tools.extend(get_jira_tools())
        elif capability == "metrics":
            tools.extend(get_linearb_tools())
        elif capability == "general":
            # General read/search surface
            tools.extend(get_confluence_tools())
            tools.extend(get_google_tools())
            tools.extend(get_jira_tools())
            tools.extend(get_linearb_tools())
        else:
            logger.debug(f"Unknown capability '{capability}', returning empty list")

        self._cache[key] = tools
        return tools

    def get_agent_tools(self, agent_name: str) -> List[BaseTool]:
        """Return tools for a specific agent by name.

        Agent names follow our conventions: 'retrieval_agent', 'react_agent',
        'grooming_agent', 'standup_agent', 'project_review_agent', etc.
        """
        key = f"agent:{agent_name}"
        if key in self._cache:
            return self._cache[key]

        tools: List[BaseTool] = []

        if agent_name == "retrieval_agent":
            tools = self.get_tools("retrieval")
        elif agent_name == "react_agent":
            tools = self.get_tools("general")
        elif agent_name in ("grooming_agent", "standup_agent", "project_review_agent"):
            tools = self.get_tools("jira")
        elif agent_name == "memory_agent":
            tools = []  # Memory currently doesn't invoke external tools
        else:
            logger.debug(f"No specific tools for agent '{agent_name}', returning empty list")

        self._cache[key] = tools
        return tools
