"""Agent registry that composes per-agent LLMs and tools."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool

from app.logging import get_logger
from app.services.llm_service import llm_service
from app.config import settings
from app.services.tools.registry import ToolRegistry

logger = get_logger(__name__)


@dataclass
class MiniAgent:
    name: str
    llm: BaseChatModel
    tools: List[BaseTool]


class AgentRegistry:
    def __init__(self, tool_registry: ToolRegistry | None = None) -> None:
        self.tool_registry = tool_registry or ToolRegistry()
        self._cache: Dict[str, MiniAgent] = {}

    def get(self, agent_name: str) -> MiniAgent:
        if agent_name in self._cache:
            return self._cache[agent_name]

        # Resolve per-agent LLM from configured provider/model
        llm = llm_service.get_agent_llm(agent_name.replace("_agent", ""))

        # Resolve tools via ToolRegistry
        tools = self.tool_registry.get_agent_tools(agent_name)

        mini = MiniAgent(name=agent_name, llm=llm, tools=tools)
        self._cache[agent_name] = mini
        logger.debug(f"Created MiniAgent for {agent_name} with {len(tools)} tools")
        return mini
