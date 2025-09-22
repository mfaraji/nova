# app/services/tools/registry.py
from __future__ import annotations

from typing import Callable, Dict, List, Tuple

from langchain_core.tools import BaseTool
from app.config import settings
from app.logging import get_logger
from .metadata import ToolMetadata

from .jira_tools import get_jira_read_entries, get_jira_write_entries
from .memory_tools import get_memory_entries                        
from .confluence_tools import get_confluence_entries                        
from .google_tools import get_google_entries                                
from .linearb_tools import get_linearb_entries                              

logger = get_logger(__name__)

ToolFactory = Callable[[], BaseTool]
ToolEntry = Tuple[ToolFactory, ToolMetadata]


class ToolRegistry:
    """Registry to retrieve tools by capability or agent name, with lazy instantiation and metadata."""

    def __init__(self) -> None:
        self._cache: Dict[str, List[BaseTool]] = {}
        self._entries: Dict[str, List[ToolEntry]] = {}
        self._build_entries()

    # ---- internal helpers --------------------------------------------------

    def _extend_if(self, cond: bool, dst: List[ToolEntry], src: List[ToolEntry]) -> None:
        if cond and src:
            dst.extend(src)

    def _build_entries(self) -> None:
        """Compose capability buckets from enabled integrations."""
        retrieval: List[ToolEntry] = []
        general: List[ToolEntry] = []
        jira_bucket: List[ToolEntry] = []
        metrics: List[ToolEntry] = []
        memory: List[ToolEntry] = []

        # Memory (always available if your app has it)
        memory.extend(get_memory_entries())

        # Confluence / Drive as retrieval
        self._extend_if(getattr(settings, "confluence_enabled", False), retrieval, get_confluence_entries())
        self._extend_if(getattr(settings, "google_enabled", False), retrieval, get_google_entries())

        # Jira read+write split
        if getattr(settings, "jira_enabled", False):
            jira_reads = get_jira_read_entries()
            jira_writes = get_jira_write_entries()
            jira_bucket.extend(jira_reads + jira_writes)     # full set for 'jira' capability
            retrieval.extend(jira_reads)                      # only reads belong to generic 'retrieval'
            general.extend(jira_reads)                        # reads are safe in general surface
            # (Optionally) also include writes in general if your policy allows:
            # general.extend(jira_writes)

        # LinearB metrics
        self._extend_if(getattr(settings, "linearb_enabled", False), metrics, get_linearb_entries())

        # General bucket also contains common retrieval + memory
        general.extend(retrieval)
        general.extend(memory)

        # Persist capability maps
        self._entries["retrieval"] = retrieval + memory
        self._entries["jira"] = jira_bucket
        self._entries["metrics"] = metrics
        self._entries["memory"] = memory
        self._entries["general"] = general

        logger.info(
            "ToolRegistry built: retrieval=%d jira=%d metrics=%d memory=%d general=%d",
            len(self._entries["retrieval"]),
            len(self._entries["jira"]),
            len(self._entries["metrics"]),
            len(self._entries["memory"]),
            len(self._entries["general"]),
        )

    # ---- public API --------------------------------------------------------

    def get_tools(self, capability: str, *, include_writes: bool = True) -> List[BaseTool]:
        """Instantiate and cache tools for a capability. Optionally filter out writes."""
        key = f"capability:{capability}:writes={include_writes}"
        if key in self._cache:
            return self._cache[key]

        entries = self._entries.get(capability, [])
        if not include_writes:
            entries = [e for e in entries if e[1].get("read_write", "read") == "read"]

        tools = [factory() for factory, _ in entries]
        self._cache[key] = tools
        return tools

    def get_tools_with_meta(self, capability: str, *, include_writes: bool = True) -> List[Tuple[BaseTool, ToolMetadata]]:
        """Instantiate tools and return alongside their metadata (for routers/telemetry)."""
        entries = self._entries.get(capability, [])
        if not include_writes:
            entries = [e for e in entries if e[1].get("read_write", "read") == "read"]

        tools = [factory() for factory, _ in entries]
        metas = [meta for _, meta in entries]
        return list(zip(tools, metas))

    def get_agent_tools(self, agent_name: str) -> List[BaseTool]:
        """Map agent → capability and filter writes conservatively."""
        # Default capability mapping
        mapping = {
            "retrieval_agent": ("retrieval", False),  # read-only
            "react_agent": ("general", True),         # can include writes if your policy allows
            "grooming_agent": ("jira", False),
            "standup_agent": ("jira", False),
            "project_review_agent": ("jira", False),
            "memory_agent": ("memory", True),
        }
        capability, include_writes = mapping.get(agent_name, ("general", False))
        return self.get_tools(capability, include_writes=include_writes)

    # Optional: refresh if settings changed at runtime
    def refresh(self) -> None:
        self._cache.clear()
        self._entries.clear()
        self._build_entries()


# Global instance for reuse across the application
tool_registry = ToolRegistry()