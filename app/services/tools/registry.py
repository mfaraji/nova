# app/services/tools/registry.py
from __future__ import annotations

from typing import Callable, Dict, List, Tuple

from langchain_core.tools import BaseTool
from app.config import settings
from app.logging import get_logger
from .metadata import ToolMetadata
from .source_protocol import SourceHandle

from .jira_tools import get_jira_read_entries, get_jira_write_entries
from .memory_tools import get_memory_entries                        
from .confluence_tools import get_confluence_entries                        
from .google_tools import get_google_entries
from .date_tools import get_date_entries                                

logger = get_logger(__name__)

ToolFactory = Callable[[], BaseTool]
ToolEntry = Tuple[ToolFactory, ToolMetadata]
SourceFactory = Callable[[], SourceHandle]


class ToolRegistry:
    """Registry to retrieve tools by capability or agent name, with lazy instantiation and metadata."""

    def __init__(self) -> None:
        self._cache: Dict[str, List[BaseTool]] = {}
        self._entries: Dict[str, List[ToolEntry]] = {}
        self._source_factories: List[SourceFactory] = []
        self._build_entries()
        self._register_default_sources()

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

        # Date utilities (always available)
        general.extend(get_date_entries())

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

    def get_tools_for_capability(self, capability: str) -> List[BaseTool]:
        """Simplified interface for ReAct supervisor - returns tools for a capability."""
        return self.get_tools(capability, include_writes=True)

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

    def _register_default_sources(self) -> None:
        """Register default knowledge sources based on enabled integrations."""
        # Only register sources that are enabled in settings
        if getattr(settings, "jira_enabled", False):
            try:
                from app.services.integrations.jira_source import JiraSource
                self._source_factories.append(lambda: JiraSource())
                logger.debug("Registered Jira source")
            except ImportError:
                logger.warning("Jira source not available")
        
        if getattr(settings, "confluence_enabled", False):
            try:
                from app.services.integrations.confluence_source import ConfluenceSource
                self._source_factories.append(lambda: ConfluenceSource())
                logger.debug("Registered Confluence source")
            except ImportError:
                logger.warning("Confluence source not available")
        
        if getattr(settings, "google_enabled", False):
            try:
                from app.services.integrations.google_source import GoogleSource
                self._source_factories.append(lambda: GoogleSource())
                logger.debug("Registered Google Drive source")
            except ImportError:
                logger.warning("Google Drive source not available")
        
        logger.info(f"Registered {len(self._source_factories)} knowledge sources")

    def get_sources(self, capability: str = "search") -> List[SourceHandle]:
        """
        Get all registered knowledge sources with the specified capability.
        
        Args:
            capability: Required capability (e.g., "search", "get")
            
        Returns:
            List of source handles that support the capability
        """
        handles = []
        for factory in self._source_factories:
            try:
                handle = factory()
                if capability in handle.spec().capabilities:
                    handles.append(handle)
            except Exception as e:
                logger.warning(f"Failed to create source handle: {e}")
        
        logger.debug(f"Found {len(handles)} sources with capability '{capability}'")
        return handles

    def register_source(self, factory: SourceFactory) -> None:
        """Register a new knowledge source factory."""
        self._source_factories.append(factory)
        logger.info("Registered new knowledge source")

    # Optional: refresh if settings changed at runtime
    def refresh(self) -> None:
        self._cache.clear()
        self._entries.clear()
        self._source_factories.clear()
        self._build_entries()
        self._register_default_sources()


# Global instance for reuse across the application
tool_registry = ToolRegistry()