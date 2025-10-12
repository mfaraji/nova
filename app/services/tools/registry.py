from __future__ import annotations

import hashlib
import json
import random
from collections import deque, defaultdict
from datetime import datetime, timedelta
from typing import Callable, Dict, List, Optional, Tuple, Any
from uuid import UUID

from langchain_core.tools import BaseTool, StructuredTool
from langchain_core.pydantic_v1 import BaseModel, create_model

from app.config import settings
from app.logging import get_logger
from app.models import AsyncSessionLocal
from .metadata import ToolMetadata
from .source_protocol import SourceHandle

from .jira_tools import get_jira_read_entries, get_jira_write_entries
from .memory_tools import get_memory_entries
from .confluence_tools import get_confluence_entries
from .google_tools import get_google_entries
from .date_tools import get_date_entries

def get_retrieval_orchestration_entries() -> List[ToolEntry]:
    """Get retrieval orchestration tool entries."""
    def _get_plan_retrieval_tool():
        from .retrieval_planner import plan_retrieval_source
        return plan_retrieval_source
    
    def _get_enterprise_retrieval_tool():
        from .enterprise_retrieval import enterprise_retrieval
        return enterprise_retrieval
    
    return [
        (_get_plan_retrieval_tool, ToolMetadata(
            description="Search external knowledge sources like Confluence and Jira to answer questions about concepts, definitions, documentation, and company information",
            capability="retrieval",
            read_write="read",
            vendor="internal"
        )),
        (_get_enterprise_retrieval_tool, ToolMetadata(
            description="Find information across multiple sources including Confluence pages, Jira issues, and documentation to answer what, how, why questions",
            capability="retrieval", 
            read_write="read",
            vendor="internal"
        ))
    ]

logger = get_logger(__name__)

ToolFactory = Callable[[], BaseTool]
ToolEntry = Tuple[ToolFactory, ToolMetadata]
SourceFactory = Callable[[], SourceHandle]


class ToolSpec:
    """Compact tool specification for dynamic selection."""
    
    def __init__(
        self,
        name: str,
        description: str,
        signature_json: Dict[str, Any],
        sensitivity: str = "read",
        vendor: str = "internal",
        tool_factory: Optional[Callable[[], BaseTool]] = None,
        tool_id: Optional[UUID] = None
    ):
        self.name = name
        self.description = description
        self.signature_json = signature_json
        self.sensitivity = sensitivity
        self.vendor = vendor
        self.tool_factory = tool_factory
        self.tool_id = tool_id
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "name": self.name,
            "description": self.description,
            "signature_json": self.signature_json,
            "sensitivity": self.sensitivity,
            "vendor": self.vendor,
            "tool_id": str(self.tool_id) if self.tool_id else None
        }
    
    def get_args_summary(self) -> str:
        """Get a concise summary of required arguments for supervisor prompt."""
        if not self.signature_json or "properties" not in self.signature_json:
            return ""
        
        props = self.signature_json["properties"]
        required = set(self.signature_json.get("required", []))
        
        if not props:
            return ""
        
        # Summarize required args
        req_args = [name for name in props.keys() if name in required]
        opt_args = [name for name in props.keys() if name not in required]
        
        parts = []
        if req_args:
            parts.append(f"requires: {', '.join(req_args)}")
        if opt_args and len(opt_args) <= 3:  # Only show if few optional args
            parts.append(f"optional: {', '.join(opt_args)}")
        
        return f" ({'; '.join(parts)})" if parts else ""


class ToolQueryCache:
    """LRU cache for tool query results with TTL."""
    
    def __init__(self, max_size: int = 100, ttl_seconds: int = 300):
        self.max_size = max_size
        self.ttl_seconds = ttl_seconds
        self._cache: Dict[str, Tuple[List[ToolSpec], datetime]] = {}
        self._access_order: List[str] = []
    
    def _make_key(self, user_msg: str, required_caps: List[str], tenant: Optional[str], auth_scope: Optional[str]) -> str:
        """Create cache key from query parameters with robustness improvements."""
        from app.config import settings
        
        # Truncate message to reasonable length and hash
        msg_truncated = user_msg.encode('utf-8', errors='ignore')[:2048]
        msg_hash = hashlib.md5(msg_truncated).hexdigest()[:8]
        
        key_data = {
            "m": msg_hash,
            "caps": sorted(required_caps),
            "tenant": tenant,
            "auth": auth_scope,
            "model": getattr(settings, "model_name", "default")  # Different models may select differently
        }
        return json.dumps(key_data, sort_keys=True, ensure_ascii=True)
    
    def get(self, user_msg: str, required_caps: List[str], tenant: Optional[str], auth_scope: Optional[str]) -> Optional[List[ToolSpec]]:
        """Get cached tool specs if still valid."""
        key = self._make_key(user_msg, required_caps, tenant, auth_scope)
        
        if key in self._cache:
            specs, cached_at = self._cache[key]
            
            # Check if cache entry is still valid
            if datetime.utcnow() - cached_at < timedelta(seconds=self.ttl_seconds):
                # Update access order
                if key in self._access_order:
                    self._access_order.remove(key)
                self._access_order.append(key)
                return specs
            else:
                # Remove expired entry
                del self._cache[key]
                if key in self._access_order:
                    self._access_order.remove(key)
        
        return None
    
    def put(self, user_msg: str, required_caps: List[str], tenant: Optional[str], auth_scope: Optional[str], specs: List[ToolSpec]) -> None:
        """Cache tool specs with TTL."""
        key = self._make_key(user_msg, required_caps, tenant, auth_scope)
        
        # Remove oldest entries if cache is full
        while len(self._cache) >= self.max_size and self._access_order:
            oldest_key = self._access_order.pop(0)
            self._cache.pop(oldest_key, None)
        
        # Add new entry with TTL jitter (±10% to prevent thundering herd)
        now = datetime.utcnow()
        jitter_seconds = random.uniform(-0.1 * self.ttl_seconds, 0.1 * self.ttl_seconds)
        jittered_timestamp = now + timedelta(seconds=jitter_seconds)
        self._cache[key] = (specs, jittered_timestamp)
        if key in self._access_order:
            self._access_order.remove(key)
        self._access_order.append(key)
    
    def clear(self) -> None:
        """Clear all cached entries."""
        self._cache.clear()
        self._access_order.clear()


class ToolRegistry:
    """Registry to retrieve tools by capability or agent name, with lazy instantiation and metadata."""

    def __init__(self) -> None:
        self._cache: Dict[str, List[BaseTool]] = {}
        self._entries: Dict[str, List[ToolEntry]] = {}
        self._source_factories: List[SourceFactory] = []
        self._query_cache = ToolQueryCache()
        self._core_tools_cache: Optional[List[BaseTool]] = None
        self._tool_singletons: Dict[str, BaseTool] = {}  # Singleton cache by tool name
        self._name_to_factory: Dict[str, Tuple[ToolFactory, ToolMetadata]] = {}  # O(1) name lookup
        
        # MRU usage tracking
        self._recent_tools = deque(maxlen=50)  # MRU ring of tool names
        self._tool_usage_counts = defaultdict(int)  # in-memory counters
        self._tool_latency_ms = defaultdict(list)  # rolling latencies (last 20)
        
        self._build_entries()
        self._register_default_sources()

    # ---- internal helpers --------------------------------------------------

    def _extend_if(self, cond: bool, dst: List[ToolEntry], src: List[ToolEntry]) -> None:
        if cond and src:
            dst.extend(src)
    
    def _get_or_create_tool(self, factory: ToolFactory) -> BaseTool:
        """Get or create a singleton tool instance by name."""
        # Create instance to get name
        tool_instance = factory()
        tool_name = tool_instance.name
        
        # Return existing singleton if available
        if tool_name in self._tool_singletons:
            return self._tool_singletons[tool_name]
        
        # Cache and return new instance
        self._tool_singletons[tool_name] = tool_instance
        return tool_instance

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
        
        # Retrieval orchestration tools (always available)
        retrieval_orchestration = get_retrieval_orchestration_entries()
        retrieval.extend(retrieval_orchestration)
        general.extend(retrieval_orchestration)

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

        # Build name→factory lookup map for O(1) instantiate()
        self._name_to_factory.clear()
        for capability, entries in self._entries.items():
            for factory, metadata in entries:
                try:
                    tool = self._get_or_create_tool(factory)
                    self._name_to_factory[tool.name] = (factory, metadata)
                except Exception as e:
                    logger.warning(f"Failed to build name mapping for tool in {capability}: {e}")

        logger.info(
            "ToolRegistry built: retrieval=%d jira=%d metrics=%d memory=%d general=%d, name_map=%d",
            len(self._entries["retrieval"]),
            len(self._entries["jira"]),
            len(self._entries["metrics"]),
            len(self._entries["memory"]),
            len(self._entries["general"]),
            len(self._name_to_factory),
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

        tools = [self._get_or_create_tool(factory) for factory, _ in entries]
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

        tools = [self._get_or_create_tool(factory) for factory, _ in entries]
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

    # ---- MRU Usage Tracking ------------------------------------------------
    
    def record_tool_usage(self, tool_name: str, *, success: bool = True, latency_ms: Optional[float] = None) -> None:
        """Record tool usage for MRU tracking and statistics."""
        # Update MRU list
        try:
            self._recent_tools.remove(tool_name)
        except ValueError:
            pass  # Tool not in recent list yet
        self._recent_tools.append(tool_name)
        
        # Update usage counts
        self._tool_usage_counts[tool_name] += 1
        
        # Update latency tracking (keep last 20 measurements)
        if latency_ms is not None:
            latency_list = self._tool_latency_ms[tool_name]
            latency_list.append(float(latency_ms))
            if len(latency_list) > 20:
                del latency_list[:-20]
        
        logger.debug(f"Recorded usage for tool '{tool_name}' (success: {success}, latency: {latency_ms}ms)")
    
    async def shortlist_for_prompt(
        self,
        user_msg: str,
        *,
        tenant_id: Optional[str] = None,
        auth_scope: Optional[str] = None,
        k_core: int = 2,
        k_recent: int = 2,
        k_dynamic: int = 4
    ) -> List[ToolSpec]:
        """
        Return a prompt shortlist combining core + recent + dynamic tools.
        
        This provides a tight, deterministic set of tools optimized for prompt efficiency.
        """
        import time
        shortlist_start = time.time()
        
        # 1) Core tools (stable, cached)
        core_start = time.time()
        core = []
        
        # Essential tools that should ALWAYS be included (memory for user context)
        essential_tool_names = {"memory_search", "memory_get", "memory_save"}
        
        all_core_tools = self.core_tools()
        
        # First, add essential tools
        for tool in all_core_tools:
            if tool.name in essential_tool_names:
                signature_json = {}
                if hasattr(tool, 'args_schema') and tool.args_schema:
                    signature_json = tool.args_schema.schema()
                
                core.append(ToolSpec(
                    name=tool.name,
                    description=tool.description,
                    signature_json=signature_json,
                    sensitivity="read",
                    vendor="internal",
                    tool_factory=lambda t=tool: t  # Capture tool instance
                ))
        
        # Then, add other core tools up to k_core limit
        remaining_slots = k_core
        for tool in all_core_tools:
            if len(core) >= len(essential_tool_names) + remaining_slots:
                break
            if tool.name not in essential_tool_names:
                signature_json = {}
                if hasattr(tool, 'args_schema') and tool.args_schema:
                    signature_json = tool.args_schema.schema()
                
                core.append(ToolSpec(
                    name=tool.name,
                    description=tool.description,
                    signature_json=signature_json,
                    sensitivity="read",
                    vendor="internal",
                    tool_factory=lambda t=tool: t  # Capture tool instance
                ))
        
        core_time = (time.time() - core_start) * 1000
        logger.debug(f"Core tools selected ({len(core)}): {[t.name for t in core]}")
        
        # 2) MRU (most recently used tools that still exist in registry)
        mru_start = time.time()
        mru_specs: List[ToolSpec] = []
        seen = set()
        for tool_name in reversed(self._recent_tools):
            if tool_name in seen:
                continue
            
            # Try to instantiate the tool
            tool_instance = self.instantiate(tool_name)
            if not tool_instance:
                continue
            
            signature_json = {}
            if hasattr(tool_instance, 'args_schema') and tool_instance.args_schema:
                signature_json = tool_instance.args_schema.schema()
            
            # Look up real sensitivity from metadata using O(1) lookup
            real_sensitivity = "read"  # Default
            real_vendor = "internal"
            if tool_name in self._name_to_factory:
                factory, metadata = self._name_to_factory[tool_name]
                real_sensitivity = metadata.get("sensitivity", "read")
                real_vendor = metadata.get("vendor", "internal")
            
            mru_specs.append(ToolSpec(
                name=tool_instance.name,
                description=tool_instance.description,
                signature_json=signature_json,
                sensitivity=real_sensitivity,  # Use real sensitivity
                vendor=real_vendor,
                tool_factory=lambda t=tool_instance: t
            ))
            seen.add(tool_name)
            
            if len(mru_specs) >= k_recent:
                break
        mru_time = (time.time() - mru_start) * 1000
        
        # 3) Dynamic (semantic/usage ranked)
        dynamic_start = time.time()
        dynamic_specs = []
        try:
            dynamic_specs = await self.query_tools(
                user_msg=user_msg,
                required_caps=None,  # Let the inferer run
                tenant_id=tenant_id,
                auth_scope=auth_scope,
                limit=k_dynamic
            )
        except Exception as e:
            logger.warning(f"Dynamic tool query failed in shortlist: {e}")
            # Continue with core + MRU only
        dynamic_time = (time.time() - dynamic_start) * 1000
        
        # Deduplicate by name, preserve order: core → MRU → dynamic
        out: List[ToolSpec] = []
        used = set()
        for block in (core, mru_specs, dynamic_specs):
            for spec in block:
                if spec.name not in used:
                    out.append(spec)
                    used.add(spec.name)
        
        # Apply token budget trimming (rough estimation)
        dedup_start = time.time()
        trimmed_out = self._trim_by_token_budget(out, max_tokens=1500)
        
        # Final security filter - ensure auth_scope permits write/admin tools
        filtered_out = self._apply_final_security_filter(trimmed_out, auth_scope)
        dedup_time = (time.time() - dedup_start) * 1000
        
        total_time = (time.time() - shortlist_start) * 1000
        
        logger.info(f"🔧 TOOL_REGISTRY_TIMING: shortlist_for_prompt={total_time:.1f}ms "
                   f"(core={core_time:.1f}ms, mru={mru_time:.1f}ms, dynamic={dynamic_time:.1f}ms, dedup={dedup_time:.1f}ms) "
                   f"-> {len(filtered_out)} tools (core={len(core)}, mru={len(mru_specs)}, dynamic={len(dynamic_specs)})")
        return filtered_out
    
    def _trim_by_token_budget(self, specs: List[ToolSpec], max_tokens: int = 1500) -> List[ToolSpec]:
        """Trim tool specs to fit within token budget, keeping most important first."""
        if not specs:
            return specs
        
        # Rough token estimation: ~4 chars per token
        estimated_tokens = 0
        trimmed = []
        
        for spec in specs:
            # Estimate tokens for this tool spec
            tool_text = f"- {spec.name}: {spec.description}"
            args_summary = spec.get_args_summary()
            if args_summary:
                tool_text += args_summary
            if spec.sensitivity in ["write", "admin"]:
                tool_text += " [⚠️ requires confirmation]"
            
            spec_tokens = len(tool_text) // 4  # Rough estimation
            
            if estimated_tokens + spec_tokens <= max_tokens:
                trimmed.append(spec)
                estimated_tokens += spec_tokens
            else:
                logger.debug(f"Token budget reached, trimming at {len(trimmed)} tools ({estimated_tokens} estimated tokens)")
                break
        
        return trimmed
    
    def _apply_final_security_filter(self, specs: List[ToolSpec], auth_scope: Optional[str]) -> List[ToolSpec]:
        """Final security check - filter out write/admin tools unless auth_scope permits."""
        if not specs:
            return specs
        
        # Define what auth scopes can access write/admin tools
        write_allowed_scopes = {"write", "admin", "owner"}
        admin_allowed_scopes = {"admin", "owner"}
        
        filtered = []
        for spec in specs:
            if spec.sensitivity == "read":
                # Read tools are always allowed
                filtered.append(spec)
            elif spec.sensitivity == "write":
                # Write tools require write+ scope
                if auth_scope in write_allowed_scopes:
                    filtered.append(spec)
                else:
                    logger.debug(f"Filtered out write tool '{spec.name}' - auth_scope '{auth_scope}' insufficient")
            elif spec.sensitivity == "admin":
                # Admin tools require admin+ scope
                if auth_scope in admin_allowed_scopes:
                    filtered.append(spec)
                else:
                    logger.debug(f"Filtered out admin tool '{spec.name}' - auth_scope '{auth_scope}' insufficient")
            else:
                # Unknown sensitivity - default deny for security
                logger.warning(f"Unknown sensitivity '{spec.sensitivity}' for tool '{spec.name}' - denying access")
        
        return filtered
    
    @staticmethod
    def format_tools_for_prompt(specs: List[ToolSpec]) -> str:
        """Format tool specs for supervisor prompt with concise descriptions."""
        lines = []
        for spec in specs:
            args_hint = spec.get_args_summary()
            sensitivity_note = ""
            if spec.sensitivity in ["write", "admin"]:
                sensitivity_note = " [⚠️ requires confirmation]"
            lines.append(f"- {spec.name}: {spec.description}{args_hint}{sensitivity_note}")
        return "\n".join(lines)
    
    # ---- Dynamic Tool Catalog API ------------------------------------------
    
    def core_tools(self) -> List[BaseTool]:
        """Get core tools that are always available (memory, basic utilities)."""
        if self._core_tools_cache is None:
            # Core tools: memory + date utilities + report_error (essential tools)
            core_entries = []
            core_entries.extend(get_memory_entries())
            core_entries.extend(get_date_entries())
            
            self._core_tools_cache = [self._get_or_create_tool(factory) for factory, _ in core_entries]
            logger.info(f"Built core tools cache with {len(self._core_tools_cache)} tools")
        
        return self._core_tools_cache
    
    def _infer_capabilities(self, user_msg: str) -> List[str]:
        """Infer required capabilities from user message using simple heuristics."""
        msg_lower = user_msg.lower()
        capabilities = set()
        
        # Keyword-based capability inference
        if any(word in msg_lower for word in ["jira", "ticket", "issue", "bug", "story", "epic"]):
            capabilities.add("jira")
        
        if any(word in msg_lower for word in ["confluence", "wiki", "document", "page"]):
            capabilities.add("confluence")
        
        if any(word in msg_lower for word in ["drive", "google", "sheet", "doc"]):
            capabilities.add("google")
        
        if any(word in msg_lower for word in ["remember", "memory", "recall", "save", "store"]):
            capabilities.add("memory")
        
        if any(word in msg_lower for word in ["search", "find", "lookup", "retrieve"]):
            capabilities.add("retrieval")
        
        # Always include general for fallback
        capabilities.add("general")
        
        return list(capabilities)
    
    async def query_tools(
        self,
        user_msg: str,
        required_caps: Optional[List[str]] = None,
        tenant_id: Optional[str] = None,
        auth_scope: Optional[str] = None,
        limit: int = 4
    ) -> List[ToolSpec]:
        """
        Query tools dynamically based on user message and context.
        
        Returns a list of ToolSpecs (compact tool descriptions) for the supervisor.
        """
        import time
        query_start = time.time()
        
        # Infer capabilities if not provided and normalize
        if required_caps is None:
            required_caps = self._infer_capabilities(user_msg)
        required_caps = sorted(set(required_caps))  # Normalize: dedupe and sort
        
        # Check cache first
        cached_specs = self._query_cache.get(user_msg, required_caps, tenant_id, auth_scope)
        if cached_specs is not None:
            logger.debug(f"Cache hit for tool query: {len(cached_specs)} specs")
            return cached_specs
        
        try:
            # Get tools from database
            db_start = time.time()
            async with AsyncSessionLocal() as db:
                from app.repositories.tool_repository import ToolRepository
                from app.services.embedding_service import embedding_service
                
                tool_repo = ToolRepository(db)
                
                # 1. Filter by capabilities, tenant, auth - explicit default-deny
                filter_start = time.time()
                sensitivity_levels = ["read"]  # Always allow read
                scope = (auth_scope or "").lower()
                
                # Explicit privilege escalation (order matters - admin includes write)
                if "admin" in scope:
                    sensitivity_levels.extend(["write", "admin"])
                elif "write" in scope:
                    sensitivity_levels.extend(["write"])
                
                candidate_tools = await tool_repo.list_enabled(
                    capabilities=required_caps,
                    tenant_id=tenant_id,
                    auth_scope=auth_scope,
                    sensitivity_levels=sensitivity_levels
                )
                filter_time = (time.time() - filter_start) * 1000
                
                if not candidate_tools:
                    db_time = (time.time() - db_start) * 1000
                    total_time = (time.time() - query_start) * 1000
                    logger.info(f"🔧 TOOL_QUERY_TIMING: query_tools={total_time:.1f}ms (db={db_time:.1f}ms, filter={filter_time:.1f}ms) -> 0 candidates, fallback to static")
                    return self._get_static_tool_specs(required_caps, limit)
                
                # 2. Semantic search if embedding service is available
                embedding_time = 0.0
                vector_search_time = 0.0
                ranking_time = 0.0
                
                if embedding_service.enabled:
                    embedding_start = time.time()
                    query_embedding = await embedding_service.embed_text(user_msg)
                    embedding_time = (time.time() - embedding_start) * 1000
                    
                    if query_embedding:
                        vector_search_start = time.time()
                        tool_ids = [tool.id for tool in candidate_tools]
                        search_results = await tool_repo.semantic_search(
                            query_embedding, 
                            filter_tool_ids=tool_ids,
                            k=limit * 2  # Get more for re-ranking
                        )
                        vector_search_time = (time.time() - vector_search_start) * 1000
                        
                        # 3. Re-rank with composite score (with guardrails)
                        ranking_start = time.time()
                        ranked_specs = []
                        
                        # Special handling for knowledge-seeking queries - boost retrieval tools
                        is_knowledge_query = any(word in user_msg.lower() for word in ['what is', 'what are', 'how does', 'explain', 'define', 'definition', 'meaning', 'concept'])
                        
                        # For knowledge queries, ensure retrieval tools are always included
                        if is_knowledge_query:
                            retrieval_tool_names = ['plan_retrieval_source', 'enterprise_retrieval', 'confluence_search']
                            search_tool_names = [tool.name for tool, _ in search_results]
                            missing_retrieval_tools = [name for name in retrieval_tool_names if name not in search_tool_names]
                            
                            # Add missing retrieval tools with a base score
                            if missing_retrieval_tools:
                                for tool in candidate_tools:
                                    if tool.name in missing_retrieval_tools:
                                        search_results.append((tool, 0.4))  # Base similarity score
                        
                        for tool, semantic_score in search_results:
                            stats = tool.stats
                            
                            # Clamp all components to [0,1] to avoid negative/extreme scores
                            semantic = max(0.0, min(1.0, float(semantic_score)))
                            success = max(0.0, min(1.0, float(stats.success_rate))) if stats else 0.5
                            recency = self._calculate_recency_score(stats.last_used_at if stats else None)
                            
                            # Latency penalty: cap at 50% penalty for very slow tools (>2s)
                            latency_penalty = 0.0 if not stats or not stats.avg_latency_ms else min(stats.avg_latency_ms / 2000.0, 0.5)
                            
                            # Boost retrieval tools for knowledge-seeking queries
                            retrieval_boost = 0.0
                            if is_knowledge_query and tool.name in ['plan_retrieval_source', 'enterprise_retrieval', 'confluence_search']:
                                retrieval_boost = 0.3  # Significant boost for knowledge queries
                            
                            # Composite score with clamped inputs
                            composite_score = (
                                (0.7 * semantic) + 
                                (0.2 * success) + 
                                (0.1 * recency) - 
                                (0.1 * latency_penalty) +
                                retrieval_boost
                            )
                            
                            # Final clamp to ensure positive scores
                            composite_score = max(0.0, composite_score)
                            
                            spec = ToolSpec(
                                name=tool.name,
                                description=tool.description_short,
                                signature_json=tool.signature_json,
                                sensitivity=tool.sensitivity,
                                vendor=tool.vendor,
                                tool_id=tool.id
                            )
                            ranked_specs.append((spec, composite_score))
                        
                        # Sort by composite score and take top results
                        ranked_specs.sort(key=lambda x: x[1], reverse=True)
                        specs = [spec for spec, _ in ranked_specs[:limit]]
                        ranking_time = (time.time() - ranking_start) * 1000
                        
                    else:
                        # Fallback to usage-based ranking
                        fallback_start = time.time()
                        specs = self._rank_by_usage(candidate_tools, limit)
                        ranking_time = (time.time() - fallback_start) * 1000
                else:
                    # Fallback to usage-based ranking
                    fallback_start = time.time()
                    specs = self._rank_by_usage(candidate_tools, limit)
                    ranking_time = (time.time() - fallback_start) * 1000
                
                # Final security filter - ensure nothing slips through
                allowed_sensitivities = set(sensitivity_levels)
                specs = [spec for spec in specs if spec.sensitivity in allowed_sensitivities]
                
                db_time = (time.time() - db_start) * 1000
                total_time = (time.time() - query_start) * 1000
                
                # Cache the results
                self._query_cache.put(user_msg, required_caps, tenant_id, auth_scope, specs)
                
                logger.info(f"🔧 TOOL_QUERY_TIMING: query_tools={total_time:.1f}ms "
                           f"(db={db_time:.1f}ms, filter={filter_time:.1f}ms, embedding={embedding_time:.1f}ms, "
                           f"vector_search={vector_search_time:.1f}ms, ranking={ranking_time:.1f}ms) "
                           f"-> {len(specs)} tools from {len(candidate_tools)} candidates")
                return specs
                
        except Exception as e:
            total_time = (time.time() - query_start) * 1000
            logger.error(f"🔧 TOOL_QUERY_TIMING: query_tools={total_time:.1f}ms -> FAILED: {e}")
            # Fallback to static tools
            return self._get_static_tool_specs(required_caps, limit)
    
    def _calculate_recency_score(self, last_used_at: Optional[datetime]) -> float:
        """Calculate recency score (0-1) based on when tool was last used."""
        if not last_used_at:
            return 0.1  # Never used gets low score
        
        days_since = (datetime.utcnow() - last_used_at).days
        if days_since <= 1:
            return 1.0
        elif days_since <= 7:
            return 0.8
        elif days_since <= 30:
            return 0.5
        else:
            return 0.2
    
    def _rank_by_usage(self, tools: List, limit: int) -> List[ToolSpec]:
        """Rank tools by usage statistics when semantic search is not available."""
        scored_tools = []
        for tool in tools:
            stats = tool.stats
            if stats:
                # Clamp components for stable scoring
                calls = max(0, stats.weekly_calls)
                success = max(0.0, min(1.0, stats.success_rate))
                latency_ms = max(stats.avg_latency_ms, 100.0)  # Min 100ms baseline
                
                # Simple usage score with clamping
                usage_score = (calls * success) / latency_ms
                usage_score = min(usage_score, 10.0)  # Cap at reasonable max
            else:
                usage_score = 0.1
            
            spec = ToolSpec(
                name=tool.name,
                description=tool.description_short,
                signature_json=tool.signature_json,
                sensitivity=tool.sensitivity,
                vendor=tool.vendor,
                tool_id=tool.id
            )
            scored_tools.append((spec, usage_score))
        
        scored_tools.sort(key=lambda x: x[1], reverse=True)
        return [spec for spec, _ in scored_tools[:limit]]
    
    def _get_static_tool_specs(self, required_caps: List[str], limit: int) -> List[ToolSpec]:
        """Fallback to static tools when database lookup fails."""
        # Use existing static tool entries as fallback
        all_entries = []
        for cap in required_caps:
            entries = self._entries.get(cap, [])
            all_entries.extend(entries)
        
        # Remove duplicates by name using singletons
        seen_names = set()
        unique_entries = []
        for factory, metadata in all_entries:
            tool = self._get_or_create_tool(factory)
            if tool.name not in seen_names:
                seen_names.add(tool.name)
                unique_entries.append((tool, metadata))
        
        # Convert to ToolSpecs
        specs = []
        for tool, metadata in unique_entries[:limit]:
            # Extract signature from tool
            signature_json = {}
            if hasattr(tool, 'args_schema') and tool.args_schema:
                signature_json = tool.args_schema.schema()
            
            spec = ToolSpec(
                name=tool.name,
                description=tool.description,
                signature_json=signature_json,
                sensitivity=metadata.get("read_write", "read"),
                vendor=metadata.get("vendor", "internal"),
                tool_factory=lambda t=tool: t  # Capture tool instance
            )
            specs.append(spec)
        
        return specs
    
    def instantiate(self, tool_name: str) -> Optional[BaseTool]:
        """Instantiate a tool by name from core tools or catalog."""
        # First check core tools
        for tool in self.core_tools():
            if tool.name == tool_name:
                return tool
        
        # Then check static tool entries using O(1) lookup
        if tool_name in self._name_to_factory:
            factory, metadata = self._name_to_factory[tool_name]
            return self._get_or_create_tool(factory)
        
        # Finally check database catalog (async operation - would need to be called differently)
        logger.warning(f"Tool '{tool_name}' not found in registry")
        return None
    
    async def instantiate_from_catalog(self, tool_name: str) -> Optional[BaseTool]:
        """Instantiate a tool from the database catalog."""
        try:
            async with AsyncSessionLocal() as db:
                from app.repositories.tool_repository import ToolRepository
                tool_repo = ToolRepository(db)
                
                tool_record = await tool_repo.get_by_name(tool_name)
                if not tool_record:
                    return None
                
                # Create a generic StructuredTool from the signature
                return self._create_tool_from_signature(
                    tool_record.name,
                    tool_record.description_short,
                    tool_record.signature_json
                )
                
        except Exception as e:
            logger.error(f"Failed to instantiate tool '{tool_name}' from catalog: {e}")
            return None
    
    def _create_tool_from_signature(self, name: str, description: str, signature_json: Dict[str, Any]) -> BaseTool:
        """Create a generic StructuredTool from JSON signature with proper type mapping."""
        
        async def dummy_func(**kwargs):
            logger.info("Catalog tool '%s' called with %s", name, kwargs)
            return {"ok": True, "tool": name, "args": kwargs}
        
        # Build args model from JSON schema with proper required/optional handling
        try:
            props = (signature_json or {}).get("properties", {}) or {}
            required = set((signature_json or {}).get("required", []) or [])
            fields = {}
            
            def map_type(json_type: str):
                """Map JSON schema types to Python types."""
                return {
                    "string": str,
                    "integer": int, 
                    "number": float,
                    "boolean": bool,
                    "array": list,  # Simple array support
                    "object": dict  # Simple object support
                }.get(json_type, str)
            
            for field_name, field_spec in props.items():
                py_type = map_type(field_spec.get("type", "string"))
                
                # Handle required vs optional with defaults
                if field_name in required:
                    fields[field_name] = (py_type, ...)
                else:
                    default_value = field_spec.get("default", None)
                    fields[field_name] = (py_type, default_value)
            
            # Create args schema if we have fields, otherwise use BaseModel
            args_schema = create_model(f"{name}Args", **fields) if fields else BaseModel
            
            return StructuredTool.from_function(
                func=dummy_func,
                name=name,
                description=description,
                args_schema=args_schema
            )
            
        except Exception as e:
            logger.error(f"Failed to create tool from signature for '{name}': {e}")
            # Return a simple tool without schema as fallback
            return StructuredTool.from_function(
                func=dummy_func,
                name=name,
                description=description
            )

    # Optional: refresh if settings changed at runtime
    def refresh(self) -> None:
        self._cache.clear()
        self._entries.clear()
        self._source_factories.clear()
        self._query_cache.clear()
        self._core_tools_cache = None
        self._tool_singletons.clear()  # Clear singleton cache
        self._build_entries()
        self._register_default_sources()


# Global instance for reuse across the application
tool_registry = ToolRegistry()