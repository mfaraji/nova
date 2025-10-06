"""LangSmith integration service for tracing and monitoring."""

import os
from typing import Optional, Dict, Any, List
from datetime import datetime

from app.config import settings
from app.logging import get_logger

logger = get_logger(__name__)


class LangSmithService:
    """Service for LangSmith tracing integration."""
    
    def __init__(self):
        self._initialized = False
    
    def initialize(self) -> None:
        """Initialize LangSmith tracing."""
        if not settings.langsmith_enabled:
            logger.info("LangSmith tracing disabled")
            return
        
        try:
            # Set LangSmith environment variables
            os.environ["LANGCHAIN_TRACING_V2"] = "true"
            os.environ["LANGCHAIN_API_KEY"] = settings.langsmith_api_key
            os.environ["LANGCHAIN_PROJECT"] = settings.langsmith_project
            os.environ["LANGCHAIN_ENDPOINT"] = settings.langsmith_endpoint
            
            self._initialized = True
            logger.info(f"LangSmith tracing initialized for project: {settings.langsmith_project}")
            
        except Exception as e:
            logger.error(f"Failed to initialize LangSmith: {e}")
            self._initialized = False
    
    def is_enabled(self) -> bool:
        """Check if LangSmith tracing is enabled and initialized."""
        return self._initialized and settings.langsmith_enabled
    
    def get_project_url(self) -> Optional[str]:
        """Get the LangSmith project URL for monitoring."""
        if not self.is_enabled():
            return None
        
        # Construct LangSmith project URL
        base_url = settings.langsmith_endpoint.replace("api.", "").replace("/api", "")
        return f"{base_url}/o/default/projects/p/{settings.langsmith_project}"
    
    def get_trace_url(self, run_id: str) -> Optional[str]:
        """Get the LangSmith trace URL for a specific run."""
        if not self.is_enabled():
            return None
        
        base_url = settings.langsmith_endpoint.replace("api.", "").replace("/api", "")
        return f"{base_url}/o/default/projects/p/{settings.langsmith_project}/r/{run_id}"
    
    def log_tool_selection(
        self,
        user_message: str,
        retrieved_candidates: List[str],
        chosen_tool: Optional[str] = None,
        core_tools_count: int = 0,
        dynamic_tools_count: int = 0,
        selection_latency_ms: Optional[int] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """Log tool selection telemetry to LangSmith."""
        if not self.is_enabled():
            return
        
        try:
            from langsmith import Client
            
            client = Client(
                api_key=settings.langsmith_api_key,
                api_url=settings.langsmith_endpoint
            )
            
            # Create telemetry event
            telemetry_data = {
                "event_type": "tool_selection",
                "timestamp": datetime.utcnow().isoformat(),
                "user_message": user_message[:200],  # Truncate for privacy
                "retrieved_candidates": retrieved_candidates,
                "chosen_tool": chosen_tool,
                "core_tools_count": core_tools_count,
                "dynamic_tools_count": dynamic_tools_count,
                "total_candidates": len(retrieved_candidates),
                "selection_latency_ms": selection_latency_ms,
                "metadata": metadata or {}
            }
            
            # Log as a custom event
            client.create_feedback(
                run_id=None,  # No specific run ID
                key="tool_selection_telemetry",
                score=1.0,  # Neutral score
                value=telemetry_data,
                comment=f"Tool selection for query: {user_message[:50]}..."
            )
            
            logger.debug(f"Logged tool selection telemetry: {chosen_tool} from {len(retrieved_candidates)} candidates")
            
        except Exception as e:
            logger.warning(f"Failed to log tool selection telemetry: {e}")
    
    def log_tool_execution(
        self,
        tool_name: str,
        success: bool,
        latency_ms: int,
        error_message: Optional[str] = None,
        tool_args: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """Log tool execution telemetry to LangSmith."""
        if not self.is_enabled():
            return
        
        try:
            from langsmith import Client
            
            client = Client(
                api_key=settings.langsmith_api_key,
                api_url=settings.langsmith_endpoint
            )
            
            # Create telemetry event
            telemetry_data = {
                "event_type": "tool_execution",
                "timestamp": datetime.utcnow().isoformat(),
                "tool_name": tool_name,
                "success": success,
                "latency_ms": latency_ms,
                "error_message": error_message,
                "tool_args": tool_args,
                "metadata": metadata or {}
            }
            
            # Score based on success and latency
            score = 1.0 if success else 0.0
            if success and latency_ms > 5000:  # Penalize slow tools
                score = 0.5
            
            # Log as a custom event
            client.create_feedback(
                run_id=None,  # No specific run ID
                key="tool_execution_telemetry",
                score=score,
                value=telemetry_data,
                comment=f"Tool execution: {tool_name} ({'success' if success else 'failed'}) in {latency_ms}ms"
            )
            
            logger.debug(f"Logged tool execution telemetry: {tool_name} ({'success' if success else 'failed'}) in {latency_ms}ms")
            
        except Exception as e:
            logger.warning(f"Failed to log tool execution telemetry: {e}")
    
    def get_run_config(self, tags: Optional[List[str]] = None, run_name: Optional[str] = None) -> Dict[str, Any]:
        """Get LangSmith run configuration for tracing."""
        if not self.is_enabled():
            return {}
        
        config = {}
        if tags:
            config["tags"] = tags
        if run_name:
            config["run_name"] = run_name
        
        return config


# Global LangSmith service instance
langsmith_service = LangSmithService()
