"""LangSmith integration service for tracing and monitoring."""

import os
from typing import Optional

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


# Global LangSmith service instance
langsmith_service = LangSmithService()
