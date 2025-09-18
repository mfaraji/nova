"""Monitoring and observability routes."""

from fastapi import APIRouter, Depends

from app.dependencies import get_request_id
from app.logging import get_logger
from app.services.langsmith_service import langsmith_service
from app.config import settings

logger = get_logger(__name__)
router = APIRouter(prefix="/monitoring", tags=["monitoring"])


@router.get("/langsmith")
async def get_langsmith_status(
    request_id: str = Depends(get_request_id)
) -> dict:
    """Get LangSmith tracing status and project information."""
    
    status = {
        "enabled": langsmith_service.is_enabled(),
        "project": settings.langsmith_project,
        "endpoint": settings.langsmith_endpoint,
        "project_url": langsmith_service.get_project_url(),
        "tracing_active": settings.langsmith_tracing
    }
    
    logger.debug("LangSmith status requested")
    return status


@router.get("/health/detailed")
async def get_detailed_health(
    request_id: str = Depends(get_request_id)
) -> dict:
    """Get detailed health status including all integrations."""
    
    return {
        "status": "healthy",
        "version": "0.1.0",
        "integrations": {
            "database": "postgresql+asyncpg",
            "langsmith": {
                "enabled": langsmith_service.is_enabled(),
                "project": settings.langsmith_project if langsmith_service.is_enabled() else None
            },
            "openai": {
                "enabled": settings.openai_enabled,
                "model": settings.model_name if settings.openai_enabled else None
            },
            "jira": {
                "enabled": settings.jira_enabled,
                "url": settings.jira_base_url if settings.jira_enabled else None
            },
            "confluence": {
                "enabled": settings.confluence_enabled,
                "url": settings.confluence_base_url if settings.confluence_enabled else None
            },
            "google": {
                "enabled": settings.google_enabled
            },
            "linearb": {
                "enabled": settings.linearb_enabled
            },
            "scheduler": {
                "enabled": settings.scheduler_enabled
            }
        },
        "agents": {
            "enabled": settings.get_enabled_agents(),
            "count": len(settings.get_enabled_agents())
        },
        "tools": {
            "enabled": settings.get_enabled_tools(),
            "count": len(settings.get_enabled_tools())
        }
    }
