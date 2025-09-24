"""FastAPI main application module."""

import uuid
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from app import __version__
from app.config import settings
from app.database import init_database
from app.dependencies import get_request_id
from app.logging import get_logger, request_id_var, setup_logging
from app.routes import messages_router, sessions_router, threads_router, scheduler_router, monitoring_router, assistants_router
from app.services.scheduler import scheduler_service
from app.services.langsmith_service import langsmith_service
from app.services.graph import shutdown_checkpointer

# Setup logging
setup_logging(level="INFO" if settings.app_env == "prod" else "DEBUG")
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Application lifespan manager."""
    logger.info("Starting Personal EM Agent", extra={"extra_data": {"version": __version__}})
    
    # Initialize LangSmith tracing
    try:
        langsmith_service.initialize()
        if langsmith_service.is_enabled():
            logger.info(f"LangSmith tracing enabled: {langsmith_service.get_project_url()}")
    except Exception as e:
        logger.error(f"Failed to initialize LangSmith: {e}")
        # Don't raise - LangSmith is optional
    
    # Initialize database
    try:
        await init_database()
        logger.info("Database initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize database: {e}")
        raise
    
    # Start scheduler service
    try:
        await scheduler_service.start()
        logger.info("Scheduler service started successfully")
    except Exception as e:
        logger.error(f"Failed to start scheduler: {e}")
        # Don't raise - scheduler is optional
    
    yield
    
    # Cleanup
    try:
        await scheduler_service.stop()
        logger.info("Scheduler service stopped")
    except Exception as e:
        logger.error(f"Error stopping scheduler: {e}")
    
    # Shutdown checkpointer to close PostgreSQL connection
    try:
        await shutdown_checkpointer()
        logger.info("Checkpointer shutdown completed")
    except Exception as e:
        logger.error(f"Error shutting down checkpointer: {e}")
    
    logger.info("Shutting down Personal EM Agent")


app = FastAPI(
    title="Personal EM Agent",
    description="Personal Engineering Manager Agent - Python 3.12, LangGraph",
    version=__version__,
    lifespan=lifespan,
)

# Enhanced CORS for development and production
allowed_origins = [
    "http://localhost:3000",
    "http://localhost:8080",
    "http://127.0.0.1:3000",
    "http://127.0.0.1:8080",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]

if settings.app_env == "dev":
    allowed_origins.append("*")

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)

# Include routers
app.include_router(sessions_router)  # Original sessions API
app.include_router(threads_router)   # LangGraph compatible threads API
app.include_router(messages_router)
app.include_router(scheduler_router)
app.include_router(monitoring_router)
app.include_router(assistants_router)  # Assistants and chat endpoints


@app.middleware("http")
async def request_logging_middleware(request: Request, call_next):
    """Log all HTTP requests with context."""
    request_id = str(uuid.uuid4())
    request_id_var.set(request_id)
    
    logger.info(
        "HTTP request started",
        extra={"extra_data": {
            "method": request.method,
            "url": str(request.url),
            "client_ip": request.client.host if request.client else None,
        }}
    )
    
    response = await call_next(request)
    
    logger.info(
        "HTTP request completed",
        extra={"extra_data": {
            "method": request.method,
            "url": str(request.url),
            "status_code": response.status_code,
        }}
    )
    
    return response


@app.get("/healthz")
async def health_check(request_id: str = Depends(get_request_id)) -> dict[str, str]:
    """Health check endpoint."""
    logger.debug("Health check requested")
    return {"status": "ok", "version": __version__}


@app.get("/config")
async def get_config(request_id: str = Depends(get_request_id)) -> dict:
    """Get application configuration and enabled features."""
    logger.debug("Configuration requested")
    
    return {
        "app_env": settings.app_env,
        "version": __version__,
        "model_provider": settings.model_provider,
        "model_name": settings.model_name,
        "feature_flags": {
            "research_enabled": settings.research_enabled,
            "jira_enabled": settings.jira_enabled,
            "confluence_enabled": settings.confluence_enabled,
            "google_enabled": settings.google_enabled,
            "openai_enabled": settings.openai_enabled,
            "langsmith_enabled": settings.langsmith_enabled,
            "scheduler_enabled": settings.scheduler_enabled,
        },
        "agent_limits": {
            "max_steps": settings.max_steps,
            "max_tokens": settings.max_tokens,
            "cost_cap_usd": settings.cost_cap_usd,
        },
        "enabled_agents": settings.get_enabled_agents(),
        "enabled_tools": settings.get_enabled_tools(),
        "per_agent_config": {
            "supervisor": {"provider": settings.supervisor_provider, "model": settings.supervisor_model},
            "memory_agent": {"provider": settings.memory_agent_provider, "model": settings.memory_agent_model},
            "retrieval_agent": {"provider": settings.retrieval_agent_provider, "model": settings.retrieval_agent_model},
            "research_agent": {"provider": settings.research_agent_provider, "model": settings.research_agent_model},
            "react_agent": {"provider": settings.react_agent_provider, "model": settings.react_agent_model},
            "grooming_agent": {"provider": settings.grooming_agent_provider, "model": settings.grooming_agent_model},
            "standup_agent": {"provider": settings.standup_agent_provider, "model": settings.standup_agent_model},
            "project_review_agent": {"provider": settings.project_review_agent_provider, "model": settings.project_review_agent_model},
        },
    }
