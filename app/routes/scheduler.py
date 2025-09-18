"""Scheduler management routes."""

from fastapi import APIRouter, Depends

from app.dependencies import get_request_id
from app.logging import get_logger
from app.services.scheduler import scheduler_service

logger = get_logger(__name__)
router = APIRouter(prefix="/scheduler", tags=["scheduler"])


@router.get("/status")
async def get_scheduler_status(
    request_id: str = Depends(get_request_id)
) -> dict:
    """Get scheduler status and job information."""
    status = scheduler_service.get_job_status()
    
    logger.debug("Scheduler status requested")
    return status


@router.get("/jobs")
async def list_scheduled_jobs(
    request_id: str = Depends(get_request_id)
) -> dict:
    """List all scheduled jobs with their next run times."""
    status = scheduler_service.get_job_status()
    
    logger.debug("Scheduled jobs list requested")
    return {
        "scheduler_status": status["status"],
        "jobs": status["jobs"],
        "timezone": status["timezone"]
    }
