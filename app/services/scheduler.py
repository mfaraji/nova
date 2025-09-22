"""APScheduler service for local cron jobs."""

import uuid
from datetime import datetime
from typing import Optional

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger

from app.config import settings
from app.logging import get_logger
from app.models import AsyncSessionLocal
from app.services.graph import create_agent_graph, process_with_graph
from app.services.llm_service import llm_service
from app.services.session_service import SessionService
from app.services.message_service import MessageService
from app.schemas import SessionCreate, MessageIn

logger = get_logger(__name__)


class SchedulerService:
    """Service for managing scheduled EM workflows."""
    
    def __init__(self):
        self.scheduler: Optional[AsyncIOScheduler] = None
        self.graph = create_agent_graph(llm_service.get_llm())
        
    async def start(self) -> None:
        """Start the scheduler service."""
        if not settings.scheduler_enabled:
            logger.info("Scheduler disabled in configuration")
            return
            
        self.scheduler = AsyncIOScheduler(timezone=settings.scheduler_timezone)
        
        # Add scheduled jobs
        await self._setup_jobs()
        
        # Start the scheduler
        self.scheduler.start()
        logger.info("Scheduler service started successfully")
    
    async def stop(self) -> None:
        """Stop the scheduler service."""
        if self.scheduler:
            self.scheduler.shutdown()
            logger.info("Scheduler service stopped")
    
    async def _setup_jobs(self) -> None:
        """Set up all scheduled jobs."""
        
        # Daily standup job
        standup_hour, standup_minute = map(int, settings.daily_standup_time.split(":"))
        self.scheduler.add_job(
            self._daily_standup_job,
            CronTrigger(hour=standup_hour, minute=standup_minute),
            id="daily_standup",
            name="Daily Standup Summary",
            misfire_grace_time=300  # 5 minutes grace period
        )
        
        # Weekly project review job
        review_hour, review_minute = map(int, settings.weekly_review_time.split(":"))
        self.scheduler.add_job(
            self._weekly_project_review_job,
            CronTrigger(
                day_of_week=settings.weekly_review_day,
                hour=review_hour,
                minute=review_minute
            ),
            id="weekly_project_review",
            name="Weekly Project Review",
            misfire_grace_time=600  # 10 minutes grace period
        )
        
        # Grooming sweep job (requires approval)
        grooming_hour, grooming_minute = map(int, settings.grooming_sweep_time.split(":"))
        self.scheduler.add_job(
            self._grooming_sweep_job,
            CronTrigger(
                day_of_week="mon,wed,fri",  # Monday, Wednesday, Friday
                hour=grooming_hour,
                minute=grooming_minute
            ),
            id="grooming_sweep",
            name="Backlog Grooming Sweep",
            misfire_grace_time=600
        )
        
        logger.info("Scheduled jobs configured: daily_standup, weekly_project_review, grooming_sweep")
    
    async def _daily_standup_job(self) -> None:
        """Execute daily standup summary job."""
        logger.info("Executing daily standup job")
        
        try:
            # Create a system session for scheduled jobs
            session_id = await self._create_system_session("Daily Standup", "scheduled_standup")
            
            # Process standup request
            result = await process_with_graph(
                graph=self.graph,
                session_id=session_id,
                user_message="Generate my daily standup summary for yesterday, today, and blocked items",
                user_id="system_scheduler"
            )
            
            # Store the result
            await self._store_job_result(session_id, result, "daily_standup")
            
            logger.info(f"Daily standup completed for session {session_id}")
            
        except Exception as e:
            logger.error(f"Daily standup job failed: {e}")
    
    async def _weekly_project_review_job(self) -> None:
        """Execute weekly project review job."""
        logger.info("Executing weekly project review job")
        
        try:
            # Create a system session for project review
            session_id = await self._create_system_session("Weekly Project Review", "scheduled_review")
            
            # Process project review request
            result = await process_with_graph(
                graph=self.graph,
                session_id=session_id,
                user_message="Generate a comprehensive project review covering milestones, risks, throughput, and next steps",
                user_id="system_scheduler"
            )
            
            # Store the result
            await self._store_job_result(session_id, result, "weekly_project_review")
            
            logger.info(f"Weekly project review completed for session {session_id}")
            
        except Exception as e:
            logger.error(f"Weekly project review job failed: {e}")
    
    async def _grooming_sweep_job(self) -> None:
        """Execute grooming sweep job (requires approval before writes)."""
        logger.info("Executing grooming sweep job")
        
        try:
            # Create a system session for grooming
            session_id = await self._create_system_session("Grooming Sweep", "scheduled_grooming")
            
            # Process grooming request
            result = await process_with_graph(
                graph=self.graph,
                session_id=session_id,
                user_message="Analyze the backlog and provide grooming recommendations for priority adjustments and missing information",
                user_id="system_scheduler"
            )
            
            # Store the result (approval required for actions)
            await self._store_job_result(session_id, result, "grooming_sweep")
            
            # Check if there are actions that require approval
            actions_to_execute = result.get("actions_to_execute", [])
            if actions_to_execute:
                logger.info(f"Grooming sweep found {len(actions_to_execute)} actions requiring approval")
                # TODO: Implement approval notification system
            
            logger.info(f"Grooming sweep completed for session {session_id}")
            
        except Exception as e:
            logger.error(f"Grooming sweep job failed: {e}")
    
    async def _create_system_session(self, title: str, job_type: str) -> uuid.UUID:
        """Create a system session for scheduled jobs."""
        async with AsyncSessionLocal() as db:
            session_service = SessionService(db)
            
            session_data = SessionCreate(
                title=f"{title} - {datetime.utcnow().strftime('%Y-%m-%d %H:%M')}",
                metadata={
                    "type": "scheduled_job",
                    "job_type": job_type,
                    "created_by": "system_scheduler",
                    "timestamp": datetime.utcnow().isoformat()
                }
            )
            
            result = await session_service.create_session(session_data)
            return result["session_id"]
    
    async def _store_job_result(self, session_id: uuid.UUID, result, job_type: str) -> None:
        """Store job result as a message in the session."""
        async with AsyncSessionLocal() as db:
            message_service = MessageService(db)
            
            # Create AI message with job result
            actions_to_execute = result.get("actions_to_execute", [])
            message_data = MessageIn(
                session_id=session_id,
                content=result.get("final_response") or f"Job completed: {job_type}",
                metadata={
                    "job_type": job_type,
                    "agent": result.get("current_agent"),
                    "intent": result.get("current_intent"),
                    "step_count": result.get("step_count"),
                    "token_count": result.get("token_count"),
                    "cost_usd": result.get("cost_usd"),
                    "errors": result.get("errors"),
                    "actions_count": len(actions_to_execute),
                    "requires_approval": any(action.get("requires_approval", False) for action in actions_to_execute)
                }
            )
            
            # Store without triggering another AI response
            await message_service._store_job_message(message_data)
    
    def get_job_status(self) -> dict:
        """Get status of scheduled jobs."""
        if not self.scheduler:
            return {"status": "disabled", "jobs": []}
        
        jobs = []
        for job in self.scheduler.get_jobs():
            jobs.append({
                "id": job.id,
                "name": job.name,
                "next_run": job.next_run_time.isoformat() if job.next_run_time else None,
                "trigger": str(job.trigger)
            })
        
        return {
            "status": "running" if self.scheduler.running else "stopped",
            "jobs": jobs,
            "timezone": settings.scheduler_timezone
        }


# Global scheduler service instance
scheduler_service = SchedulerService()
