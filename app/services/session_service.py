"""Session service for business logic."""

from typing import List, Optional
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.repositories import SessionRepository
from app.schemas import SessionCreate, SessionOut, SessionSummary
from app.logging import get_logger

logger = get_logger(__name__)


class SessionService:
    """Service for session business logic."""
    
    def __init__(self, db_session: AsyncSession):
        self.db = db_session
        self.repository = SessionRepository(db_session)
    
    async def create_session(self, session_data: SessionCreate) -> dict[str, UUID]:
        """Create a new chat session."""
        session = await self.repository.create_session(
            title=session_data.title,
            meta_data=session_data.metadata
        )
        
        await self.db.commit()
        
        logger.debug(f"Created new session: {session.id}")
        return {"session_id": session.id}
    
    async def list_sessions(self, limit: int = 50) -> List[SessionSummary]:
        """List recent chat sessions."""
        sessions = await self.repository.list_recent(limit)
        
        session_summaries = [
            SessionSummary(
                id=session.id,
                title=session.title,
                created_at=session.created_at,
                updated_at=session.updated_at,
                message_count=session.message_count
            )
            for session in sessions
        ]
        
        logger.debug(f"Listed {len(session_summaries)} sessions")
        return session_summaries
    
    async def get_session(self, session_id: UUID) -> Optional[SessionOut]:
        """Get session by ID."""
        session = await self.repository.get_by_id_with_messages(session_id)
        
        if not session:
            return None
        
        session_out = SessionOut(
            id=session.id,
            title=session.title,
            metadata=session.meta_data,
            created_at=session.created_at,
            updated_at=session.updated_at,
            message_count=session.message_count
        )
        
        logger.debug(f"Retrieved session: {session_id}")
        return session_out
    
    async def update_session_timestamp(self, session_id: UUID) -> None:
        """Update session's last updated timestamp."""
        session = await self.repository.get_by_id(session_id)
        if session:
            await self.repository.update_timestamp(session)
            await self.db.commit()
    
    async def delete_session(self, session_id: UUID) -> bool:
        """Delete a session and all its messages."""
        session = await self.repository.get_by_id(session_id)
        
        if not session:
            logger.warning(f"Session not found for deletion: {session_id}")
            return False
        
        await self.repository.delete(session)
        await self.db.commit()
        
        logger.info(f"Deleted session: {session_id}")
        return True