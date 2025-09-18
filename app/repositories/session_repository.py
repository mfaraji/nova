"""Session repository for database operations."""

from typing import List, Optional
from uuid import UUID

from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.models import Session
from .base_repository import BaseRepository


class SessionRepository(BaseRepository[Session]):
    """Repository for session database operations."""
    
    def __init__(self, db_session: AsyncSession):
        super().__init__(Session, db_session)
    
    async def get_by_id_with_messages(self, session_id: UUID) -> Optional[Session]:
        """Get session by ID with messages loaded."""
        stmt = (
            select(Session)
            .options(selectinload(Session.messages))
            .where(Session.id == session_id)
        )
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()
    
    async def list_recent(self, limit: int = 50) -> List[Session]:
        """List recent sessions ordered by updated_at."""
        stmt = (
            select(Session)
            .options(selectinload(Session.messages))
            .order_by(desc(Session.updated_at))
            .limit(limit)
        )
        result = await self.db.execute(stmt)
        return list(result.scalars().all())
    
    async def create_session(self, title: Optional[str], meta_data: dict) -> Session:
        """Create a new session."""
        session = Session(title=title, meta_data=meta_data)
        return await self.create(session)
    
    async def update_timestamp(self, session: Session) -> Session:
        """Update session's updated_at timestamp."""
        from datetime import datetime
        session.updated_at = datetime.utcnow()
        return await self.update(session)
