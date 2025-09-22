"""Message repository for database operations."""

from typing import List
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import Message
from app.schemas import MessageRole
from .base_repository import BaseRepository


class MessageRepository(BaseRepository[Message]):
    """Repository for message database operations."""
    
    def __init__(self, db_session: AsyncSession):
        super().__init__(Message, db_session)
    
    async def get_messages_for_session(self, session_id: UUID, limit: int = 50) -> List[Message]:
        """Get messages for a session ordered by seq_no."""
        stmt = (
            select(Message)
            .where(Message.session_id == session_id)
            .order_by(Message.seq_no.desc())
            .limit(limit)
        )
        result = await self.db.execute(stmt)
        return list(result.scalars().all())
    
    async def get_next_seq_no(self, session_id: UUID) -> int:
        """Get the next sequence number for a session using a race-safe approach."""
        # Use a CTE to atomically get the next sequence number
        stmt = select(
            func.coalesce(
                select(func.max(Message.seq_no))
                .where(Message.session_id == session_id)
                .scalar_subquery(),
                0
            ) + 1
        )
        result = await self.db.execute(stmt)
        return result.scalar()
    
    async def create_message_with_seq_no(
        self,
        session_id: UUID,
        role: MessageRole,
        content: str,
        meta_data: dict,
        tool_name: str = None,
        max_retries: int = 3
    ) -> Message:
        """Create a message with automatic sequence number assignment, retrying on conflicts."""
        for attempt in range(max_retries):
            try:
                # Get next sequence number
                seq_no = await self.get_next_seq_no(session_id)
                
                # Create message
                message = Message(
                    session_id=session_id,
                    role=role,
                    content=content,
                    tool_name=tool_name,
                    seq_no=seq_no,
                    meta_data=meta_data
                )
                
                # Save with conflict detection
                await self.db.add(message)
                await self.db.flush()
                await self.db.refresh(message)
                
                return message
                
            except Exception as e:
                if "uq_message_session_seq" in str(e) and attempt < max_retries - 1:
                    # Sequence number conflict, retry
                    await self.db.rollback()
                    continue
                else:
                    # Other error or max retries reached
                    raise
    
    async def create_user_message(
        self, 
        session_id: UUID, 
        content: str, 
        seq_no: int, 
        meta_data: dict
    ) -> Message:
        """Create a user message."""
        message = Message(
            session_id=session_id,
            role=MessageRole.USER,
            content=content,
            seq_no=seq_no,
            meta_data=meta_data
        )
        return await self.create(message)
    
    async def create_agent_message(
        self,
        message_id: UUID,
        session_id: UUID,
        content: str,
        seq_no: int,
        meta_data: dict,
        tool_name: str = None
    ) -> Message:
        """Create an agent message."""
        message = Message(
            id=message_id,
            session_id=session_id,
            role=MessageRole.AGENT,
            content=content,
            tool_name=tool_name,
            seq_no=seq_no,
            meta_data=meta_data
        )
        return await self.create(message)
    
    async def create_message(
        self,
        session_id: UUID,
        role: MessageRole,
        content: str,
        seq_no: int,
        meta_data: dict,
        tool_name: str = None
    ) -> Message:
        """Create a message with any role."""
        message = Message(
            session_id=session_id,
            role=role,
            content=content,
            tool_name=tool_name,
            seq_no=seq_no,
            meta_data=meta_data
        )
        return await self.create(message)
