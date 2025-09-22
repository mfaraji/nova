"""Message service for business logic."""

import uuid
from typing import List, Optional
from uuid import UUID

from langchain_core.messages import HumanMessage
from sqlalchemy.ext.asyncio import AsyncSession

from app.repositories import MessageRepository, SessionRepository
from app.schemas import MessageIn, MessageOut, MessageRole
from app.services.graph import create_agent_graph, process_with_graph
from app.services.llm_service import llm_service
from app.services.mock_llm import mock_llm_service
from app.utils.idempotency import idempotency_cache
from app.logging import get_logger

logger = get_logger(__name__)


class MessageService:
    """Service for message business logic."""
    
    def __init__(self, db_session: AsyncSession):
        self.db = db_session
        self.message_repo = MessageRepository(db_session)
        self.session_repo = SessionRepository(db_session)
        self._graph = None
    
    async def _get_graph(self):
        """Get the compiled graph, creating it if necessary."""
        if self._graph is None:
            self._graph = await create_agent_graph()
        return self._graph
    
    async def list_messages(self, session_id: UUID, limit: int = 50) -> List[MessageOut]:
        """Get ordered message history for a session."""
        # Verify session exists
        session = await self.session_repo.get_by_id(session_id)
        if not session:
            raise ValueError("Session not found")
        
        messages = await self.message_repo.get_messages_for_session(session_id, limit)
        
        message_objects = [
            MessageOut(
                id=msg.id,
                session_id=msg.session_id,
                role=msg.role,
                content=msg.content,
                tool_name=msg.tool_name,
                seq_no=msg.seq_no,
                metadata=msg.meta_data,
                created_at=msg.created_at
            )
            for msg in messages
        ]
        
        logger.debug(f"Listed {len(message_objects)} messages for session {session_id}")
        return message_objects
    
    async def send_message(
        self, 
        message_data: MessageIn, 
        idempotency_key: Optional[str] = None
    ) -> MessageOut:
        """Send a message and get AI response (non-streaming)."""
        session_id = message_data.session_id
        
        # Check idempotency
        if idempotency_key:
            cached_result = idempotency_cache.get(idempotency_key)
            if cached_result:
                logger.debug(f"Returning cached result for idempotency key: {idempotency_key}")
                return MessageOut(**cached_result)
        
        # Verify session exists
        session = await self.session_repo.get_by_id(session_id)
        if not session:
            raise ValueError("Session not found")
        
        # Get next sequence number
        next_seq_no = await self.message_repo.get_next_seq_no(session_id)
        
        # Create human message
        user_message = await self.message_repo.create_user_message(
            session_id=session_id,
            content=message_data.content,
            seq_no=next_seq_no,
            meta_data=message_data.metadata
        )
        
        # Process with LangGraph multi-agent system
        graph = await self._get_graph()
        graph_result = await process_with_graph(
            graph=graph,
            session_id=session_id,
            user_message=message_data.content,
            user_id=None  # TODO: Add user management
        )
        
        # Create AI message from graph result
        agent_message = await self.message_repo.create_agent_message(
            message_id=uuid.uuid4(),
            session_id=session_id,
            content=graph_result.get("final_response") or graph_result.get("supervisor_fallback_response") or "🤔 I processed your request, but I'm not sure what to say about it!",
            seq_no=next_seq_no + 1,
            meta_data={
                "agent": graph_result.get("current_agent"),
                "intent": graph_result.get("current_intent"),
                "step_count": graph_result.get("step_count"),
                "token_count": graph_result.get("token_count"),
                "cost_usd": graph_result.get("cost_usd"),
                "errors": graph_result.get("errors")
            }
        )
        
        # Update session timestamp
        await self.session_repo.update_timestamp(session)
        
        # Commit all changes
        await self.db.commit()
        
        # Create response
        agent_message_out = MessageOut(
            id=agent_message.id,
            session_id=agent_message.session_id,
            role=agent_message.role,
            content=agent_message.content,
            tool_name=agent_message.tool_name,
            seq_no=agent_message.seq_no,
            metadata=agent_message.meta_data,
            created_at=agent_message.created_at
        )
        
        # Cache result if idempotency key provided
        if idempotency_key:
            idempotency_cache.set(idempotency_key, agent_message_out.model_dump())
        
        logger.debug(f"Processed message for session {session_id}")
        return agent_message_out
    
    async def _store_job_message(self, message_data: MessageIn) -> None:
        """Store a job result message without triggering AI response."""
        session_id = message_data.session_id
        
        # Verify session exists
        session = await self.session_repo.get_by_id(session_id)
        if not session:
            raise ValueError("Session not found")
        
        # Get next sequence number
        next_seq_no = await self.message_repo.get_next_seq_no(session_id)
        
        # Create system message (not human, so no AI response triggered)
        system_message = await self.message_repo.create_message(
            session_id=session_id,
            role=MessageRole.SYSTEM,
            content=message_data.content,
            seq_no=next_seq_no,
            meta_data=message_data.metadata
        )
        
        # Update session timestamp
        await self.session_repo.update_timestamp(session)
        
        # Commit changes
        await self.db.commit()
        
        logger.debug(f"Stored job message for session {session_id}")
    
    async def process_streaming_message(self, session_id: UUID, message: str, stream_id: str) -> None:
        """Process a streaming message in the background."""
        from app.models import AsyncSessionLocal
        from app.utils.sse import sse_manager
        from app.schemas import StreamEvent
        
        # Create new DB session for background task
        async with AsyncSessionLocal() as bg_db:
            try:
                message_repo = MessageRepository(bg_db)
                session_repo = SessionRepository(bg_db)
                
                # Send start event
                await sse_manager.send_event(stream_id, StreamEvent(
                    event="start",
                    data={"message": "Processing message..."},
                    session_id=session_id
                ))
                
                # Get session
                session = await session_repo.get_by_id(session_id)
                if not session:
                    logger.error(f"Session {session_id} not found for streaming")
                    await sse_manager.send_event(stream_id, StreamEvent(
                        event="error",
                        data={"error": "Session not found"},
                        session_id=session_id
                    ))
                    await sse_manager.close_stream(stream_id)
                    return
                
                # Get next sequence number
                next_seq_no = await message_repo.get_next_seq_no(session_id)
                
                # Create human message
                user_message = await message_repo.create_user_message(
                    session_id=session_id,
                    content=message,
                    seq_no=next_seq_no,
                    meta_data={}
                )
                
                # Send processing event
                await sse_manager.send_event(stream_id, StreamEvent(
                    event="processing",
                    data={"message": "Generating AI response..."},
                    session_id=session_id
                ))
                
                # Process with LangGraph multi-agent system
                graph = await self._get_graph()
                graph_result = await process_with_graph(
                    graph=graph,
                    session_id=session_id,
                    user_message=message,
                    user_id=None
                )
                
                # Create AI message from graph result
                agent_message_id = uuid.uuid4()
                ai_content = graph_result.get("final_response") or graph_result.get("supervisor_fallback_response") or "🤔 I processed your request, but I'm not sure what to say about it!"
                
                agent_message = await message_repo.create_agent_message(
                    message_id=agent_message_id,
                    session_id=session_id,
                    content=ai_content,
                    seq_no=next_seq_no + 1,
                    meta_data={
                        "agent": graph_result.get("current_agent"),
                        "intent": graph_result.get("current_intent"),
                        "step_count": graph_result.get("step_count"),
                        "token_count": graph_result.get("token_count"),
                        "cost_usd": graph_result.get("cost_usd"),
                        "errors": graph_result.get("errors"),
                        "streaming": True
                    }
                )
                
                # Update session timestamp
                await session_repo.update_timestamp(session)
                
                # Commit all changes
                await bg_db.commit()
                
                # Send the AI response as streaming tokens (simulate streaming)
                words = ai_content.split()
                for i, word in enumerate(words):
                    token = word + (" " if i < len(words) - 1 else "")
                    await sse_manager.send_event(stream_id, StreamEvent(
                        event="data",
                        data={
                            "event": "data",
                            "data": {
                                "type": "agent",
                                "content": token,
                                "id": str(agent_message_id),
                                "metadata": {
                                    "agent": graph_result.get("current_agent"),
                                    "intent": graph_result.get("current_intent"),
                                    "is_partial": i < len(words) - 1
                                }
                            }
                        },
                        session_id=session_id,
                        message_id=agent_message_id
                    ))
                    
                    # Small delay to simulate realistic streaming
                    import asyncio
                    await asyncio.sleep(0.05)
                
                # Send final event
                await sse_manager.send_event(stream_id, StreamEvent(
                    event="end",
                    data={
                        "event": "end",
                        "message_id": str(agent_message_id),
                        "total_tokens": len(words)
                    },
                    session_id=session_id,
                    message_id=agent_message_id
                ))
                
                # Close the stream
                await sse_manager.close_stream(stream_id)
                
                logger.debug(f"Processed streaming message for session {session_id}")
                
            except Exception as e:
                logger.error(f"Error processing streaming message: {e}")
                await bg_db.rollback()
                
                # Send error event
                await sse_manager.send_event(stream_id, StreamEvent(
                    event="error",
                    data={"error": str(e)},
                    session_id=session_id
                ))
                await sse_manager.close_stream(stream_id)
                raise
