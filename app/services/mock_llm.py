"""Mock LLM service for testing and development."""

import asyncio
import uuid
from datetime import datetime
from typing import AsyncGenerator, Optional
from uuid import UUID

from app.logging import get_logger
from app.schemas import MessageOut, MessageRole, StreamEvent, StreamTokenEvent, StreamFinalEvent
from app.utils.sse import sse_manager

logger = get_logger(__name__)


class MockLLMService:
    """Mock LLM service that echoes user input with streaming."""

    async def process_message(
        self, 
        session_id: UUID, 
        user_message: str,
        stream_id: Optional[str] = None
    ) -> MessageOut:
        """Process a user message and return AI response."""
        
        # Create AI response message
        ai_message_id = uuid.uuid4()
        
        # Generate response content (echo with some variation)
        response_content = f"I received your message: '{user_message}'. This is a mock AI response for testing purposes."
        
        # If streaming is requested, stream the response
        if stream_id:
            await self._stream_response(
                stream_id=stream_id,
                session_id=session_id,
                message_id=ai_message_id,
                content=response_content
            )
        
        # Create the final message
        ai_message = MessageOut(
            id=ai_message_id,
            session_id=session_id,
            role=MessageRole.AGENT,
            content=response_content,
            tool_name=None,
            seq_no=0,  # This will be set properly when saving to DB
            metadata={"model": "mock", "provider": "mock"},
            created_at=datetime.utcnow()
        )
        
        logger.debug(f"Mock LLM processed message for session {session_id}")
        return ai_message

    async def _stream_response(
        self,
        stream_id: str,
        session_id: UUID,
        message_id: UUID,
        content: str
    ) -> None:
        """Stream the response token by token."""
        
        # Split content into tokens (simple word-based tokenization)
        tokens = content.split()
        
        logger.debug(f"Starting to stream {len(tokens)} tokens for message {message_id}")
        
        # Stream each token with a small delay
        for i, token in enumerate(tokens):
            # Add space before token (except first)
            if i > 0:
                token = " " + token
                
            # Create token event
            token_event = StreamEvent(
                event="token",
                data=StreamTokenEvent(
                    token=token,
                    message_id=message_id
                ).model_dump(),
                session_id=session_id,
                message_id=message_id
            )
            
            # Send token event
            await sse_manager.send_event(stream_id, token_event)
            
            # Small delay to simulate real streaming
            await asyncio.sleep(0.05)
        
        # Send final event
        final_message = MessageOut(
            id=message_id,
            session_id=session_id,
            role=MessageRole.AGENT,
            content=content,
            tool_name=None,
            seq_no=0,  # Will be set properly when saving to DB
            metadata={"model": "mock", "provider": "mock"},
            created_at=datetime.utcnow()
        )
        
        final_event = StreamEvent(
            event="final",
            data=StreamFinalEvent(message=final_message).model_dump(),
            session_id=session_id,
            message_id=message_id
        )
        
        await sse_manager.send_event(stream_id, final_event)
        logger.debug(f"Completed streaming for message {message_id}")


# Global mock LLM service instance
mock_llm_service = MockLLMService()
