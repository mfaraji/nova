"""Message management routes."""

import uuid
from typing import List, Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Header
from sse_starlette import EventSourceResponse

from app.dependencies import get_request_id, get_message_service
from app.logging import get_logger
from app.schemas import MessageIn, MessageOut
from app.services import MessageService
from app.utils.sse import sse_manager

logger = get_logger(__name__)
router = APIRouter(tags=["messages"])


@router.get("/messages", response_model=List[MessageOut])
async def list_messages(
    session_id: UUID = Query(description="Session ID to get messages for"),
    limit: int = Query(default=50, le=100),
    message_service: MessageService = Depends(get_message_service),
    request_id: str = Depends(get_request_id)
) -> List[MessageOut]:
    """Get ordered message history for a session."""
    try:
        return await message_service.list_messages(session_id, limit)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.post("/messages", response_model=MessageOut)
async def send_message(
    message_data: MessageIn,
    message_service: MessageService = Depends(get_message_service),
    idempotency_key: Optional[str] = Header(None, alias="Idempotency-Key"),
    request_id: str = Depends(get_request_id)
) -> MessageOut:
    """Send a message and get AI response (non-streaming)."""
    try:
        return await message_service.send_message(message_data, idempotency_key)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.get("/stream")
async def stream_messages(
    session_id: UUID = Query(description="Session ID to stream to"),
    message: str = Query(description="Message content to process"),
    message_service: MessageService = Depends(get_message_service),
    request_id: str = Depends(get_request_id)
) -> EventSourceResponse:
    """Stream AI response for a message using Server-Sent Events."""
    
    # Create unique stream ID
    stream_id = f"{session_id}_{uuid.uuid4()}"
    
    # Create the stream
    await sse_manager.create_stream(stream_id)
    
    # Start background processing using service layer
    import asyncio
    asyncio.create_task(
        message_service.process_streaming_message(session_id, message, stream_id)
    )
    
    logger.debug(f"Started streaming for session {session_id}")
    return sse_manager.create_response(stream_id)
