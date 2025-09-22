"""Assistants routes for LangGraph Agent Chat UI compatibility."""

import json
from typing import List
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, HTTPException, Query
from sse_starlette import EventSourceResponse
from pydantic import BaseModel

from app.dependencies import get_request_id, get_message_service
from app.logging import get_logger
from app.config import settings
from app.schemas import MessageIn
from app.utils.sse import sse_manager

logger = get_logger(__name__)
router = APIRouter(tags=["assistants"])


class AssistantInfo(BaseModel):
    """Assistant information."""
    assistant_id: str
    graph_id: str
    name: str
    description: str
    version: str


@router.get("/assistants")
async def list_assistants(
    request_id: str = Depends(get_request_id)
) -> List[AssistantInfo]:
    """List available assistants."""
    
    assistants = [
        AssistantInfo(
            assistant_id="em-agent",
            graph_id="em-agent-graph",
            name="Personal EM Agent",
            description=f"Personal Engineering Manager Agent with {len(settings.get_enabled_agents())} agents and {len(settings.get_enabled_tools())} tools enabled",
            version="0.1.0"
        )
    ]
    
    logger.debug("Listed assistants")
    return assistants


@router.get("/assistants/{assistant_id}")
async def get_assistant(
    assistant_id: str,
    request_id: str = Depends(get_request_id)
) -> AssistantInfo:
    """Get assistant details."""
    
    if assistant_id != "em-agent":
        raise HTTPException(status_code=404, detail="Assistant not found")
    
    return AssistantInfo(
        assistant_id="em-agent",
        graph_id="em-agent-graph",
        name="Personal EM Agent", 
        description=f"Personal Engineering Manager Agent with {len(settings.get_enabled_agents())} agents and {len(settings.get_enabled_tools())} tools enabled",
        version="0.1.0"
    )


@router.get("/chat/stream")
async def chat_stream(
    payload: str = Query(..., description="JSON payload with prompt and session_id"),
    request_id: str = Depends(get_request_id)
) -> EventSourceResponse:
    """Stream chat responses for Agent Chat UI."""
    
    try:
        # Parse the payload
        data = json.loads(payload)
        prompt = data.get("prompt", "")
        session_id = data.get("session_id")
        
        if not session_id:
            raise HTTPException(status_code=400, detail="session_id required in payload")
        
        # Create unique stream ID
        stream_id = f"chat_{session_id}_{uuid4()}"
        
        # Create the stream
        await sse_manager.create_stream(stream_id)
        
        # Start background processing
        async def process_chat_message():
            try:
                from app.models import AsyncSessionLocal
                from app.services import MessageService
                from app.schemas import StreamEvent
                
                async with AsyncSessionLocal() as bg_db:
                    message_service = MessageService(bg_db)
                    
                    # Create message request
                    message_request = MessageIn(
                        session_id=UUID(session_id),
                        content=prompt,
                        metadata={"source": "agent_chat_ui"}
                    )
                    
                    # Process the message
                    response = await message_service.send_message(message_request)
                    
                    # Send the response as SSE in Agent Chat UI format
                    final_event = StreamEvent(
                        event="data",
                        data={
                            "type": "agent",
                            "content": response.content,
                            "id": str(response.id),
                            "metadata": response.metadata
                        },
                        session_id=UUID(session_id),
                        message_id=response.id
                    )
                    
                    await sse_manager.send_event(stream_id, final_event)
                    
            except Exception as e:
                logger.error(f"Chat stream processing failed: {e}")
                error_event = StreamEvent(
                    event="error",
                    data={"error": str(e)},
                    session_id=UUID(session_id) if session_id else None
                )
                await sse_manager.send_event(stream_id, error_event)
            finally:
                await sse_manager.close_stream(stream_id)
        
        import asyncio
        
        # Start background processing
        asyncio.create_task(process_chat_message())
        
        logger.debug(f"Started chat stream for session {session_id}")
        return sse_manager.create_response(stream_id)
        
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="Invalid JSON payload")
    except Exception as e:
        logger.error(f"Chat stream failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
