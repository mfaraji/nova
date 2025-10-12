"""Thread management routes (LangGraph compatible)."""

from typing import List
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query

from app.dependencies import get_request_id, get_session_service, get_message_service
from app.logging import get_logger
from app.schemas import SessionCreate, SessionOut, SessionSummary
from app.services import SessionService, MessageService

logger = get_logger(__name__)

# Keep both endpoints for backward compatibility  
sessions_router = APIRouter(prefix="/sessions", tags=["sessions"])
threads_router = APIRouter(prefix="/threads", tags=["threads"])

# Use sessions_router as the main router for backward compatibility
router = sessions_router


# ================================
# SESSIONS ENDPOINTS (Original API)
# ================================

@router.post("", response_model=dict[str, UUID])
async def create_session(
    session_data: SessionCreate,
    session_service: SessionService = Depends(get_session_service),
    request_id: str = Depends(get_request_id)
) -> dict[str, UUID]:
    """Create a new chat session."""
    return await session_service.create_session(session_data)


@router.get("", response_model=List[SessionSummary])
async def list_sessions(
    limit: int = Query(default=50, le=100),
    session_service: SessionService = Depends(get_session_service),
    request_id: str = Depends(get_request_id)
) -> List[SessionSummary]:
    """List recent chat sessions."""
    return await session_service.list_sessions(limit)


@router.get("/{session_id}", response_model=SessionOut)
async def get_session(
    session_id: UUID,
    session_service: SessionService = Depends(get_session_service),
    request_id: str = Depends(get_request_id)
) -> SessionOut:
    """Get session metadata and basic info."""
    session = await session_service.get_session(session_id)
    
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    
    return session


@router.delete("/{session_id}", status_code=204)
async def delete_session(
    session_id: UUID,
    session_service: SessionService = Depends(get_session_service),
    request_id: str = Depends(get_request_id)
) -> None:
    """Delete a session and all its messages."""
    success = await session_service.delete_session(session_id)
    
    if not success:
        raise HTTPException(status_code=404, detail="Session not found")
    
    return None


# ================================
# THREADS ENDPOINTS (LangGraph Compatible)
# ================================

@threads_router.post("", response_model=dict[str, str])
async def create_thread(
    session_data: SessionCreate,
    session_service: SessionService = Depends(get_session_service),
    request_id: str = Depends(get_request_id)
) -> dict[str, str]:
    """Create a new thread (LangGraph compatible)."""
    result = await session_service.create_session(session_data)
    return {"thread_id": str(result["session_id"])}


@threads_router.get("", response_model=List[dict])
async def list_threads(
    limit: int = Query(default=50, le=100),
    session_service: SessionService = Depends(get_session_service),
    request_id: str = Depends(get_request_id)
) -> List[dict]:
    """List recent threads (LangGraph compatible)."""
    sessions = await session_service.list_sessions(limit)
    
    return [
        {
            "thread_id": str(session.id),
            "created_at": session.created_at.isoformat(),
            "updated_at": session.updated_at.isoformat(),
            "metadata": {"title": session.title, "message_count": session.message_count}
        }
        for session in sessions
    ]


@threads_router.get("/{thread_id}", response_model=dict)
async def get_thread(
    thread_id: str,
    session_service: SessionService = Depends(get_session_service),
    request_id: str = Depends(get_request_id)
) -> dict:
    """Get thread details (LangGraph compatible)."""
    try:
        session_uuid = UUID(thread_id)
        session = await session_service.get_session(session_uuid)
        
        if not session:
            raise HTTPException(status_code=404, detail="Thread not found")
        
        return {
            "thread_id": thread_id,
            "created_at": session.created_at.isoformat(),
            "updated_at": session.updated_at.isoformat(),
            "metadata": {"title": session.title, "message_count": session.message_count}
        }
        
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid thread ID format")


@threads_router.post("/{thread_id}/runs", response_model=dict)
async def create_run(
    thread_id: str,
    run_data: dict,
    message_service: MessageService = Depends(get_message_service),
    request_id: str = Depends(get_request_id)
) -> dict:
    """Create a run (send message) - LangGraph compatible."""
    try:
        from app.schemas import MessageIn
        from uuid import uuid4
        
        session_uuid = UUID(thread_id)
        
        # Extract message content from LangGraph format
        if "input" in run_data:
            content = run_data["input"]
            if isinstance(content, dict):
                # Handle different input formats
                if "messages" in content:
                    messages = content["messages"]
                    if messages and isinstance(messages, list):
                        content = messages[-1].get("content", str(content))
                    else:
                        content = str(messages)
                elif "prompt" in content:
                    content = content["prompt"]
                else:
                    content = str(content)
            else:
                content = str(content)
        else:
            content = str(run_data)
        
        # Create message request
        message_request = MessageIn(
            session_id=session_uuid,
            content=content,
            metadata=run_data.get("metadata", {"source": "agent_chat_ui"})
        )
        
        # Process the message
        response = await message_service.send_message(message_request)
        
        run_id = str(uuid4())
        
        return {
            "run_id": run_id,
            "thread_id": thread_id,
            "assistant_id": run_data.get("assistant_id", "em-agent"),
            "status": "completed",
            "created_at": response.created_at.isoformat(),
            "output": {
                "content": response.content,
                "metadata": response.metadata
            }
        }
        
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Run creation failed: {e}")
        raise HTTPException(status_code=500, detail="Run creation failed")


@threads_router.get("/{thread_id}/runs", response_model=List[dict])
async def list_runs(
    thread_id: str,
    message_service: MessageService = Depends(get_message_service),
    request_id: str = Depends(get_request_id)
) -> List[dict]:
    """List runs for a thread (LangGraph compatible)."""
    try:
        session_uuid = UUID(thread_id)
        messages = await message_service.list_messages(session_uuid, limit=50)
        
        # Convert messages to run format
        runs = []
        for msg in messages:
            if msg.role == "agent":  # Only agent messages represent completed runs
                runs.append({
                    "run_id": str(msg.id),
                    "thread_id": thread_id,
                    "assistant_id": "em-agent",
                    "status": "completed",
                    "created_at": msg.created_at.isoformat(),
                    "output": {
                        "content": msg.content,
                        "metadata": msg.metadata
                    }
                })
        
        return runs
        
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid thread ID format")


@threads_router.get("/{thread_id}/messages", response_model=List[dict])
async def get_thread_messages(
    thread_id: str,
    message_service: MessageService = Depends(get_message_service),
    request_id: str = Depends(get_request_id)
) -> List[dict]:
    """Get messages for a thread in LangGraph format."""
    try:
        session_uuid = UUID(thread_id)
        messages = await message_service.list_messages(session_uuid, limit=50)
        
        # Convert to LangGraph message format
        langgraph_messages = []
        for msg in messages:
            langgraph_messages.append({
                "id": str(msg.id),
                "type": "user" if msg.role == "user" else "agent",
                "content": msg.content,
                "created_at": msg.created_at.isoformat(),
                "metadata": msg.metadata
            })
        
        return langgraph_messages
        
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid thread ID format")
