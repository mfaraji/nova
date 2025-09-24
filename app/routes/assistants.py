"""Assistants routes for LangGraph Agent Chat UI compatibility."""

import asyncio
import json
from datetime import datetime
from typing import AsyncGenerator, List
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app.dependencies import get_request_id
from app.logging import get_logger
from app.config import settings
from app.schemas import MessageIn

logger = get_logger(__name__)
router = APIRouter(tags=["assistants"])


def sse_event(event: str | None, data) -> str:
    """Format data as a Server-Sent Event."""
    payload = json.dumps(data, separators=(",", ":")) if not isinstance(data, str) else data
    if event:
        return f"event: {event}\ndata: {payload}\n\n"
    return f"data: {payload}\n\n"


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
    request: Request,
    # Back-compat: either payload=<json> OR direct query params
    payload: str | None = Query(None, description="JSON payload with prompt and session_id"),
    session_id: str | None = Query(None),
    message: str | None = Query(None, alias="prompt"),  # allow ?message=... or ?prompt=...
    request_id: str = Depends(get_request_id),
):
    """
    Stream chat responses for Agent Chat UI with immediate first bytes and heartbeats.
    
    This robust implementation ensures:
    - Immediate first chunk (priming comment)
    - Regular heartbeats every 5 seconds
    - Proper SSE event formatting
    - Client disconnect detection
    - Integration with existing message service
    """
    
    try:
        # Parse input: prefer explicit params; fallback to JSON payload
        if session_id and (message is not None):
            prompt = message
        elif payload:
            data = json.loads(payload)
            prompt = data.get("prompt") or data.get("message") or ""
            session_id = session_id or data.get("session_id")
        else:
            raise HTTPException(status_code=400, detail="Provide either payload=<json> or session_id & message/prompt")
        
        if not session_id:
            raise HTTPException(status_code=400, detail="session_id required")
        
        async def robust_chat_stream() -> AsyncGenerator[str, None]:
            """Generate robust SSE stream for chat."""
            
            # 1. IMMEDIATE PRIMING BYTES - send a comment line immediately
            yield f": connected {datetime.utcnow().isoformat()}Z\n\n"

            # Optional: init event so the UI can flip to "streaming" instantly
            yield sse_event("data", {"type": "init", "session_id": session_id})
            
            # Create unique stream ID
            stream_id = f"chat_{session_id}_{uuid4()}"
            
            async def heartbeat_generator():
                """Generate heartbeat comments every 5 seconds."""
                while True:
                    await asyncio.sleep(5)
                    # Only check disconnect during heartbeat, not during processing
                    try:
                        if await request.is_disconnected():
                            break
                    except Exception:
                        # If disconnect check fails, continue anyway
                        pass
                    yield f": hb {datetime.utcnow().isoformat()}Z\n\n"
            
            async def chat_processor():
                """Process the chat message and yield events."""
                try:
                    # Send initial ready event
                    yield sse_event("ready", {
                        "ts": datetime.utcnow().timestamp(),
                        "session_id": session_id,
                        "stream_id": stream_id
                    })
                    
                    # Send processing started event
                    yield sse_event("processing_started", {
                        "prompt": prompt[:100] + "..." if len(prompt) > 100 else prompt
                    })
                    
                    # Process the message using streaming graph processing
                    from app.models import AsyncSessionLocal
                    from app.services import MessageService
                    from app.services.graph import create_agent_graph, process_with_graph
                    from app.repositories import MessageRepository, SessionRepository
                    
                    async with AsyncSessionLocal() as bg_db:
                        message_repo = MessageRepository(bg_db)
                        session_repo = SessionRepository(bg_db)
                        
                        # Verify session exists
                        session = await session_repo.get_by_id(UUID(session_id))
                        if not session:
                            yield sse_event("error", {"error": "Session not found"})
                            return
                        
                        # Get next sequence number and create user message
                        next_seq_no = await message_repo.get_next_seq_no(UUID(session_id))
                        user_message = await message_repo.create_user_message(
                            session_id=UUID(session_id),
                            content=prompt,
                            seq_no=next_seq_no,
                            meta_data={"source": "agent_chat_ui", "streaming": True}
                        )
                        
                        # Use streaming graph processing
                        graph = create_agent_graph()
                        final_response = None
                        message_id = str(uuid4())
                        
                        try:
                            # Use non-streaming graph processing with timeout to detect hanging
                            graph_task = asyncio.create_task(
                                process_with_graph(graph, UUID(session_id), prompt)
                            )
                            
                            # Wait for result with timeout
                            try:
                                graph_result = await asyncio.wait_for(graph_task, timeout=30.0)
                                final_response = graph_result.get("final_response") or graph_result.get("supervisor_fallback_response")
                                
                                # If no final_response, check if there are AI messages with content (questions/clarifications)
                                if not final_response and "messages" in graph_result:
                                    messages = graph_result["messages"]
                                    for msg in reversed(messages):  # Check from most recent
                                        if hasattr(msg, 'content') and msg.content and hasattr(msg, 'type') and msg.type == 'ai':
                                            final_response = msg.content
                                            break
                                
                            except asyncio.TimeoutError:
                                # Graph processing is taking too long - likely waiting for user input
                                graph_task.cancel()
                                yield sse_event("error", {
                                    "error": "AI processing timeout",
                                    "details": "The AI may be waiting for additional input or clarification"
                                })
                                return
                            
                            # If we got a response, process it
                            if final_response:
                                # Create agent message in database
                                agent_message = await message_repo.create_agent_message(
                                    message_id=uuid4(),
                                    session_id=UUID(session_id),
                                    content=final_response,
                                    seq_no=next_seq_no + 1,
                                    meta_data={"source": "agent_chat_ui", "streaming": True}
                                )
                                
                                # Commit to database
                                await bg_db.commit()
                                
                                # Stream the response as tokens
                                words = final_response.split(" ")
                                
                                # Send initial data event with metadata
                                yield sse_event("data", {
                                    "type": "agent",
                                    "id": str(agent_message.id),
                                    "metadata": agent_message.meta_data,
                                    "streaming": True
                                })
                                
                                # Stream tokens
                                for i, word in enumerate(words):
                                    yield sse_event("data", {
                                        "type": "token",
                                        "content": word + " ",
                                        "index": i,
                                        "message_id": str(agent_message.id)
                                    })
                                    await asyncio.sleep(0.05)  # Realistic streaming delay
                                
                                # Send final complete message event
                                yield sse_event("data", {
                                    "type": "agent",
                                    "content": final_response,
                                    "id": str(agent_message.id),
                                    "metadata": agent_message.meta_data,
                                    "complete": True
                                })
                                
                                # Send completion event
                                yield sse_event("done", {
                                    "ts": datetime.utcnow().timestamp(),
                                    "message_id": str(agent_message.id),
                                    "total_tokens": len(words)
                                })
                            else:
                                # No final response - AI might be waiting or there was an issue
                                yield sse_event("error", {
                                    "error": "No response received from AI",
                                    "details": "The AI may be waiting for additional input or encountered an issue"
                                })
                                
                        except Exception as e:
                            logger.error(f"Error in streaming graph processing: {e}")
                            yield sse_event("error", {
                                "error": str(e),
                                "details": "Graph processing failed"
                            })
                        
                except Exception as e:
                    logger.error(f"Error in chat processing: {e}")
                    yield sse_event("error", {
                        "error": str(e),
                        "ts": datetime.utcnow().timestamp()
                    })
            
            # Use asyncio to manage both heartbeats and chat processing
            heartbeat_task = None
            chat_task = None
            
            try:
                # Create async iterators
                heartbeat_iter = heartbeat_generator().__aiter__()
                chat_iter = chat_processor().__aiter__()
                
                # Start both tasks
                heartbeat_task = asyncio.create_task(heartbeat_iter.__anext__())
                chat_task = asyncio.create_task(chat_iter.__anext__())
                
                # Process events from both generators
                while True:
                    done, pending = await asyncio.wait(
                        {heartbeat_task, chat_task}, 
                        return_when=asyncio.FIRST_COMPLETED,
                        timeout=2.0  # Longer timeout to be less aggressive
                    )
                    
                    if not done:
                        # timeout path: yield control briefly to avoid busy loop
                        await asyncio.sleep(0)
                        # Only check disconnect on timeout, not during active processing
                        try:
                            if await asyncio.wait_for(request.is_disconnected(), timeout=0.1):
                                logger.debug(f"Client disconnected from chat stream {stream_id}")
                                break
                        except (asyncio.TimeoutError, Exception):
                            pass
                        continue
                    
                    # Process completed tasks
                    for task in done:
                        try:
                            result = task.result()
                            yield result
                            
                            # Restart the appropriate task
                            if task == heartbeat_task:
                                heartbeat_task = asyncio.create_task(heartbeat_iter.__anext__())
                            elif task == chat_task:
                                chat_task = asyncio.create_task(chat_iter.__anext__())
                                
                        except StopAsyncIteration:
                            # Chat processing is complete, only heartbeats continue
                            if task == chat_task:
                                chat_task = None
                            elif task == heartbeat_task:
                                # If heartbeat stops, we're done
                                break
                        except Exception as e:
                            logger.error(f"Error in chat stream task: {e}")
                            yield sse_event("error", {"error": str(e)})
                    
                    # If chat processing is done, exit after a short delay
                    if chat_task is None:
                        await asyncio.sleep(2)  # Give client time to process final events
                        break
                        
            except Exception as e:
                logger.error(f"Error in chat stream generator: {e}")
                yield sse_event("error", {"error": str(e)})
            finally:
                # Cleanup tasks
                if heartbeat_task and not heartbeat_task.done():
                    heartbeat_task.cancel()
                if chat_task and not chat_task.done():
                    chat_task.cancel()
                
                # Send final comment
                yield f": end {datetime.utcnow().isoformat()}Z\n\n"
        
        # Set proper SSE headers
        headers = {
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # Disable nginx buffering
            # If you rely on cookies for auth, set a specific origin and enable credentials:
            # "Access-Control-Allow-Origin": "https://yourapp.example",
            # "Access-Control-Allow-Credentials": "true",
            "Access-Control-Allow-Origin": "*",
        }
        
        logger.debug(f"Starting robust chat stream for session {session_id}")
        return StreamingResponse(
            robust_chat_stream(),
            media_type="text/event-stream; charset=utf-8",
            headers=headers
        )
        
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="Invalid JSON payload")
    except Exception as e:
        logger.error(f"Chat stream failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/stream")
async def stream_alias(
    request: Request,
    session_id: str | None = Query(None),
    message: str | None = Query(None),
    payload: str | None = Query(None),
    request_id: str = Depends(get_request_id)
):
    """
    Alias for /chat/stream to maintain compatibility with existing frontend.
    
    This endpoint accepts the same parameters as /chat/stream but provides
    a shorter URL path that matches frontend expectations.
    """
    return await chat_stream(
        request=request,
        payload=payload,
        session_id=session_id,
        message=message,
        request_id=request_id
    )
