"""Assistants routes for LangGraph Agent Chat UI compatibility."""

import asyncio
import json
from datetime import datetime
from typing import AsyncGenerator, List
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from langchain.callbacks.base import AsyncCallbackHandler
from langchain_google_vertexai import ChatVertexAI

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


class SSETokenStreamer(AsyncCallbackHandler):
    """
    LangChain async callback that pushes tokens into an asyncio.Queue
    for the SSE generator to consume and forward to the client.
    """
    def __init__(self, queue: asyncio.Queue):
        self.queue = queue

    async def on_llm_new_token(self, token: str, **kwargs):
        # push raw token event; the SSE layer will format it
        await self.queue.put({"type": "token", "content": token})

    async def on_llm_end(self, response, **kwargs):
        # DON'T signal end here! The LLM finishing means it finished generating
        # the structured output (thought + action), NOT the final user-facing message.
        # The producer will signal end after extracting and streaming the final content.
        pass
        
    async def on_llm_error(self, error: Exception, **kwargs):
        # Signal error in the token stream
        await self.queue.put({"type": "error", "error": str(error)})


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
                        
                        # Use the graph for streaming to get full tool/memory support
                        from app.services.graph.graph import create_react_graph
                        from langchain_core.messages import HumanMessage
                        
                        # Announce streaming metadata to the client
                        yield sse_event("data", {
                            "type": "agent",
                            "metadata": {"source": "agent_chat_ui", "streaming": True},
                            "streaming": True
                        })

                        # Prepare a queue for token events from the callback
                        token_queue: asyncio.Queue = asyncio.Queue()
                        streamer = SSETokenStreamer(token_queue)
                        
                        # Start the LLM call in the background using the graph
                        # Note: full_chunks will contain tokens from the LLM streaming callback
                        # BUT: For supervisor with structured output, those tokens are JSON metadata
                        # (thought + action), NOT the final user-facing content!
                        # We'll use the final content extracted from graph result instead.
                        full_chunks: list[str] = []

                        async def graph_producer():
                            """Run the graph and stream the final response."""
                            try:
                                logger.debug(f"Starting graph streaming for prompt: {prompt[:100]}...")
                                
                                # Create the graph
                                graph = await create_react_graph()
                                
                                # Run the graph with streaming callback
                                # Note: The callback will receive structured output tokens (JSON),
                                # not the final user-facing message
                                from langchain_core.runnables import RunnableConfig
                                config = RunnableConfig(
                                    callbacks=[streamer],
                                    configurable={
                                        "thread_id": session_id,  # Required for checkpointing
                                        "user_id": None  # TODO: Get from auth
                                    }
                                )
                                
                                result = await graph.ainvoke(
                                    {
                                        "session_id": UUID(session_id),
                                        "user_id": None,  # TODO: Get from auth
                                        "messages": [HumanMessage(content=prompt)]
                                    },
                                    config=config
                                )
                                
                                # IMPORTANT: Clear full_chunks before extracting final content
                                # The chunks collected so far are from structured output (JSON),
                                # not the user-facing message!
                                num_cleared = len(full_chunks)
                                full_chunks.clear()
                                logger.debug(f"Cleared {num_cleared} structured output chunks, extracting final content")
                                
                                # Extract the final response from graph result
                                messages = result.get("messages", [])
                                final_content = ""
                                if messages:
                                    last_message = messages[-1]
                                    if hasattr(last_message, "content"):
                                        final_content = last_message.content
                                        logger.info(f"Graph produced final content: {len(final_content)} chars - '{final_content[:100]}...'")
                                        
                                        # Stream the final content for better UX
                                        if final_content:
                                            logger.info("Streaming final response from graph result")
                                            # Stream in small chunks for better performance
                                            chunk_size = 3  # characters per chunk for smoother streaming
                                            for i in range(0, len(final_content), chunk_size):
                                                chunk = final_content[i:i+chunk_size]
                                                await token_queue.put({"type": "token", "content": chunk})
                                                # Let consumer handle appending to full_chunks
                                        else:
                                            logger.warning("Graph completed but no content in final message")
                                
                                logger.debug(f"Graph streaming completed. Signaling end.")
                                # Signal end of stream
                                await token_queue.put({"type": "end"})
                            except Exception as e:
                                logger.error(f"Error in graph producer: {e}")
                                await token_queue.put({"type": "error", "error": str(e)})
                                await token_queue.put({"type": "end"})

                        # Consumer of the token queue -> yields SSE tokens to client and accumulates full text
                        async def token_consumer():
                            while True:
                                evt = await token_queue.get()
                                if evt is None:
                                    break
                                if evt.get("type") == "token":
                                    tok = evt.get("content", "")
                                    full_chunks.append(tok)
                                    logger.debug(f"Received token: {tok[:50]}... (total chunks: {len(full_chunks)})")
                                    # send each token to front-end
                                    yield sse_event("data", {
                                        "type": "token",
                                        "content": tok,
                                    })
                                elif evt.get("type") == "error":
                                    logger.error(f"Token stream error: {evt.get('error')}")
                                    yield sse_event("error", {"error": evt.get("error")})
                                    break
                                elif evt.get("type") == "end":
                                    # producer finished
                                    logger.debug(f"Stream ended. Total chunks received: {len(full_chunks)}")
                                    break

                        # Run producer and consume tokens concurrently until end
                        producer_task = asyncio.create_task(graph_producer())
                        consumer_iter = token_consumer().__aiter__()
                        while True:
                            try:
                                chunk = await consumer_iter.__anext__()
                                # each chunk is already an SSE-formatted string from sse_event()
                                yield chunk
                            except StopAsyncIteration:
                                break
                            except Exception as e:
                                logger.error(f"Error consuming token stream: {e}")
                                yield sse_event("error", {"error": str(e)})
                                break

                        # Ensure producer is done
                        try:
                            await producer_task
                        except Exception as e:
                            logger.error(f"Graph producer failed: {e}")
                            yield sse_event("error", {"error": str(e)})

                        # Build full text and persist to DB (mirrors your previous logic)
                        final_response = "".join(full_chunks)
                        logger.info(f"Stream complete. Full response length: {len(final_response)} chars, chunks: {len(full_chunks)}")
                        
                        # If no content was streamed, provide a fallback message
                        if not final_response or final_response.strip() == "":
                            logger.warning(f"No content received from LLM streaming for session {session_id}")
                            final_response = "I apologize, but I couldn't generate a response. Please try again."

                        # Create agent message in database
                        agent_message = await message_repo.create_agent_message(
                            message_id=uuid4(),
                            session_id=UUID(session_id),
                            content=final_response,
                            seq_no=next_seq_no + 1,
                            meta_data={"source": "agent_chat_ui", "streaming": True}
                        )
                        await bg_db.commit()
                        
                        logger.debug(f"Created agent message {agent_message.id} with content length: {len(final_response)}")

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
                            "total_tokens": len(full_chunks)
                        })
                        # -------------------- REAL LANGCHAIN STREAMING END --------------------
                        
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
