"""Server-Sent Events (SSE) utilities."""

import asyncio
import json
from typing import Any, AsyncGenerator, Dict, Optional

from sse_starlette import EventSourceResponse

from app.logging import get_logger
from app.schemas import StreamEvent

logger = get_logger(__name__)


class SSEManager:
    """Manages Server-Sent Events streaming."""

    def __init__(self):
        self._active_streams: Dict[str, asyncio.Queue] = {}

    async def create_stream(self, stream_id: str) -> asyncio.Queue:
        """Create a new SSE stream."""
        if stream_id in self._active_streams:
            logger.warning(f"Stream {stream_id} already exists, replacing")
            
        queue = asyncio.Queue()
        self._active_streams[stream_id] = queue
        logger.debug(f"Created SSE stream: {stream_id}")
        return queue

    async def send_event(self, stream_id: str, event: StreamEvent) -> None:
        """Send an event to a specific stream."""
        if stream_id not in self._active_streams:
            logger.warning(f"Attempted to send event to non-existent stream: {stream_id}")
            return
            
        try:
            await self._active_streams[stream_id].put(event)
            logger.debug(f"Sent event to stream {stream_id}: {event.event}")
        except Exception as e:
            logger.error(f"Error sending event to stream {stream_id}: {e}")

    async def close_stream(self, stream_id: str) -> None:
        """Close and cleanup a stream."""
        if stream_id in self._active_streams:
            queue = self._active_streams.pop(stream_id)
            # Signal end of stream
            await queue.put(None)
            logger.debug(f"Closed SSE stream: {stream_id}")

    async def stream_generator(self, stream_id: str) -> AsyncGenerator[Dict[str, Any], None]:
        """Generate SSE events for a stream."""
        if stream_id not in self._active_streams:
            logger.error(f"Stream {stream_id} not found")
            return

        queue = self._active_streams[stream_id]
        
        try:
            while True:
                # Wait for next event with timeout
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=30.0)
                    
                    # None signals end of stream
                    if event is None:
                        break
                        
                    # Yield the event data
                    yield {
                        "event": event.event,
                        "data": json.dumps(event.model_dump(), default=str)
                    }
                    
                except asyncio.TimeoutError:
                    # Send keepalive
                    yield {
                        "event": "keepalive",
                        "data": json.dumps({"timestamp": asyncio.get_event_loop().time()})
                    }
                    
        except Exception as e:
            logger.error(f"Error in stream generator for {stream_id}: {e}")
            yield {
                "event": "error",
                "data": json.dumps({"error": str(e)})
            }
        finally:
            # Cleanup
            await self.close_stream(stream_id)

    def create_response(self, stream_id: str) -> EventSourceResponse:
        """Create an EventSourceResponse for the stream."""
        return EventSourceResponse(
            self.stream_generator(stream_id),
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "Access-Control-Allow-Origin": "*",
                "Access-Control-Allow-Headers": "Cache-Control"
            }
        )


# Global SSE manager instance
sse_manager = SSEManager()
