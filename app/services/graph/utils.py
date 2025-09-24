"""Utility functions for agent graph operations."""

import asyncio
from typing import Any, Dict

from langchain_core.messages import AIMessage
from langchain_core.tools import tool

from app.logging import get_logger
from .state import AgentState

logger = get_logger(__name__)

# Constants
MAX_SUBGRAPH_TURNS = 4


# Retry mechanism for model and tool calls
async def retry_coroutine(coro, retries=2, backoff=0.5, timeout=30):
    """Retry a coroutine with exponential backoff and timeout.
    
    Args:
        coro: The coroutine to retry
        retries: Number of retry attempts (default: 2)
        backoff: Base backoff delay in seconds (default: 0.5)
        timeout: Timeout in seconds for each attempt (default: 30)
    
    Returns:
        The result of the coroutine
        
    Raises:
        The last exception if all retries fail
    """
    for i in range(retries + 1):
        try:
            # Add soft timeout per operation to prevent hanging
            async with asyncio.timeout(timeout):
                return await coro
        except asyncio.TimeoutError as e:
            if i >= retries:
                logger.error(f"Operation timed out after {retries + 1} attempts (timeout: {timeout}s)")
                raise
            delay = (i + 1) * backoff
            logger.warning(f"Timeout on attempt {i + 1}, retrying in {delay}s")
            await asyncio.sleep(delay)
        except Exception as e:
            if i >= retries:
                logger.error(f"Retry failed after {retries + 1} attempts: {e}")
                raise
            delay = (i + 1) * backoff
            logger.warning(f"Retry attempt {i + 1} failed, retrying in {delay}s: {e}")
            await asyncio.sleep(delay)


# Error tool for LLM recovery
@tool("report_error")
async def report_error(error_message: str) -> dict:
    """Report an error that occurred during processing.
    
    Use this tool when you encounter an error or exception that prevents
    normal operation. This helps the system understand what went wrong
    and potentially recover or provide alternative assistance.
    
    Args:
        error_message: A clear description of the error that occurred
        
    Returns:
        Structured JSON response with error details
    """
    logger.warning(f"LLM reported error: {error_message}")
    return {"ok": False, "type": "llm_error", "message": error_message}


def create_finalizer_node(agent_name: str):
    """Create a finalizer node that formats the agent's last message into final_response.
    
    This ensures each subgraph has a single exit that always sets final_response consistently.
    
    Args:
        agent_name: Name of the agent for logging context
        
    Returns:
        A node function that formats the final response
    """
    def finalizer_node(state: AgentState) -> Dict[str, Any]:
        """Format the agent's last AIMessage into final_response."""
        # Find the last AIMessage (not ToolMessage/SystemMessage)
        messages = state.get("messages", [])
        if not messages:
            return {"final_response": "Task completed"}
        
        # Get the last message and safely extract content
        last_msg = messages[-1]
        final_response = getattr(last_msg, "content", "") or "Task completed"
        
        # Strip sentinel tokens and clean up
        final_response = (final_response
                         .replace("<|END|>", "")
                         .replace("DONE", "")
                         .strip())
        
        # Ensure we have meaningful content
        if not final_response:
            final_response = "Task completed"
        
        # Log the finalization
        logger.debug(f"Finalizing {agent_name} response: {final_response[:100]}...")
        
        return {"final_response": final_response}
    
    return finalizer_node


def exceeded_budget(state: AgentState, agent_name: str) -> bool:
    """Check if agent has exceeded its iteration budget.
    
    Uses a simple counter stored in state instead of parsing message shapes.
    Much more reliable and provider-agnostic.
    
    Returns True if budget exceeded, False otherwise.
    """
    agent_turns = state.get("agent_turns", {})
    return agent_turns.get(agent_name, 0) >= MAX_SUBGRAPH_TURNS
