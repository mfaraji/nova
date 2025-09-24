# app/services/graph/graph.py
from __future__ import annotations
import os
from typing import Dict, Any, List, Optional
from uuid import UUID

from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langchain_core.messages import BaseMessage, HumanMessage
import psycopg
from psycopg.rows import dict_row
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

from app.config import settings
from app.logging import get_logger
from app.services.tools.registry import tool_registry
from app.services.llm_service import llm_service
from .state import AgentState
from .supervisor import supervisor_node  # ReAct supervisor that emits tool call or final answer

logger = get_logger(__name__)

# Global checkpointer instance
_postgres_saver: Optional[AsyncPostgresSaver] = None

async def setup_checkpointer() -> Optional[AsyncPostgresSaver]:
    """Setup PostgreSQL checkpointer for conversation persistence."""
    global _postgres_saver
    
    if _postgres_saver is not None:
        return _postgres_saver
    
    try:
        # Get database URL from settings or environment
        db_url = getattr(settings, 'database_url', None) or os.environ.get('DATABASE_URL')
        if not db_url:
            logger.warning("No database URL found, checkpointing disabled")
            return None
            
        # Create async connection with autocommit for checkpointer
        aconn = await psycopg.AsyncConnection.connect(
            db_url,
            autocommit=True,
            row_factory=dict_row
        )
        
        # Create checkpointer and setup tables
        _postgres_saver = AsyncPostgresSaver(aconn)
        await _postgres_saver.setup()
        
        logger.info("PostgreSQL checkpointer setup completed")
        return _postgres_saver
        
    except Exception as e:
        logger.error(f"Failed to setup checkpointer: {e}")
        return None

async def get_checkpointer() -> Optional[AsyncPostgresSaver]:
    """Get the checkpointer instance, setting it up if needed."""
    global _postgres_saver
    
    if _postgres_saver is None:
        _postgres_saver = await setup_checkpointer()
    
    return _postgres_saver

async def shutdown_checkpointer() -> None:
    """Shutdown the checkpointer and close the async PostgreSQL connection."""
    global _postgres_saver
    
    if _postgres_saver is not None:
        try:
            if hasattr(_postgres_saver, 'conn') and _postgres_saver.conn:
                await _postgres_saver.conn.close()
                logger.info("PostgreSQL checkpointer connection closed")
            _postgres_saver = None
        except Exception as e:
            logger.error(f"Error closing checkpointer connection: {e}")

def _should_call_tools(state: Dict[str, Any]) -> str:
    """Decide whether to execute a tool or end."""
    msgs: List[BaseMessage] = state.get("messages", [])
    if not msgs:
        return "end"
    last = msgs[-1]
    if getattr(last, "tool_calls", None):
        return "tools"
    return "end"

async def create_react_graph(llm=None):
    """Create the ReAct LangGraph workflow with central brain + tools architecture.
    
    Args:
        llm: Optional LLM instance (for backwards compatibility, ignored in ReAct architecture)
    """
    # 1) Prepare LLM and toolbox
    supervisor_llm = llm_service.get_agent_llm("supervisor")
    tools = tool_registry.get_tools_for_capability("general")  # Use available method
    tool_node = ToolNode(tools)

    # 2) Build graph
    g = StateGraph(AgentState)

    async def _supervisor_adapter(state: AgentState) -> Dict[str, Any]:
        """Adapter allows dependency injection without globals."""
        return await supervisor_node(state, llm=supervisor_llm)

    g.add_node("supervisor", _supervisor_adapter)
    g.add_node("tools", tool_node)

    g.set_entry_point("supervisor")

    g.add_conditional_edges(
        "supervisor",
        _should_call_tools,
        {"tools": "tools", "end": END},
    )
    g.add_edge("tools", "supervisor")

    # Get checkpointer for persistence
    checkpointer = await get_checkpointer()
    
    # Compile the graph with checkpointer if available
    if checkpointer:
        compiled_graph = g.compile(checkpointer=checkpointer)
        logger.info("ReAct LangGraph workflow compiled successfully with PostgreSQL checkpointing")
    else:
        compiled_graph = g.compile()
        logger.info("ReAct LangGraph workflow compiled successfully without checkpointing")
    
    return compiled_graph

# Backwards compatibility - alias for existing code
def create_agent_graph(llm=None, llm_resolver=None):
    """Legacy function name that creates a ReAct graph synchronously.
    
    Args:
        llm: Optional LLM instance (for backwards compatibility, ignored)
        llm_resolver: Optional LLM resolver (for backwards compatibility, ignored)
    """
    import asyncio
    
    # Handle case where we're already in an async context
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        # No running loop, create new one
        return asyncio.run(create_react_graph(llm))
    else:
        # Running loop exists, create task
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor() as executor:
            future = executor.submit(asyncio.run, create_react_graph(llm))
            return future.result()

# Helper functions for direct usage
async def run_once(graph, session_id: UUID, user_message: str, user_id: str | None = None) -> AgentState:
    """Run a single message through the ReAct graph."""
    state = AgentState(
        session_id=session_id, 
        user_id=user_id, 
        messages=[HumanMessage(content=user_message)],
        agent_turns={}  # Initialize to avoid KeyError
    )
    
    # Configuration for checkpointing with thread_id
    config = {
        "configurable": {
            "thread_id": str(session_id),
            "user_id": user_id
        },
        "tags": ["chat-session", f"user:{user_id}"] if user_id else ["chat-session"],
        "metadata": {
            "user_id": user_id,
            "session_id": str(session_id),
            "message_length": len(user_message)
        }
    }
    
    try:
        result = await graph.ainvoke(state, config=config)
        return result
    except Exception as e:
        logger.error(f"Error in graph processing: {e}")
        # Return error state
        return {
            "session_id": session_id,
            "user_id": user_id,
            "messages": state.get("messages", []) if isinstance(state, dict) else getattr(state, 'messages', []),
            "errors": [f"Graph processing failed: {e}"],
            "final_response": "Sorry, I encountered an error processing your request."
        }

async def run_stream(graph, session_id: UUID, user_message: str, user_id: str | None = None):
    """Stream events from the ReAct graph execution."""
    state = AgentState(
        session_id=session_id, 
        user_id=user_id, 
        messages=[HumanMessage(content=user_message)],
        agent_turns={}  # Initialize to avoid KeyError
    )
    
    # Configuration for checkpointing with thread_id
    config = {
        "configurable": {
            "thread_id": str(session_id),
            "user_id": user_id
        },
        "tags": ["chat-session", f"user:{user_id}"] if user_id else ["chat-session"],
        "metadata": {
            "user_id": user_id,
            "session_id": str(session_id),
            "message_length": len(user_message)
        }
    }
    
    try:
        async for chunk in graph.astream(state, config=config):
            yield chunk
    except Exception as e:
        logger.error(f"Error in graph streaming: {e}")
        yield {
            "event": "error",
            "data": {
                "session_id": session_id,
                "user_id": user_id,
                "error": f"Graph processing failed: {e}",
                "final_response": "Sorry, I encountered an error processing your request."
            }
        }

# Legacy function names for backwards compatibility
async def process_with_graph(graph, session_id: UUID, user_message: str, user_id: str = None) -> dict:
    """Legacy wrapper for run_once that returns dict instead of AgentState."""
    result = await run_once(graph, session_id, user_message, user_id)
    # Ensure result is a dict for backwards compatibility
    if hasattr(result, '__dict__'):
        return result.__dict__
    return result

async def process_with_streaming(graph, session_id: UUID, user_message: str, user_id: str = None):
    """Legacy wrapper for run_stream."""
    async for chunk in run_stream(graph, session_id, user_message, user_id):
        yield chunk

async def process_with_filtered_streaming(graph, session_id: UUID, user_message: str, user_id: str = None, include_events: List[str] = None):
    """Legacy wrapper for filtered streaming."""
    if include_events is None:
        include_events = [
            'on_chain_start',
            'on_chain_end', 
            'on_tool_start',
            'on_tool_end',
            'on_chat_model_start',
            'on_chat_model_stream'
        ]
    
    async for event in run_stream(graph, session_id, user_message, user_id):
        # Filter events based on type
        event_type = event.get('event', '')
        if event_type in include_events or event_type == 'error':
            yield event

def coerce_to_agent_state(state_dict: dict, session_id: UUID = None, user_id: str = None) -> AgentState:
    """Defensively coerce a state dictionary to AgentState for HTTP layer if needed."""
    try:
        # Extract known fields, provide defaults for missing ones
        coerced_data = {}
        
        # Required fields with defaults
        coerced_data["session_id"] = state_dict.get("session_id", session_id)
        coerced_data["user_id"] = state_dict.get("user_id", user_id)
        coerced_data["messages"] = state_dict.get("messages", [])
        
        # Optional fields with defaults
        coerced_data["current_intent"] = state_dict.get("current_intent", "")
        coerced_data["supervisor_decision"] = state_dict.get("supervisor_decision", "")
        coerced_data["final_response"] = state_dict.get("final_response", "")
        coerced_data["errors"] = state_dict.get("errors", [])
        
        # Only include fields that exist in AgentState model
        filtered_data = {k: v for k, v in coerced_data.items() if k in AgentState.model_fields}
        
        return AgentState(**filtered_data)
        
    except Exception as e:
        logger.error(f"Error coercing state to AgentState: {e}")
        # Return minimal valid AgentState
        return AgentState(
            session_id=session_id,
            user_id=user_id,
            messages=[],
            errors=[f"State coercion failed: {e}"],
            final_response="Error processing request"
        )