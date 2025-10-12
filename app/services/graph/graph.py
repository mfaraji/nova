from __future__ import annotations
import os
from typing import Dict, Any, List, Optional
from uuid import UUID

from langgraph.graph import StateGraph, END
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
        
        # Convert SQLAlchemy-style URL to psycopg-compatible URL
        # postgresql+asyncpg://... -> postgresql://...
        psycopg_url = db_url.replace('postgresql+asyncpg://', 'postgresql://')
        logger.info(f"Setting up checkpointer with URL: {psycopg_url.split('@')[0]}@[REDACTED]")
            
        # Create async connection with autocommit for checkpointer
        aconn = await psycopg.AsyncConnection.connect(
            psycopg_url,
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
    # 1) Prepare LLM 
    supervisor_llm = llm_service.get_agent_llm("supervisor")
    
    # Get core tools that are always available
    core_tools = tool_registry.core_tools()
    
    # Create a dynamic tool node that can handle both core and catalog tools
    async def dynamic_tool_node(state: AgentState) -> Dict[str, Any]:
        """Dynamic tool node that can instantiate tools on-demand."""
        from langchain_core.messages import ToolMessage
        
        messages = state.get("messages", [])
        if not messages:
            return {"messages": []}
        
        last_message = messages[-1]
        if not hasattr(last_message, 'tool_calls') or not last_message.tool_calls:
            return {"messages": []}
        
        tool_responses = []
        for tool_call in last_message.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call.get("args", {})
            tool_call_id = tool_call.get("id", "")
            
            # Validate that required arguments are provided
            if not tool_args:
                tool_message = ToolMessage(
                    content=f"Error: Tool '{tool_name}' called with empty arguments. All tools require proper parameters.",
                    tool_call_id=tool_call_id,
                    name=tool_name
                )
                tool_responses.append(tool_message)
                continue
            
            # Start timing for telemetry
            import time
            start_time = time.time()
            success = False
            
            try:
                # Try to find tool in core tools first
                tool_instance = None
                for tool in core_tools:
                    if tool.name == tool_name:
                        tool_instance = tool
                        break
                
                # If not found in core tools, try static registry
                if not tool_instance:
                    tool_instance = tool_registry.instantiate(tool_name)
                
                # If still not found, try database catalog
                if not tool_instance:
                    tool_instance = await tool_registry.instantiate_from_catalog(tool_name)
                
                if tool_instance:
                    # Execute the tool
                    result = await tool_instance.ainvoke(tool_args)
                    success = True
                    
                    tool_message = ToolMessage(
                        content=str(result),
                        tool_call_id=tool_call_id,
                        name=tool_name
                    )
                else:
                    # Tool not found
                    tool_message = ToolMessage(
                        content=f"Error: Tool '{tool_name}' not found",
                        tool_call_id=tool_call_id,
                        name=tool_name
                    )
                
                tool_responses.append(tool_message)
                
            except Exception as e:
                logger.error(f"Error executing tool '{tool_name}': {e}")
                tool_message = ToolMessage(
                    content=f"Error executing {tool_name}: {str(e)}",
                    tool_call_id=tool_call_id,
                    name=tool_name
                )
                tool_responses.append(tool_message)
            finally:
                # Record tool usage for MRU tracking
                elapsed_ms = (time.time() - start_time) * 1000.0
                try:
                    tool_registry.record_tool_usage(tool_name, latency_ms=elapsed_ms, success=success)
                except Exception as usage_error:
                    logger.debug(f"Failed to record tool usage for {tool_name}: {usage_error}")
            
            # Record outcome for telemetry  
            latency_ms = int((time.time() - start_time) * 1000)
            
            # Log to LangSmith
            try:
                from app.services.langsmith_service import langsmith_service
                error_msg = None if success else str(tool_responses[-1].content) if tool_responses else "Unknown error"
                
                langsmith_service.log_tool_execution(
                    tool_name=tool_name,
                    success=success,
                    latency_ms=latency_ms,
                    error_message=error_msg,
                    tool_args=tool_args,
                    metadata={"execution_context": "dynamic_tool_node"}
                )
            except Exception as e:
                logger.debug(f"Failed to log tool execution telemetry: {e}")
                
                # Record database stats
                try:
                    # Record tool usage stats (async, don't block on failure)
                    async def record_stats():
                        try:
                            from app.models import AsyncSessionLocal
                            from app.repositories.tool_repository import ToolRepository
                            async with AsyncSessionLocal() as db:
                                tool_repo = ToolRepository(db)
                                # Try to find tool by name to get ID
                                tool_record = await tool_repo.get_by_name(tool_name)
                                if tool_record:
                                    await tool_repo.record_outcome(tool_record.id, success, latency_ms)
                                    await db.commit()
                        except Exception as e:
                            logger.debug(f"Failed to record tool stats: {e}")
                    
                    # Fire and forget stats recording
                    import asyncio
                    asyncio.create_task(record_stats())
                    
                    # Record MRU usage in tool registry
                    tool_registry.record_tool_usage(tool_name, success=success, latency_ms=latency_ms)
                    
                except:
                    pass  # Don't let telemetry errors break tool execution
        
        return {"messages": tool_responses}

    # 2) Build graph
    g = StateGraph(AgentState)

    async def _supervisor_adapter(state: AgentState) -> Dict[str, Any]:
        """Adapter allows dependency injection without globals."""
        return await supervisor_node(state, llm=supervisor_llm)

    g.add_node("supervisor", _supervisor_adapter)
    g.add_node("tools", dynamic_tool_node)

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