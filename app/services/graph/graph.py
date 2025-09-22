"""LangGraph workflow definition."""

import os
from functools import partial
from uuid import UUID
from typing import Any, List, Optional, Callable

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, END
import psycopg
from psycopg.rows import dict_row
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

from app.config import settings
from app.logging import get_logger
from app.services.llm_service import llm_service
from .agents import (
    create_memory_agent_subgraph,
    create_retrieval_agent_subgraph,
    create_research_agent_subgraph,
    create_react_agent_subgraph,
    create_grooming_agent_subgraph,
    create_standup_agent_subgraph,
    create_project_review_agent_subgraph,
)
from .state import AgentState, stop_condition
from .supervisor import supervisor_node

logger = get_logger(__name__)

# Global checkpointer instance
_postgres_saver: Optional[AsyncPostgresSaver] = None

async def setup_checkpointer() -> AsyncPostgresSaver:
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
    """Shutdown the checkpointer and close the async PostgreSQL connection.
    
    This should be called during application shutdown to prevent lingering connections.
    """
    global _postgres_saver
    
    if _postgres_saver is not None:
        try:
            # Get the connection from the saver and close it
            if hasattr(_postgres_saver, 'conn') and _postgres_saver.conn:
                await _postgres_saver.conn.close()
                logger.info("PostgreSQL checkpointer connection closed")
            
            _postgres_saver = None
            
        except Exception as e:
            logger.error(f"Error closing checkpointer connection: {e}")
    else:
        logger.debug("No checkpointer to shutdown")

def _build_enabled_agents_list() -> List[str]:
    """Build list of enabled agent names based on settings."""
    enabled_agents = []
    
    # Always available agents
    enabled_agents.extend(["memory_agent", "react_agent"])
    
    # Conditional agents based on settings
    if settings.jira_enabled or settings.confluence_enabled or settings.google_enabled:
        enabled_agents.append("retrieval_agent")
    
    if settings.research_enabled:
        enabled_agents.append("research_agent")
    
    if settings.jira_enabled:
        enabled_agents.extend([
            "grooming_agent",
            "standup_agent", 
            "project_review_agent"
        ])
    
    return enabled_agents


def _get_valid_agents() -> List[str]:
    """Get list of valid agents for routing validation.
    
    This mirrors _build_enabled_agents_list() to ensure consistency
    between supervisor validation and router logic.
    """
    return _build_enabled_agents_list()


async def create_agent_graph(
    llm: BaseChatModel = None,
    llm_resolver: Optional[Callable[[str], BaseChatModel]] = None
) -> Any:
    """Create the LangGraph workflow for multi-agent processing with checkpointing.
    
    Args:
        llm: Optional base LLM (deprecated, use llm_resolver instead)
        llm_resolver: Optional callable to resolve LLMs by agent name for testing
        
    Returns:
        Compiled LangGraph (from workflow.compile()) ready for execution.
    """
    
    # Use injected resolver or fall back to llm_service
    if llm_resolver is None:
        llm_resolver = lambda agent: llm_service.get_agent_llm(agent)
    
    # Build supervisor dependencies at graph build time
    supervisor_llm = llm_resolver("supervisor").bind(temperature=0)
    supervisor_llm = supervisor_llm.with_config({"tags": ["supervisor"]})
    enabled_agents = _build_enabled_agents_list()
    
    # Create supervisor node with dependency injection via partial
    supervisor_with_deps = partial(
        supervisor_node,
        llm=supervisor_llm,
        enabled_agents=enabled_agents
    )
    
    # Create agent subgraphs with their specific LLMs using injected resolver
    memory_subgraph = create_memory_agent_subgraph(llm_resolver("memory_agent"))
    retrieval_subgraph = create_retrieval_agent_subgraph(llm_resolver("retrieval_agent"))
    research_subgraph = create_research_agent_subgraph(llm_resolver("research_agent"))
    react_subgraph = create_react_agent_subgraph(llm_resolver("react_agent"))
    
    # Specialist agent subgraphs
    grooming_subgraph = create_grooming_agent_subgraph(llm_resolver("grooming_agent"))
    standup_subgraph = create_standup_agent_subgraph(llm_resolver("standup_agent"))
    project_review_subgraph = create_project_review_agent_subgraph(llm_resolver("project_review_agent"))
    
    # Create the main graph
    workflow = StateGraph(AgentState)
    
    # Add supervisor node function with injected dependencies
    workflow.add_node("supervisor", supervisor_with_deps)
    
    # Add agent subgraphs as nodes
    workflow.add_node("memory_agent", memory_subgraph)
    workflow.add_node("retrieval_agent", retrieval_subgraph)
    workflow.add_node("react_agent", react_subgraph)
    
    # Add specialist nodes if enabled
    if settings.jira_enabled:
        workflow.add_node("grooming_agent", grooming_subgraph)
        workflow.add_node("standup_agent", standup_subgraph)
        workflow.add_node("project_review_agent", project_review_subgraph)
    
    if settings.research_enabled:
        workflow.add_node("research_agent", research_subgraph)
    
    # Set entry point
    workflow.set_entry_point("supervisor")
    
    # Add conditional edges from supervisor
    def route_to_agent(state: AgentState) -> str:
        """Route to the appropriate agent based on supervisor decision.
        
        Uses _get_valid_agents() to ensure consistency with supervisor validation.
        """
        # Check stop condition first to prevent runaway loops
        if stop_condition(state):
            logger.warning("Stop condition met in router, ending workflow")
            return "END"
            
        # Check if supervisor is requesting clarification
        current_intent = state.get("current_intent")
        if current_intent == "clarification_needed":
            logger.debug("Supervisor requested clarification, ending workflow")
            return "END"
        
        # Get the next agent from the supervisor's decision
        supervisor_decision = state.get("supervisor_decision")
        if supervisor_decision:
            next_agent = supervisor_decision
            
            # Handle special supervisor decisions
            if next_agent == "clarification":
                return "END"
            
            # Validate agent exists using shared helper (matches supervisor validation)
            valid_agents = _get_valid_agents()
            
            if next_agent in valid_agents:
                logger.debug(f"Routing to agent: {next_agent}")
                return next_agent
        
        # Fallback to react_agent if no valid decision
        logger.debug("No valid supervisor decision, defaulting to react_agent")
        return "react_agent"
    
    # Add conditional routing from supervisor
    workflow.add_conditional_edges(
        "supervisor",
        route_to_agent,
        {
            "memory_agent": "memory_agent",
            "retrieval_agent": "retrieval_agent", 
            "research_agent": "research_agent" if settings.research_enabled else "react_agent",
            "grooming_agent": "grooming_agent" if settings.jira_enabled else "react_agent",
            "standup_agent": "standup_agent" if settings.jira_enabled else "react_agent",
            "project_review_agent": "project_review_agent" if settings.jira_enabled else "react_agent",
            "react_agent": "react_agent",
            "END": END,  # Allow direct end for clarifications
        }
    )
    
    # All agents end the workflow
    workflow.add_edge("memory_agent", END)
    workflow.add_edge("retrieval_agent", END)
    workflow.add_edge("react_agent", END)
    
    if settings.research_enabled:
        workflow.add_edge("research_agent", END)
    
    if settings.jira_enabled:
        workflow.add_edge("grooming_agent", END)
        workflow.add_edge("standup_agent", END) 
        workflow.add_edge("project_review_agent", END)
    
    # Get checkpointer for persistence
    checkpointer = await get_checkpointer()
    
    # Compile the graph with checkpointer
    if checkpointer:
        compiled_graph = workflow.compile(checkpointer=checkpointer)
        logger.info("LangGraph workflow compiled successfully with PostgreSQL checkpointing")
    else:
        compiled_graph = workflow.compile()
        logger.info("LangGraph workflow compiled successfully without checkpointing")
    
    return compiled_graph


async def process_with_graph(
    graph: Any,  # Compiled graph from create_agent_graph
    session_id: UUID,
    user_message: str,
    user_id: str = None
) -> dict:
    """Process a user message through the agent graph with checkpointing.
    
    Returns the final state as a dictionary (merge-safe).
    Includes tags for better tracing and observability.
    """
    
    # Create initial state with agent_turns initialized
    initial_state = AgentState(
        session_id=session_id,
        user_id=user_id,
        messages=[HumanMessage(content=user_message)],
        agent_turns={}  # Initialize agent_turns to avoid KeyError
    )
    
    # Configuration for checkpointing with thread_id, tags, and metadata for tracing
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
        # Run the graph with checkpointing configuration
        result = await graph.ainvoke(initial_state, config=config)
        
        # LangGraph returns the merged state as a dictionary
        # Don't coerce back to AgentState - keep it merge-safe
        if isinstance(result, dict):
            logger.debug(f"Graph processing completed for session {session_id} with checkpointing")
            return result
        else:
            # Unexpected result type - return error state
            logger.error(f"Unexpected graph result type: {type(result)}")
            return {
                "session_id": session_id,
                "user_id": user_id,
                "messages": initial_state.get("messages", []) if isinstance(initial_state, dict) else getattr(initial_state, 'messages', []),
                "errors": [f"Unexpected graph result type: {type(result)}"],
                "final_response": "Sorry, I encountered an error processing your request."
            }
        
    except Exception as e:
        logger.error(f"Error in graph processing: {e}")
        return {
            "session_id": session_id,
            "user_id": user_id,
            "messages": initial_state.get("messages", []) if isinstance(initial_state, dict) else getattr(initial_state, 'messages', []),
            "errors": [f"Graph processing failed: {e}"],
            "final_response": "Sorry, I encountered an error processing your request."
        }


async def process_with_streaming(
    graph: Any,  # Compiled graph from create_agent_graph
    session_id: UUID,
    user_message: str,
    user_id: str = None
):
    """Process a user message through the agent graph with rich event streaming.
    
    Yields detailed events including node start/finish, tool calls, state updates, etc.
    Provides much richer telemetry than basic astream().
    Includes tags for better tracing and observability.
    """
    
    # Create initial state with agent_turns initialized
    initial_state = AgentState(
        session_id=session_id,
        user_id=user_id,
        messages=[HumanMessage(content=user_message)],
        agent_turns={}  # Initialize agent_turns to avoid KeyError
    )
    
    # Configuration for checkpointing with thread_id, tags, and metadata for tracing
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
        # Stream detailed events from graph execution
        # astream_events provides: node start/finish, tool calls, state updates, errors, etc.
        async for event in graph.astream_events(
            initial_state, 
            config=config,
            version="v1"  # Specify event format version
        ):
            yield event  # Rich event with type, data, metadata
            
        logger.debug(f"Graph event streaming completed for session {session_id}")
        
    except Exception as e:
        logger.error(f"Error in graph event streaming: {e}")
        yield {
            "event": "error",
            "data": {
                "session_id": session_id,
                "user_id": user_id,
                "error": f"Graph processing failed: {e}",
                "final_response": "Sorry, I encountered an error processing your request."
            }
        }


async def process_with_filtered_streaming(
    graph: Any,  # Compiled graph from create_agent_graph
    session_id: UUID,
    user_message: str,
    user_id: str = None,
    include_events: List[str] = None
):
    """Process with event streaming, filtering for specific event types.
    
    Args:
        graph: Compiled LangGraph
        session_id: Session identifier
        user_message: User's message
        user_id: Optional user identifier
        include_events: List of event types to include (e.g., ['on_chain_start', 'on_tool_start'])
    
    Yields:
        Filtered events based on include_events parameter
        
    Note:
        Includes tags for better tracing and observability.
    """
    
    if include_events is None:
        include_events = [
            'on_chain_start',
            'on_chain_end', 
            'on_tool_start',
            'on_tool_end',
            'on_chat_model_start',
            'on_chat_model_stream'
        ]
    
    async for event in process_with_streaming(graph, session_id, user_message, user_id):
        # Filter events based on type
        event_type = event.get('event', '')
        if event_type in include_events or event_type == 'error':
            yield event


def coerce_to_agent_state(state_dict: dict, session_id: UUID = None, user_id: str = None) -> AgentState:
    """Defensively coerce a state dictionary to AgentState for HTTP layer if needed.
    
    Only use this if your HTTP layer requires AgentState objects.
    Handles missing fields gracefully with defaults.
    """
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
