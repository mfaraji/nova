"""LangGraph workflow definition."""

import uuid
from typing import Any, Dict
from uuid import UUID

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, END

from app.config import settings
from app.logging import get_logger
from app.services.llm_service import llm_service
from .agents import (
    GroomingAgent,
    MemoryAgent,
    ProjectReviewAgent,
    ReactAgent,
    ResearchAgent,
    RetrievalAgent,
    StandupAgent,
)
from .state import AgentState
from .supervisor import SupervisorAgent

logger = get_logger(__name__)


def create_agent_graph(llm: BaseChatModel = None) -> StateGraph:
    """Create the LangGraph workflow for multi-agent processing."""
    
    # Initialize agents with their specific LLMs
    supervisor = SupervisorAgent(llm_service.get_agent_llm("supervisor"))
    memory_agent = MemoryAgent(llm_service.get_agent_llm("memory_agent"))
    retrieval_agent = RetrievalAgent(llm_service.get_agent_llm("retrieval_agent"))
    research_agent = ResearchAgent(llm_service.get_agent_llm("research_agent"))
    react_agent = ReactAgent(llm_service.get_agent_llm("react_agent"))
    
    # Specialist agents
    grooming_agent = GroomingAgent(llm_service.get_agent_llm("grooming_agent"))
    standup_agent = StandupAgent(llm_service.get_agent_llm("standup_agent"))
    project_review_agent = ProjectReviewAgent(llm_service.get_agent_llm("project_review_agent"))
    
    # Create the graph
    workflow = StateGraph(AgentState)
    
    # Add nodes
    workflow.add_node("supervisor", supervisor.classify_intent)
    workflow.add_node("memory_agent", memory_agent.process)
    workflow.add_node("retrieval_agent", retrieval_agent.process)
    workflow.add_node("react_agent", react_agent.process)
    
    # Add specialist nodes if enabled
    if settings.jira_enabled:
        workflow.add_node("grooming_agent", grooming_agent.process)
        workflow.add_node("standup_agent", standup_agent.process)
        workflow.add_node("project_review_agent", project_review_agent.process)
    
    if settings.research_enabled:
        workflow.add_node("research_agent", research_agent.process)
    
    # Set entry point
    workflow.set_entry_point("supervisor")
    
    # Add conditional edges from supervisor
    def route_to_agent(state: AgentState) -> str:
        """Route to the appropriate agent based on supervisor decision."""
        # Check if supervisor is requesting clarification
        if state.current_intent == "clarification_needed":
            logger.debug("Supervisor requested clarification, ending workflow")
            return "END"
        
            
        # Capabilities overview ends the workflow with final_response
        if state.current_intent == "capabilities" or getattr(state, "supervisor_decision", None) == "capabilities":
            logger.debug("Supervisor provided capabilities overview, ending workflow")
            return "END"

        # Identity/personality overview also ends the workflow
        if state.current_intent == "identity" or getattr(state, "supervisor_decision", None) == "identity":
            logger.debug("Supervisor provided identity overview, ending workflow")
            return "END"
        
        # Get the next agent from the supervisor's output
        if hasattr(state, 'supervisor_decision') and state.supervisor_decision:
            next_agent = state.supervisor_decision
        else:
            # Fallback routing logic
            if state.current_intent == "memory_operation":
                next_agent = "memory_agent"
            elif state.current_intent == "document_retrieval":
                next_agent = "retrieval_agent"
            elif state.current_intent == "research" and settings.research_enabled:
                next_agent = "research_agent"
            elif state.current_intent == "grooming" and settings.jira_enabled:
                next_agent = "grooming_agent"
            elif state.current_intent == "standup" and settings.jira_enabled:
                next_agent = "standup_agent"
            elif state.current_intent == "project_review" and settings.jira_enabled:
                next_agent = "project_review_agent"
            else:
                next_agent = "react_agent"
        
        logger.debug(f"Routing to agent: {next_agent}")
        return next_agent
    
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
    
    # Compile the graph
    compiled_graph = workflow.compile()
    
    logger.info("LangGraph workflow compiled successfully")
    return compiled_graph


async def process_with_graph(
    graph: StateGraph,
    session_id: UUID,
    user_message: str,
    user_id: str = None
) -> AgentState:
    """Process a user message through the agent graph."""
    
    # Create initial state
    initial_state = AgentState(
        session_id=session_id,
        user_id=user_id,
        messages=[HumanMessage(content=user_message)]
    )
    
    try:
        # Run the graph - LangGraph processes the state
        result = await graph.ainvoke(initial_state)
        
        # LangGraph should return the updated AgentState
        if isinstance(result, AgentState):
            final_state = result
        elif isinstance(result, dict):
            # If it's a dict, convert back to AgentState
            final_state = AgentState(**{k: v for k, v in result.items() if k in AgentState.model_fields})
            # Preserve the original session_id and user_id
            final_state.session_id = session_id
            final_state.user_id = user_id
        else:
            # Fallback - use initial state with error
            initial_state.add_error("Unexpected graph result type")
            final_state = initial_state
        
        logger.debug(f"Graph processing completed for session {session_id}")
        return final_state
        
    except Exception as e:
        logger.error(f"Error in graph processing: {e}")
        initial_state.add_error(f"Graph processing failed: {e}")
        initial_state.final_response = "Sorry, I encountered an error processing your request."
        return initial_state
