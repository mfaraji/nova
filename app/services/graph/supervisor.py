"""Supervisor agent for intent classification and routing."""

from typing import Any, Dict, List, Optional, Literal
from pydantic import BaseModel, Field

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.language_models import BaseChatModel

from app.logging import get_logger
from .state import AgentState

logger = get_logger(__name__)

AgentName = Literal[
    "memory_agent", "retrieval_agent", "research_agent",
    "grooming_agent", "standup_agent", "project_review_agent", "react_agent"
]

# Intent mapping to normalize LLM outputs to router-expected values
INTENT_MAP = {
    # Memory operations
    "store_memory": "memory_operation",
    "recall_memory": "memory_operation", 
    "save_information": "memory_operation",
    "remember": "memory_operation",
    
    # Document retrieval
    "search_documents": "document_retrieval",
    "find_documents": "document_retrieval",
    "retrieve_information": "document_retrieval",
    "lookup": "document_retrieval",
    
    # Research operations
    "web_research": "research",
    "external_research": "research",
    "investigate": "research",
    
    # Jira operations
    "backlog_grooming": "grooming",
    "prioritization": "grooming",
    "standup_summary": "standup",
    "daily_standup": "standup",
    "project_analysis": "project_review",
    "risk_assessment": "project_review",
    
    # General operations
    "content_creation": "general",
    "writing": "general",
    "planning": "general",
    "coding": "general",
    
    # Meta operations
    "capabilities": "capabilities",
    "identity": "identity",
    
    # Error states
    "error": "error",
    "unclear_request": "clarification_needed",
    "incomplete_memory_request": "clarification_needed",
    "ambiguous": "clarification_needed",
}

# Pydantic schemas for structured output
class SupervisorDecision(BaseModel):
    """Structured output for supervisor routing decisions."""
    
    agent: Literal[
        "memory_agent", 
        "retrieval_agent", 
        "research_agent", 
        "react_agent",
        "grooming_agent", 
        "standup_agent", 
        "project_review_agent",
        "clarification"
    ] = Field(description="The agent to route to, or 'clarification' if unclear")
    
    intent: str = Field(description="The classified user intent (e.g., 'store_memory', 'search_documents', 'capabilities')")
    
    clarify_question: Optional[str] = Field(
        default=None, 
        description="Clarifying question to ask user if intent is unclear (only when agent='clarification')"
    )
    reason: str = Field(description="Brief explanation of why this agent was chosen")


async def supervisor_node(
    state: AgentState, 
    config: Dict[str, Any] = None,
    *,
    llm: BaseChatModel,
    enabled_agents: List[str]
) -> Dict[str, Any]:
    """Pure supervisor node that classifies user intent and decides routing.
    
    This is a pure function that:
    - Takes immutable inputs (state, injected dependencies)
    - Returns partial state updates as a dictionary
    - Has no side effects (except logging for observability)
    - Does not mutate input objects
    - NEVER adds acknowledgment messages (avoids mixed responsibilities)
    - Uses deterministic routing (temperature=0) for consistent decisions
    
    Args:
        state: Current agent state (MessagesState with automatic message handling)
        config: LangGraph config for per-run metadata (unused by supervisor)
        llm: LLM instance for intent classification (injected via partial)
        enabled_agents: List of enabled agent names (injected via partial)
        
    Returns:
        Dict with updated state fields: current_intent, supervisor_decision
        ONLY adds messages for clarification - otherwise completely silent to let specialist agents craft first response
    """
    
    # Handle state as dictionary (LangGraph passes state as dict)
    messages = state.get("messages", [])
    if not messages:
        logger.error("No messages to process")
        return {
            "current_intent": "error",
            "supervisor_decision": "react_agent"
        }
    
    # MessagesState automatically handles message history - get the latest message
    latest_message = messages[-1]
    
    # Ensure we have a human message to process
    if not isinstance(latest_message, HumanMessage):
        # Find the most recent human message
        human_messages = [msg for msg in reversed(messages) if isinstance(msg, HumanMessage)]
        if not human_messages:
            logger.error("No human messages found")
            return {
                "current_intent": "error", 
                "supervisor_decision": "react_agent"
            }
        latest_message = human_messages[0]
    
    # Use LLM-based classification for consistent routing
    return await _llm_classify_intent_node(latest_message.content, llm, enabled_agents)


async def _llm_classify_intent_node(message: str, llm: BaseChatModel, enabled_agents: List[str] = None) -> Dict[str, Any]:
    """LLM-based intent classification using structured output with deterministic routing.
    
    LLM is pre-configured with temperature=0 at graph build time for consistent routing.
    """
    
    if enabled_agents is None:
        enabled_agents = []
    
    # Fast-path: capability questions - route to react_agent to handle
    lower_msg = message.lower()
    if any(phrase in lower_msg for phrase in [
        "what can you do", "what do you do", "capabilities", "what are your capabilities",
        "help you with", "how can you help", "what you can do"
    ]):
        logger.debug("Supervisor routing capabilities question to react_agent")
        decision = SupervisorDecision(
            agent="react_agent",
            intent="capabilities",
            reason="User is asking about system capabilities"
        )
        return await _process_supervisor_decision(decision, message, llm, enabled_agents)

    # Fast-path: identity/personality questions - route to react_agent to handle
    if any(phrase in lower_msg for phrase in [
        "what are you", "who are you", "what is your role", "what's your role",
        "introduce yourself", "tell me about yourself"
    ]):
        logger.debug("Supervisor routing identity question to react_agent")
        decision = SupervisorDecision(
            agent="react_agent",
            intent="identity",
            reason="User is asking about system identity"
        )
        return await _process_supervisor_decision(decision, message, llm, enabled_agents)

    # Agent descriptions for prompt
    AGENT_DESCRIPTIONS = {
        "memory_agent": "for saving and recalling information",
        "retrieval_agent": "for accessing documents and data from Confluence/Google Drive/Jira",
        "research_agent": "for web research and external information",
        "grooming_agent": "for backlog grooming and prioritization",
        "standup_agent": "for daily standup summaries",
        "project_review_agent": "for project progress and risk analysis",
        "react_agent": "for general tasks and writing operations"
    }
    
    # Build available agents list with descriptions for prompt
    available_agents_list = []
    for agent_name in enabled_agents:
        description = AGENT_DESCRIPTIONS.get(agent_name, "for specialized tasks")
        available_agents_list.append(f"{agent_name} - {description}")
    
    # Always include react_agent if not already present
    if "react_agent" not in enabled_agents:
        available_agents_list.append("react_agent - for general tasks and writing operations")
    
    system_prompt = f"""You are a supervisor agent that classifies user intents and routes them to the appropriate specialist agent.

Available agents:
{chr(10).join(f'- {agent}' for agent in available_agents_list)}

Decision rules:
- Route to memory_agent when the user wants to store, save, or update persistent user/project facts or preferences (even if phrased informally).
- Route to retrieval_agent when the user wants to find or read existing information from tools like Confluence/Google Drive/Jira.
- Route to react_agent for drafting, editing, summarizing, planning, coding, or general tasks that create content or transform text.
- Route to specialist agents when the request clearly matches their domain and they are enabled.
- If intent is unclear, set agent to 'clarification' and provide a clarify_question.

Examples:
User: "Remember my Jira project key is DE."
→ agent: memory_agent, intent: store_memory, reason: User wants to store project information

User: "Search Confluence for the deployment guide."
→ agent: retrieval_agent, intent: search_documents, reason: User wants to find existing documentation

User: "Draft an email to the team about tomorrow's release."
→ agent: react_agent, intent: content_creation, reason: User wants to create written content

User: "help"
→ agent: clarification, intent: unclear_request, clarify_question: What would you like me to help you with today?, reason: Request is too vague to route

User: "Remember this."
→ agent: clarification, intent: incomplete_memory_request, clarify_question: What should I store? Please provide a label and value., reason: Memory request lacks specific information

Always provide a clear reason for your routing decision."""

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=f"User message: {message}")
    ]
    
    try:
        # LLM already has temperature=0 bound at graph build time
        # Use structured output with the injected LLM
        structured_llm = llm.with_structured_output(SupervisorDecision)
        decision = await structured_llm.ainvoke(messages)
        
        logger.debug(f"Supervisor decision: {decision}")
        return await _process_supervisor_decision(decision, message, llm, enabled_agents)
        
    except Exception as e:
        logger.error(f"Error in LLM intent classification: {e}")
        # Fallback decision
        fallback_decision = SupervisorDecision(
            agent="react_agent",
            intent="error",
            reason=f"Error in classification: {e}"
        )
        return await _process_supervisor_decision(fallback_decision, message, llm, enabled_agents)


async def _process_supervisor_decision(decision: SupervisorDecision, user_message: str, llm: BaseChatModel, enabled_agents: List[str] = None) -> Dict[str, Any]:
    """Pure function to process supervisor decision and return state updates.
    
    Does not mutate the input decision object - creates new values as needed.
    Normalizes intent values using INTENT_MAP to match router expectations.
    """
    
    # Handle clarification requests - ONLY time supervisor adds a message
    if decision.agent == "clarification":
        # Pure function: don't mutate decision object
        clarify_question = decision.clarify_question or "Could you please provide more details about what you'd like me to help with?"
        
        # Normalize intent for clarification
        normalized_intent = INTENT_MAP.get(decision.intent, decision.intent)
        
        logger.debug(f"Supervisor requesting clarification: {clarify_question}")
        return {
            "current_intent": normalized_intent,
            "supervisor_decision": "clarification",
            "messages": [AIMessage(content=clarify_question)]
        }
    
    # Build valid agents set from enabled agents list
    if enabled_agents is None:
        enabled_agents = []
    
    # No parsing needed - enabled_agents contains simple agent names
    valid_agents = set(enabled_agents)
    
    # Always include react_agent as fallback
    valid_agents.add("react_agent")
    
    # Pure function: create new values instead of mutating
    if decision.agent not in valid_agents:
        logger.warning(f"Invalid agent choice '{decision.agent}' not in valid agents {sorted(valid_agents)}, defaulting to react_agent")
        final_agent = "react_agent"
        raw_intent = decision.intent
        final_reason = f"Invalid agent choice '{decision.agent}', defaulted to react_agent"
    else:
        final_agent = decision.agent
        raw_intent = decision.intent
        final_reason = decision.reason
        logger.debug(f"Agent choice '{decision.agent}' validated against enabled agents {sorted(valid_agents)}")
    
    # Normalize intent using mapping
    final_intent = INTENT_MAP.get(raw_intent, raw_intent)
    if final_intent != raw_intent:
        logger.debug(f"Intent normalized: '{raw_intent}' -> '{final_intent}'")
    
    # For normal routing: ONLY update state, no messages
    # Supervisor stays completely silent - specialist agent crafts the first response
    # This avoids mixed responsibilities and turn-counting confusion
    logger.info(f"Final routing decision: {final_agent} - {final_reason} (intent: {final_intent})")
    return {
        "current_intent": final_intent,
        "supervisor_decision": final_agent
        # NO messages - specialist agent has full control of first response
    }