"""Supervisor agent for intent classification and routing."""

from typing import Dict, Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.language_models import BaseChatModel

from app.config import settings
from app.logging import get_logger
from .state import AgentState

logger = get_logger(__name__)


class SupervisorAgent:
    """Supervisor agent that classifies user intent and routes to appropriate agents."""
    
    def __init__(self, llm: BaseChatModel):
        self.llm = llm
        
    async def classify_intent(self, state: AgentState) -> Dict[str, Any]:
        """Classify user intent and decide which agent should handle the request."""
        
        if not state.messages:
            state.add_error("No messages to process")
            return {"next_agent": "react_agent"}
        
        # Get the latest human message
        human_messages = [msg for msg in state.messages if isinstance(msg, HumanMessage)]
        if not human_messages:
            state.add_error("No human messages found")
            return {"next_agent": "react_agent"}
            
        latest_message = human_messages[-1].content
        
        # For mock mode, use simple keyword-based routing
        if settings.supervisor_provider == "MOCK":
            return self._mock_classify_intent(latest_message, state)
        
        # For real LLM, use sophisticated classification
        return await self._llm_classify_intent(latest_message, state)
    
    def _mock_classify_intent(self, message: str, state: AgentState) -> Dict[str, Any]:
        """Mock intent classification using simple keywords."""
        message_lower = message.lower()
        
        # Capabilities / what can you do
        if any(phrase in message_lower for phrase in [
            "what can you do", "what do you do", "capabilities", "what are your capabilities",
            "help you with", "how can you help", "what you can do"
        ]):
            state.current_intent = "capabilities"
            state.supervisor_decision = "capabilities"
            state.final_response = (
                "I can help with:\n"
                "- Memory: save and recall notes, facts, decisions.\n"
                "- Retrieval: search Confluence/Google Drive/Jira (if connected).\n"
                "- ReAct: draft/edit text, summarize, plan, code, and general tasks.\n"
                "- Specialist (if enabled): backlog grooming, standups, project reviews.\n\n"
                "Tell me what you want to do, and I’ll route it."
            )
            logger.debug("Supervisor responding with capabilities overview")
            return {
                "current_intent": "capabilities",
                "supervisor_decision": "capabilities",
                "final_response": state.final_response,
                "messages": state.messages,
                "session_id": state.session_id,
                "user_id": state.user_id,
                "current_agent": "supervisor",
                "token_count": state.token_count,
                "errors": state.errors
            }

        # Identity / personality - "what are you", "who are you"
        if any(phrase in message_lower for phrase in [
            "what are you", "who are you", "what is your role", "what's your role",
            "introduce yourself", "tell me about yourself"
        ]):
            state.current_intent = "identity"
            state.supervisor_decision = "identity"
            state.final_response = (
                "I'm your AI project assistant. I triage requests, route them to the right specialist, "
                "and help with memory, document retrieval, planning, writing, and Jira workflows. "
                "Ask me for anything—from saving a note to drafting a plan—and I’ll get it done."
            )
            logger.debug("Supervisor responding with identity/personality overview")
            return {
                "current_intent": "identity",
                "supervisor_decision": "identity",
                "final_response": state.final_response,
                "messages": state.messages,
                "session_id": state.session_id,
                "user_id": state.user_id,
                "current_agent": "supervisor",
                "token_count": state.token_count,
                "errors": state.errors
            }
        
        # Memory operations
        if any(keyword in message_lower for keyword in ["remember", "save", "recall", "memory"]):
            state.current_intent = "memory_operation"
            state.supervisor_decision = "memory_agent"
            logger.debug(f"Supervisor routing to memory_agent for: {message[:50]}...")
            return {"next_agent": "memory_agent"}
        
        # Document retrieval
        if any(keyword in message_lower for keyword in ["document", "confluence", "gdrive", "search docs", "search confluence"]):
            # Always allow retrieval agent for testing (even if integrations not configured)
            state.current_intent = "document_retrieval"
            state.supervisor_decision = "retrieval_agent"
            logger.debug(f"Supervisor routing to retrieval_agent for: {message[:50]}...")
            return {"next_agent": "retrieval_agent"}
        
        # Research
        if any(keyword in message_lower for keyword in ["research", "web search", "look up", "find online"]):
            if settings.research_enabled:
                state.current_intent = "research"
                state.supervisor_decision = "research_agent"
                logger.debug(f"Supervisor routing to research_agent for: {message[:50]}...")
                return {"next_agent": "research_agent"}
        
        # Specialist workflows
        if any(keyword in message_lower for keyword in ["groom", "grooming", "backlog", "priority"]):
            # Always allow grooming agent for testing
            state.current_intent = "grooming"
            state.supervisor_decision = "grooming_agent"
            logger.debug(f"Supervisor routing to grooming_agent for: {message[:50]}...")
            return {"next_agent": "grooming_agent"}
                
        if any(keyword in message_lower for keyword in ["standup", "daily", "yesterday", "today", "blocked"]):
            # Always allow standup agent for testing
            state.current_intent = "standup"
            state.supervisor_decision = "standup_agent"
            logger.debug(f"Supervisor routing to standup_agent for: {message[:50]}...")
            return {"next_agent": "standup_agent"}
                
        if any(keyword in message_lower for keyword in ["project review", "milestone", "progress", "risk"]):
            # Always allow project review agent for testing
            state.current_intent = "project_review"
            state.supervisor_decision = "project_review_agent"
            logger.debug(f"Supervisor routing to project_review_agent for: {message[:50]}...")
            return {"next_agent": "project_review_agent"}
        
        # Default to react agent for general tasks
        state.current_intent = "general_task"
        state.supervisor_decision = "react_agent"
        logger.debug(f"Supervisor routing to react_agent (default) for: {message[:50]}...")
        return {"next_agent": "react_agent"}
    
    async def _llm_classify_intent(self, message: str, state: AgentState) -> Dict[str, Any]:
        """Use LLM for sophisticated intent classification."""
        # Fast-path: capability questions (avoid LLM roundtrip)
        lower_msg = message.lower()
        if any(phrase in lower_msg for phrase in [
            "what can you do", "what do you do", "capabilities", "what are your capabilities",
            "help you with", "how can you help", "what you can do"
        ]):
            state.current_intent = "capabilities"
            state.supervisor_decision = "capabilities"
            state.final_response = (
                "I can help with:\n"
                "- Memory: save and recall notes, facts, decisions.\n"
                "- Retrieval: search Confluence/Google Drive/Jira (if connected).\n"
                "- ReAct: draft/edit text, summarize, plan, code, and general tasks.\n"
                "- Specialist (if enabled): backlog grooming, standups, project reviews.\n\n"
                "Tell me what you want to do, and I’ll route it."
            )
            logger.debug("Supervisor responding with capabilities overview (LLM fast-path)")
            return {
                "current_intent": "capabilities",
                "supervisor_decision": "capabilities",
                "final_response": state.final_response,
                "messages": state.messages,
                "session_id": state.session_id,
                "user_id": state.user_id,
                "current_agent": "supervisor",
                "token_count": state.token_count,
                "errors": state.errors
            }

        # Fast-path: identity/personality questions
        if any(phrase in lower_msg for phrase in [
            "what are you", "who are you", "what is your role", "what's your role",
            "introduce yourself", "tell me about yourself"
        ]):
            state.current_intent = "identity"
            state.supervisor_decision = "identity"
            state.final_response = (
                "I'm your AI project assistant. I triage requests, route them to the right specialist, "
                "and help with memory, document retrieval, planning, writing, and Jira workflows. "
                "Ask me for anything—from saving a note to drafting a plan—and I’ll get it done."
            )
            logger.debug("Supervisor responding with identity/personality overview (LLM fast-path)")
            return {
                "current_intent": "identity",
                "supervisor_decision": "identity",
                "final_response": state.final_response,
                "messages": state.messages,
                "session_id": state.session_id,
                "user_id": state.user_id,
                "current_agent": "supervisor",
                "token_count": state.token_count,
                "errors": state.errors
            }

        # Build available agents list
        available_agents = []
        if settings.jira_enabled or settings.confluence_enabled or settings.google_enabled:
            available_agents.append("retrieval_agent - for accessing documents and data")
        if settings.research_enabled:
            available_agents.append("research_agent - for web research and external information")
        if settings.jira_enabled:
            available_agents.extend([
                "grooming_agent - for backlog grooming and prioritization",
                "standup_agent - for daily standup summaries",
                "project_review_agent - for project progress and risk analysis"
            ])
        available_agents.extend([
            "memory_agent - for saving and recalling information",
            "react_agent - for general tasks and writing operations"
        ])
        
        system_prompt = f"""You are a supervisor agent that classifies user intents and routes them to the appropriate specialist agent.

Available agents:
{chr(10).join(f'- {agent}' for agent in available_agents)}

Analyze the user's message and determine which agent should handle it. Consider:
1. What type of task is being requested?
2. What data sources or integrations are needed?
3. Whether this requires reading vs writing operations?

If the user's intent is clear, respond with just the agent name (e.g., "memory_agent", "retrieval_agent", etc.).

If the user's intent is unclear or ambiguous, respond with "CLARIFY:" followed by a brief, friendly question. Keep it concise and conversational. For example:
- "CLARIFY: I can help you with these functions, let me know if you need more details about any of them."
- "CLARIFY: What would you like me to help you with today?"
- "CLARIFY: Are you looking to save information, retrieve something, or need help with a task?"

Keep clarifying questions short, friendly, and professional."""

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=f"User message: {message}")
        ]
        
        try:
            response = await self.llm.ainvoke(messages)
            response_content = response.content.strip()
            
            # Check if supervisor is asking for clarification
            if response_content.upper().startswith("CLARIFY:"):
                clarifying_question = response_content[8:].strip()  # Remove "CLARIFY:" prefix
                
                # Set state to indicate clarification needed
                state.current_intent = "clarification_needed"
                state.supervisor_decision = "clarification"
                state.final_response = clarifying_question
                state.add_tokens(len(response.content))
                
                logger.debug(f"Supervisor requesting clarification: {clarifying_question}")
                
                # Return the full state with the clarifying question
                return {
                    "current_intent": "clarification_needed",
                    "supervisor_decision": "clarification", 
                    "final_response": clarifying_question,
                    "messages": state.messages,
                    "session_id": state.session_id,
                    "user_id": state.user_id,
                    "current_agent": "supervisor",
                    "token_count": state.token_count + len(response.content),
                    "errors": state.errors
                }
            
            # Normal agent routing
            agent_choice = response_content.lower()
            
            # Validate agent choice
            valid_agents = [
                "memory_agent", "retrieval_agent", "research_agent", 
                "grooming_agent", "standup_agent", "project_review_agent", "react_agent"
            ]
            
            if agent_choice not in valid_agents:
                logger.warning(f"Invalid agent choice '{agent_choice}', defaulting to react_agent")
                agent_choice = "react_agent"
            
            state.current_intent = "llm_classified"
            state.supervisor_decision = agent_choice
            state.add_tokens(len(response.content))
            
            return {"next_agent": agent_choice}
            
        except Exception as e:
            logger.error(f"Error in LLM intent classification: {e}")
            state.add_error(f"Supervisor classification failed: {e}")
            return {"next_agent": "react_agent"}
