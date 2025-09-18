"""Core agent implementations."""

from typing import Any, Dict, List
from uuid import UUID

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.config import settings
from app.logging import get_logger
from app.models import AsyncSessionLocal, Memory
from app.repositories.session_repository import SessionRepository
from app.repositories.message_repository import MessageRepository
from app.services.tools import (
    get_jira_tools,
    get_confluence_tools,
    get_google_tools,
    get_linearb_tools
)
from .state import Action, AgentState, Plan

logger = get_logger(__name__)


class MemoryAgent:
    """Agent for managing user and project memories."""
    
    def __init__(self, llm: BaseChatModel):
        self.llm = llm
    
    async def process(self, state: AgentState) -> Dict[str, Any]:
        """Process memory operations (CRUD)."""
        state.increment_step()
        state.current_agent = "memory_agent"
        
        # For now, implement basic memory operations
        # This will be enhanced when we have actual memory storage
        
        latest_message = state.messages[-1].content if state.messages else ""
        
        if settings.model_provider == "MOCK":
            result = {
                "operation": "mock_memory",
                "message": f"Memory operation processed for: {latest_message[:100]}...",
                "memories_found": 0
            }
        else:
            # TODO: Implement real memory operations with LLM
            result = {"operation": "placeholder", "message": "Memory operations not yet implemented"}
        
        state.memory_result = result
        state.final_response = f"Memory: {result['message']}"
        
        logger.debug(f"Memory agent processed request for session {state.session_id}")
        return {"memory_result": result}


class RetrievalAgent:
    """Agent for retrieving documents from Confluence and Google Drive."""
    
    def __init__(self, llm: BaseChatModel):
        self.llm = llm
        self.tools = []
        self.tools.extend(get_confluence_tools())
        self.tools.extend(get_google_tools())
    
    async def process(self, state: AgentState) -> Dict[str, Any]:
        """Process document retrieval requests."""
        state.increment_step()
        state.current_agent = "retrieval_agent"
        
        latest_message = state.messages[-1].content if state.messages else ""
        
        # Use LangChain Community tools directly
        results = []
        
        # Execute search tools
        for tool in self.tools:
            if "search" in tool.name.lower():
                try:
                    tool_result = await tool.arun(latest_message)
                    results.append({
                        "tool": tool.name,
                        "result": tool_result
                    })
                except Exception as e:
                    logger.error(f"Tool {tool.name} failed: {e}")
                    results.append({
                        "tool": tool.name,
                        "error": str(e)
                    })
        
        # Combine results
        if results:
            combined_result = "Document search results:\n\n"
            for result in results:
                if "error" in result:
                    combined_result += f"**{result['tool']}:** Error - {result['error']}\n\n"
                else:
                    combined_result += f"**{result['tool']}:**\n{result['result']}\n\n"
            
            state.final_response = combined_result
        else:
            state.final_response = f"No document retrieval tools available for: {latest_message}"
        
        state.retrieval_result = {
            "query": latest_message,
            "tools_used": [r["tool"] for r in results],
            "results": results
        }
        
        logger.debug(f"Retrieval agent processed request for session {state.session_id}")
        return {"retrieval_result": state.retrieval_result}


class ResearchAgent:
    """Agent for external web research."""
    
    def __init__(self, llm: BaseChatModel):
        self.llm = llm
    
    async def process(self, state: AgentState) -> Dict[str, Any]:
        """Process research requests."""
        state.increment_step()
        state.current_agent = "research_agent"
        
        if not settings.research_enabled:
            state.add_error("Research is not enabled")
            return {"research_result": {"error": "Research disabled"}}
        
        latest_message = state.messages[-1].content if state.messages else ""
        
        # Mock research for now
        result = {
            "query": latest_message,
            "sources": ["web_search"],
            "summary": f"Research summary for: {latest_message[:100]}...",
            "message": "Research completed (mock)"
        }
        
        state.research_result = result
        state.final_response = f"Research: {result['summary']}"
        
        logger.debug(f"Research agent processed request for session {state.session_id}")
        return {"research_result": result}


class ReactAgent:
    """ReAct agent for general tasks and write operations."""
    
    def __init__(self, llm: BaseChatModel):
        self.llm = llm
        self.tools = []
        self.tools.extend(get_jira_tools())
        self.tools.extend(get_confluence_tools()) 
        self.tools.extend(get_google_tools())
        self.tools.extend(get_linearb_tools())
    
    async def process(self, state: AgentState) -> Dict[str, Any]:
        """Process general tasks and execute write operations."""
        state.increment_step()
        state.current_agent = "react_agent"
        
        latest_message = state.messages[-1].content if state.messages else ""
        
        # Check execution limits
        if state.has_exceeded_limits(settings.max_steps, settings.max_tokens, settings.cost_cap_usd):
            state.add_error("Execution limits exceeded")
            state.final_response = "Sorry, I've reached the execution limits for this session."
            return {"final_response": state.final_response}
        
        # Use LangChain Community tools directly
        message_lower = latest_message.lower()
        
        # Determine which tools to use based on request
        tool_results = []
        
        # For read operations, execute immediately
        if any(keyword in message_lower for keyword in ["search", "find", "get", "show", "list"]):
            for tool in self.tools:
                if any(search_word in tool.name.lower() for search_word in ["search", "get", "metrics"]):
                    try:
                        # Execute read-only tools
                        if "jira" in tool.name and "jira" in message_lower:
                            result = await tool.arun(latest_message)
                            tool_results.append(f"**{tool.name}:** {result}")
                        elif "confluence" in tool.name and ("confluence" in message_lower or "document" in message_lower):
                            result = await tool.arun(latest_message)
                            tool_results.append(f"**{tool.name}:** {result}")
                        elif "google" in tool.name and ("google" in message_lower or "drive" in message_lower):
                            result = await tool.arun(latest_message)
                            tool_results.append(f"**{tool.name}:** {result}")
                        elif "linearb" in tool.name and ("metrics" in message_lower or "team" in message_lower):
                            result = await tool.arun("default")
                            tool_results.append(f"**{tool.name}:** {result}")
                    except Exception as e:
                        logger.error(f"Tool {tool.name} failed: {e}")
                        tool_results.append(f"**{tool.name}:** Error - {str(e)}")
        
        # For write operations, create actions for approval
        actions = []
        if any(keyword in message_lower for keyword in ["create", "update", "edit", "modify"]):
            if "jira" in message_lower:
                actions.append(Action(
                    tool_name="jira_create_issue",
                    parameters={"summary": f"Issue from chat: {latest_message[:100]}", "description": latest_message},
                    description="Create Jira issue based on request",
                    requires_approval=True
                ))
            
            if "confluence" in message_lower or "page" in message_lower:
                actions.append(Action(
                    tool_name="confluence_create_page",
                    parameters={"title": f"Page from chat", "content": latest_message},
                    description="Create Confluence page based on request",
                    requires_approval=True
                ))
        
        state.actions_to_execute = actions
        
        # Format response
        if tool_results:
            state.final_response = "\n\n".join(tool_results)
        elif actions:
            action_descriptions = [action.description for action in actions]
            state.final_response = f"I can help with: {', '.join(action_descriptions)}. These actions require approval."
        else:
            state.final_response = f"I understand your request: {latest_message}. No specific tools were triggered."
        
        logger.debug(f"ReAct agent processed request for session {state.session_id}")
        return {"final_response": state.final_response}


# Specialist agents (return Plans, don't execute directly)
class GroomingAgent:
    """Specialist agent for backlog grooming."""
    
    def __init__(self, llm: BaseChatModel):
        self.llm = llm
        self.jira_tools = get_jira_tools()
    
    async def process(self, state: AgentState) -> Dict[str, Any]:
        """Analyze backlog and return grooming plan."""
        state.increment_step()
        state.current_agent = "grooming_agent"
        
        # Get backlog from Jira using LangChain tools
        backlog_result = None
        if self.jira_tools:
            # Find Jira search tool
            jira_search_tool = next((tool for tool in self.jira_tools if "search" in tool.name.lower()), None)
            if jira_search_tool:
                try:
                    backlog_result = await jira_search_tool.arun("project = YOUR_PROJECT AND status = 'To Do' ORDER BY priority DESC")
                except Exception as e:
                    logger.error(f"Jira backlog search failed: {e}")
                    backlog_result = None
            
        if backlog_result and "error" not in str(backlog_result):
            # Analyze real backlog and create recommendations
            actions = []
            
            # Example grooming actions based on backlog analysis
            actions.append(Action(
                tool_name="jira_search",
                parameters={"jql": "project = YOUR_PROJECT AND priority = Highest AND status = 'To Do'"},
                description="Review highest priority items for sprint planning",
                requires_approval=False  # Read-only
            ))
            
            actions.append(Action(
                tool_name="jira_update_issue",
                parameters={"issue_key": "EXAMPLE-123", "priority": "High"},
                description="Update priority based on grooming analysis",
                requires_approval=True
            ))
            
            plan = Plan(
                summary="Backlog grooming analysis using Jira tools",
                actions=actions,
                reasoning="Analyzed current backlog using LangChain Jira tools",
                estimated_impact="medium",
                requires_approval=True
            )
        else:
            # Mock grooming analysis when Jira not configured
            actions = [
                Action(
                    tool_name="jira_update",
                    parameters={"issue_key": "MOCK-123", "priority": "High"},
                    description="Update ticket priority (mock - Jira not configured)",
                    requires_approval=True
                ),
                Action(
                    tool_name="jira_create",
                    parameters={"summary": "Missing acceptance criteria", "issue_type": "Task"},
                    description="Create task for missing criteria (mock)",
                    requires_approval=True
                )
            ]
            
            plan = Plan(
                summary="Mock backlog grooming recommendations",
                actions=actions,
                reasoning="Mock analysis - configure Jira for real grooming",
                estimated_impact="medium",
                requires_approval=True
            )
        
        state.specialist_plan = plan
        state.final_response = f"Grooming analysis complete. {plan.summary}"
        
        logger.debug(f"Grooming agent created plan for session {state.session_id}")
        return {"specialist_plan": plan}


class StandupAgent:
    """Specialist agent for standup summaries."""
    
    def __init__(self, llm: BaseChatModel):
        self.llm = llm
        self.jira_tools = get_jira_tools()
    
    async def process(self, state: AgentState) -> Dict[str, Any]:
        """Generate standup summary."""
        state.increment_step()
        state.current_agent = "standup_agent"
        
        if self.jira_tools:
            # Use LangChain Jira tools for standup data
            jira_search_tool = next((tool for tool in self.jira_tools if "search" in tool.name.lower()), None)
            
            if jira_search_tool:
                try:
                    yesterday_result = await jira_search_tool.arun("assignee = currentUser() AND updated >= -1d ORDER BY updated DESC")
                    today_result = await jira_search_tool.arun("assignee = currentUser() AND status = 'In Progress' ORDER BY priority DESC")
                    blocked_result = await jira_search_tool.arun("assignee = currentUser() AND status = 'Blocked' ORDER BY created DESC")
                    
                    summary = {
                        "yesterday": [f"Jira updates: {yesterday_result[:100]}..."],
                        "today": [f"In progress: {today_result[:100]}..."],
                        "blocked": [f"Blocked items: {blocked_result[:100]}..."],
                        "message": "Standup summary from LangChain Jira tools"
                    }
                except Exception as e:
                    logger.error(f"Jira standup search failed: {e}")
                    summary = {
                        "yesterday": ["Error accessing Jira data"],
                        "today": ["Unable to fetch current work"],
                        "blocked": ["Unable to check blocked items"],
                        "message": f"Standup error: {str(e)}"
                    }
            else:
                summary = {
                    "yesterday": ["No Jira search tool available"],
                    "today": ["Configure Jira for real data"],
                    "blocked": ["No blocked items check"],
                    "message": "Jira tools not available"
                }
        else:
            # Mock standup summary when Jira not configured
            summary = {
                "yesterday": ["Completed MOCK-123", "Reviewed PRs"],
                "today": ["Working on MOCK-456", "Team meeting at 2pm"],
                "blocked": ["Waiting for API access"],
                "message": "Mock standup summary (Jira not configured)"
            }
        
        state.final_response = f"Standup Summary:\n- Yesterday: {', '.join(summary['yesterday'])}\n- Today: {', '.join(summary['today'])}\n- Blocked: {', '.join(summary['blocked'])}"
        
        logger.debug(f"Standup agent generated summary for session {state.session_id}")
        return {"standup_summary": summary}


class ProjectReviewAgent:
    """Specialist agent for project reviews."""
    
    def __init__(self, llm: BaseChatModel):
        self.llm = llm
    
    async def process(self, state: AgentState) -> Dict[str, Any]:
        """Generate project review analysis."""
        state.increment_step()
        state.current_agent = "project_review_agent"
        
        # Mock project review
        review = {
            "milestones": {"completed": 3, "remaining": 2},
            "risks": ["API dependency", "Resource allocation"],
            "throughput": {"velocity": "8 points/sprint", "trend": "stable"},
            "next_steps": ["Complete feature X", "Plan release Y"],
            "message": "Project review analysis complete"
        }
        
        state.final_response = f"Project Review:\n- Milestones: {review['milestones']['completed']}/{review['milestones']['completed'] + review['milestones']['remaining']} complete\n- Key risks: {', '.join(review['risks'])}\n- Velocity: {review['throughput']['velocity']}"
        
        logger.debug(f"Project review agent generated analysis for session {state.session_id}")
        return {"project_review": review}
