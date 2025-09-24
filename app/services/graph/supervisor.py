"""ReAct supervisor for central brain + tools architecture."""

import uuid
from typing import Any, Dict, List, Union
from pydantic import BaseModel, Field

from langchain_core.messages import AIMessage, SystemMessage, BaseMessage
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool

from app.logging import get_logger
from .state import AgentState

logger = get_logger(__name__)


class ToolCall(BaseModel):
    """Represents a tool call decision."""
    tool_name: str = Field(..., description="Name of the tool to call")
    tool_input: Dict[str, Any] = Field(default_factory=dict, description="Input parameters for the tool")


class FinalAnswer(BaseModel):
    """Represents a final answer to the user."""
    response: str = Field(..., description="Final response to the user")


class ReActStep(BaseModel):
    """ReAct step with internal thought and a single action: tool call or final answer."""
    thought: str = Field(..., description="Internal reasoning only - never shown to user")
    action: Union[ToolCall, FinalAnswer] = Field(..., description="The action to take: either call a tool or provide a final answer.")


def get_react_system_prompt(tools: List[BaseTool]) -> str:
    """Generate system prompt for ReAct supervisor with a general reasoning policy."""
    tool_lines = "\n".join([f"- {t.name}: {t.description}" for t in tools])
    return f"""You are a helpful AI assistant. Your goal is to answer the user's question efficiently.

To do this, you will use a ReAct process:
1. **Thought**: Analyze the user's request and create a plan.
2. **Action**: Either call ONE tool or provide a final answer.

**Decision Policy:**
- If you can answer directly from your knowledge, provide a final answer immediately.
- For questions about user's information (like "what is my X", "my project", "my settings"), ALWAYS check memory first using memory_search before asking clarifying questions.
- If the request is unclear/ambiguous AND you've already checked memory, ask ONE concise clarifying question as your final answer.
- Otherwise, choose the SINGLE BEST tool to call first. Prefer focused tools over general ones.
- Never call multiple tools in parallel - choose one tool at a time.
- When you have sufficient information to answer, provide your final answer rather than calling more tools.

**Tool Usage Examples:**
When calling tools, you MUST provide the required arguments. Here are examples:

- To resolve a date span: {{"tool_name": "resolve_date_span", "tool_input": {{"span": "last month"}}}}
- To search memory: {{"tool_name": "memory_search", "tool_input": {{"query": "user preferences"}}}}
- To save to memory: {{"tool_name": "memory_save", "tool_input": {{"key": "project_name", "value": "PROJ-123"}}}}
- To search Jira: {{"tool_name": "jira_search", "tool_input": {{"jql": "project = PROJ AND issuetype = Bug"}}}}

**Memory-First Examples:**
For user-specific questions, search memory FIRST:
- "what is my jira project" → {{"tool_name": "memory_search", "tool_input": {{"query": "jira project"}}}}
- "my project settings" → {{"tool_name": "memory_search", "tool_input": {{"query": "project settings"}}}}
- "what is my team" → {{"tool_name": "memory_search", "tool_input": {{"query": "team"}}}}
- "my confluence space" → {{"tool_name": "memory_search", "tool_input": {{"query": "confluence space"}}}}

**CRITICAL PARAMETER REQUIREMENTS:**
- memory_search REQUIRES: query (string) - the search term/question
- memory_save REQUIRES: key (string), value (string) - what to store
- memory_get REQUIRES: key (string) - what to retrieve
- resolve_date_span REQUIRES: span (string) - the date expression
- jira_search REQUIRES: jql (string) - the JQL query

**NEVER pass empty objects {{}} - always include the required parameters!**

**End Criteria:**
- Provide a final answer when you have enough information to help the user.
- Stop calling tools once you can give a complete, helpful response.

Available tools:
{tool_lines}

You must respond with valid JSON that adheres to the required schema."""


async def supervisor_node(state: AgentState, llm: BaseChatModel) -> Dict[str, List[BaseMessage]]:
    """ReAct supervisor node that plans and either calls a tool or provides a final answer."""
    from app.services.tools.registry import tool_registry
    
    messages = state.get("messages", [])
    if not messages:
        logger.error("No messages to process")
        return {"messages": [AIMessage(content="Sorry, I didn't receive any message to process.")]}
    
    tools = tool_registry.get_tools_for_capability("general")
    system_prompt = get_react_system_prompt(tools)
    full_messages = [SystemMessage(content=system_prompt)] + messages
    
    try:
        # Using with_structured_output with function_calling method to avoid schema issues
        structured_llm = llm.with_structured_output(ReActStep, method="function_calling")
        step = await structured_llm.ainvoke(full_messages)
        
        logger.debug(f"ReAct step - thought: {step.thought[:100]}...")
        
        # This single AIMessage will contain the thought for tracing purposes
        ai_message = AIMessage(content="", additional_kwargs={"thought": step.thought})
        
        # Action is now a Union, so we check its type
        if isinstance(step.action, FinalAnswer):
            logger.info("Supervisor providing final answer")
            ai_message.content = step.action.response
            return {"messages": [ai_message]}
        
        elif isinstance(step.action, ToolCall):
            logger.info(f"Supervisor calling tool: {step.action.tool_name}")
            ai_message.tool_calls = [{
                "name": step.action.tool_name,
                "args": step.action.tool_input,
                "id": str(uuid.uuid4())
            }]
            return {"messages": [ai_message]}
            
    except Exception as e:
        logger.error(f"Error in supervisor planning: {e}", exc_info=True)
        error_message = AIMessage(content="Sorry, I encountered an error while planning my response.")
        return {"messages": [error_message]}
