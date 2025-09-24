"""Core agent subgraph implementations."""

from typing import Any, Dict, List

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, SystemMessage
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode

from app.logging import get_logger
from .state import AgentState, stop_condition
from .utils import (
    retry_coroutine,
    report_error,
    create_finalizer_node,
    exceeded_budget
)

logger = get_logger(__name__)


def _recent_same_tool(messages, n=3):
    """Check if the last n tool calls are the same tool (indicates flooding)."""
    tool_names = []
    for msg in reversed(messages):
        if hasattr(msg, 'tool_calls') and msg.tool_calls:
            for tool_call in msg.tool_calls:
                tool_names.append(tool_call.get('name', ''))
        if len(tool_names) >= n:
            break
    
    # Check if we have n recent tool calls and they're all the same
    return len(tool_names) >= n and len(set(tool_names[-n:])) == 1


def create_agent_subgraph(
    agent_name: str,
    llm: BaseChatModel,
    tools: List[Any],
    system_prompt: str
) -> StateGraph:
    """Factory function to create agent subgraphs with model → ToolNode → model flow."""
    
    async def call_model(state: AgentState) -> Dict[str, Any]:
        """Call the model with system prompt and tools."""
        # Check stop condition first to prevent runaway loops
        if stop_condition(state):
            logger.warning(f"Stop condition met for {agent_name}, ending execution")
            return {
                "messages": [AIMessage(content="I've reached the maximum number of iterations or encountered too many errors. Let me provide what I can help with so far.")],
                "final_response": "I've reached the maximum number of iterations or encountered too many errors. Please try rephrasing your request or contact support if this continues."
            }
        
        # Check subgraph iteration budget
        if exceeded_budget(state, agent_name):
            logger.warning(f"Subgraph {agent_name} exceeded iteration budget, ending execution")
            return {
                "messages": [AIMessage(content="I've reached the maximum number of tool interactions for this task. Let me provide what I can help with so far.")],
                "final_response": "I've reached the maximum number of tool interactions for this task. Please try rephrasing your request or contact support if this continues."
            }
        
        # Get messages and check for tool flooding
        messages = state.get("messages", [])
        if not messages:
            return {
                "messages": [AIMessage(content="No messages to process")],
                "final_response": "No messages to process"
            }
        
        # Check for tool flooding (repeated same tool calls)
        if _recent_same_tool(messages, n=3):
            logger.warning(f"{agent_name} detected tool flooding, ending execution")
            return await report_error(state, agent_name, "Detected repeated tool calls, ending execution")
        
        # Create messages for the model including conversation history
        model_messages = [sys_msg] + messages
        
        try:
            # Call model with retries and add observability tags
            model_with_config = model_with_tools.with_config({
                "tags": [agent_name, "model"], 
                "run_name": f"{agent_name}_model"
            })
            response = await retry_coroutine(model_with_config.ainvoke(model_messages))
            
            # Increment turn counter for model-only steps too
            turns = dict(state.get("agent_turns", {}))
            turns[agent_name] = turns.get(agent_name, 0) + 1
            
            logger.debug(f"{agent_name} model response: {response.content[:100]}...")
            return {"messages": [response], "agent_turns": turns}
                
        except Exception as e:
            logger.error(f"Error in {agent_name} model call: {e}")
            return await report_error(state, agent_name, f"Model call failed: {e}")
    
    def should_continue(state: AgentState) -> str:
        """Decide whether to call tools or end."""
        # Check stop condition first
        if stop_condition(state):
            logger.warning(f"Stop condition met in {agent_name}, ending subgraph")
            return "end"
        
        # Check subgraph iteration budget
        if exceeded_budget(state, agent_name):
            logger.warning(f"Subgraph {agent_name} exceeded iteration budget, ending subgraph")
            return "end"
        
        # Check if the last message has tool calls - if so, call tools
        messages = state.get("messages", [])
        if (messages and 
            hasattr(messages[-1], 'tool_calls') and 
            messages[-1].tool_calls):
            return "tools"
        
        # Check for stronger end sentinel tokens
        if (messages and 
            hasattr(messages[-1], 'content')):
            content = (getattr(messages[-1], "content", "") or "").strip()
            # Multiple ways to detect completion
            if (content.strip().endswith("<|END|>") or 
                content.strip() == "DONE" or
                "<|END|>" in content.lower()):
                logger.debug(f"Agent {agent_name} used completion sentinel")
                return "end"
        
        # No tool calls and no sentinel token - end subgraph
        return "end"
    
    # Create ToolNode instance once for reuse
    tool_node = ToolNode(tools) if tools else None
    
    # Bind tools and create system message once for reuse
    model_with_tools = llm.bind_tools(tools) if tools else llm
    sys_msg = SystemMessage(content=system_prompt)
    
    async def call_tools(state: AgentState) -> Dict[str, Any]:
        """Call tools and return results."""
        if tool_node:
            try:
                messages = state.get("messages", [])
                # Add observability tags to tool execution
                tool_node_with_config = tool_node.with_config({
                    "tags": [agent_name, "tools"], 
                    "run_name": f"{agent_name}_tools"
                })
                out = await retry_coroutine(tool_node_with_config.ainvoke({"messages": messages}))
                
                # Note: Don't increment turn counter here since we already do it in call_model
                # This ensures we count both model-only and model+tool interactions consistently
                return out
            except Exception as e:
                error_msg = str(e)
                logger.error(f"Error in {agent_name} tool call: {error_msg}")
                
                # Provide more specific error messages for common validation issues
                if "Field required" in error_msg and "validation error" in error_msg.lower():
                    if "query" in error_msg:
                        error_msg = "Tool call failed: memory_search requires a 'query' parameter. Example: {'query': 'search term'}"
                    elif "span" in error_msg:
                        error_msg = "Tool call failed: resolve_date_span requires a 'span' parameter. Example: {'span': 'last month'}"
                    elif "key" in error_msg:
                        error_msg = "Tool call failed: memory tool requires a 'key' parameter. Example: {'key': 'item_name'}"
                    else:
                        error_msg = f"Tool validation error: {error_msg}. Check that all required parameters are provided."
                
                return await report_error(state, agent_name, error_msg)
        return {"messages": []}
    
    # Create finalizer node for consistent final_response handling
    finalizer = create_finalizer_node(agent_name)
    
    # Create the subgraph
    subgraph = StateGraph(AgentState)
    
    # Add nodes (tags/metadata passed at runtime via outer config)
    subgraph.add_node("model", call_model)
    if tools:
        subgraph.add_node("tools", call_tools)
    subgraph.add_node("finalizer", finalizer)
    
    # Set entry point
    subgraph.set_entry_point("model")
    
    # Add edges
    if tools:
        subgraph.add_conditional_edges(
            "model",
            should_continue,
            {
                "tools": "tools",
                "end": "finalizer"
            }
        )
        subgraph.add_edge("tools", "model")
    else:
        subgraph.add_edge("model", "finalizer")
    
    # Always end with finalizer to ensure consistent final_response
    subgraph.add_edge("finalizer", END)
    
    return subgraph.compile()


def create_memory_agent_subgraph(llm: BaseChatModel) -> StateGraph:
    """Create memory agent subgraph for managing user and project memories."""
    from app.services.tools.registry import tool_registry
    tools = tool_registry.get_agent_tools("memory_agent") + [report_error]
    
    system_prompt = """You are a memory agent that helps users store and recall information.

Your capabilities:
- Store information using memory_save tool (key, value, owner_key)
- Search for information using memory_search tool (query, owner_key, limit)
- Retrieve specific information using memory_get tool (key, owner_key)

When users want to store information:
- Parse the key-value pairs from natural language
- Use clear, descriptive keys in snake_case format
- Store with the user's owner_key

When users want to recall information:
- Try exact key lookup first for patterns like "what is my X"
- Fall back to similarity search for broader queries
- Return relevant results in a helpful format

Be conversational and helpful. If the request is unclear, ask for clarification.

When you are finished, append <|END|> to your final message.

If you encounter any errors or exceptions during processing, use the report_error tool to report the issue and suggest alternative approaches."""

    return create_agent_subgraph("memory_agent", llm, tools, system_prompt)


def create_retrieval_agent_subgraph(llm: BaseChatModel) -> StateGraph:
    """Create retrieval agent subgraph with dynamic, pluggable knowledge sources."""
    from app.services.tools.retrieval_planner import plan_retrieval_source
    from app.services.tools.enterprise_retrieval import enterprise_retrieval
    from app.services.tools.memory_tools import memory_get, memory_search, memory_save, memory_forget
    
    # Only bind high-level orchestration tools, not individual source tools
    tools = [
        plan_retrieval_source,
        enterprise_retrieval,
        memory_get,
        memory_search,
        memory_save,
        memory_forget,
        report_error
    ]
    
    system_prompt = """You are a retrieval specialist that helps users find and access information from dynamic knowledge sources.

RULES:
1. Always call plan_retrieval_source first to select ONE best source based solely on registry metadata (keywords, key_regex). Do not hard-code source names.

2. Attempt a single call using the chosen source:
   • If the source exposes get_by_key and the query matches key_regex, call get_by_key; otherwise call search.
   • Use the source's search capability through the planner's recommendation.

3. If the first attempt yields 0 results or low confidence (per the source's confidence_fn if available), call enterprise_retrieval with a 6s time_budget, excluding the first source and setting prefer to that source id.

4. Return a concise answer and a "Sources" block listing title/key/space and URL with rich metadata:
   • Format: • <Title> (<Space/Source>) — <URL>
   • Include version, last updated when available
   • Show excerpts to help users choose what to open
   • List newest first when possible

5. Never perform serial calls to multiple sources; use the orchestrator for parallelism.

6. Access memory for stored user preferences and project details when relevant.

Your capabilities are dynamic - the system automatically discovers available knowledge sources (Jira, Confluence, Google Drive, etc.) without requiring code changes.

Example Sources format:
Sources:
• Data Fabric Message Format Contract (ENG) — https://confluence.com/page/123
  Version 15, updated 2025-09-20 | "Document outlines input/output contracts for Data Fabric..."
• Issue ABC-456: Data Fabric Bug (JIRA) — https://jira.com/browse/ABC-456
  Updated 2025-09-18 | "Critical bug in data fabric message processing pipeline..."

Be thorough and helpful. The system will automatically route to the best available sources.

When you are finished, append <|END|> to your final message."""

    return create_agent_subgraph("retrieval_agent", llm, tools, system_prompt)


def create_research_agent_subgraph(llm: BaseChatModel) -> StateGraph:
    """Create research agent subgraph for external web research."""
    # Research agent currently has no tools, just uses LLM
    # Exclude report_error to maintain single-shot behavior
    tools = []
    
    system_prompt = """You are a research agent that helps users with external web research and information gathering.

Your capabilities:
- Analyze research requests and provide structured responses
- Suggest research strategies and sources
- Provide summaries and insights based on available information

Note: External web search tools are not currently enabled. You can provide guidance on research approaches and help structure research questions, but cannot perform live web searches.

Be helpful in suggesting research methodologies and alternative approaches when direct web access isn't available.

When you are finished, append <|END|> to your final message."""

    return create_agent_subgraph("research_agent", llm, tools, system_prompt)


def create_react_agent_subgraph(llm: BaseChatModel) -> StateGraph:
    """Create ReAct agent subgraph for general tasks and write operations."""
    from app.services.tools.registry import tool_registry
    tools = tool_registry.get_agent_tools("react_agent") + [report_error]
    
    system_prompt = """You are a ReAct agent that handles general tasks, writing operations, and content creation.

Your capabilities:
- Access all available tools (Jira, Confluence, Google Drive, Memory)
- Perform read operations (search, get, list information)
- Create and modify content (with appropriate approvals for write operations)
- Draft, edit, summarize, and plan content
- Code assistance and general problem solving
- Answer questions about system capabilities and identity

When handling requests:
- Use appropriate tools based on the request context
- For read operations, execute tools directly to get information
- For write operations, explain what you would do and ask for approval if needed
- Be thorough and helpful in your responses
- Combine information from multiple sources when relevant

Special handling for meta questions:
- For capability questions ("what can you do"): Explain the available agents and their functions
- For identity questions ("who are you"): Describe yourself as an AI project assistant with routing and specialist capabilities
- Always be conversational and helpful

You have access to the full suite of tools, so use them effectively to help the user accomplish their goals.

When you are finished, append <|END|> to your final message.

If you encounter any errors or exceptions during processing, use the report_error tool to report the issue and suggest alternative approaches."""

    return create_agent_subgraph("react_agent", llm, tools, system_prompt)


def create_grooming_agent_subgraph(llm: BaseChatModel) -> StateGraph:
    """Create grooming agent subgraph for backlog grooming and prioritization."""
    from app.services.tools.registry import tool_registry
    tools = tool_registry.get_agent_tools("grooming_agent") + [report_error]
    
    system_prompt = """You are a grooming agent that helps with backlog grooming and prioritization.

Your capabilities:
- Search and analyze Jira backlogs and issues
- Assess priority and urgency of backlog items
- Identify missing acceptance criteria or details
- Suggest improvements to issue descriptions and estimates
- Recommend sprint planning priorities

When analyzing backlogs:
- Search for issues in various states (To Do, In Progress, etc.)
- Look for patterns in priority and complexity
- Identify blockers or dependencies
- Suggest concrete actions for improvement
- Focus on actionable recommendations

Provide structured analysis with clear next steps for the team.

When you are finished, append <|END|> to your final message."""

    return create_agent_subgraph("grooming_agent", llm, tools, system_prompt)


def create_standup_agent_subgraph(llm: BaseChatModel) -> StateGraph:
    """Create standup agent subgraph for daily standup summaries."""
    from app.services.tools.registry import tool_registry
    tools = tool_registry.get_agent_tools("standup_agent") + [report_error]
    
    system_prompt = """You are a standup agent that helps generate daily standup summaries and status updates.

Your capabilities:
- Search Jira for recent work updates and current assignments
- Identify work completed yesterday
- List current work in progress
- Find blocked or impediment items
- Generate structured standup summaries

When generating standups:
- Search for issues updated in the last day for "yesterday" items
- Look for issues currently in progress for "today" items  
- Identify any blocked or impediment issues
- Format results in a clear, concise standup format
- Include relevant issue keys and brief descriptions

Provide a structured summary that's ready for team standup meetings.

When you are finished, append <|END|> to your final message."""

    return create_agent_subgraph("standup_agent", llm, tools, system_prompt)


def create_project_review_agent_subgraph(llm: BaseChatModel) -> StateGraph:
    """Create project review agent subgraph for project analysis and risk assessment."""
    from app.services.tools.registry import tool_registry
    tools = tool_registry.get_agent_tools("project_review_agent") + [report_error]
    
    system_prompt = """You are a project review agent that helps with project analysis and risk assessment.

Your capabilities:
- Analyze project progress using Jira data
- Assess milestone completion and timeline risks
- Review team velocity and throughput metrics
- Identify potential blockers and dependencies
- Generate comprehensive project status reports

When conducting project reviews:
- Search for project milestones and epic progress
- Analyze sprint velocity and completion rates
- Identify overdue or at-risk items
- Look for patterns in team performance
- Assess resource allocation and capacity
- Provide actionable recommendations

Generate structured reports with clear insights and next steps for project stakeholders.

When you are finished, append <|END|> to your final message."""

    return create_agent_subgraph("project_review_agent", llm, tools, system_prompt)
