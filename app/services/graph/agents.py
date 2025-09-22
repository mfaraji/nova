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
    exceeded_budget,
    MAX_SUBGRAPH_TURNS
)

logger = get_logger(__name__)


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
        
        # Get the latest message (MessagesState handles history automatically)
        messages = state.get("messages", [])
        if not messages:
            return {
                "messages": [AIMessage(content="No messages to process")],
                "final_response": "No messages to process"
            }
        
        latest_message = messages[-1]
        
        # Create messages for the model including conversation history
        model_messages = [sys_msg] + messages
        
        try:
            response = await retry_coroutine(model_with_tools.ainvoke(model_messages))
            
            # Return the response - MessagesState will handle appending automatically
            return {"messages": [response]}
                
        except Exception as e:
            logger.error(f"Error in {agent_name} model call: {e}")
            return {
                "messages": [AIMessage(content=f"Sorry, I encountered an error processing your request.")],
                "final_response": f"Sorry, I encountered an error processing your request."
            }
    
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
        
        # Check for sentinel token to end subgraph
        if (messages and 
            hasattr(messages[-1], 'content')):
            content = (getattr(messages[-1], "content", "") or "").strip()
            if "<|END|>" in content:
                logger.debug(f"Agent {agent_name} used <|END|> sentinel token")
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
            messages = state.get("messages", [])
            out = await retry_coroutine(tool_node.ainvoke({"messages": messages}))
            # Increment turn counter only after tools run
            agent_turns = state.get("agent_turns", {})
            turns = dict(agent_turns)
            turns[agent_name] = turns.get(agent_name, 0) + 1
            out["agent_turns"] = turns
            return out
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
    """Create retrieval agent subgraph for document retrieval from Confluence, Google Drive, and Jira."""
    from app.services.tools.registry import tool_registry
    tools = tool_registry.get_agent_tools("retrieval_agent") + [report_error]
    
    system_prompt = """You are a retrieval agent that helps users find and access documents and information.

Your capabilities:
- Search Confluence pages and documents
- Search Google Drive files and folders  
- Search Jira issues and projects
- Access memory for stored user preferences and project details

When users request information:
- Use the appropriate search tools based on the request
- Search multiple sources when relevant
- Provide clear, organized results
- Include relevant links and context

Be helpful and thorough in your searches. If you can't find what they're looking for, suggest alternative search terms or sources.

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
- Access all available tools (Jira, Confluence, Google Drive, LinearB, Memory)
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
