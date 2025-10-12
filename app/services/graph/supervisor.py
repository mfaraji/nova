"""ReAct supervisor for central brain + tools architecture."""

import re
import time
import uuid
from typing import Any, Dict, List, Union, Optional
from pydantic import BaseModel, Field

from langchain_core.messages import AIMessage, SystemMessage, BaseMessage
from langchain_core.language_models import BaseChatModel

from app.logging import get_logger
from .state import AgentState

logger = get_logger(__name__)

# Add near the top of supervisor.py
_MEM_PATTERNS = [
    re.compile(r"^\s*what\s+is\s+my\s+(.+?)\s*\??$", re.I),
    re.compile(r"^\s*what'?s\s+my\s+(.+?)\s*\??$", re.I),
    re.compile(r"^\s*my\s+(.+?)\s*\??$", re.I),
]


class ToolCall(BaseModel):
    """Represents a tool call decision."""
    tool_name: str = Field(..., description="Name of the tool to call")
    tool_input: Dict[str, Any] = Field(..., description="Input parameters for the tool")


class FinalAnswer(BaseModel):
    """Represents a final answer to the user."""
    response: str = Field(..., description="Final response to the user")


class ReActStep(BaseModel):
    """ReAct step with internal thought and a single action: tool call or final answer."""
    thought: str = Field(..., description="Internal reasoning only - never shown to user")
    action: Union[ToolCall, FinalAnswer] = Field(..., description="The action to take: either call a tool or provide a final answer.")


async def _maybe_short_circuit_memory(user_text: str) -> Optional[List[BaseMessage]]:
    """If the query looks like a simple memory lookup, do it directly without LLM."""
    slot = None
    for pat in _MEM_PATTERNS:
        m = pat.match(user_text or "")
        if m:
            slot = m.group(1).strip()
            break
    if not slot:
        return None

    from app.services.tools.registry import tool_registry
    
    # First try exact key match with memory_get
    mem_get_tool = tool_registry.instantiate("memory_get")
    if mem_get_tool:
        # Try common key variations (all must match the memory key pattern: ^[a-z0-9_]{1,64}$)
        key_variations = [
            slot.lower().replace(" ", "_"),     # "github username" -> "github_username"
            slot.lower().replace(" ", ""),      # "github username" -> "githubusername"
            slot.replace(" ", "_").lower(),     # normalize to lowercase with underscores
            f"my_{slot.lower().replace(' ', '_')}", # "github username" -> "my_github_username"
            slot.split()[-1].lower() if " " in slot else slot.lower(),  # "github username" -> "username"
        ]
        
        # Filter out invalid keys that don't match the pattern
        import re
        key_pattern = re.compile(r'^[a-z0-9_]{1,64}$')
        key_variations = [k for k in key_variations if key_pattern.match(k)]
        
        for key_var in key_variations:
            try:
                result = await mem_get_tool.ainvoke({"key": key_var})
                if isinstance(result, dict) and result.get("ok") and result.get("value"):
                    val = result.get("value")
                    friendly = f"Your **{slot}** is: {val}"
                    logger.info(f"Short-circuit exact match for '{user_text}' -> key '{key_var}'")
                    return [AIMessage(content=friendly)]
            except Exception as e:
                logger.debug(f"Exact key match failed for '{key_var}': {e}")
                continue

    # If exact match fails, try semantic search
    mem_search_tool = tool_registry.instantiate("memory_search")
    if not mem_search_tool:
        return None

    try:
        result = await mem_search_tool.ainvoke({"query": slot, "limit": 5})
    except Exception as e:
        logger.warning(f"short-circuit memory_search failed: {e}")
        return None

    if not isinstance(result, dict) or not result.get("ok"):
        return None

    hits = result.get("hits", []) or []
    if not hits:
        # Fall back to normal ReAct flow
        return None

    # Pick best hit and use stricter confidence heuristic
    hits_sorted = sorted(hits, key=lambda h: h.get("score", 0), reverse=True)
    best = hits_sorted[0]
    score = float(best.get("score") or 0)
    best_key = best.get("key", "").lower()
    
    # Check if the best hit is actually relevant to the query
    slot_words = set(slot.lower().replace("_", " ").split())
    key_words = set(best_key.replace("_", " ").split())
    word_overlap = len(slot_words.intersection(key_words)) / len(slot_words) if slot_words else 0

    # Only answer if high confidence AND good word overlap
    if score >= 0.8 and word_overlap >= 0.5:
        val = best.get("value")
        friendly = f"Your **{slot}** is: {val}" if val is not None else f"I found a record for **{slot}**, but it has no value stored."
        logger.info(f"Short-circuit semantic match for '{user_text}' -> key '{best_key}' (score: {score:.3f}, overlap: {word_overlap:.3f})")
        return [AIMessage(content=friendly)]

    # If no confident match, fall back to normal ReAct flow instead of showing disambiguation
    logger.debug(f"Short-circuit failed for '{user_text}' - best match: '{best_key}' (score: {score:.3f}, overlap: {word_overlap:.3f})")
    return None


def get_react_system_prompt(tool_specs: List) -> str:
    """Generate system prompt for ReAct supervisor with tool specs."""
    from app.services.tools.registry import ToolRegistry
    
    # Format all tool specs consistently
    tool_lines = ToolRegistry.format_tools_for_prompt(tool_specs)
    
    return f"""You are a helpful AI assistant. Your goal is to answer the user's question efficiently.

To do this, you will use a ReAct process:
1. **Thought**: Analyze the user's request and create a detailed plan with clear steps.
2. **Action**: Either call ONE tool or provide a final answer.

**Planning Process:**
When analyzing a request, follow this mental model:
1. What is the user asking for? (understand the goal)
2. What context/information do I need? (identify dependencies)
3. Do I need to check memory for user-specific context first?
4. What is the sequence of steps to achieve the goal?
5. What is the FIRST tool I should call?

**Decision Policy:**
- If you can answer directly from your knowledge, provide a final answer immediately.
- For questions about user's information (like "what is my X", "my project", "my settings"), ALWAYS check memory first using memory_search before asking clarifying questions.
- For requests that require user-specific context (like "my Jira tickets", "issues in my project"), FIRST check memory for that context, THEN use it in subsequent calls.
- For user data lookups, call `memory_search` first. It returns full records (key, value, score).
- Do NOT call `memory_get` if `memory_search` already returned the value you need.
- If the request is unclear/ambiguous AND you've already checked memory, ask ONE concise clarifying question as your final answer.
- Otherwise, choose the SINGLE BEST tool to call first. Prefer focused tools over general ones.
- Never call multiple tools in parallel - choose one tool at a time.
- When you have sufficient information to answer, provide your final answer rather than calling more tools.

**Tool Usage Examples:**
When calling tools, you MUST provide the required arguments. Here are examples:

- To resolve a date span: {{"tool_name": "resolve_date_span", "tool_input": {{"span": "last month"}}}}
- To search memory: {{"tool_name": "memory_search", "tool_input": {{"query": "user preferences"}}}}
- To save to memory: {{"tool_name": "memory_save", "tool_input": {{"key": "project_name", "value": "PROJ-123"}}}}
- To forget/delete from memory: {{"tool_name": "memory_forget", "tool_input": {{"key": "project_name"}}}}
- To search Jira: {{"tool_name": "jira_search", "tool_input": {{"jql": "project = PROJ AND issuetype = Bug"}}}}
- To search across multiple sources: {{"tool_name": "enterprise_retrieval", "tool_input": {{"query": "data fabric architecture"}}}}
- To search enterprise knowledge: {{"tool_name": "enterprise_retrieval", "tool_input": {{"query": "what is data fabric"}}}}

**Memory-First Examples:**
For user-specific questions, search memory FIRST (returns full records with key, value, score):
- "what is my jira project" → {{"tool_name": "memory_search", "tool_input": {{"query": "jira project"}}}}
- "my project settings" → {{"tool_name": "memory_search", "tool_input": {{"query": "project settings"}}}}
- "what is my team" → {{"tool_name": "memory_search", "tool_input": {{"query": "team"}}}}
- "my confluence space" → {{"tool_name": "memory_search", "tool_input": {{"query": "confluence space"}}}}

**Important**: memory_search returns complete records with values. Do NOT follow up with memory_get.

**Multi-Step Planning Examples:**
For requests that require user context, plan the full sequence in your thought, then execute step-by-step.
CRITICAL: ALL tool calls MUST use "tool_input" to wrap parameters!

Example 1: "give me jira query to get all tickets in the current sprint"
```json
{{
  "thought": "User wants a JQL query for their sprint tickets. I need to: 1. Check memory for user's Jira project (memory_search) 2. Once I have the project, construct JQL with that project and current sprint 3. Call jira_search with the JQL. First step: Check memory for jira project",
  "action": {{
    "tool_name": "memory_search",
    "tool_input": {{
      "query": "jira project"
    }}
  }}
}}
```

Example 2: "show me open bugs in my project"
```json
{{
  "thought": "User wants open bugs. I need to: 1. Check memory for their project name (memory_search) 2. Use that project in jira_search with JQL for open bugs. First step: Check memory for project",
  "action": {{
    "tool_name": "memory_search",
    "tool_input": {{
      "query": "project"
    }}
  }}
}}
```

Example 3: Once you have the project from memory, construct the JQL:
```json
{{
  "thought": "I found the user's Jira project is 'DE'. Now I can construct the JQL query: project = DE AND sprint in openSprints()",
  "action": {{
    "tool_name": "jira_search",
    "tool_input": {{
      "jql": "project = DE AND sprint in openSprints()"
    }}
  }}
}}
```

**Memory Operations Examples:**
- "remember my name is John" → {{"tool_name": "memory_save", "tool_input": {{"key": "name", "value": "John"}}}}
- "forget my name" → {{"tool_name": "memory_forget", "tool_input": {{"key": "name"}}}}
- "delete my project" → {{"tool_name": "memory_forget", "tool_input": {{"key": "project"}}}}
- "remove my team info" → {{"tool_name": "memory_forget", "tool_input": {{"key": "team"}}}}

**CRITICAL PARAMETER REQUIREMENTS:**
- memory_search REQUIRES: query (string) - the search term/question
- memory_save REQUIRES: key (string), value (string) - what to store
- memory_get REQUIRES: key (string) - what to retrieve
- memory_forget REQUIRES: key (string) - what to delete from memory
- resolve_date_span REQUIRES: span (string) - the date expression
- jira_search REQUIRES: jql (string) - the JQL query
- enterprise_retrieval REQUIRES: query (string) - the search query to find information across multiple sources

**CRITICAL: NEVER pass empty objects {{}} - always include the required parameters!**
**ALL tool calls MUST include the required arguments. Empty tool_input {{}} will cause validation errors.**

**End Criteria:**
- Provide a final answer when you have enough information to help the user.
- Stop calling tools once you can give a complete, helpful response.

Available tools:
{tool_lines}

You must respond with valid JSON that adheres to the required schema."""


async def supervisor_node(state: AgentState, llm: BaseChatModel) -> Dict[str, List[BaseMessage]]:
    """ReAct supervisor node that plans and either calls a tool or provides a final answer."""
    from app.services.tools.registry import tool_registry
    from app.services.langsmith_service import langsmith_service
    
    messages = state.get("messages", [])
    if not messages:
        logger.error("No messages to process")
        return {"messages": [AIMessage(content="Sorry, I didn't receive any message to process.")]}
    
    # Extract latest user message text
    user_text = ""
    for msg in reversed(messages):
        if getattr(msg, "type", "") == "human" and getattr(msg, "content", ""):
            user_text = msg.content
            break
    if not user_text and messages and getattr(messages[-1], "content", ""):
        user_text = messages[-1].content

    # Short-circuit simple memory lookup (skips LLM altogether)
    short = await _maybe_short_circuit_memory(user_text)
    if short:
        logger.info(f"Short-circuited memory query: {user_text[:50]}...")
        return {"messages": short}
    
    # Get the latest user message for dynamic tool fetching (keep original logic)
    user_message = user_text
    
    # Get optimized tool shortlist (core + recent + dynamic)
    selection_start_time = time.time()
    
    try:
        # Extract user context from state if available
        user_id = state.get("user_id")
        tenant_id = state.get("tenant_id")  # TODO: Add tenant support to state
        auth_scope = "read"  # Default to read-only, TODO: get from user session
        
        # Get shortlist combining core + MRU + dynamic tools
        tool_specs = await tool_registry.shortlist_for_prompt(
            user_msg=user_message,
            tenant_id=tenant_id,
            auth_scope=auth_scope,
            k_core=3,  # A few core tools
            k_recent=2,  # Recent tools user has used
            k_dynamic=3  # Dynamic tools based on query
        )
        
        logger.debug(f"Got shortlist of {len(tool_specs)} tools for query: {user_message[:50]}...")
        
    except Exception as e:
        logger.warning(f"Tool shortlist failed, using core tools only: {e}")
        # Fallback to core tools
        core_tools = tool_registry.core_tools()
        tool_specs = []
        for tool in core_tools[:3]:
            signature_json = {}
            if hasattr(tool, 'args_schema') and tool.args_schema:
                signature_json = tool.args_schema.schema()
            
            from app.services.tools.registry import ToolSpec
            tool_specs.append(ToolSpec(
                name=tool.name,
                description=tool.description,
                signature_json=signature_json,
                sensitivity="read",
                vendor="internal"
            ))
    
    selection_latency_ms = int((time.time() - selection_start_time) * 1000)
    
    # Generate system prompt with shortlisted tools
    prompt_start_time = time.time()
    system_prompt = get_react_system_prompt(tool_specs)
    prompt_latency_ms = int((time.time() - prompt_start_time) * 1000)
    
    logger.info(f"🔧 SUPERVISOR_TIMING: tool_selection={selection_latency_ms}ms, prompt_generation={prompt_latency_ms}ms")
    logger.debug(f"📋 System prompt length: {len(system_prompt)} chars")
    logger.debug(f"📋 Shortlisted tools: {[spec.name for spec in tool_specs]}")
    logger.debug(f"📋 System prompt excerpt: {system_prompt[:500]}...")
    
    full_messages = [SystemMessage(content=system_prompt)] + messages
    logger.debug(f"📋 Full messages count: {len(full_messages)} (1 system + {len(messages)} user messages)")
    
    try:
        # Using with_structured_output with function_calling method to avoid schema issues
        structured_llm = llm.with_structured_output(ReActStep, method="function_calling")
        
        # Time the LLM call
        llm_start_time = time.time()
        step = await structured_llm.ainvoke(full_messages)
        llm_latency_ms = int((time.time() - llm_start_time) * 1000)
        
        supervisor_total_time = int((time.time() - selection_start_time) * 1000)
        
        logger.info(f"🔧 SUPERVISOR_TIMING: supervisor_node={supervisor_total_time}ms "
                   f"(tool_selection={selection_latency_ms}ms, prompt_generation={prompt_latency_ms}ms, llm_response={llm_latency_ms}ms)")
        logger.info(f"🤔 Supervisor thought: {step.thought[:200]}...")
        logger.info(f"⚡ Action type: {type(step.action).__name__}")
        
        # Store tool context for telemetry
        tools_context = {
            "shortlisted_tools": [spec.name for spec in tool_specs],
            "total_tools_count": len(tool_specs),
            "selection_method": "core_mru_dynamic",
            "selection_latency_ms": selection_latency_ms,
            "prompt_generation_latency_ms": prompt_latency_ms,
            "llm_response_latency_ms": llm_latency_ms
        }
        
        # This single AIMessage will contain the thought for tracing purposes
        ai_message = AIMessage(
            content="", 
            additional_kwargs={
                "thought": step.thought,
                "tools_context": tools_context
            }
        )
        
        # Action is now a Union, so we check its type
        if isinstance(step.action, FinalAnswer):
            logger.info("Supervisor providing final answer")
            ai_message.content = step.action.response
            
            # Log tool selection telemetry (no tool chosen)
            langsmith_service.log_tool_selection(
                user_message=user_message,
                retrieved_candidates=[spec.name for spec in tool_specs],
                chosen_tool=None,
                core_tools_count=len([s for s in tool_specs if s.vendor == "internal"]),
                dynamic_tools_count=len(tool_specs),
                selection_latency_ms=selection_latency_ms,
                metadata={
                    "action_type": "final_answer", 
                    "selection_method": "core_mru_dynamic",
                    "prompt_generation_latency_ms": prompt_latency_ms,
                    "llm_response_latency_ms": llm_latency_ms
                }
            )
            
            return {"messages": [ai_message]}
        
        elif isinstance(step.action, ToolCall):
            logger.info(f"Supervisor calling tool: {step.action.tool_name}")
            
            # Check if this is a write/admin tool that requires confirmation
            selected_spec = next(
                (spec for spec in tool_specs if spec.name == step.action.tool_name),
                None
            )
            
            if selected_spec and selected_spec.sensitivity in ["write", "admin"]:
                # For write/admin tools, ask for confirmation first
                confirmation_msg = f"⚠️ The tool '{step.action.tool_name}' requires confirmation as it can modify data. Do you want me to proceed? (yes/no)"
                ai_message.content = confirmation_msg
                
                # Log tool selection telemetry (confirmation required)
                langsmith_service.log_tool_selection(
                    user_message=user_message,
                    retrieved_candidates=[spec.name for spec in tool_specs],
                    chosen_tool=step.action.tool_name,
                    core_tools_count=len([s for s in tool_specs if s.vendor == "internal"]),
                    dynamic_tools_count=len(tool_specs),
                    selection_latency_ms=selection_latency_ms,
                    metadata={
                        "action_type": "confirmation_required", 
                        "sensitivity": selected_spec.sensitivity, 
                        "selection_method": "core_mru_dynamic",
                        "prompt_generation_latency_ms": prompt_latency_ms,
                        "llm_response_latency_ms": llm_latency_ms
                    }
                )
                
                return {"messages": [ai_message]}
            
            # Log tool selection telemetry (tool chosen)
            langsmith_service.log_tool_selection(
                user_message=user_message,
                retrieved_candidates=[spec.name for spec in tool_specs],
                chosen_tool=step.action.tool_name,
                core_tools_count=len([s for s in tool_specs if s.vendor == "internal"]),
                dynamic_tools_count=len(tool_specs),
                selection_latency_ms=selection_latency_ms,
                metadata={
                    "action_type": "tool_call",
                    "tool_args": step.action.tool_input,
                    "is_core_tool": step.action.tool_name in [t.name for t in tool_registry.core_tools()],
                    "selection_method": "core_mru_dynamic",
                    "prompt_generation_latency_ms": prompt_latency_ms,
                    "llm_response_latency_ms": llm_latency_ms
                }
            )
            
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
