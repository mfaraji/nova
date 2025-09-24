from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, TypedDict
from uuid import UUID

from langgraph.graph import MessagesState

# Iteration control constants
MAX_TURNS = 6          # number of supervisor→tool→supervisor cycles
MAX_MESSAGES = 2 * MAX_TURNS + 4  # buffer for user + final messages

# Optional: structured objects your tools/supervisor may pass around
@dataclass
class Action:
    tool_name: str
    parameters: Dict[str, Any]
    description: str
    priority: int = 1             # 1=high, 2=medium, 3=low
    requires_approval: bool = True

@dataclass 
class Plan:
    summary: str
    actions: List[Action]
    reasoning: str
    estimated_impact: str         # "low" | "medium" | "high"
    requires_approval: bool = True

class AgentState(MessagesState):
    """TypedDict state used by LangGraph. No methods; dict-like behavior only."""

    # Core identifiers
    session_id: UUID
    user_id: Optional[str]

    # ReAct loop bookkeeping
    step_count: int                 # increment per supervisor/tool step
    agent_turns: Dict[str, int]     # optional: per-“agent”/component counters
    errors: List[str]

    # Optional metadata
    token_count: int
    cost_usd: float

    # Optional routing/intent (if you keep light intent tagging)
    current_intent: Optional[str]

    # Final output (set when done)
    final_response: Optional[str]

    # You can keep these if legacy code references them; otherwise remove.
    current_agent: Optional[str]
    supervisor_decision: Optional[str]
    supervisor_fallback_response: Optional[str]
    memory_result: Optional[Dict[str, Any]]
    retrieval_result: Optional[Dict[str, Any]]
    research_result: Optional[Dict[str, Any]]
    specialist_plan: Optional[Plan]
    actions_to_execute: List[Action]

# ---------- helper functions (operate on dict state) ----------

def increment_step(state: AgentState) -> None:
    state["step_count"] = int(state.get("step_count", 0)) + 1

def add_tokens(state: AgentState, count: int) -> None:
    state["token_count"] = int(state.get("token_count", 0)) + int(count)

def add_cost(state: AgentState, cost: float) -> None:
    state["cost_usd"] = float(state.get("cost_usd", 0.0)) + float(cost)

def add_error(state: AgentState, error: str) -> None:
    errs = list(state.get("errors", []))
    errs.append(error)
    state["errors"] = errs

def stop_condition(state: AgentState) -> bool:
    """Generic guard for runaway loops."""
    # 1) Final answer set
    if state.get("final_response"):
        return True
    # 2) Message growth guard
    msgs = state.get("messages", [])
    if msgs and len(msgs) > MAX_MESSAGES:
        return True
    # 3) Error guard
    errs = state.get("errors", [])
    if errs and len(errs) >= 3:
        return True
    # 4) Turn budget
    if int(state.get("step_count", 0)) >= MAX_TURNS:
        return True
    return False