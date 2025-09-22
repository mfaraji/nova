"""LangGraph state definitions and data structures."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from uuid import UUID

from langgraph.graph import MessagesState

# Iteration control constants
MAX_TURNS = 6
MAX_MESSAGES = 2 * MAX_TURNS

@dataclass
class Action:
    """Represents a write action to be executed by the react agent."""
    
    tool_name: str
    parameters: Dict[str, Any]
    description: str
    priority: int = 1  # 1=high, 2=medium, 3=low
    requires_approval: bool = True


@dataclass 
class Plan:
    """Represents a plan with multiple actions (returned by specialists)."""
    
    summary: str
    actions: List[Action]
    reasoning: str
    estimated_impact: str  # low, medium, high
    requires_approval: bool = True


class AgentState(MessagesState):
    """State passed between agents in the LangGraph workflow."""
    
    # Core identifiers
    session_id: UUID
    user_id: Optional[str] = None
    
    # Current processing
    current_intent: Optional[str] = None
    current_agent: Optional[str] = None
    
    # Agent outputs
    supervisor_decision: Optional[str] = None
    supervisor_fallback_response: Optional[str] = None
    memory_result: Optional[Dict[str, Any]] = None
    retrieval_result: Optional[Dict[str, Any]] = None
    research_result: Optional[Dict[str, Any]] = None
    specialist_plan: Optional[Plan] = None
    
    # Execution tracking
    step_count: int = 0
    token_count: int = 0
    cost_usd: float = 0.0
    agent_turns: Dict[str, int] = field(default_factory=dict)  # Track turns per agent
    
    # Final output
    final_response: Optional[str] = None
    actions_to_execute: List[Action] = []
    
    # Error handling
    errors: List[str] = []
    
    model_config = {"arbitrary_types_allowed": True}
        
    def increment_step(self) -> None:
        """Increment the step counter."""
        self.step_count += 1
        
    def add_tokens(self, count: int) -> None:
        """Add to the token counter."""
        self.token_count += count
        
    def add_cost(self, cost: float) -> None:
        """Add to the cost counter."""
        self.cost_usd += cost
        
    def add_error(self, error: str) -> None:
        """Add an error to the error list."""
        self.errors.append(error)
        
    def has_exceeded_limits(self, max_steps: int, max_tokens: int, cost_cap: float) -> bool:
        """Check if any execution limits have been exceeded."""
        return (
            self.step_count >= max_steps or
            self.token_count >= max_tokens or
            (cost_cap > 0 and self.cost_usd >= cost_cap)
        )


def stop_condition(state: AgentState) -> bool:
    """Check if the workflow should stop to prevent runaway loops.
    
    Args:
        state: Current agent state
        
    Returns:
        True if workflow should stop, False otherwise
    """
    # Stop if we have a final response
    final_response = state.get('final_response')
    if final_response:
        return True
    
    # Stop if we've exceeded message limits (prevents infinite loops)
    messages = state.get('messages', [])
    if len(messages) > MAX_MESSAGES:
        return True
    
    # Stop if we've had too many consecutive errors
    errors = state.get('errors', [])
    if len(errors) >= 3:
        return True
        
    return False
