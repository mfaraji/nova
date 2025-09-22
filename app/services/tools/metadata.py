from typing import TypedDict, Literal

class ToolMetadata(TypedDict):
    """Metadata for a tool."""
    capabilities: list[Literal["retrieval", "jira", "metrics", "memory", "general"]]
    vendor: str
    rate_limit_per_minute: int
    timeout_seconds: int