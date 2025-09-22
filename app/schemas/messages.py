"""Message-related Pydantic schemas."""

from datetime import datetime
from enum import Enum
from typing import Any, Optional
from uuid import UUID

from pydantic import BaseModel, Field


class MessageRole(str, Enum):
    """Message role enumeration."""
    
    USER = "user"
    AGENT = "agent"
    TOOL = "tool"
    SYSTEM = "system"


class MessageIn(BaseModel):
    """Schema for incoming messages."""
    
    session_id: UUID = Field(description="Session ID this message belongs to")
    content: str = Field(description="Message content")
    metadata: Optional[dict[str, Any]] = Field(default_factory=dict, description="Additional message metadata")


class MessageOut(BaseModel):
    """Schema for message output."""
    
    id: UUID = Field(description="Unique message identifier")
    session_id: UUID = Field(description="Session ID this message belongs to")
    role: MessageRole = Field(description="Message role (user, agent, tool, system)")
    content: str = Field(description="Message content")
    tool_name: Optional[str] = Field(None, description="Tool name if this is a tool message")
    seq_no: int = Field(description="Sequence number within the session")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Message metadata")
    created_at: datetime = Field(description="Message creation timestamp")

    model_config = {"from_attributes": True}


class StreamEvent(BaseModel):
    """Schema for streaming events."""
    
    event: str = Field(description="Event type: token, tool_start, tool_end, final")
    data: dict[str, Any] = Field(description="Event data")
    session_id: Optional[UUID] = Field(None, description="Associated session ID")
    message_id: Optional[UUID] = Field(None, description="Associated message ID")


class StreamTokenEvent(BaseModel):
    """Schema for token streaming events."""
    
    token: str = Field(description="Token content")
    message_id: UUID = Field(description="Message being streamed")


class StreamToolEvent(BaseModel):
    """Schema for tool execution events."""
    
    tool_name: str = Field(description="Name of the tool")
    status: str = Field(description="Tool status: start, end, error")
    result: Optional[dict[str, Any]] = Field(None, description="Tool execution result")


class StreamFinalEvent(BaseModel):
    """Schema for final message events."""
    
    message: MessageOut = Field(description="Complete final message")
