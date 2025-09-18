"""Session-related Pydantic schemas."""

from datetime import datetime
from typing import Any, Optional
from uuid import UUID

from pydantic import BaseModel, Field


class SessionCreate(BaseModel):
    """Schema for creating a new session."""
    
    title: Optional[str] = Field(None, description="Optional session title")
    metadata: Optional[dict[str, Any]] = Field(default_factory=dict, description="Additional session metadata")


class SessionOut(BaseModel):
    """Schema for session output."""
    
    id: UUID = Field(description="Unique session identifier")
    title: Optional[str] = Field(None, description="Session title")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Session metadata")
    created_at: datetime = Field(description="Session creation timestamp")
    updated_at: datetime = Field(description="Session last update timestamp")
    message_count: int = Field(default=0, description="Number of messages in session")

    model_config = {"from_attributes": True}


class SessionSummary(BaseModel):
    """Schema for session summary in lists."""
    
    id: UUID = Field(description="Unique session identifier")
    title: Optional[str] = Field(None, description="Session title")
    created_at: datetime = Field(description="Session creation timestamp")
    updated_at: datetime = Field(description="Session last update timestamp")
    message_count: int = Field(default=0, description="Number of messages in session")

    model_config = {"from_attributes": True}
