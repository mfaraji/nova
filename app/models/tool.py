"""Tool catalog models for dynamic tool discovery and selection."""

from datetime import datetime
from typing import List, Optional, Dict, Any
from uuid import UUID, uuid4

from sqlalchemy import Column, String, Boolean, Integer, Float, TIMESTAMP, ForeignKey, Text, ARRAY
from sqlalchemy.dialects.postgresql import UUID as PG_UUID, JSONB
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
from pgvector.sqlalchemy import Vector

from .base import Base


class Tool(Base):
    """Tool catalog entry with metadata for dynamic discovery."""
    
    __tablename__ = "tools"
    
    id: UUID = Column(PG_UUID(as_uuid=True), primary_key=True, default=uuid4)
    name: str = Column(Text, unique=True, nullable=False)
    version: str = Column(Text, nullable=False, default="1.0.0")
    signature_json: Dict[str, Any] = Column(JSONB, nullable=False)
    description_short: str = Column(Text, nullable=False)
    description_long: Optional[str] = Column(Text, nullable=True)
    capabilities: List[str] = Column(ARRAY(Text), nullable=False, default=[])
    vendor: str = Column(Text, nullable=False, default="internal")
    sensitivity: str = Column(Text, nullable=False, default="read")  # read, write, admin
    owner_team: Optional[str] = Column(Text, nullable=True)
    auth_scope: Optional[str] = Column(Text, nullable=True)
    enabled: bool = Column(Boolean, nullable=False, default=True)
    tenant_id: Optional[str] = Column(Text, nullable=True)
    created_at: datetime = Column(TIMESTAMP(timezone=True), server_default=func.now(), nullable=False)
    updated_at: datetime = Column(TIMESTAMP(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False)
    deprecation_at: Optional[datetime] = Column(TIMESTAMP(timezone=True), nullable=True)
    
    # Relationships
    embeddings = relationship("ToolEmbedding", back_populates="tool", cascade="all, delete-orphan")
    stats = relationship("ToolStats", back_populates="tool", cascade="all, delete-orphan", uselist=False)
    policies = relationship("ToolPolicy", back_populates="tool", cascade="all, delete-orphan", uselist=False)
    
    def __repr__(self) -> str:
        return f"<Tool(name='{self.name}', version='{self.version}', enabled={self.enabled})>"


class ToolEmbedding(Base):
    """Tool embeddings for semantic search."""
    
    __tablename__ = "tool_embeddings"
    
    tool_id: UUID = Column(PG_UUID(as_uuid=True), ForeignKey("tools.id", ondelete="CASCADE"), primary_key=True)
    chunk_type: str = Column(Text, primary_key=True)  # name, short, long, examples
    weight: float = Column(Float, nullable=False, default=1.0)
    embedding: List[float] = Column(Vector(1536), nullable=False)  # OpenAI ada-002 dimensions
    
    # Relationships
    tool = relationship("Tool", back_populates="embeddings")
    
    def __repr__(self) -> str:
        return f"<ToolEmbedding(tool_id='{self.tool_id}', chunk_type='{self.chunk_type}')>"


class ToolStats(Base):
    """Tool usage statistics for ranking and optimization."""
    
    __tablename__ = "tool_stats"
    
    tool_id: UUID = Column(PG_UUID(as_uuid=True), ForeignKey("tools.id", ondelete="CASCADE"), primary_key=True)
    weekly_calls: int = Column(Integer, nullable=False, default=0)
    success_rate: float = Column(Float, nullable=False, default=0.0)
    avg_latency_ms: float = Column(Float, nullable=False, default=0.0)
    last_used_at: Optional[datetime] = Column(TIMESTAMP(timezone=True), nullable=True)
    
    # Relationships
    tool = relationship("Tool", back_populates="stats")
    
    def __repr__(self) -> str:
        return f"<ToolStats(tool_id='{self.tool_id}', calls={self.weekly_calls}, success_rate={self.success_rate})>"


class ToolPolicy(Base):
    """Tool access policies and gating rules (scaffold for future use)."""
    
    __tablename__ = "tool_policies"
    
    tool_id: UUID = Column(PG_UUID(as_uuid=True), ForeignKey("tools.id", ondelete="CASCADE"), primary_key=True)
    policy_json: Dict[str, Any] = Column(JSONB, nullable=False)
    
    # Relationships
    tool = relationship("Tool", back_populates="policies")
    
    def __repr__(self) -> str:
        return f"<ToolPolicy(tool_id='{self.tool_id}')>"
