"""Memory database model."""

from datetime import datetime
from typing import Any, Optional

from sqlalchemy import String, UniqueConstraint, Index, DateTime
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column
from sqlalchemy.ext.mutable import MutableDict
from pgvector.sqlalchemy import Vector

from .base import Base, TimestampMixin, UUIDMixin


class Memory(Base, UUIDMixin, TimestampMixin):
    """Memory storage model for user and project context."""
    
    __tablename__ = "memories"
    
    owner_scope: Mapped[str] = mapped_column(String(20), nullable=False)  # 'user' or 'project'
    owner_key: Mapped[str] = mapped_column(String(255), nullable=False)  # user_id, project_id, etc.
    key: Mapped[str] = mapped_column(String(255), nullable=False)  # memory key/name
    value: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)  # memory content
    
    # Optional vector embedding for semantic search
    embedding: Mapped[Optional[list[float]]] = mapped_column(Vector(1536), nullable=True)  # OpenAI embedding size
    
    # Soft delete support
    deleted_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    
    __table_args__ = (
        UniqueConstraint("owner_scope", "owner_key", "key", name="uq_mem_scope_owner_key"),
        Index("ix_mem_embedding_ivfflat", "embedding", postgresql_using="ivfflat"),
        Index("ix_mem_deleted_at", "deleted_at"),
        Index("ix_mem_value_gin", "value", postgresql_using="gin"),
    )
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Wrap value with MutableDict for change tracking
        if hasattr(self, 'value') and self.value is not None:
            self.value = MutableDict(self.value)
    
    def __repr__(self) -> str:
        return f"<Memory(id={self.id}, scope={self.owner_scope}, key={self.key})>"
