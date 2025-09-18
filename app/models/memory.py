"""Memory database model."""

from typing import Any, Optional

from sqlalchemy import JSON, String, Text
from sqlalchemy.orm import Mapped, mapped_column
from pgvector.sqlalchemy import Vector

from .base import Base, TimestampMixin, UUIDMixin


class Memory(Base, UUIDMixin, TimestampMixin):
    """Memory storage model for user and project context."""
    
    __tablename__ = "memories"
    
    owner_scope: Mapped[str] = mapped_column(String(20), nullable=False)  # 'user' or 'project'
    owner_key: Mapped[str] = mapped_column(String(255), nullable=False)  # user_id, project_id, etc.
    key: Mapped[str] = mapped_column(String(255), nullable=False)  # memory key/name
    value: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)  # memory content
    
    # Optional vector embedding for semantic search
    embedding: Mapped[Optional[list[float]]] = mapped_column(Vector(1536), nullable=True)  # OpenAI embedding size
    
    def __repr__(self) -> str:
        return f"<Memory(id={self.id}, scope={self.owner_scope}, key={self.key})>"
