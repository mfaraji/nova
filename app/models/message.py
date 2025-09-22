"""Message database model."""

import uuid
from typing import Any, Optional

from sqlalchemy import ForeignKey, Integer, String, Text, Enum, UniqueConstraint, Index
from sqlalchemy.dialects.postgresql import UUID, JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.ext.mutable import MutableDict

from app.schemas import MessageRole

from .base import Base, TimestampMixin, UUIDMixin


class Message(Base, UUIDMixin, TimestampMixin):
    """Chat message model."""
    
    __tablename__ = "messages"
    
    session_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), 
        ForeignKey("sessions.id", ondelete="CASCADE"),
        nullable=False
    )
    role: Mapped[MessageRole] = mapped_column(Enum(MessageRole, name="message_role"), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    tool_name: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    seq_no: Mapped[int] = mapped_column(Integer, nullable=False)
    meta_data: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict, nullable=False)
    
    # Relationship to session
    session: Mapped["Session"] = relationship("Session", back_populates="messages")
    
    __table_args__ = (
        UniqueConstraint("session_id", "seq_no", name="uq_message_session_seq"),
        Index("ix_message_session_seq", "session_id", "seq_no"),
        Index("ix_message_meta_data_gin", "meta_data", postgresql_using="gin"),
    )
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Wrap meta_data with MutableDict for change tracking
        if hasattr(self, 'meta_data') and self.meta_data is not None:
            self.meta_data = MutableDict(self.meta_data)
    
    def __repr__(self) -> str:
        return f"<Message(id={self.id}, session_id={self.session_id}, role={self.role}, seq_no={self.seq_no})>"
