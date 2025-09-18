"""Session database model."""

from typing import Any, Optional

from sqlalchemy import JSON, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .base import Base, TimestampMixin, UUIDMixin


class Session(Base, UUIDMixin, TimestampMixin):
    """Chat session model."""
    
    __tablename__ = "sessions"
    
    title: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    meta_data: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    
    # Relationship to messages
    messages: Mapped[list["Message"]] = relationship(
        "Message", 
        back_populates="session",
        cascade="all, delete-orphan",
        order_by="Message.seq_no"
    )
    
    @property
    def message_count(self) -> int:
        """Get the number of messages in this session."""
        return len(self.messages) if self.messages else 0
