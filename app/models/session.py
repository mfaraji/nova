"""Session database model."""

from typing import Any, Optional

from sqlalchemy import String, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.ext.mutable import MutableDict

from .base import Base, TimestampMixin, UUIDMixin


class Session(Base, UUIDMixin, TimestampMixin):
    """Chat session model."""
    
    __tablename__ = "sessions"
    
    title: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    meta_data: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict, nullable=False)
    
    # Relationship to messages
    messages: Mapped[list["Message"]] = relationship(
        "Message", 
        back_populates="session",
        cascade="all, delete-orphan",
        order_by="Message.seq_no"
    )
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Wrap meta_data with MutableDict for change tracking
        if hasattr(self, 'meta_data') and self.meta_data is not None:
            self.meta_data = MutableDict(self.meta_data)
    
    @property
    def message_count(self) -> int:
        """Get the number of messages in this session."""
        return len(self.messages) if self.messages else 0
