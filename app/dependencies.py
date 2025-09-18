"""FastAPI dependency injection utilities."""

import uuid
from typing import Optional

from fastapi import Depends, Header
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.logging import request_id_var, session_id_var
from app.services import SessionService, MessageService


async def get_request_id(x_request_id: Optional[str] = Header(None)) -> str:
    """Get or generate request ID for tracking."""
    request_id = x_request_id or str(uuid.uuid4())
    request_id_var.set(request_id)
    return request_id


async def get_session_id(x_session_id: Optional[str] = Header(None)) -> Optional[str]:
    """Get session ID from headers if provided."""
    if x_session_id:
        session_id_var.set(x_session_id)
    return x_session_id


async def get_session_service(db: AsyncSession = Depends(get_db)) -> SessionService:
    """Get session service dependency."""
    return SessionService(db)


async def get_message_service(db: AsyncSession = Depends(get_db)) -> MessageService:
    """Get message service dependency."""
    return MessageService(db)
