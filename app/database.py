"""Database dependencies and utilities."""

from typing import AsyncGenerator

from sqlalchemy.ext.asyncio import AsyncSession

from app.models import AsyncSessionLocal


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """Get database session dependency."""
    async with AsyncSessionLocal() as session:
        try:
            yield session
        finally:
            await session.close()


async def init_database() -> None:
    """Initialize database tables."""
    from app.models import Base, engine
    
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
