"""Memory repository for CRUD operations on memories."""

from __future__ import annotations

from typing import List, Optional

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession
from pgvector.sqlalchemy import Vector

from app.logging import get_logger
from app.models.memory import Memory

logger = get_logger(__name__)


class MemoryRepository:
    def __init__(self, db: AsyncSession) -> None:
        self.db = db

    async def get(self, owner_scope: str, owner_key: str, key: str) -> Optional[Memory]:
        stmt = (
            select(Memory)
            .where(Memory.owner_scope == owner_scope, Memory.owner_key == owner_key, Memory.key == key, Memory.deleted_at.is_(None))
        )
        res = await self.db.execute(stmt)
        return res.scalar_one_or_none()

    async def upsert(self, owner_scope: str, owner_key: str, key: str, value: dict, embedding: Optional[List[float]] = None) -> Memory:
        """Race-safe upsert using PostgreSQL INSERT ... ON CONFLICT."""
        base = {
            "owner_scope": owner_scope,
            "owner_key": owner_key,
            "key": key,
            "value": value,
            "embedding": embedding,
        }
        
        # Build the update set, only including embedding if it's not None
        update_set = {"value": value}
        if embedding is not None:
            update_set["embedding"] = embedding
            
        stmt = insert(Memory).values(**base).on_conflict_do_update(
            index_elements=["owner_scope", "owner_key", "key"],
            set_=update_set,
        ).returning(Memory)
        
        res = await self.db.execute(stmt)
        mem = res.scalar_one()
        
        logger.debug("Upserted memory %s for %s:%s", key, owner_scope, owner_key)
        return mem

    async def search_similar(self, owner_scope: str, owner_key: str, query_embedding: List[float], limit: int = 5) -> List[dict]:
        """Find memories similar to query embedding using cosine distance. Returns list of dicts with memory and distance."""
        # Clamp the search limit to protect the DB/vector search
        limit = max(1, min(limit, 20))
        
        # Calculate distance and select memory with distance
        stmt = (
            select(Memory, Memory.embedding.cosine_distance(query_embedding).label('distance'))
            .where(Memory.owner_scope == owner_scope, Memory.owner_key == owner_key, Memory.embedding.is_not(None), Memory.deleted_at.is_(None))
            .order_by(Memory.embedding.cosine_distance(query_embedding))
            .limit(limit)
        )
        
        res = await self.db.execute(stmt)
        results = []
        for memory, distance in res:
            results.append({
                "memory": memory,
                "distance": float(distance)
            })
        
        logger.debug("Found %d similar memories for %s:%s", len(results), owner_scope, owner_key)
        return results

    async def delete(self, owner_scope: str, owner_key: str, key: str) -> bool:
        """Soft delete a memory by key. Returns True if deleted, False if not found."""
        from sqlalchemy import update
        from datetime import datetime
        
        stmt = (
            update(Memory)
            .where(Memory.owner_scope == owner_scope, Memory.owner_key == owner_key, Memory.key == key, Memory.deleted_at.is_(None))
            .values(deleted_at=datetime.utcnow())
        )
        
        res = await self.db.execute(stmt)
        return (res.rowcount or 0) > 0
