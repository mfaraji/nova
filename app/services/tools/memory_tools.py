"""Memory management tools for storing and retrieving user/project information."""

import asyncio
from typing import Literal

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from app.config import settings
from app.logging import get_logger
from app.models import AsyncSessionLocal
from app.repositories.memory_repository import MemoryRepository
from app.services.embedding_service import embedding_service

logger = get_logger(__name__)

# Global context for runtime owner resolution
_runtime_context = {"user_id": "anonymous"}


def set_runtime_context(user_id: str = None):
    """Set runtime context for owner resolution."""
    if user_id:
        _runtime_context["user_id"] = user_id


def _get_owner_from_context(owner_key: str) -> str:
    """Get owner key from runtime context if anonymous."""
    if owner_key == "anonymous":
        return _runtime_context.get("user_id", "anonymous")
    return owner_key


def _safe_log_value(value: str, max_length: int = 200) -> str:
    """Truncate value for safe logging to avoid PII leakage."""
    if len(value) > max_length:
        return value[:max_length] + "…"
    return value


async def _get_embedding_with_retry(text: str, max_retries: int = 2, timeout_seconds: float = 10.0):
    """Get embedding with timeout and retries."""
    last_error = None
    
    for attempt in range(max_retries + 1):
        try:
            async with asyncio.timeout(timeout_seconds):
                embedding = await embedding_service.embed_text(text)
                if embedding is not None:
                    return embedding
                else:
                    raise ValueError("Embedding service returned None")
                    
        except asyncio.TimeoutError:
            last_error = f"Embedding timeout after {timeout_seconds}s (attempt {attempt + 1}/{max_retries + 1})"
            logger.warning(last_error)
        except Exception as e:
            last_error = f"Embedding error: {e} (attempt {attempt + 1}/{max_retries + 1})"
            logger.warning(last_error)
            
        if attempt < max_retries:
            # Exponential backoff: 0.5s, 1s, 2s...
            delay = 0.5 * (2 ** attempt)
            await asyncio.sleep(delay)
    
    # All retries failed
    logger.error(f"All embedding attempts failed. Last error: {last_error}")
    raise RuntimeError(f"Failed to get embedding after {max_retries + 1} attempts: {last_error}")


class MemorySaveInput(BaseModel):
    """Input for memory save tool."""
    key: str = Field(..., pattern=r"^[a-z0-9_]{1,64}$", description="snake_case key")
    value: str = Field(..., max_length=2000, description="The value to store")
    owner_scope: Literal["user", "project", "team"] = "user"
    owner_key: str = Field(default="anonymous", description="Owner identifier")


class MemoryGetInput(BaseModel):
    """Input for memory get tool."""
    key: str = Field(..., pattern=r"^[a-z0-9_]{1,64}$", description="snake_case key")
    owner_scope: Literal["user", "project", "team"] = "user"
    owner_key: str = Field(default="anonymous", description="Owner identifier")


class MemorySearchInput(BaseModel):
    """Input for memory search tool."""
    query: str = Field(..., min_length=1, max_length=500, description="Search query for semantic similarity")
    owner_scope: Literal["user", "project", "team"] = "user"
    owner_key: str = Field(default="anonymous", description="Owner identifier")
    limit: int = Field(default=5, ge=1, le=50, description="Maximum number of results")


class MemoryForgetInput(BaseModel):
    """Input for memory forget tool."""
    key: str = Field(..., pattern=r"^[a-z0-9_]{1,64}$", description="snake_case key")
    owner_scope: Literal["user", "project", "team"] = "user"
    owner_key: str = Field(default="anonymous", description="Owner identifier")


@tool("memory_save", args_schema=MemorySaveInput)
async def memory_save(key: str, value: str, owner_scope: str = "user", owner_key: str = "anonymous") -> dict:
    """Save a key-value pair to memory with optional embedding for searchability."""
    try:
        # Normalize key and resolve owner from context
        key = key.strip().lower()
        owner_key = _get_owner_from_context(owner_key)
        
        async with AsyncSessionLocal() as db:
            repo = MemoryRepository(db)
            
            # Generate embedding for searchability with retries
            searchable_text = f"{key.replace('_', ' ')}: {value}"
            embedding = await _get_embedding_with_retry(searchable_text)
            
            # Save memory
            memory = await repo.upsert(owner_scope, owner_key, key, {"value": value}, embedding)
            await db.commit()
            
            # Safe logging to avoid PII leakage
            safe_value = _safe_log_value(value)
            logger.info("Saved memory %s=%s for %s:%s", key, safe_value, owner_scope, owner_key)
            return {
                "ok": True,
                "action": "save",
                "key": key,
                "value": value,
                "owner": {"scope": owner_scope, "key": owner_key}
            }
            
    except Exception as e:
        logger.error(f"Error saving memory: {e}")
        return {"ok": False, "error": str(e), "action": "save"}


@tool("memory_get", args_schema=MemoryGetInput)
async def memory_get(key: str, owner_scope: str = "user", owner_key: str = "anonymous") -> dict:
    """Retrieve a memory by exact key match."""
    try:
        # Normalize key and resolve owner from context
        key = key.strip().lower()
        owner_key = _get_owner_from_context(owner_key)
        
        async with AsyncSessionLocal() as db:
            repo = MemoryRepository(db)
            memory = await repo.get(owner_scope, owner_key, key)
            
            if memory:
                value = memory.value.get("value", "")
                safe_value = _safe_log_value(value)
                logger.debug("Retrieved memory: %s = %s", key, safe_value)
                return {
                    "ok": True,
                    "action": "get",
                    "key": key,
                    "value": value,
                    "owner": {"scope": owner_scope, "key": owner_key}
                }
            else:
                logger.debug("Memory not found: %s", key)
                return {
                    "ok": False,
                    "action": "get",
                    "key": key,
                    "error": "Memory not found",
                    "owner": {"scope": owner_scope, "key": owner_key}
                }
                
    except Exception as e:
        logger.error(f"Error retrieving memory: {e}")
        return {"ok": False, "error": str(e), "action": "get"}


@tool("memory_search", args_schema=MemorySearchInput)
async def memory_search(query: str, owner_scope: str = "user", owner_key: str = "anonymous", limit: int = 5) -> dict:
    """
    Semantic search over user/project memory.
    Returns: {"ok": True, "count": N, "hits": [{"key": str, "value": Any, "score": float, "owner_key": str | None, "metadata": dict | None}, ...]}
    """
    try:
        # Resolve owner from context
        owner_key = _get_owner_from_context(owner_key)
        
        if not embedding_service.enabled:
            return {
                "ok": False,
                "error": "Semantic search not available (embeddings disabled)",
                "query": query,
                "count": 0,
                "hits": []
            }
            
        async with AsyncSessionLocal() as db:
            repo = MemoryRepository(db)
            
            # Generate query embedding with retries
            query_embedding = await _get_embedding_with_retry(query)
            
            # Search similar memories
            similar_results = await repo.search_similar(owner_scope, owner_key, query_embedding, limit)
            
            # Build hits with FULL value included
            hits = []
            candidates_for_nli = []
            
            for result in similar_results[:limit]:
                memory = result["memory"]
                distance = result["distance"]
                value = memory.value.get("value", "")
                
                # Convert distance to score (higher is better, distance is lower is better)
                # Assuming distance is in range [0, 2] for cosine distance
                score = max(0.0, 1.0 - (distance / 2.0)) if distance is not None else 0.0
                
                hit = {
                    "key": memory.key,
                    "value": value,             # <---- include full value
                    "score": float(score),      # normalize to 0-1 range
                    "owner_key": owner_key,
                    "metadata": {
                        "created_at": memory.created_at.isoformat() if memory.created_at else None,
                        "updated_at": memory.updated_at.isoformat() if memory.updated_at else None,
                        "distance": distance  # Keep original distance for debugging
                    }
                }
                
                hits.append(hit)
                candidates_for_nli.append(f"{memory.key}: {value}")
            
            # Apply NLI filtering if enabled
            if hits and candidates_for_nli:
                try:
                    from app.services.nli_service import nli_service
                    
                    # Batch evaluate relevance with scores
                    nli_results = await nli_service.batch_is_relevant_with_scores(query, candidates_for_nli)
                    
                    # Filter hits based on NLI results
                    filtered_hits = []
                    filtered_count = 0
                    
                    for hit, candidate, nli_result in zip(hits, candidates_for_nli, nli_results):
                        if nli_result.is_relevant:
                            # Add NLI score to metadata for telemetry
                            hit["metadata"]["nli_score"] = nli_result.score
                            filtered_hits.append(hit)
                        else:
                            filtered_count += 1
                            logger.info(
                                f"NLI filtered out candidate '{hit['key']}={hit['value'][:50]}...' "
                                f"for query '{query}' (score={nli_result.score:.3f} < {settings.memory_nli_threshold})"
                            )
                    
                    hits = filtered_hits
                    
                    if filtered_count > 0:
                        logger.info(f"NLI filtered out {filtered_count}/{len(nli_results)} candidates for query: {query}")
                        
                except Exception as e:
                    logger.warning(f"NLI filtering failed, returning unfiltered results: {e}")
                    # Continue with unfiltered hits
            
            logger.debug("Found %d similar memories for query: %s (after NLI filtering)", len(hits), query)
            return {"ok": True, "count": len(hits), "hits": hits}
                
    except Exception as e:
        logger.error(f"Error searching memories: {e}")
        return {"ok": False, "error": str(e), "count": 0, "hits": []}


@tool("memory_forget", args_schema=MemoryForgetInput)
async def memory_forget(key: str, owner_scope: str = "user", owner_key: str = "anonymous") -> dict:
    """Delete a memory by key."""
    try:
        # Normalize key and resolve owner from context
        key = key.strip().lower()
        owner_key = _get_owner_from_context(owner_key)
        
        async with AsyncSessionLocal() as db:
            repo = MemoryRepository(db)
            success = await repo.delete(owner_scope, owner_key, key)
            await db.commit()
            
            if success:
                logger.info("Deleted memory: %s for %s:%s", key, owner_scope, owner_key)
                return {
                    "ok": True,
                    "action": "forget",
                    "key": key,
                    "owner": {"scope": owner_scope, "key": owner_key}
                }
            else:
                logger.debug("Memory not found for deletion: %s", key)
                return {
                    "ok": False,
                    "action": "forget",
                    "key": key,
                    "error": "Memory not found",
                    "owner": {"scope": owner_scope, "key": owner_key}
                }
                
    except Exception as e:
        logger.error(f"Error deleting memory: {e}")
        return {"ok": False, "error": str(e), "action": "forget"}


def get_memory_entries():
    """Get memory tool entries for the registry."""
    from .metadata import ToolMetadata
    
    return [
        (lambda: memory_save, ToolMetadata(
            capabilities=["memory", "general"],
            vendor="internal",
            rate_limit_per_minute=60,
            timeout_seconds=30
        )),
        (lambda: memory_get, ToolMetadata(
            capabilities=["memory", "general"],
            vendor="internal", 
            rate_limit_per_minute=60,
            timeout_seconds=30
        )),
        (lambda: memory_search, ToolMetadata(
            capabilities=["memory", "general"],
            vendor="internal",
            rate_limit_per_minute=30,
            timeout_seconds=30
        )),
        (lambda: memory_forget, ToolMetadata(
            capabilities=["memory", "general"],
            vendor="internal",
            rate_limit_per_minute=60,
            timeout_seconds=30
        )),
    ]


# For backward compatibility, also export as instances
MEMORY_TOOLS = [
    memory_save,
    memory_get,
    memory_search,
    memory_forget,
]
