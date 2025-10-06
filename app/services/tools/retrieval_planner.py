"""Metadata-driven retrieval planner tool."""

from __future__ import annotations

from typing import Optional

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from app.logging import get_logger

logger = get_logger(__name__)


class PlanRetrievalArgs(BaseModel):
    """Arguments for retrieval planning."""
    query: str = Field(..., description="Search query to plan retrieval for")
    default: Optional[str] = Field(None, description="Default source ID if no clear match")


@tool("plan_retrieval_source", args_schema=PlanRetrievalArgs)
async def plan_retrieval_source(query: str, default: Optional[str] = None) -> dict:
    """
    Plan retrieval by selecting the best knowledge source based on metadata-driven heuristics.
    
    Uses source specifications (keywords, key_regex) to intelligently route queries
    without hard-coding source names.
    
    Args:
        query: Search query string
        default: Default source ID if no clear winner
        
    Returns:
        Dict with selected source_id and reasoning
    """
    try:
        # Get all available sources (lazy import to avoid circular dependency)
        from app.services.tools.registry import tool_registry
        handles = tool_registry.get_sources("search")
        
        if not handles:
            return {
                "ok": False,
                "error": "No knowledge sources available",
                "source_id": None
            }
        
        logger.debug(f"Planning retrieval for query: '{query}' across {len(handles)} sources")
        
        # First priority: Check for exact key matches
        for handle in handles:
            spec = handle.spec()
            if spec.matches_key(query):
                logger.info(f"Key match: '{query}' matches {spec.id} pattern {spec.key_regex}")
                return {
                    "ok": True,
                    "source_id": spec.id,
                    "reason": f"Query matches {spec.display_name} key pattern",
                    "confidence": 1.0
                }
        
        # Second priority: Keyword-based scoring
        scored_sources = []
        for handle in handles:
            spec = handle.spec()
            keyword_score = spec.keyword_score(query)
            scored_sources.append((handle, keyword_score))
        
        # Sort by keyword score (descending)
        scored_sources.sort(key=lambda x: x[1], reverse=True)
        
        # Select best source
        if scored_sources and scored_sources[0][1] > 0:
            best_handle, best_score = scored_sources[0]
            best_spec = best_handle.spec()
            logger.info(f"Keyword match: '{query}' best matches {best_spec.id} (score: {best_score:.2f})")
            return {
                "ok": True,
                "source_id": best_spec.id,
                "reason": f"Best keyword match for {best_spec.display_name}",
                "confidence": best_score
            }
        
        # Fallback: Use default or first available source
        fallback_source = None
        if default:
            # Try to find the specified default
            for handle in handles:
                if handle.spec().id == default:
                    fallback_source = handle
                    break
        
        if not fallback_source and handles:
            fallback_source = handles[0]
        
        if fallback_source:
            fallback_spec = fallback_source.spec()
            logger.info(f"Fallback: Using {fallback_spec.id} as default source")
            return {
                "ok": True,
                "source_id": fallback_spec.id,
                "reason": f"Fallback to {fallback_spec.display_name}",
                "confidence": 0.1
            }
        
        return {
            "ok": False,
            "error": "No suitable source found",
            "source_id": None
        }
        
    except Exception as e:
        logger.error(f"Retrieval planning error: {e}")
        return {
            "ok": False,
            "error": str(e),
            "source_id": None
        }
