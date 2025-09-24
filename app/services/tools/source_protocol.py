"""Universal source contract protocol for dynamic retrieval system."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Protocol, Set


@dataclass
class SourceSpec:
    """Metadata specification for a knowledge source."""
    
    id: str  # e.g., "jira", "confluence", "gdrive"
    display_name: str  # e.g., "Jira Issues", "Confluence Pages"
    capabilities: Set[str]  # e.g., {"search", "get"}
    keywords: Set[str]  # planner hints: {"ticket", "issue"} or {"doc", "guide"}
    key_regex: Optional[str] = None  # e.g., r"^[A-Z]{2,10}-\d{1,6}$" for Jira keys
    per_call_timeout_s: int = 3  # timeout for individual calls to this source
    default_top_k: int = 5  # default number of results to return
    confidence_fn: Optional[Callable[[Dict[str, Any]], float]] = None  # score 0-1
    
    def matches_key(self, query: str) -> bool:
        """Check if query matches this source's key pattern."""
        if not self.key_regex:
            return False
        return bool(re.match(self.key_regex, query.strip()))
    
    def keyword_score(self, query: str) -> float:
        """Calculate keyword relevance score for this source."""
        if not self.keywords:
            return 0.0
        
        query_lower = query.lower()
        matches = sum(1 for keyword in self.keywords if keyword in query_lower)
        return matches / len(self.keywords) if self.keywords else 0.0


class SourceHandle(Protocol):
    """Protocol that all knowledge sources must implement."""
    
    def spec(self) -> SourceSpec:
        """Return the source specification metadata."""
        ...
    
    async def search(self, query: str, top_k: int) -> Dict[str, Any]:
        """
        Search this source for relevant content.
        
        Args:
            query: Search query string
            top_k: Maximum number of results to return
            
        Returns:
            Normalized dict: {
                "ok": bool,
                "results": [
                    {
                        "title": str,  # or "summary" 
                        "url": str,
                        "updated": Optional[str],  # ISO format
                        "meta": Dict[str, Any]  # source-specific metadata
                    },
                    ...
                ],
                "error": Optional[str]  # if ok=False
            }
        """
        ...
    
    async def get_by_key(self, key: str) -> Dict[str, Any]:
        """
        Get specific item by key/ID (optional capability).
        
        Args:
            key: Unique identifier for the item
            
        Returns:
            Same format as search() but typically single result
        """
        # Default implementation falls back to search
        return await self.search(key, 1)


def default_confidence_fn(payload: Dict[str, Any]) -> float:
    """Default confidence function for sources without custom logic."""
    if not payload.get("ok", False):
        return 0.0
    
    results = payload.get("results", [])
    if not results:
        return 0.0
    
    # Base confidence on result count and quality
    result_count = len(results)
    if result_count == 0:
        return 0.0
    
    # Check result quality (presence of key fields)
    quality_score = 0.0
    for result in results[:3]:  # Check top 3 results
        if result.get("title") or result.get("summary"):
            quality_score += 0.3
        if result.get("url"):
            quality_score += 0.2
        if result.get("updated"):
            quality_score += 0.1
    
    # Normalize by number of results checked
    avg_quality = quality_score / min(len(results), 3)
    
    # Combine result count and quality
    count_factor = min(result_count / 5.0, 1.0)  # Normalize to 5 results
    return (count_factor * 0.6) + (avg_quality * 0.4)
