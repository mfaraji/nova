"""Confluence source adapter implementing the SourceHandle protocol."""

from __future__ import annotations

from typing import Any, Dict

from app.logging import get_logger
from app.services.integrations.confluence_client import confluence_client
from app.services.tools.source_protocol import SourceHandle, SourceSpec

logger = get_logger(__name__)


class ConfluenceSource(SourceHandle):
    """Confluence knowledge source adapter."""
    
    def spec(self) -> SourceSpec:
        """Return Confluence source specification."""
        return SourceSpec(
            id="confluence",
            display_name="Confluence Pages",
            capabilities={"search", "get"},
            keywords={
                "what is", "how to", "guide", "documentation", "doc", "wiki", 
                "runbook", "process", "procedure", "confluence", "page", "knowledge"
            },
            key_regex=None,  # Confluence doesn't have a standard key format
            per_call_timeout_s=3,
            default_top_k=5,
            confidence_fn=self._confluence_confidence,
        )
    
    def _confluence_confidence(self, payload: Dict[str, Any]) -> float:
        """Calculate confidence score for Confluence results."""
        if not payload.get("ok", False):
            return 0.0
        
        results = payload.get("results", [])
        if not results:
            return 0.0
        
        # Confluence results quality based on metadata richness
        result_count = len(results)
        base_confidence = min(result_count / 5.0, 1.0)
        
        # Check result quality
        quality_bonus = 0.0
        for result in results[:3]:
            meta = result.get("meta", {})
            if meta.get("space"):
                quality_bonus += 0.1
            if meta.get("version"):
                quality_bonus += 0.1
            if meta.get("excerpt"):
                quality_bonus += 0.1
            if meta.get("last_updated"):
                quality_bonus += 0.05
        
        return min(base_confidence + quality_bonus, 1.0)
    
    async def search(self, query: str, top_k: int) -> Dict[str, Any]:
        """
        Search Confluence pages.
        
        Args:
            query: Search query string
            top_k: Maximum number of results
            
        Returns:
            Normalized results dict
        """
        try:
            # Build CQL query for text search
            cql = f'type=page AND text ~ "{query}"'
            
            # Use existing confluence search tool
            from app.services.tools.confluence_tools import confluence_search
            
            search_result = await confluence_search.ainvoke({
                "cql": cql,
                "limit": top_k
            })
            
            if not search_result.get("ok", False):
                return {
                    "ok": False,
                    "results": [],
                    "error": search_result.get("error", "Confluence search failed")
                }
            
            # Normalize results
            normalized_results = []
            for page in search_result.get("results", []):
                normalized_result = {
                    "title": page.get("title", ""),
                    "url": page.get("url", ""),
                    "updated": page.get("last_updated"),
                    "meta": {
                        "space": page.get("space"),
                        "version": page.get("version"),
                        "excerpt": page.get("excerpt"),
                        "last_updated": page.get("last_updated"),
                        "access_restricted": page.get("access_restricted", False),
                    }
                }
                normalized_results.append(normalized_result)
            
            return {
                "ok": True,
                "results": normalized_results
            }
            
        except Exception as e:
            logger.error(f"Confluence search error: {e}")
            return {
                "ok": False,
                "results": [],
                "error": str(e)
            }
    
    async def get_by_key(self, key: str) -> Dict[str, Any]:
        """
        Get specific Confluence page by ID.
        
        Args:
            key: Confluence page ID
            
        Returns:
            Normalized results dict
        """
        try:
            # Use existing confluence get_page tool
            from app.services.tools.confluence_tools import confluence_get_page
            
            page_result = await confluence_get_page.ainvoke({
                "page_id": key,
                "expand": "body.storage,version,space"
            })
            
            if not page_result.get("ok", False):
                return {
                    "ok": False,
                    "results": [],
                    "error": page_result.get("error", "Confluence page not found")
                }
            
            page = page_result.get("page", {})
            normalized_result = {
                "title": page.get("title", ""),
                "url": page.get("url", ""),
                "updated": page.get("last_updated"),
                "meta": {
                    "space": page.get("space"),
                    "version": page.get("version"),
                    "excerpt": page.get("excerpt"),
                    "last_updated": page.get("last_updated"),
                    "access_restricted": page.get("access_restricted", False),
                    "body_html": page.get("body_html"),
                }
            }
            
            return {
                "ok": True,
                "results": [normalized_result]
            }
            
        except Exception as e:
            logger.error(f"Confluence get_by_key error for {key}: {e}")
            return {
                "ok": False,
                "results": [],
                "error": str(e)
            }
