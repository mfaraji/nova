"""Jira source adapter implementing the SourceHandle protocol."""

from __future__ import annotations

import re
from typing import Any, Dict

from app.logging import get_logger
from app.services.integrations.jira_client import jira_client
from app.services.tools.source_protocol import SourceHandle, SourceSpec, default_confidence_fn

logger = get_logger(__name__)


class JiraSource(SourceHandle):
    """Jira knowledge source adapter."""
    
    def spec(self) -> SourceSpec:
        """Return Jira source specification."""
        return SourceSpec(
            id="jira",
            display_name="Jira Issues",
            capabilities={"search", "get"},
            keywords={"ticket", "issue", "bug", "task", "story", "epic", "jira", "project"},
            key_regex=r"^[A-Z]{2,10}-\d{1,6}$",
            per_call_timeout_s=3,
            default_top_k=5,
            confidence_fn=self._jira_confidence,
        )
    
    def _jira_confidence(self, payload: Dict[str, Any]) -> float:
        """Calculate confidence score for Jira results."""
        if not payload.get("ok", False):
            return 0.0
        
        results = payload.get("results", [])
        if not results:
            return 0.0
        
        # Jira results are typically high quality if they exist
        # Boost confidence for exact key matches
        result_count = len(results)
        base_confidence = min(result_count / 5.0, 1.0)
        
        # Check if results have good metadata
        quality_bonus = 0.0
        for result in results[:3]:
            if result.get("status"):
                quality_bonus += 0.1
            if result.get("assignee"):
                quality_bonus += 0.1
            if result.get("issue_type"):
                quality_bonus += 0.1
        
        return min(base_confidence + quality_bonus, 1.0)
    
    async def search(self, query: str, top_k: int) -> Dict[str, Any]:
        """
        Search Jira issues.
        
        Args:
            query: Search query string
            top_k: Maximum number of results
            
        Returns:
            Normalized results dict
        """
        try:
            # Check if query looks like a Jira key
            if self.spec().matches_key(query):
                return await self.get_by_key(query.strip())
            
            # Build JQL query for text search
            jql = f'text ~ "{query}" ORDER BY updated DESC'
            
            # Use existing jira_client
            issues = await jira_client.search(jql, max_results=top_k)
            
            # Normalize results
            normalized_results = []
            for issue in issues:
                normalized_result = {
                    "title": issue.get("summary", ""),
                    "url": issue.get("url", ""),
                    "updated": issue.get("updated"),
                    "meta": {
                        "key": issue.get("key"),
                        "status": issue.get("status"),
                        "assignee": issue.get("assignee"),
                        "issue_type": issue.get("issue_type"),
                        "priority": issue.get("priority"),
                    }
                }
                normalized_results.append(normalized_result)
            
            return {
                "ok": True,
                "results": normalized_results
            }
            
        except Exception as e:
            logger.error(f"Jira search error: {e}")
            return {
                "ok": False,
                "results": [],
                "error": str(e)
            }
    
    async def get_by_key(self, key: str) -> Dict[str, Any]:
        """
        Get specific Jira issue by key.
        
        Args:
            key: Jira issue key (e.g., "ABC-123")
            
        Returns:
            Normalized results dict
        """
        try:
            issue = await jira_client.get_issue(key)
            
            normalized_result = {
                "title": issue.get("summary", ""),
                "url": issue.get("url", ""),
                "updated": issue.get("updated"),
                "meta": {
                    "key": issue.get("key"),
                    "status": issue.get("status"),
                    "assignee": issue.get("assignee"),
                    "issue_type": issue.get("issue_type"),
                    "priority": issue.get("priority"),
                    "description": issue.get("description"),
                }
            }
            
            return {
                "ok": True,
                "results": [normalized_result]
            }
            
        except Exception as e:
            logger.error(f"Jira get_by_key error for {key}: {e}")
            return {
                "ok": False,
                "results": [],
                "error": str(e)
            }
