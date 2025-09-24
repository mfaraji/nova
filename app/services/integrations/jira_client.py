"""Jira client integration - vendor-specific client code."""
from __future__ import annotations

import asyncio
from typing import Any, Dict, List, Optional
from pydantic import BaseModel

from app.config import settings
from app.logging import get_logger

logger = get_logger(__name__)


class JiraIssue(BaseModel):
    """Normalized Jira issue model."""
    key: str
    summary: Optional[str] = None
    status: Optional[str] = None
    assignee: Optional[str] = None
    issue_type: Optional[str] = None
    priority: Optional[str] = None
    updated: Optional[str] = None
    url: str
    description: Optional[str] = None


class JiraTransition(BaseModel):
    """Jira transition model."""
    id: str
    name: str


class JiraClient:
    """Async Jira client with normalized methods."""
    
    def __init__(self):
        self._client: Optional[Any] = None
        self._base_url = settings.jira_base_url
        self._email = settings.jira_email
        self._token = settings.jira_token
    
    def _get_client(self):
        """Get or create the Jira client."""
        if self._client is None:
            if not getattr(settings, "jira_enabled", False):
                raise RuntimeError("Jira not configured/enabled")
            
            # Import here to avoid circular dependencies
            from atlassian import Jira
            logger.info(f"Creating Jira client for {self._base_url}")
            self._client = Jira(
                url=self._base_url,
                username=self._email,
                password=self._token,
                cloud=True,
            )
        return self._client
    
    async def _with_timeout(self, coro, timeout_s: float = 30):
        """Run a coroutine with a hard timeout."""
        async with asyncio.timeout(timeout_s):
            return await coro
    
    async def _retry(self, coro_fn, *, retries: int = 2, backoff: float = 0.5, timeout_s: float = 30):
        """Retry a coroutine factory with exponential backoff and outer timeout."""
        last_err = None
        for i in range(retries + 1):
            try:
                return await self._with_timeout(coro_fn(), timeout_s=timeout_s)
            except Exception as e:
                last_err = e
                if i < retries:
                    delay = (i + 1) * backoff
                    logger.warning(f"Jira op failed (attempt {i+1}/{retries+1}): {e}. Retrying in {delay}s.")
                    await asyncio.sleep(delay)
        raise last_err
    
    def _issue_url(self, key: str) -> str:
        """Generate issue URL."""
        base = self._base_url.rstrip("/")
        return f"{base}/browse/{key}"
    
    def _normalize_issue(self, issue: Dict[str, Any]) -> Dict[str, Any]:
        """Normalize Atlassian API issue response to a lean dict."""
        fields = issue.get("fields", {})
        assignee = fields.get("assignee")
        status = fields.get("status", {})
        issuetype = fields.get("issuetype", {})
        priority = fields.get("priority", {})
        
        return {
            "key": issue.get("key"),
            "summary": fields.get("summary"),
            "status": status.get("name") if status else None,
            "assignee": assignee.get("displayName") if assignee else None,
            "issue_type": issuetype.get("name") if issuetype else None,
            "priority": priority.get("name") if priority else None,
            "updated": fields.get("updated"),
            "url": self._issue_url(issue.get("key")),
        }
    
    async def _get_transition_id(self, issue_key: str, name_or_id: str) -> Optional[str]:
        """Get transition ID by name or ID."""
        client = self._get_client()
        transitions_response = await asyncio.to_thread(client.get_issue_transitions, issue_key)
        transitions = transitions_response.get("transitions", [])
        for t in transitions:
            if t["id"] == name_or_id or t["name"].lower() == name_or_id.lower():
                return t["id"]
        return None
    
    async def search(
        self, 
        jql: str, 
        max_results: int = 25, 
        fields: str = "summary,status,assignee,issuetype,priority,updated"
    ) -> List[Dict[str, Any]]:
        """Search Jira issues using JQL."""
        client = self._get_client()
        
        async def _run():
            response = await asyncio.to_thread(
                client.jql,
                jql,
                limit=max_results,
                fields=fields,
            )
            issues = response.get("issues", [])
            return [self._normalize_issue(issue) for issue in issues]
        
        return await self._retry(_run)
    
    async def get_issue(
        self, 
        key: str, 
        fields: str = "summary,status,assignee,issuetype,priority,updated,description"
    ) -> Dict[str, Any]:
        """Get a single issue by key."""
        client = self._get_client()
        logger.info(f"Getting issue {key} with fields {fields}")
        
        async def _run():
            issue = await asyncio.to_thread(
                client.issue,
                key,
                fields=fields,
            )
            data = self._normalize_issue(issue)
            if "description" in fields.split(","):
                data["description"] = issue.get("fields", {}).get("description")
            return data
        
        return await self._retry(_run)
    
    async def list_transitions(self, key: str) -> List[Dict[str, str]]:
        """List available transitions for an issue."""
        client = self._get_client()
        
        async def _run():
            response = await asyncio.to_thread(client.get_issue_transitions, key)
            transitions = response.get("transitions", [])
            return [{"id": t["id"], "name": t["name"]} for t in transitions]
        
        return await self._retry(_run)
    
    async def create_issue(
        self,
        project_key: str,
        summary: str,
        description: Optional[str] = None,
        issue_type: str = "Task"
    ) -> Dict[str, str]:
        """Create a new issue."""
        client = self._get_client()
        fields = {
            "project": {"key": project_key},
            "summary": summary,
            "issuetype": {"name": issue_type},
        }
        if description:
            fields["description"] = description
        
        async def _run():
            response = await asyncio.to_thread(client.issue_create, fields=fields)
            key = response.get("key")
            return {"key": key, "url": self._issue_url(key)}
        
        return await self._retry(_run)
    
    async def update_issue(self, key: str, fields: Dict[str, Any]) -> bool:
        """Update issue fields."""
        client = self._get_client()
        
        async def _run():
            await asyncio.to_thread(client.issue_update, key, fields=fields)
            return True
        
        return await self._retry(_run)
    
    async def transition_issue(self, key: str, transition: str) -> bool:
        """Transition an issue by transition name or id."""
        transition_id = await self._get_transition_id(key, transition)
        if not transition_id:
            raise ValueError(f"Transition '{transition}' not available for {key}")
        
        client = self._get_client()
        
        async def _run():
            await asyncio.to_thread(client.set_issue_status, key, transition_id)
            return True
        
        return await self._retry(_run)
    
    async def comment_issue(self, key: str, comment: str) -> bool:
        """Add a comment to an issue."""
        client = self._get_client()
        
        async def _run():
            await asyncio.to_thread(client.issue_add_comment, key, comment)
            return True
        
        return await self._retry(_run)


# Global client instance
jira_client = JiraClient()
