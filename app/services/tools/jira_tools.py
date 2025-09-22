# app/services/tools/jira_tools.py
from __future__ import annotations

import asyncio
from typing import Any, Dict, Optional
from pydantic import BaseModel, Field, conint
from langchain_core.tools import tool
from langchain_community.utilities.jira import JiraAPIWrapper

from app.config import settings
from app.logging import get_logger

logger = get_logger(__name__)

# -----------------------------
# Core helpers (client, retry, normalize, transitions)
# -----------------------------

DEFAULT_FIELDS = "summary,status,assignee,issuetype,priority,updated"

def _jira_client() -> JiraAPIWrapper:
    if not getattr(settings, "jira_enabled", False):
        raise RuntimeError("Jira not configured/enabled")
    return JiraAPIWrapper(
        jira_instance_url=settings.jira_base_url,
        jira_username=settings.jira_email,
        jira_api_token=settings.jira_token,
        jira_cloud=True,
    )

async def _with_timeout(coro, timeout_s: float = 30):
    """Run a coroutine with a hard timeout."""
    async with asyncio.timeout(timeout_s):
        return await coro

async def _retry(coro_fn, *, retries: int = 2, backoff: float = 0.5, timeout_s: float = 30):
    """Retry a coroutine factory with exponential backoff and outer timeout."""
    last_err = None
    for i in range(retries + 1):
        try:
            return await _with_timeout(coro_fn(), timeout_s=timeout_s)
        except Exception as e:
            last_err = e
            if i < retries:
                delay = (i + 1) * backoff
                logger.warning(f"Jira op failed (attempt {i+1}/{retries+1}): {e}. Retrying in {delay}s.")
                await asyncio.sleep(delay)
    raise last_err

def _issue_url(key: str) -> str:
    base = settings.jira_base_url.rstrip("/")
    return f"{base}/browse/{key}"

def _norm_issue(issue) -> Dict[str, Any]:
    """Normalize jira-python Issue to a lean dict."""
    f = issue.fields
    assignee = getattr(f, "assignee", None)
    return {
        "key": issue.key,
        "summary": getattr(f, "summary", None),
        "status": getattr(getattr(f, "status", None), "name", None),
        "assignee": getattr(assignee, "displayName", None) if assignee else None,
        "issue_type": getattr(getattr(f, "issuetype", None), "name", None),
        "priority": getattr(getattr(f, "priority", None), "name", None),
        "updated": getattr(f, "updated", None),
        "url": _issue_url(issue.key),
    }

async def _get_transition_id(client: JiraAPIWrapper, issue_key: str, name_or_id: str) -> Optional[str]:
    """Accepts transition name or id; always returns a valid id if available."""
    transitions = await asyncio.to_thread(client.jira.transitions, issue_key)
    for t in transitions:
        if t["id"] == name_or_id or t["name"].lower() == name_or_id.lower():
            return t["id"]
    return None

# -----------------------------
# Schemas (structured args)
# -----------------------------

class SearchJQLArgs(BaseModel):
    jql: str = Field(..., description="JQL query string.")
    max_results: conint(ge=1, le=100) = 25
    fields: str = Field(default=DEFAULT_FIELDS, description="Comma-separated field names to fetch.")

class GetIssueArgs(BaseModel):
    key: str = Field(..., description="Issue key, e.g., DE-123")
    fields: str = Field(default=f"{DEFAULT_FIELDS},description")

class CreateIssueArgs(BaseModel):
    project_key: str
    summary: str
    description: Optional[str] = None
    issue_type: str = Field(default="Task")
    dry_run: bool = Field(default=True, description="Set to false only after explicit user confirmation.")

class UpdateIssueArgs(BaseModel):
    key: str
    fields: Dict[str, Any]
    dry_run: bool = True

class TransitionIssueArgs(BaseModel):
    key: str
    transition: str = Field(..., description="Transition name or id")
    dry_run: bool = True

class CommentIssueArgs(BaseModel):
    key: str
    comment: str
    dry_run: bool = True

class ListTransitionsArgs(BaseModel):
    key: str

# -----------------------------
# Tools: READ
# -----------------------------

@tool("jira_search", args_schema=SearchJQLArgs)
async def jira_search(*args, **kwargs) -> Dict[str, Any]:
    """Search Jira issues using JQL. Returns normalized issues."""
    try:
        # Handle both direct args and keyword args
        if args and isinstance(args[0], SearchJQLArgs):
            search_args = args[0]
        else:
            # Convert kwargs to SearchJQLArgs
            search_args = SearchJQLArgs(**kwargs)
        
        client = _jira_client()
        async def _run():
            issues = await asyncio.to_thread(
                client.jira.search_issues,
                search_args.jql,
                maxResults=search_args.max_results,
                fields=search_args.fields,
            )
            return [ _norm_issue(i) for i in issues ]
        hits = await _retry(_run)
        return {"ok": True, "jql": search_args.jql, "count": len(hits), "issues": hits}
    except Exception as e:
        logger.error(f"jira_search error: {e}")
        jql = search_args.jql if 'search_args' in locals() else kwargs.get('jql', 'unknown')
        return {"ok": False, "error": str(e), "jql": jql, "issues": []}

@tool("jira_get_issue", args_schema=GetIssueArgs)
async def jira_get_issue(*args, **kwargs) -> Dict[str, Any]:
    """Fetch a single issue by key."""
    try:
        # Handle both direct args and keyword args
        if args and isinstance(args[0], GetIssueArgs):
            issue_args = args[0]
        else:
            # Convert kwargs to GetIssueArgs
            issue_args = GetIssueArgs(**kwargs)
        
        client = _jira_client()
        async def _run():
            issue = await asyncio.to_thread(
                client.jira.issue,
                issue_args.key,
                fields=issue_args.fields,
            )
            data = _norm_issue(issue)
            if "description" in issue_args.fields.split(","):
                data["description"] = getattr(issue.fields, "description", None)
            return data
        data = await _retry(_run)
        return {"ok": True, "issue": data}
    except Exception as e:
        logger.error(f"jira_get_issue error: {e}")
        key = issue_args.key if 'issue_args' in locals() else kwargs.get('key', 'unknown')
        return {"ok": False, "error": str(e), "key": key}

@tool("jira_list_transitions", args_schema=ListTransitionsArgs)
async def jira_list_transitions(*args, **kwargs) -> Dict[str, Any]:
    """List available transitions for an issue."""
    try:
        # Handle both direct args and keyword args
        if args and isinstance(args[0], ListTransitionsArgs):
            trans_args = args[0]
        else:
            # Convert kwargs to ListTransitionsArgs
            trans_args = ListTransitionsArgs(**kwargs)
        
        client = _jira_client()
        async def _run():
            trans = await asyncio.to_thread(client.jira.transitions, trans_args.key)
            return [{"id": t["id"], "name": t["name"]} for t in trans]
        tlist = await _retry(_run)
        return {"ok": True, "key": trans_args.key, "transitions": tlist}
    except Exception as e:
        logger.error(f"jira_list_transitions error: {e}")
        key = trans_args.key if 'trans_args' in locals() else kwargs.get('key', 'unknown')
        return {"ok": False, "error": str(e), "key": key, "transitions": []}

# -----------------------------
# Tools: WRITE (safe by default with dry_run)
# -----------------------------

@tool("jira_create_issue", args_schema=CreateIssueArgs)
async def jira_create_issue(*args, **kwargs) -> Dict[str, Any]:
    """Create an issue. Requires dry_run=False after explicit user confirmation."""
    try:
        # Handle both direct args and keyword args
        if args and isinstance(args[0], CreateIssueArgs):
            create_args = args[0]
        else:
            # Convert kwargs to CreateIssueArgs
            create_args = CreateIssueArgs(**kwargs)
        
        if create_args.dry_run:
            return {
                "ok": False, "needs_confirmation": True, "action": "create_issue",
                "preview": {
                    "project_key": create_args.project_key,
                    "summary": create_args.summary,
                    "description": create_args.description,
                    "issue_type": create_args.issue_type,
                },
                "message": "Confirm by setting dry_run=False."
            }
        client = _jira_client()
        payload = {
            "project": {"key": create_args.project_key},
            "summary": create_args.summary,
            "description": create_args.description,
            "issuetype": {"name": create_args.issue_type},
        }
        async def _run():
            new = await asyncio.to_thread(client.jira.create_issue, fields=payload)
            return {"key": new.key, "url": _issue_url(new.key)}
        res = await _retry(_run)
        return {"ok": True, "created": res}
    except Exception as e:
        logger.error(f"jira_create_issue error: {e}")
        return {"ok": False, "error": str(e)}

@tool("jira_update_issue", args_schema=UpdateIssueArgs)
async def jira_update_issue(*args, **kwargs) -> Dict[str, Any]:
    """Update issue fields. Requires dry_run=False after preview."""
    try:
        if args.dry_run:
            return {
                "ok": False, "needs_confirmation": True, "action": "update_issue",
                "preview": {"key": args.key, "fields": args.fields},
                "message": "Confirm by setting dry_run=False."
            }
        client = _jira_client()
        async def _run():
            issue = await asyncio.to_thread(client.jira.issue, args.key)
            await asyncio.to_thread(issue.update, fields=args.fields)
            return True
        await _retry(_run)
        return {"ok": True, "updated": {"key": args.key}}
    except Exception as e:
        logger.error(f"jira_update_issue error: {e}")
        return {"ok": False, "error": str(e), "key": args.key}

@tool("jira_transition_issue", args_schema=TransitionIssueArgs)
async def jira_transition_issue(*args, **kwargs) -> Dict[str, Any]:
    """Transition an issue by transition name or id. Requires dry_run=False."""
    try:
        client = _jira_client()
        tid = await _get_transition_id(client, args.key, args.transition)
        if not tid:
            return {"ok": False, "error": f"Transition '{args.transition}' not available for {args.key}."}
        if args.dry_run:
            return {
                "ok": False, "needs_confirmation": True, "action": "transition_issue",
                "preview": {"key": args.key, "transition_id": tid, "transition": args.transition},
                "message": "Confirm by setting dry_run=False."
            }
        async def _run():
            await asyncio.to_thread(client.jira.transition_issue, args.key, tid)
            return True
        await _retry(_run)
        return {"ok": True, "transitioned": {"key": args.key, "transition_id": tid}}
    except Exception as e:
        logger.error(f"jira_transition_issue error: {e}")
        return {"ok": False, "error": str(e), "key": args.key}

@tool("jira_comment_issue", args_schema=CommentIssueArgs)
async def jira_comment_issue(*args, **kwargs) -> Dict[str, Any]:
    """Add a comment to an issue. Requires dry_run=False."""
    try:
        if args.dry_run:
            return {
                "ok": False, "needs_confirmation": True, "action": "comment_issue",
                "preview": {"key": args.key, "comment": args.comment},
                "message": "Confirm by setting dry_run=False."
            }
        client = _jira_client()
        async def _run():
            await asyncio.to_thread(client.jira.add_comment, args.key, args.comment)
            return True
        await _retry(_run)
        return {"ok": True, "commented": {"key": args.key}}
    except Exception as e:
        logger.error(f"jira_comment_issue error: {e}")
        return {"ok": False, "error": str(e), "key": args.key}


def get_jira_read_entries():
    """Get Jira read-only tool entries for the registry."""
    from .metadata import ToolMetadata
    
    return [
        (lambda: jira_search, ToolMetadata(
            capabilities=["jira", "retrieval", "general"],
            vendor="atlassian",
            rate_limit_per_minute=100,
            timeout_seconds=30
        )),
        (lambda: jira_get_issue, ToolMetadata(
            capabilities=["jira", "retrieval", "general"],
            vendor="atlassian",
            rate_limit_per_minute=100,
            timeout_seconds=30
        )),
        (lambda: jira_list_transitions, ToolMetadata(
            capabilities=["jira", "retrieval", "general"],
            vendor="atlassian",
            rate_limit_per_minute=100,
            timeout_seconds=30
        )),
    ]


def get_jira_write_entries():
    """Get Jira write tool entries for the registry."""
    from .metadata import ToolMetadata
    
    return [
        (lambda: jira_create_issue, ToolMetadata(
            capabilities=["jira"],
            vendor="atlassian",
            rate_limit_per_minute=20,
            timeout_seconds=30
        )),
        (lambda: jira_update_issue, ToolMetadata(
            capabilities=["jira"],
            vendor="atlassian",
            rate_limit_per_minute=20,
            timeout_seconds=30
        )),
        (lambda: jira_transition_issue, ToolMetadata(
            capabilities=["jira"],
            vendor="atlassian",
            rate_limit_per_minute=20,
            timeout_seconds=30
        )),
        (lambda: jira_comment_issue, ToolMetadata(
            capabilities=["jira"],
            vendor="atlassian",
            rate_limit_per_minute=20,
            timeout_seconds=30
        )),
    ]