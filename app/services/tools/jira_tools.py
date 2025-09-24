# app/services/tools/jira_tools.py
from __future__ import annotations

from typing import Any, Dict, Optional
from pydantic import BaseModel, Field, conint
from langchain_core.tools import tool

from app.services.integrations.jira_client import jira_client
from app.logging import get_logger

logger = get_logger(__name__)

# -----------------------------
# Constants
# -----------------------------

DEFAULT_FIELDS = "summary,status,assignee,issuetype,priority,updated"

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
        
        issues = await jira_client.search(
            jql=search_args.jql,
            max_results=search_args.max_results,
            fields=search_args.fields
        )
        return {"ok": True, "jql": search_args.jql, "count": len(issues), "issues": issues}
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
        
        issue = await jira_client.get_issue(
            key=issue_args.key,
            fields=issue_args.fields
        )
        return {"ok": True, "key": issue_args.key, "issue": issue}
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
        
        transitions = await jira_client.list_transitions(trans_args.key)
        return {"ok": True, "key": trans_args.key, "transitions": transitions}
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
        
        result = await jira_client.create_issue(
            project_key=create_args.project_key,
            summary=create_args.summary,
            description=create_args.description,
            issue_type=create_args.issue_type
        )
        return {"ok": True, "action": "create_issue", "created": result}
    except Exception as e:
        logger.error(f"jira_create_issue error: {e}")
        return {"ok": False, "action": "create_issue", "error": str(e)}

@tool("jira_update_issue", args_schema=UpdateIssueArgs)
async def jira_update_issue(*args, **kwargs) -> Dict[str, Any]:
    """Update issue fields. Requires dry_run=False after preview."""
    try:
        # Handle both direct args and keyword args
        if args and isinstance(args[0], UpdateIssueArgs):
            update_args = args[0]
        else:
            # Convert kwargs to UpdateIssueArgs
            update_args = UpdateIssueArgs(**kwargs)
        
        if update_args.dry_run:
            return {
                "ok": False, "needs_confirmation": True, "action": "update_issue",
                "preview": {"key": update_args.key, "fields": update_args.fields},
                "message": "Confirm by setting dry_run=False."
            }
        
        await jira_client.update_issue(update_args.key, update_args.fields)
        return {"ok": True, "action": "update_issue", "updated": {"key": update_args.key}}
    except Exception as e:
        logger.error(f"jira_update_issue error: {e}")
        key = update_args.key if 'update_args' in locals() else kwargs.get('key', 'unknown')
        return {"ok": False, "action": "update_issue", "error": str(e), "key": key}

@tool("jira_transition_issue", args_schema=TransitionIssueArgs)
async def jira_transition_issue(*args, **kwargs) -> Dict[str, Any]:
    """Transition an issue by transition name or id. Requires dry_run=False."""
    try:
        # Handle both direct args and keyword args
        if args and isinstance(args[0], TransitionIssueArgs):
            trans_args = args[0]
        else:
            # Convert kwargs to TransitionIssueArgs
            trans_args = TransitionIssueArgs(**kwargs)
        
        if trans_args.dry_run:
            # Get available transitions for preview
            try:
                transitions = await jira_client.list_transitions(trans_args.key)
                available_transition = next(
                    (t for t in transitions if t["name"].lower() == trans_args.transition.lower() or t["id"] == trans_args.transition),
                    None
                )
                if not available_transition:
                    return {
                        "ok": False, 
                        "error": f"Transition '{trans_args.transition}' not available for {trans_args.key}",
                        "key": trans_args.key,
                        "available_transitions": transitions
                    }
                return {
                    "ok": False, "needs_confirmation": True, "action": "transition_issue",
                    "preview": {
                        "key": trans_args.key, 
                        "transition_id": available_transition["id"], 
                        "transition": available_transition["name"]
                    },
                    "message": "Confirm by setting dry_run=False."
                }
            except Exception as e:
                return {"ok": False, "error": f"Could not preview transition: {str(e)}", "key": trans_args.key}
        
        await jira_client.transition_issue(trans_args.key, trans_args.transition)
        return {"ok": True, "action": "transition_issue", "transitioned": {"key": trans_args.key, "transition": trans_args.transition}}
    except Exception as e:
        logger.error(f"jira_transition_issue error: {e}")
        key = trans_args.key if 'trans_args' in locals() else kwargs.get('key', 'unknown')
        return {"ok": False, "action": "transition_issue", "error": str(e), "key": key}

@tool("jira_comment_issue", args_schema=CommentIssueArgs)
async def jira_comment_issue(*args, **kwargs) -> Dict[str, Any]:
    """Add a comment to an issue. Requires dry_run=False."""
    try:
        # Handle both direct args and keyword args
        if args and isinstance(args[0], CommentIssueArgs):
            comment_args = args[0]
        else:
            # Convert kwargs to CommentIssueArgs
            comment_args = CommentIssueArgs(**kwargs)
        
        if comment_args.dry_run:
            return {
                "ok": False, "needs_confirmation": True, "action": "comment_issue",
                "preview": {"key": comment_args.key, "comment": comment_args.comment},
                "message": "Confirm by setting dry_run=False."
            }
        
        await jira_client.comment_issue(comment_args.key, comment_args.comment)
        return {"ok": True, "action": "comment_issue", "commented": {"key": comment_args.key}}
    except Exception as e:
        logger.error(f"jira_comment_issue error: {e}")
        key = comment_args.key if 'comment_args' in locals() else kwargs.get('key', 'unknown')
        return {"ok": False, "action": "comment_issue", "error": str(e), "key": key}


# -----------------------------
# Tool Registry Factories
# -----------------------------

def get_jira_read_entries():
    """Get Jira read-only tool entries for the registry."""
    from .metadata import ToolMetadata
    
    base_meta = ToolMetadata(
        capabilities=["jira", "retrieval", "general"],
        vendor="atlassian",
        rate_limit_per_minute=100,
        timeout_seconds=30,
        read_write="read"
    )
    
    return [
        (lambda: jira_search, base_meta),
        (lambda: jira_get_issue, base_meta),
        (lambda: jira_list_transitions, base_meta),
    ]


def get_jira_write_entries():
    """Get Jira write tool entries for the registry."""
    from .metadata import ToolMetadata
    
    base_meta = ToolMetadata(
        capabilities=["jira"],
        vendor="atlassian",
        rate_limit_per_minute=20,
        timeout_seconds=30,
        read_write="write"
    )
    
    return [
        (lambda: jira_create_issue, base_meta),
        (lambda: jira_update_issue, base_meta),
        (lambda: jira_transition_issue, base_meta),
        (lambda: jira_comment_issue, base_meta),
    ]