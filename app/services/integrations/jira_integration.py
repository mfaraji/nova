"""Jira integration using langchain-community tools."""

from typing import Any, Dict, List, Optional

from langchain_community.tools.jira.tool import JiraAction
from langchain_community.utilities.jira import JiraAPIWrapper

from app.config import settings
from app.logging import get_logger

logger = get_logger(__name__)


class JiraIntegration:
    """Jira integration using LangChain community tools."""
    
    def __init__(self):
        self.jira_wrapper: Optional[JiraAPIWrapper] = None
        self._initialize_jira()
    
    def _initialize_jira(self) -> None:
        """Initialize Jira API wrapper if configured."""
        if not settings.jira_enabled:
            logger.debug("Jira not configured, skipping initialization")
            return
        
        try:
            self.jira_wrapper = JiraAPIWrapper(
                jira_url=settings.jira_base_url,
                jira_username=settings.jira_email,
                jira_api_token=settings.jira_token,
                jira_cloud=True
            )
            logger.info("Jira integration initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize Jira: {e}")
            self.jira_wrapper = None
    
    def is_available(self) -> bool:
        """Check if Jira integration is available."""
        return self.jira_wrapper is not None
    
    async def search_issues(self, jql: str, max_results: int = 50) -> Dict[str, Any]:
        """Search Jira issues using JQL."""
        if not self.is_available():
            return {"error": "Jira not configured", "issues": []}
        
        try:
            # Use JiraAction for search
            jira_tool = JiraAction(
                api_wrapper=self.jira_wrapper,
                mode="jql",
                jql=jql,
                limit=max_results
            )
            
            result = await jira_tool.arun("")
            
            logger.debug(f"Jira search completed: {jql}")
            return {
                "jql": jql,
                "issues": result,
                "count": len(result) if isinstance(result, list) else 0
            }
            
        except Exception as e:
            logger.error(f"Jira search failed: {e}")
            return {"error": str(e), "issues": []}
    
    async def create_issue(
        self, 
        summary: str, 
        description: str,
        issue_type: str = "Task",
        project_key: str = None
    ) -> Dict[str, Any]:
        """Create a new Jira issue."""
        if not self.is_available():
            return {"error": "Jira not configured"}
        
        try:
            # Use JiraAction for creation
            jira_tool = JiraAction(
                api_wrapper=self.jira_wrapper,
                mode="create_issue"
            )
            
            issue_data = {
                "summary": summary,
                "description": description,
                "issuetype": {"name": issue_type}
            }
            
            if project_key:
                issue_data["project"] = {"key": project_key}
            
            result = await jira_tool.arun(str(issue_data))
            
            logger.debug(f"Jira issue created: {summary}")
            return {"success": True, "result": result}
            
        except Exception as e:
            logger.error(f"Jira issue creation failed: {e}")
            return {"error": str(e)}
    
    async def update_issue(self, issue_key: str, fields: Dict[str, Any]) -> Dict[str, Any]:
        """Update a Jira issue."""
        if not self.is_available():
            return {"error": "Jira not configured"}
        
        try:
            # Use JiraAction for update
            jira_tool = JiraAction(
                api_wrapper=self.jira_wrapper,
                mode="edit_issue"
            )
            
            update_data = {
                "issue_key": issue_key,
                "fields": fields
            }
            
            result = await jira_tool.arun(str(update_data))
            
            logger.debug(f"Jira issue updated: {issue_key}")
            return {"success": True, "result": result}
            
        except Exception as e:
            logger.error(f"Jira issue update failed: {e}")
            return {"error": str(e)}
    
    async def transition_issue(self, issue_key: str, transition: str) -> Dict[str, Any]:
        """Transition a Jira issue to a new status."""
        if not self.is_available():
            return {"error": "Jira not configured"}
        
        try:
            # Use JiraAction for transition
            jira_tool = JiraAction(
                api_wrapper=self.jira_wrapper,
                mode="transition_issue"
            )
            
            transition_data = {
                "issue_key": issue_key,
                "transition": transition
            }
            
            result = await jira_tool.arun(str(transition_data))
            
            logger.debug(f"Jira issue transitioned: {issue_key} -> {transition}")
            return {"success": True, "result": result}
            
        except Exception as e:
            logger.error(f"Jira issue transition failed: {e}")
            return {"error": str(e)}
    
    async def get_project_info(self, project_key: str) -> Dict[str, Any]:
        """Get information about a Jira project."""
        if not self.is_available():
            return {"error": "Jira not configured"}
        
        try:
            # Use JiraAction for project info
            jira_tool = JiraAction(
                api_wrapper=self.jira_wrapper,
                mode="get_projects"
            )
            
            result = await jira_tool.arun(project_key)
            
            logger.debug(f"Jira project info retrieved: {project_key}")
            return {"success": True, "project": result}
            
        except Exception as e:
            logger.error(f"Jira project info failed: {e}")
            return {"error": str(e)}


# Global Jira integration instance
jira_integration = JiraIntegration()
