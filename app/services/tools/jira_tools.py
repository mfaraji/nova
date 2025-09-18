"""Jira tools using LangChain Community."""

from typing import List

from langchain_community.tools.jira.tool import JiraAction
from langchain_community.utilities.jira import JiraAPIWrapper
from langchain_core.tools import BaseTool

from app.config import settings
from app.logging import get_logger

logger = get_logger(__name__)


def get_jira_tools() -> List[BaseTool]:
    """Get configured Jira tools from LangChain Community."""
    
    if not settings.jira_enabled:
        logger.debug("Jira not configured, returning empty tools list")
        return []
    
    try:
        # Initialize Jira API wrapper
        jira_wrapper = JiraAPIWrapper(
            jira_url=settings.jira_base_url,
            jira_username=settings.jira_email,
            jira_api_token=settings.jira_token,
            jira_cloud=True
        )
        
        # Create Jira tools using LangChain Community
        tools = [
            JiraAction(
                api_wrapper=jira_wrapper,
                mode="jql",
                name="jira_search",
                description="Search Jira issues using JQL (Jira Query Language). Input should be a valid JQL query string."
            ),
            JiraAction(
                api_wrapper=jira_wrapper,
                mode="get_projects",
                name="jira_get_projects", 
                description="Get list of Jira projects. No input required."
            ),
            JiraAction(
                api_wrapper=jira_wrapper,
                mode="create_issue",
                name="jira_create_issue",
                description="Create a new Jira issue. Input should be a JSON string with issue details including summary, description, project key, and issue type."
            ),
            JiraAction(
                api_wrapper=jira_wrapper,
                mode="edit_issue",
                name="jira_update_issue",
                description="Update an existing Jira issue. Input should be a JSON string with issue key and fields to update."
            ),
            JiraAction(
                api_wrapper=jira_wrapper,
                mode="get_issue",
                name="jira_get_issue",
                description="Get details of a specific Jira issue. Input should be the issue key (e.g., 'PROJ-123')."
            )
        ]
        
        logger.info(f"Initialized {len(tools)} Jira tools")
        return tools
        
    except Exception as e:
        logger.error(f"Failed to initialize Jira tools: {e}")
        return []


def get_mock_jira_tools() -> List[BaseTool]:
    """Get mock Jira tools for testing when Jira is not configured."""
    from langchain_core.tools import tool
    
    @tool
    def mock_jira_search(jql: str) -> str:
        """Mock Jira search tool."""
        return f"Mock Jira search results for JQL: {jql}. Configure Jira for real results."
    
    @tool  
    def mock_jira_create(issue_data: str) -> str:
        """Mock Jira issue creation tool."""
        return f"Mock Jira issue created: {issue_data}. Configure Jira for real creation."
    
    @tool
    def mock_jira_update(update_data: str) -> str:
        """Mock Jira issue update tool."""
        return f"Mock Jira issue updated: {update_data}. Configure Jira for real updates."
    
    return [mock_jira_search, mock_jira_create, mock_jira_update]
