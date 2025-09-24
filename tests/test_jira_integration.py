"""
Pytest tests for Jira integration.
Tests both the JiraClient and the LangChain tool wrappers.
"""

import pytest
import asyncio
from unittest.mock import Mock, patch, AsyncMock

# Import the modules to test
from app.services.integrations.jira_client import JiraClient, jira_client
from app.services.tools.jira_tools import jira_get_issue, jira_search, GetIssueArgs, SearchJQLArgs


class TestJiraClient:
    """Test the JiraClient class."""
    
    @pytest.fixture
    def mock_jira_issue(self):
        """Mock Jira issue object."""
        issue = Mock()
        issue.key = "DE-4734"
        issue.fields = Mock()
        issue.fields.summary = "Test Issue Summary"
        issue.fields.status = Mock()
        issue.fields.status.name = "In Progress"
        issue.fields.assignee = Mock()
        issue.fields.assignee.displayName = "Test User"
        issue.fields.issuetype = Mock()
        issue.fields.issuetype.name = "Task"
        issue.fields.priority = Mock()
        issue.fields.priority.name = "High"
        issue.fields.updated = "2024-01-15T10:30:00.000+0000"
        issue.fields.description = "This is a test issue description"
        return issue
    
    @pytest.fixture
    def mock_jira_transitions(self):
        """Mock Jira transitions."""
        return [
            {"id": "11", "name": "To Do"},
            {"id": "21", "name": "In Progress"},
            {"id": "31", "name": "Done"}
        ]
    
    @pytest.mark.asyncio
    async def test_get_issue_success(self, mock_jira_issue):
        """Test successful issue retrieval."""
        with patch.object(jira_client, '_get_client') as mock_get_client:
            mock_client = Mock()
            mock_client.jira = Mock()
            mock_get_client.return_value = mock_client
            
            # Mock the async call
            with patch('asyncio.to_thread', new_callable=AsyncMock) as mock_to_thread:
                mock_to_thread.return_value = mock_jira_issue
                
                result = await jira_client.get_issue("DE-4734")
                
                # Verify the call
                mock_to_thread.assert_called_once()
                mock_client.jira.issue.assert_called_once_with("DE-4734", fields="summary,status,assignee,issuetype,priority,updated,description")
                
                # Verify the result
                assert result["key"] == "DE-4734"
                assert result["summary"] == "Test Issue Summary"
                assert result["status"] == "In Progress"
                assert result["assignee"] == "Test User"
                assert result["issue_type"] == "Task"
                assert result["priority"] == "High"
                assert result["description"] == "This is a test issue description"
                assert "url" in result
                assert result["url"].endswith("/browse/DE-4734")
    
    @pytest.mark.asyncio
    async def test_search_issues(self):
        """Test issue search functionality."""
        with patch.object(jira_client, '_get_client') as mock_get_client:
            mock_client = Mock()
            mock_client.jira = Mock()
            mock_get_client.return_value = mock_client
            
            # Mock search results
            mock_issues = [Mock() for _ in range(2)]
            for i, issue in enumerate(mock_issues):
                issue.key = f"DE-{4734 + i}"
                issue.fields = Mock()
                issue.fields.summary = f"Test Issue {i + 1}"
                issue.fields.status = Mock()
                issue.fields.status.name = "Open"
                issue.fields.assignee = None
                issue.fields.issuetype = Mock()
                issue.fields.issuetype.name = "Task"
                issue.fields.priority = Mock()
                issue.fields.priority.name = "Medium"
                issue.fields.updated = "2024-01-15T10:30:00.000+0000"
            
            with patch('asyncio.to_thread', new_callable=AsyncMock) as mock_to_thread:
                mock_to_thread.return_value = mock_issues
                
                result = await jira_client.search("project = DE", max_results=10)
                
                # Verify the call
                mock_to_thread.assert_called_once()
                mock_client.jira.search_issues.assert_called_once_with(
                    "project = DE", 
                    maxResults=10, 
                    fields="summary,status,assignee,issuetype,priority,updated"
                )
                
                # Verify the result
                assert len(result) == 2
                assert result[0]["key"] == "DE-4734"
                assert result[1]["key"] == "DE-4735"
    
    @pytest.mark.asyncio
    async def test_list_transitions(self, mock_jira_transitions):
        """Test listing issue transitions."""
        with patch.object(jira_client, '_get_client') as mock_get_client:
            mock_client = Mock()
            mock_client.jira = Mock()
            mock_get_client.return_value = mock_client
            
            with patch('asyncio.to_thread', new_callable=AsyncMock) as mock_to_thread:
                mock_to_thread.return_value = mock_jira_transitions
                
                result = await jira_client.list_transitions("DE-4734")
                
                # Verify the call
                mock_to_thread.assert_called_once()
                mock_client.jira.transitions.assert_called_once_with("DE-4734")
                
                # Verify the result
                assert len(result) == 3
                assert result[0]["id"] == "11"
                assert result[0]["name"] == "To Do"
                assert result[1]["id"] == "21"
                assert result[1]["name"] == "In Progress"
    
    @pytest.mark.asyncio
    async def test_get_issue_not_found(self):
        """Test handling of issue not found."""
        with patch.object(jira_client, '_get_client') as mock_get_client:
            mock_client = Mock()
            mock_client.jira = Mock()
            mock_get_client.return_value = mock_client
            
            with patch('asyncio.to_thread', new_callable=AsyncMock) as mock_to_thread:
                mock_to_thread.side_effect = Exception("Issue does not exist or you do not have permission to see it")
                
                with pytest.raises(Exception, match="Issue does not exist"):
                    await jira_client.get_issue("DE-9999")


class TestJiraTools:
    """Test the LangChain tool wrappers."""
    
    @pytest.mark.asyncio
    async def test_jira_get_issue_tool_success(self):
        """Test successful tool execution."""
        with patch.object(jira_client, 'get_issue', new_callable=AsyncMock) as mock_get_issue:
            mock_get_issue.return_value = {
                "key": "DE-4734",
                "summary": "Test Issue",
                "status": "In Progress",
                "url": "https://test.atlassian.net/browse/DE-4734"
            }
            
            args = GetIssueArgs(key="DE-4734")
            result = await jira_get_issue(args)
            
            # Verify the call
            mock_get_issue.assert_called_once_with(key="DE-4734", fields="summary,status,assignee,issuetype,priority,updated,description")
            
            # Verify the result
            assert result["ok"] is True
            assert result["key"] == "DE-4734"
            assert "issue" in result
            assert result["issue"]["summary"] == "Test Issue"
    
    @pytest.mark.asyncio
    async def test_jira_get_issue_tool_error(self):
        """Test tool error handling."""
        with patch.object(jira_client, 'get_issue', new_callable=AsyncMock) as mock_get_issue:
            mock_get_issue.side_effect = Exception("Network error")
            
            args = GetIssueArgs(key="DE-4734")
            result = await jira_get_issue(args)
            
            # Verify error handling
            assert result["ok"] is False
            assert "error" in result
            assert result["key"] == "DE-4734"
    
    @pytest.mark.asyncio
    async def test_jira_search_tool_success(self):
        """Test successful search tool execution."""
        with patch.object(jira_client, 'search', new_callable=AsyncMock) as mock_search:
            mock_search.return_value = [
                {"key": "DE-4734", "summary": "Test Issue 1"},
                {"key": "DE-4735", "summary": "Test Issue 2"}
            ]
            
            args = SearchJQLArgs(jql="project = DE", max_results=10)
            result = await jira_search(args)
            
            # Verify the call
            mock_search.assert_called_once_with(
                jql="project = DE",
                max_results=10,
                fields="summary,status,assignee,issuetype,priority,updated"
            )
            
            # Verify the result
            assert result["ok"] is True
            assert result["jql"] == "project = DE"
            assert result["count"] == 2
            assert len(result["issues"]) == 2


@pytest.mark.integration
class TestJiraIntegration:
    """Integration tests that require actual Jira configuration."""
    
    @pytest.mark.asyncio
    async def test_real_jira_connection(self):
        """Test actual connection to Jira (requires valid config)."""
        # This test will only run if Jira is properly configured
        from app.config import settings
        
        if not getattr(settings, "jira_enabled", False):
            pytest.skip("Jira not configured - skipping integration test")
        
        # Test fetching a real issue
        try:
            result = await jira_client.get_issue("DE-4734")
            assert "key" in result
            assert result["key"] == "DE-4734"
        except Exception as e:
            pytest.fail(f"Failed to fetch real issue DE-4734: {e}")


if __name__ == "__main__":
    # Run tests with: python -m pytest tests/test_jira_integration.py -v
    pytest.main([__file__, "-v"])
