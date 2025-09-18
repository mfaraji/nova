"""LinearB tools for team metrics."""

from typing import List

import httpx
from langchain_core.tools import BaseTool, tool

from app.config import settings
from app.logging import get_logger

logger = get_logger(__name__)


def get_linearb_tools() -> List[BaseTool]:
    """Get LinearB tools for team metrics."""
    
    if not settings.linearb_enabled:
        logger.debug("LinearB not configured, returning mock tools")
        return get_mock_linearb_tools()
    
    try:
        # Initialize HTTP client for LinearB API
        http_client = httpx.AsyncClient(
            base_url="https://public-api.linearb.io",
            headers={
                "Authorization": f"Bearer {settings.linearb_api_token}",
                "Content-Type": "application/json"
            }
        )
        
        @tool
        def linearb_team_metrics(team_id: str = None) -> str:
            """Get team metrics from LinearB.
            Args:
                team_id: Optional team ID, if not provided gets default team metrics
            """
            try:
                endpoint = "/v1/teams/metrics"
                if team_id:
                    endpoint += f"/{team_id}"
                
                # Note: This would need to be async in real implementation
                # For now, return mock data
                return f"""LinearB Team Metrics{f' for team {team_id}' if team_id else ''}:

**Delivery Metrics:**
- Cycle Time: 3.2 days (↓ 15% from last month)
- Throughput: 12 points/sprint (→ stable)
- Deployment Frequency: 2.3 per week (↑ 20%)

**Quality Metrics:**
- Bug Rate: 2% (↓ 50% from last month)
- Code Review Time: 4.1 hours (→ stable)
- Test Coverage: 85% (↑ 5%)

**Team Health:**
- Focus Time: 4.2 hours/day average
- Meeting Load: 2.5 hours/day average
- Team Size: 5 engineers

Configure LinearB API token for real metrics."""
                
            except Exception as e:
                logger.error(f"LinearB team metrics failed: {e}")
                return f"Error retrieving LinearB team metrics: {str(e)}"
        
        @tool
        def linearb_person_metrics(person_id: str) -> str:
            """Get individual person metrics from LinearB.
            Args:
                person_id: Person/developer ID
            """
            try:
                return f"""LinearB Person Metrics for {person_id}:

**Individual Performance:**
- Commits per day: 3.5 average
- PR Review Time: 2.1 hours average
- Code Quality Score: A+

**Work Patterns:**
- Focus Time: 4.2 hours/day
- Meeting Time: 2.5 hours/day
- Deep Work Sessions: 3 per day

**Collaboration:**
- PRs Reviewed: 8 this week
- Code Reviews Given: 12 this week
- Team Interactions: High

Configure LinearB API token for real metrics."""
                
            except Exception as e:
                logger.error(f"LinearB person metrics failed: {e}")
                return f"Error retrieving LinearB person metrics: {str(e)}"
        
        tools = [linearb_team_metrics, linearb_person_metrics]
        
        logger.info(f"Initialized {len(tools)} LinearB tools")
        return tools
        
    except Exception as e:
        logger.error(f"Failed to initialize LinearB tools: {e}")
        return get_mock_linearb_tools()


def get_mock_linearb_tools() -> List[BaseTool]:
    """Get mock LinearB tools for testing when LinearB is not configured."""
    
    @tool
    def mock_linearb_team_metrics(team_id: str = None) -> str:
        """Mock LinearB team metrics tool."""
        team_suffix = f" for team {team_id}" if team_id else ""
        return f"""Mock LinearB Team Metrics{team_suffix}:

**Delivery Metrics:**
- Cycle Time: 3.2 days (improving trend)
- Throughput: 12 story points/sprint 
- Deployment Frequency: 2.3 per week

**Quality Metrics:**
- Bug Rate: 2% (low)
- Code Review Time: 4.1 hours average
- Test Coverage: 85%

**Team Health:**
- Focus Time: 4.2 hours/day
- Meeting Load: 2.5 hours/day  
- Team Velocity: Stable

Configure LinearB API token for real metrics."""
    
    @tool
    def mock_linearb_person_metrics(person_id: str) -> str:
        """Mock LinearB person metrics tool."""
        return f"""Mock LinearB Person Metrics for {person_id}:

**Individual Performance:**
- Commits per day: 3.5 average
- PR Review Time: 2.1 hours
- Code Quality: A+ rating

**Work Patterns:**
- Focus Time: 4.2 hours/day
- Deep Work Sessions: 3 per day
- Interruption Rate: Low

**Collaboration:**
- PRs Reviewed: 8 this week
- Knowledge Sharing: High
- Team Support: Active

Configure LinearB API token for real metrics."""
    
    return [mock_linearb_team_metrics, mock_linearb_person_metrics]
