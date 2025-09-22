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
        def linearb_team_metrics(team_id: str = None) -> dict:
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
                return {
                    "ok": True,
                    "action": "team_metrics",
                    "team_id": team_id,
                    "metrics": {
                        "delivery": {
                            "cycle_time": "3.2 days (↓ 15% from last month)",
                            "throughput": "12 points/sprint (→ stable)",
                            "deployment_frequency": "2.3 per week (↑ 20%)"
                        },
                        "quality": {
                            "bug_rate": "2% (↓ 50% from last month)",
                            "code_review_time": "4.1 hours (→ stable)",
                            "test_coverage": "85% (↑ 5%)"
                        },
                        "team_health": {
                            "focus_time": "4.2 hours/day average",
                            "meeting_load": "2.5 hours/day average",
                            "team_size": "5 engineers"
                        }
                    },
                    "note": "Configure LinearB API token for real metrics"
                }
                
            except Exception as e:
                logger.error(f"LinearB team metrics failed: {e}")
                return {"ok": False, "error": str(e), "action": "team_metrics"}
        
        @tool
        def linearb_person_metrics(person_id: str) -> dict:
            """Get individual person metrics from LinearB.
            Args:
                person_id: Person/developer ID
            """
            try:
                return {
                    "ok": True,
                    "action": "person_metrics",
                    "person_id": person_id,
                    "metrics": {
                        "individual_performance": {
                            "commits_per_day": "3.5 average",
                            "pr_review_time": "2.1 hours average",
                            "code_quality_score": "A+"
                        },
                        "work_patterns": {
                            "focus_time": "4.2 hours/day",
                            "meeting_time": "2.5 hours/day",
                            "deep_work_sessions": "3 per day"
                        },
                        "collaboration": {
                            "prs_reviewed": "8 this week",
                            "code_reviews_given": "12 this week",
                            "team_interactions": "High"
                        }
                    },
                    "note": "Configure LinearB API token for real metrics"
                }
                
            except Exception as e:
                logger.error(f"LinearB person metrics failed: {e}")
                return {"ok": False, "error": str(e), "action": "person_metrics"}
        
        tools = [linearb_team_metrics, linearb_person_metrics]
        
        logger.info(f"Initialized {len(tools)} LinearB tools")
        return tools
        
    except Exception as e:
        logger.error(f"Failed to initialize LinearB tools: {e}")
        return get_mock_linearb_tools()


def get_mock_linearb_tools() -> List[BaseTool]:
    """Get mock LinearB tools for testing when LinearB is not configured."""
    
    @tool
    def mock_linearb_team_metrics(team_id: str = None) -> dict:
        """Mock LinearB team metrics tool."""
        return {
            "ok": True,
            "action": "team_metrics",
            "team_id": team_id,
            "metrics": {
                "delivery": {
                    "cycle_time": "3.2 days (improving trend)",
                    "throughput": "12 story points/sprint",
                    "deployment_frequency": "2.3 per week"
                },
                "quality": {
                    "bug_rate": "2% (low)",
                    "code_review_time": "4.1 hours average",
                    "test_coverage": "85%"
                },
                "team_health": {
                    "focus_time": "4.2 hours/day",
                    "meeting_load": "2.5 hours/day",
                    "team_velocity": "Stable"
                }
            },
            "note": "Configure LinearB API token for real metrics"
        }
    
    @tool
    def mock_linearb_person_metrics(person_id: str) -> dict:
        """Mock LinearB person metrics tool."""
        return {
            "ok": True,
            "action": "person_metrics",
            "person_id": person_id,
            "metrics": {
                "individual_performance": {
                    "commits_per_day": "3.5 average",
                    "pr_review_time": "2.1 hours",
                    "code_quality": "A+ rating"
                },
                "work_patterns": {
                    "focus_time": "4.2 hours/day",
                    "deep_work_sessions": "3 per day",
                    "interruption_rate": "Low"
                },
                "collaboration": {
                    "prs_reviewed": "8 this week",
                    "knowledge_sharing": "High",
                    "team_support": "Active"
                }
            },
            "note": "Configure LinearB API token for real metrics"
        }
    
    return [mock_linearb_team_metrics, mock_linearb_person_metrics]


def get_linearb_entries():
    """Get LinearB tool entries for the registry."""
    from .metadata import ToolMetadata
    
    return [
        (lambda: get_linearb_tools()[0], ToolMetadata(
            capabilities=["metrics"],
            vendor="linearb",
            rate_limit_per_minute=30,
            timeout_seconds=30
        )),
        (lambda: get_linearb_tools()[1], ToolMetadata(
            capabilities=["metrics"],
            vendor="linearb",
            rate_limit_per_minute=30,
            timeout_seconds=30
        )),
    ]
