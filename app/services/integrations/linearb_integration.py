"""LinearB integration for team and person metrics."""

from typing import Any, Dict, List, Optional

import httpx

from app.config import settings
from app.logging import get_logger

logger = get_logger(__name__)


class LinearBIntegration:
    """LinearB integration for team metrics (read-only)."""
    
    def __init__(self):
        self.http_client: Optional[httpx.AsyncClient] = None
        self._initialize_linearb()
    
    def _initialize_linearb(self) -> None:
        """Initialize LinearB HTTP client if configured."""
        if not settings.linearb_enabled:
            logger.debug("LinearB not configured, skipping initialization")
            return
        
        try:
            self.http_client = httpx.AsyncClient(
                base_url="https://public-api.linearb.io",
                headers={
                    "Authorization": f"Bearer {settings.linearb_api_token}",
                    "Content-Type": "application/json"
                }
            )
            logger.info("LinearB integration initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize LinearB: {e}")
            self.http_client = None
    
    def is_available(self) -> bool:
        """Check if LinearB integration is available."""
        return self.http_client is not None
    
    async def get_team_metrics(self, team_id: str = None) -> Dict[str, Any]:
        """Get team metrics from LinearB."""
        if not self.is_available():
            return self._mock_team_metrics()
        
        try:
            # LinearB API endpoint for team metrics
            endpoint = "/v1/teams/metrics"
            if team_id:
                endpoint += f"/{team_id}"
            
            response = await self.http_client.get(endpoint)
            response.raise_for_status()
            
            data = response.json()
            
            logger.debug(f"LinearB team metrics retrieved for team: {team_id}")
            return {
                "success": True,
                "metrics": data,
                "team_id": team_id
            }
            
        except Exception as e:
            logger.error(f"LinearB team metrics failed: {e}")
            return self._mock_team_metrics()
    
    async def get_person_metrics(self, person_id: str) -> Dict[str, Any]:
        """Get individual person metrics from LinearB."""
        if not self.is_available():
            return self._mock_person_metrics(person_id)
        
        try:
            response = await self.http_client.get(f"/v1/people/{person_id}/metrics")
            response.raise_for_status()
            
            data = response.json()
            
            logger.debug(f"LinearB person metrics retrieved: {person_id}")
            return {
                "success": True,
                "metrics": data,
                "person_id": person_id
            }
            
        except Exception as e:
            logger.error(f"LinearB person metrics failed: {e}")
            return self._mock_person_metrics(person_id)
    
    async def get_delivery_metrics(self, project_id: str = None) -> Dict[str, Any]:
        """Get delivery metrics from LinearB."""
        if not self.is_available():
            return self._mock_delivery_metrics()
        
        try:
            endpoint = "/v1/delivery/metrics"
            params = {}
            if project_id:
                params["project_id"] = project_id
            
            response = await self.http_client.get(endpoint, params=params)
            response.raise_for_status()
            
            data = response.json()
            
            logger.debug(f"LinearB delivery metrics retrieved for project: {project_id}")
            return {
                "success": True,
                "metrics": data,
                "project_id": project_id
            }
            
        except Exception as e:
            logger.error(f"LinearB delivery metrics failed: {e}")
            return self._mock_delivery_metrics()
    
    def _mock_team_metrics(self) -> Dict[str, Any]:
        """Return mock team metrics when LinearB is not configured."""
        return {
            "success": True,
            "metrics": {
                "cycle_time": {"average": "3.2 days", "trend": "improving"},
                "throughput": {"velocity": "12 points/sprint", "trend": "stable"},
                "quality": {"bug_rate": "2%", "trend": "improving"},
                "team_size": 5,
                "active_projects": 2
            },
            "source": "mock",
            "message": "Mock team metrics (LinearB not configured)"
        }
    
    def _mock_person_metrics(self, person_id: str) -> Dict[str, Any]:
        """Return mock person metrics when LinearB is not configured."""
        return {
            "success": True,
            "metrics": {
                "commits_per_day": 3.5,
                "pr_review_time": "2.1 hours",
                "focus_time": "4.2 hours/day",
                "meetings": "2.5 hours/day",
                "code_quality": "A+"
            },
            "person_id": person_id,
            "source": "mock",
            "message": "Mock person metrics (LinearB not configured)"
        }
    
    def _mock_delivery_metrics(self) -> Dict[str, Any]:
        """Return mock delivery metrics when LinearB is not configured."""
        return {
            "success": True,
            "metrics": {
                "deployment_frequency": "2.3 per week",
                "lead_time": "4.1 days",
                "mttr": "1.2 hours",
                "change_failure_rate": "3%"
            },
            "source": "mock",
            "message": "Mock delivery metrics (LinearB not configured)"
        }
    
    async def close(self) -> None:
        """Close HTTP client connections."""
        if self.http_client:
            await self.http_client.aclose()


# Global LinearB integration instance
linearb_integration = LinearBIntegration()
