"""Confluence integration using langchain-community and HTTP client."""

import asyncio
from typing import Any, Dict, List, Optional

import httpx
from langchain_community.document_loaders import ConfluenceLoader

from app.config import settings
from app.logging import get_logger

logger = get_logger(__name__)


class ConfluenceIntegration:
    """Confluence integration for reading and writing pages."""
    
    def __init__(self):
        self.loader: Optional[ConfluenceLoader] = None
        self.http_client: Optional[httpx.AsyncClient] = None
        self._initialize_confluence()
    
    def _initialize_confluence(self) -> None:
        """Initialize Confluence loader and HTTP client if configured."""
        if not settings.confluence_enabled:
            logger.debug("Confluence not configured, skipping initialization")
            return
        
        try:
            # Initialize document loader for reading
            self.loader = ConfluenceLoader(
                url=settings.confluence_base_url,
                username=settings.confluence_email,
                api_key=settings.confluence_token,
                cloud=True
            )
            
            # Initialize HTTP client for writing
            auth = (settings.confluence_email, settings.confluence_token)
            self.http_client = httpx.AsyncClient(
                base_url=settings.confluence_base_url,
                auth=auth,
                headers={"Content-Type": "application/json"}
            )
            
            logger.info("Confluence integration initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize Confluence: {e}")
            self.loader = None
            self.http_client = None
    
    def is_available(self) -> bool:
        """Check if Confluence integration is available."""
        return self.loader is not None and self.http_client is not None
    
    async def search_pages(self, query: str, space_key: str = None, limit: int = 10) -> Dict[str, Any]:
        """Search Confluence pages."""
        if not self.is_available():
            return {"error": "Confluence not configured", "pages": []}
        
        try:
            # Build search parameters
            search_params = {"cql": f"text ~ \"{query}\""}
            if space_key:
                search_params["cql"] += f" AND space = {space_key}"
            search_params["limit"] = limit
            
            # Use the loader's search capability
            documents = await asyncio.to_thread(
                self.loader.load
            )
            
            # Filter documents based on query (simple text matching)
            filtered_docs = []
            for doc in documents[:limit]:
                if query.lower() in doc.page_content.lower():
                    filtered_docs.append({
                        "title": doc.metadata.get("title", "Unknown"),
                        "url": doc.metadata.get("source", ""),
                        "content": doc.page_content[:500] + "..." if len(doc.page_content) > 500 else doc.page_content,
                        "space": doc.metadata.get("space", ""),
                    })
            
            logger.debug(f"Confluence search completed: {query}")
            return {
                "query": query,
                "pages": filtered_docs,
                "count": len(filtered_docs)
            }
            
        except Exception as e:
            logger.error(f"Confluence search failed: {e}")
            return {"error": str(e), "pages": []}
    
    async def get_page_content(self, page_id: str) -> Dict[str, Any]:
        """Get content of a specific Confluence page."""
        if not self.is_available():
            return {"error": "Confluence not configured"}
        
        try:
            response = await self.http_client.get(f"/rest/api/content/{page_id}?expand=body.storage")
            response.raise_for_status()
            
            data = response.json()
            
            logger.debug(f"Confluence page retrieved: {page_id}")
            return {
                "id": data["id"],
                "title": data["title"],
                "content": data["body"]["storage"]["value"],
                "url": f"{settings.confluence_base_url}/pages/viewpage.action?pageId={page_id}"
            }
            
        except Exception as e:
            logger.error(f"Confluence page retrieval failed: {e}")
            return {"error": str(e)}
    
    async def create_page(
        self, 
        space_key: str, 
        title: str, 
        content: str,
        parent_id: str = None
    ) -> Dict[str, Any]:
        """Create a new Confluence page."""
        if not self.is_available():
            return {"error": "Confluence not configured"}
        
        try:
            page_data = {
                "type": "page",
                "title": title,
                "space": {"key": space_key},
                "body": {
                    "storage": {
                        "value": content,
                        "representation": "storage"
                    }
                }
            }
            
            if parent_id:
                page_data["ancestors"] = [{"id": parent_id}]
            
            response = await self.http_client.post("/rest/api/content", json=page_data)
            response.raise_for_status()
            
            result = response.json()
            
            logger.debug(f"Confluence page created: {title}")
            return {
                "success": True,
                "page_id": result["id"],
                "title": result["title"],
                "url": f"{settings.confluence_base_url}{result['_links']['webui']}"
            }
            
        except Exception as e:
            logger.error(f"Confluence page creation failed: {e}")
            return {"error": str(e)}
    
    async def update_page(self, page_id: str, title: str, content: str) -> Dict[str, Any]:
        """Update an existing Confluence page."""
        if not self.is_available():
            return {"error": "Confluence not configured"}
        
        try:
            # Get current page version
            page_response = await self.http_client.get(f"/rest/api/content/{page_id}")
            page_response.raise_for_status()
            current_page = page_response.json()
            
            # Update page data
            update_data = {
                "id": page_id,
                "type": "page",
                "title": title,
                "version": {"number": current_page["version"]["number"] + 1},
                "body": {
                    "storage": {
                        "value": content,
                        "representation": "storage"
                    }
                }
            }
            
            response = await self.http_client.put(f"/rest/api/content/{page_id}", json=update_data)
            response.raise_for_status()
            
            result = response.json()
            
            logger.debug(f"Confluence page updated: {page_id}")
            return {
                "success": True,
                "page_id": result["id"],
                "title": result["title"],
                "version": result["version"]["number"]
            }
            
        except Exception as e:
            logger.error(f"Confluence page update failed: {e}")
            return {"error": str(e)}
    
    async def close(self) -> None:
        """Close HTTP client connections."""
        if self.http_client:
            await self.http_client.aclose()


# Global Confluence integration instance
confluence_integration = ConfluenceIntegration()
