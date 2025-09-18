"""Google Drive and Docs integration using langchain-community."""

import asyncio
from typing import Any, Dict, List, Optional

from app.config import settings
from app.logging import get_logger

logger = get_logger(__name__)


class GoogleIntegration:
    """Google Drive and Docs integration."""
    
    def __init__(self):
        self.drive_loader = None
        self._initialize_google()
    
    def _initialize_google(self) -> None:
        """Initialize Google Drive loader if configured."""
        if not settings.google_enabled:
            logger.debug("Google not configured, skipping initialization")
            return
        
        try:
            from langchain_community.document_loaders import GoogleDriveLoader
            
            self.drive_loader = GoogleDriveLoader(
                credentials_path=settings.google_credentials_json_path,
                token_path="token.json"  # Will be created automatically
            )
            logger.info("Google Drive integration initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize Google Drive: {e}")
            self.drive_loader = None
    
    def is_available(self) -> bool:
        """Check if Google integration is available."""
        return self.drive_loader is not None
    
    async def search_documents(self, query: str, limit: int = 10) -> Dict[str, Any]:
        """Search Google Drive documents."""
        if not self.is_available():
            return self._mock_search_documents(query, limit)
        
        try:
            # Load documents (this will load all accessible documents)
            documents = await asyncio.to_thread(self.drive_loader.load)
            
            # Filter documents based on query
            filtered_docs = []
            for doc in documents:
                if query.lower() in doc.page_content.lower() or query.lower() in doc.metadata.get("title", "").lower():
                    filtered_docs.append({
                        "title": doc.metadata.get("title", "Unknown"),
                        "url": doc.metadata.get("source", ""),
                        "content": doc.page_content[:500] + "..." if len(doc.page_content) > 500 else doc.page_content,
                        "type": doc.metadata.get("type", "unknown"),
                        "id": doc.metadata.get("id", "")
                    })
                    
                    if len(filtered_docs) >= limit:
                        break
            
            logger.debug(f"Google Drive search completed: {query}")
            return {
                "query": query,
                "documents": filtered_docs,
                "count": len(filtered_docs)
            }
            
        except Exception as e:
            logger.error(f"Google Drive search failed: {e}")
            return self._mock_search_documents(query, limit)
    
    async def get_document_content(self, document_id: str) -> Dict[str, Any]:
        """Get content of a specific Google document."""
        if not self.is_available():
            return self._mock_document_content(document_id)
        
        try:
            # Load specific document
            documents = await asyncio.to_thread(
                self.drive_loader.load_by_id,
                [document_id]
            )
            
            if not documents:
                return {"error": "Document not found"}
            
            doc = documents[0]
            
            logger.debug(f"Google document retrieved: {document_id}")
            return {
                "id": document_id,
                "title": doc.metadata.get("title", "Unknown"),
                "content": doc.page_content,
                "type": doc.metadata.get("type", "unknown"),
                "url": doc.metadata.get("source", "")
            }
            
        except Exception as e:
            logger.error(f"Google document retrieval failed: {e}")
            return self._mock_document_content(document_id)
    
    def _mock_search_documents(self, query: str, limit: int) -> Dict[str, Any]:
        """Return mock search results when Google Drive is not configured."""
        return {
            "query": query,
            "documents": [
                {
                    "title": f"Mock Document: {query}",
                    "url": "https://docs.google.com/document/d/mock123",
                    "content": f"This is a mock document containing information about {query}. In a real implementation, this would be fetched from Google Drive.",
                    "type": "document",
                    "id": "mock123"
                }
            ],
            "count": 1,
            "source": "mock",
            "message": "Mock Google Drive results (not configured)"
        }
    
    def _mock_document_content(self, document_id: str) -> Dict[str, Any]:
        """Return mock document content when Google Drive is not configured."""
        return {
            "id": document_id,
            "title": f"Mock Document {document_id}",
            "content": f"This is mock content for document {document_id}. In a real implementation, this would be fetched from Google Drive.",
            "type": "document",
            "url": f"https://docs.google.com/document/d/{document_id}",
            "source": "mock",
            "message": "Mock Google Drive document (not configured)"
        }


# Global Google integration instance
google_integration = GoogleIntegration()