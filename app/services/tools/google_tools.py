"""Google Drive tools using LangChain Community."""

from typing import List

from langchain_community.document_loaders import GoogleDriveLoader  
from langchain_core.tools import BaseTool, tool

from app.config import settings
from app.logging import get_logger

logger = get_logger(__name__)


def get_google_tools() -> List[BaseTool]:
    """Get configured Google Drive tools from LangChain Community."""
    
    if not settings.google_enabled:
        logger.debug("Google Drive not configured, returning mock tools")
        return get_mock_google_tools()
    
    try:
        # Initialize Google Drive loader
        drive_loader = GoogleDriveLoader(
            credentials_path=settings.google_credentials_json_path,
            token_path="token.json"
        )
        
        @tool
        def google_drive_search(query: str, limit: int = 10) -> dict:
            """Search Google Drive documents for content.
            Args:
                query: Search query string
                limit: Maximum number of results to return
            """
            try:
                # Load documents from Google Drive
                documents = drive_loader.load()
                
                # Filter based on query
                filtered_docs = []
                for doc in documents:
                    if (query.lower() in doc.page_content.lower() or 
                        query.lower() in doc.metadata.get("title", "").lower()):
                        filtered_docs.append({
                            "title": doc.metadata.get("title", "Unknown"),
                            "url": doc.metadata.get("source", ""),
                            "content": doc.page_content[:500] + "..." if len(doc.page_content) > 500 else doc.page_content,
                            "type": doc.metadata.get("type", "unknown"),
                            "id": doc.metadata.get("id", "")
                        })
                        
                        if len(filtered_docs) >= limit:
                            break
                
                return {
                    "ok": True,
                    "action": "search",
                    "query": query,
                    "count": len(filtered_docs),
                    "documents": filtered_docs
                }
                    
            except Exception as e:
                logger.error(f"Google Drive search failed: {e}")
                return {"ok": False, "error": str(e), "action": "search"}
        
        @tool
        def google_drive_get_document(document_id: str) -> dict:
            """Get content of a specific Google Drive document by ID."""
            try:
                documents = drive_loader.load_by_id([document_id])
                
                if not documents:
                    return {
                        "ok": False,
                        "action": "get_document",
                        "document_id": document_id,
                        "error": "Document not found"
                    }
                
                doc = documents[0]
                return {
                    "ok": True,
                    "action": "get_document",
                    "document_id": document_id,
                    "document": {
                        "title": doc.metadata.get('title', 'Unknown'),
                        "content": doc.page_content,
                        "source": doc.metadata.get('source', 'Unknown'),
                        "type": doc.metadata.get('type', 'unknown'),
                        "id": doc.metadata.get('id', document_id)
                    }
                }
                
            except Exception as e:
                logger.error(f"Google Drive document retrieval failed: {e}")
                return {"ok": False, "error": str(e), "action": "get_document"}
        
        tools = [google_drive_search, google_drive_get_document]
        
        logger.info(f"Initialized {len(tools)} Google Drive tools")
        return tools
        
    except Exception as e:
        logger.error(f"Failed to initialize Google Drive tools: {e}")
        return get_mock_google_tools()


def get_mock_google_tools() -> List[BaseTool]:
    """Get mock Google Drive tools for testing when Google is not configured."""
    
    @tool
    def mock_google_drive_search(query: str, limit: int = 10) -> dict:
        """Mock Google Drive search tool."""
        return {
            "ok": True,
            "action": "search",
            "query": query,
            "count": 2,
            "documents": [
                {
                    "title": "Mock Project Plan",
                    "url": "https://docs.google.com/document/d/mock123",
                    "content": f"This is mock content about {query}. It contains project timelines, milestones, and resource allocation details for the upcoming quarter.",
                    "type": "Google Docs",
                    "id": "mock123"
                },
                {
                    "title": "Mock Technical Design",
                    "url": "https://docs.google.com/document/d/mock456",
                    "content": f"Mock technical design document related to {query}. Includes system architecture, database schema, and API specifications.",
                    "type": "Google Docs",
                    "id": "mock456"
                }
            ],
            "note": "Configure Google Drive for real results"
        }
    
    @tool
    def mock_google_drive_get_document(document_id: str) -> dict:
        """Mock Google Drive document retrieval tool."""
        return {
            "ok": True,
            "action": "get_document",
            "document_id": document_id,
            "document": {
                "title": f"Mock Google Document {document_id}",
                "content": f"""This is mock content for Google Drive document {document_id}. In a real implementation, this would contain the actual document content from Google Drive.

## Executive Summary:
Mock summary content that provides an overview of the document's purpose and key findings.

## Detailed Content:
- Mock section with detailed analysis
- Mock data and metrics
- Mock recommendations and next steps

## Conclusion:
Mock conclusion summarizing the key points and proposed actions.

Configure Google Drive for real document content.""",
                "source": f"https://docs.google.com/document/d/{document_id}",
                "type": "document",
                "id": document_id
            }
        }
    
    return [mock_google_drive_search, mock_google_drive_get_document]


def get_google_entries():
    """Get Google Drive tool entries for the registry."""
    from .metadata import ToolMetadata
    
    return [
        (lambda: get_google_tools()[0], ToolMetadata(
            capabilities=["retrieval", "general"],
            vendor="google",
            rate_limit_per_minute=60,
            timeout_seconds=30
        )),
        (lambda: get_google_tools()[1], ToolMetadata(
            capabilities=["retrieval", "general"],
            vendor="google",
            rate_limit_per_minute=60,
            timeout_seconds=30
        )),
    ]