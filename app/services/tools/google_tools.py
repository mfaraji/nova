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
        def google_drive_search(query: str, limit: int = 10) -> str:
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
                
                if filtered_docs:
                    result = f"Found {len(filtered_docs)} Google Drive documents:\n"
                    for doc in filtered_docs:
                        result += f"- **{doc['title']}** ({doc['type']})\n  {doc['content'][:200]}...\n  {doc['url']}\n\n"
                    return result
                else:
                    return f"No Google Drive documents found for query: {query}"
                    
            except Exception as e:
                logger.error(f"Google Drive search failed: {e}")
                return f"Error searching Google Drive: {str(e)}"
        
        @tool
        def google_drive_get_document(document_id: str) -> str:
            """Get content of a specific Google Drive document by ID."""
            try:
                documents = drive_loader.load_by_id([document_id])
                
                if not documents:
                    return f"Google Drive document not found: {document_id}"
                
                doc = documents[0]
                return f"""**{doc.metadata.get('title', 'Unknown')}**

{doc.page_content}

Source: {doc.metadata.get('source', 'Unknown')}
Type: {doc.metadata.get('type', 'unknown')}"""
                
            except Exception as e:
                logger.error(f"Google Drive document retrieval failed: {e}")
                return f"Error retrieving Google Drive document: {str(e)}"
        
        tools = [google_drive_search, google_drive_get_document]
        
        logger.info(f"Initialized {len(tools)} Google Drive tools")
        return tools
        
    except Exception as e:
        logger.error(f"Failed to initialize Google Drive tools: {e}")
        return get_mock_google_tools()


def get_mock_google_tools() -> List[BaseTool]:
    """Get mock Google Drive tools for testing when Google is not configured."""
    
    @tool
    def mock_google_drive_search(query: str, limit: int = 10) -> str:
        """Mock Google Drive search tool."""
        return f"""Found 2 mock Google Drive documents for "{query}":

- **Mock Project Plan** (Google Docs)
  This is mock content about {query}. It contains project timelines, milestones, and resource allocation details for the upcoming quarter.
  https://docs.google.com/document/d/mock123

- **Mock Technical Design** (Google Docs)
  Mock technical design document related to {query}. Includes system architecture, database schema, and API specifications.
  https://docs.google.com/document/d/mock456

Configure Google Drive for real results."""
    
    @tool
    def mock_google_drive_get_document(document_id: str) -> str:
        """Mock Google Drive document retrieval tool."""
        return f"""**Mock Google Document {document_id}**

This is mock content for Google Drive document {document_id}. In a real implementation, this would contain the actual document content from Google Drive.

## Executive Summary:
Mock summary content that provides an overview of the document's purpose and key findings.

## Detailed Content:
- Mock section with detailed analysis
- Mock data and metrics
- Mock recommendations and next steps

## Conclusion:
Mock conclusion summarizing the key points and proposed actions.

Configure Google Drive for real document content.

Source: https://docs.google.com/document/d/{document_id}
Type: document"""
    
    return [mock_google_drive_search, mock_google_drive_get_document]