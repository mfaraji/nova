"""Confluence tools using LangChain Community."""

from typing import List

from langchain_community.document_loaders import ConfluenceLoader
from langchain_core.tools import BaseTool, tool

from app.config import settings
from app.logging import get_logger

logger = get_logger(__name__)


def get_confluence_tools() -> List[BaseTool]:
    """Get configured Confluence tools from LangChain Community."""
    
    if not settings.confluence_enabled:
        logger.debug("Confluence not configured, returning mock tools")
        return get_mock_confluence_tools()
    
    try:
        # Initialize Confluence loader
        confluence_loader = ConfluenceLoader(
            url=settings.confluence_base_url,
            username=settings.confluence_email,
            api_key=settings.confluence_token,
            cloud=True
        )
        
        @tool
        def confluence_search(query: str, space_key: str = None, limit: int = 10) -> str:
            """Search Confluence pages for content.
            Args:
                query: Search query string
                space_key: Optional space key to limit search
                limit: Maximum number of results to return
            """
            try:
                # Load documents from Confluence
                documents = confluence_loader.load()
                
                # Filter based on query
                filtered_docs = []
                for doc in documents:
                    if (query.lower() in doc.page_content.lower() or 
                        query.lower() in doc.metadata.get("title", "").lower()):
                        if not space_key or doc.metadata.get("space") == space_key:
                            filtered_docs.append({
                                "title": doc.metadata.get("title", "Unknown"),
                                "url": doc.metadata.get("source", ""),
                                "content": doc.page_content[:500] + "..." if len(doc.page_content) > 500 else doc.page_content,
                                "space": doc.metadata.get("space", "")
                            })
                            
                        if len(filtered_docs) >= limit:
                            break
                
                if filtered_docs:
                    result = f"Found {len(filtered_docs)} Confluence pages:\n"
                    for doc in filtered_docs:
                        result += f"- **{doc['title']}** ({doc['space']})\n  {doc['content'][:200]}...\n  {doc['url']}\n\n"
                    return result
                else:
                    return f"No Confluence pages found for query: {query}"
                    
            except Exception as e:
                logger.error(f"Confluence search failed: {e}")
                return f"Error searching Confluence: {str(e)}"
        
        @tool
        def confluence_get_page(page_id: str) -> str:
            """Get content of a specific Confluence page by ID."""
            try:
                # This would require additional implementation with REST API
                return f"Confluence page content for ID: {page_id} (requires REST API implementation)"
            except Exception as e:
                return f"Error retrieving Confluence page: {str(e)}"
        
        tools = [confluence_search, confluence_get_page]
        
        logger.info(f"Initialized {len(tools)} Confluence tools")
        return tools
        
    except Exception as e:
        logger.error(f"Failed to initialize Confluence tools: {e}")
        return get_mock_confluence_tools()


def get_mock_confluence_tools() -> List[BaseTool]:
    """Get mock Confluence tools for testing when Confluence is not configured."""
    
    @tool
    def mock_confluence_search(query: str, space_key: str = None, limit: int = 10) -> str:
        """Mock Confluence search tool."""
        space_info = f" in space {space_key}" if space_key else ""
        return f"""Found 2 mock Confluence pages for "{query}"{space_info}:

- **Mock API Documentation** (DEV)
  This is mock content about {query}. It contains detailed information about API endpoints, authentication, and usage examples.
  https://yourcompany.atlassian.net/wiki/spaces/DEV/pages/123456

- **Mock Project Requirements** (PROJ)
  Mock requirements document related to {query}. Includes user stories, acceptance criteria, and technical specifications.
  https://yourcompany.atlassian.net/wiki/spaces/PROJ/pages/789012

Configure Confluence for real results."""
    
    @tool
    def mock_confluence_get_page(page_id: str) -> str:
        """Mock Confluence page retrieval tool."""
        return f"""**Mock Confluence Page {page_id}**

This is mock content for Confluence page {page_id}. In a real implementation, this would contain the actual page content from Confluence.

## Key Points:
- Mock bullet point 1 with important information
- Mock bullet point 2 with additional details
- Mock bullet point 3 with conclusions

## Technical Details:
Mock technical content that would be relevant to the page topic.

Configure Confluence for real page content.

Source: https://yourcompany.atlassian.net/wiki/pages/viewpage.action?pageId={page_id}"""
    
    return [mock_confluence_search, mock_confluence_get_page]