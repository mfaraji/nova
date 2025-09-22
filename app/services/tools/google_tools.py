from __future__ import annotations
import asyncio
from typing import List, Optional
from pydantic import BaseModel, Field, validator
from langchain_core.tools import tool
from langchain_community.document_loaders import GoogleDriveLoader

from app.config import settings
from app.logging import get_logger

logger = get_logger(__name__)

# Constants
MAX_SNIPPET_LENGTH = 1000
MAX_LIMIT = 50
MIN_LIMIT = 1
RETRY_ATTEMPTS = 3
RETRY_BASE_DELAY = 1.0

def _drive_loader() -> GoogleDriveLoader:
    """Create a GoogleDriveLoader instance with proper configuration."""
    if not getattr(settings, "google_enabled", False):
        raise RuntimeError("Google Drive is not enabled")
    
    return GoogleDriveLoader(
        credentials_path=settings.google_credentials_json_path,
        token_path=getattr(settings, "google_token_path", "token.json"),
    )

async def _run_io_with_retry(fn, *args, **kwargs):
    """Run I/O operation with exponential backoff retry for Drive API errors."""
    last_exception = None
    
    for attempt in range(RETRY_ATTEMPTS):
        try:
            return await asyncio.to_thread(fn, *args, **kwargs)
        except Exception as e:
            last_exception = e
            error_str = str(e).lower()
            
            # Check if this is a retryable error
            if any(term in error_str for term in [
                "ratelimitexceeded", "backenderror", "internal error", 
                "service unavailable", "timeout", "5"
            ]):
                if attempt < RETRY_ATTEMPTS - 1:
                    delay = RETRY_BASE_DELAY * (2 ** attempt)
                    logger.warning(f"Drive API error (attempt {attempt + 1}/{RETRY_ATTEMPTS}): {e}. Retrying in {delay}s...")
                    await asyncio.sleep(delay)
                    continue
            
            # Non-retryable error or final attempt
            break
    
    # Re-raise the last exception
    raise last_exception

class DriveSearchArgs(BaseModel):
    query: str = Field(..., description="Google Drive 'q' syntax, e.g. fullText contains 'foo'")
    limit: int = Field(10, ge=MIN_LIMIT, le=MAX_LIMIT, description=f"Number of results to return ({MIN_LIMIT}-{MAX_LIMIT})")
    supports_all_drives: bool = Field(False, description="Include files from shared drives")
    include_trashed: bool = Field(False, description="Include trashed files")
    folder_id: Optional[str] = Field(None, description="Search within specific folder ID")
    mime_types: Optional[List[str]] = Field(None, description="Filter by MIME types (e.g., 'application/pdf')")
    owned_by_me: Optional[bool] = Field(None, description="Filter to files owned by me")
    shared_with_me: Optional[bool] = Field(None, description="Filter to files shared with me")
    
    @validator('query')
    def validate_query(cls, v):
        if not v or not v.strip():
            raise ValueError("Query cannot be empty")
        return v.strip()
    
    @validator('mime_types')
    def validate_mime_types(cls, v):
        if v is not None:
            # Basic MIME type validation
            for mime_type in v:
                if not isinstance(mime_type, str) or '/' not in mime_type:
                    raise ValueError(f"Invalid MIME type: {mime_type}")
        return v

class DriveGetArgs(BaseModel):
    document_id: str = Field(..., description="Google Drive file ID")
    
    @validator('document_id')
    def validate_document_id(cls, v):
        if not v or not v.strip():
            raise ValueError("Document ID cannot be empty")
        return v.strip()

# ---------- tools ----------

@tool("google_drive_search", args_schema=DriveSearchArgs)
async def google_drive_search(args: DriveSearchArgs) -> dict:
    """
    Search Google Drive using Drive API query syntax (server-side filtering).
    Example query:
      fullText contains 'design' and mimeType != 'application/vnd.google-apps.folder'
    """
    try:
        # Check if Google Drive is enabled
        if not getattr(settings, "google_enabled", False):
            return {
                "ok": False, 
                "action": "search", 
                "error": "Google Drive is not enabled",
                "documents": []
            }
        
        # Build enhanced query with filters
        query_parts = [args.query]
        
        if args.folder_id:
            query_parts.append(f"'{args.folder_id}' in parents")
        
        if args.mime_types:
            mime_conditions = [f"mimeType = '{mime}'" for mime in args.mime_types]
            query_parts.append(f"({' or '.join(mime_conditions)})")
        
        if args.owned_by_me is not None:
            if args.owned_by_me:
                query_parts.append("owners in me")
            else:
                query_parts.append("not owners in me")
        
        if args.shared_with_me is not None:
            if args.shared_with_me:
                query_parts.append("sharedWithMe")
            else:
                query_parts.append("not sharedWithMe")
        
        enhanced_query = " and ".join(query_parts)
        
        # Create scoped loader with enhanced query
        scoped = GoogleDriveLoader(
            credentials_path=settings.google_credentials_json_path,
            token_path=getattr(settings, "google_token_path", "token.json"),
            query=enhanced_query,
            supports_all_drives=args.supports_all_drives,
            include_trashed=args.include_trashed,
        )
        
        docs = await _run_io_with_retry(scoped.load)

        items = []
        for d in docs[:args.limit]:
            meta = d.metadata or {}
            content = d.page_content or ""
            is_truncated = len(content) > MAX_SNIPPET_LENGTH
            
            items.append({
                "title": meta.get("title") or meta.get("name") or "Untitled",
                "id": meta.get("id"),
                "mimeType": meta.get("mimeType"),
                "source": meta.get("source"),
                "snippet": content[:MAX_SNIPPET_LENGTH] + ("…" if is_truncated else ""),
                "truncated": is_truncated,
                "size": len(content) if content else 0,
            })

        return {
            "ok": True, 
            "action": "search", 
            "query": args.query,
            "enhanced_query": enhanced_query,
            "count": len(items), 
            "documents": items
        }

    except Exception as e:
        logger.error("Google Drive search failed: %s", e)
        return {"ok": False, "action": "search", "error": str(e), "documents": []}

@tool("google_drive_get_document", args_schema=DriveGetArgs)
async def google_drive_get_document(args: DriveGetArgs) -> dict:
    """Get a specific file's full content by Drive file ID."""
    try:
        # Check if Google Drive is enabled
        if not getattr(settings, "google_enabled", False):
            return {
                "ok": False, 
                "action": "get_document", 
                "error": "Google Drive is not enabled",
                "document_id": args.document_id
            }
        
        loader = _drive_loader()
        docs = await _run_io_with_retry(loader.load_by_id, [args.document_id])
        
        if not docs:
            return {
                "ok": False, 
                "action": "get_document", 
                "document_id": args.document_id, 
                "error": "Document not found or access denied"
            }
        
        d = docs[0]
        meta = d.metadata or {}
        content = d.page_content or ""
        
        return {
            "ok": True,
            "action": "get_document",
            "document_id": args.document_id,
            "document": {
                "title": meta.get("title") or meta.get("name") or "Untitled",
                "id": meta.get("id") or args.document_id,
                "mimeType": meta.get("mimeType"),
                "source": meta.get("source"),
                "content": content,
                "size": len(content),
                "lastModified": meta.get("modifiedTime"),
                "createdTime": meta.get("createdTime"),
                "owners": meta.get("owners", []),
            },
        }
    except Exception as e:
        logger.error("Google Drive document retrieval failed: %s", e)
        return {
            "ok": False, 
            "action": "get_document", 
            "error": str(e), 
            "document_id": args.document_id
        }

def get_google_entries():
    """Return factories + metadata for ToolRegistry."""
    from .metadata import ToolMetadata

    def f_search():
        return google_drive_search

    def f_get():
        return google_drive_get_document

    # Base metadata for Google Drive tools
    base_meta = {
        "capabilities": ["retrieval", "general"],
        "vendor": "google",
        "rate_limit_per_minute": 60,
        "timeout_seconds": 30,
        "read_write": "read"
    }
    
    return [
        (f_search, ToolMetadata(
            **base_meta,
            description="Search Google Drive using Drive query syntax with advanced filtering"
        )),
        (f_get, ToolMetadata(
            **base_meta,
            description="Fetch a Google Drive document by file ID with full content"
        )),
    ]
