# app/services/tools/confluence_tools.py
from __future__ import annotations

from pydantic import BaseModel, Field, conint
from langchain_core.tools import tool

from app.logging import get_logger
from app.services.integrations.confluence_client import confluence_client

logger = get_logger(__name__)

class CQLSearchArgs(BaseModel):
    cql: str = Field(..., description='Confluence Query Language string, e.g. `type=page AND text ~ "runbook"`')
    limit: conint(ge=1, le=50) = 25

class GetPageArgs(BaseModel):
    page_id: str = Field(..., description="Confluence page id")
    expand: str = Field(default="body.storage,version,space")

class GetChildrenArgs(BaseModel):
    page_id: str
    expand: str = "version"

class GetAttachmentsArgs(BaseModel):
    page_id: str
    limit: conint(ge=1, le=100) = 50

# -------- Tools --------

def _rank_confluence_results(results: list, query_terms: str = "") -> list:
    """Rank Confluence results by relevance, canonical spaces, and recency."""
    
    # Define canonical spaces for common topics
    CANONICAL_SPACES = {
        "data fabric": ["DATA", "ENG", "DATAFABRIC"],
        "deployment": ["DEVOPS", "ENG", "INFRA"],
        "api": ["ENG", "DEV", "API"],
        "security": ["SEC", "SECURITY", "ENG"],
    }
    
    # Determine if query matches canonical topics
    query_lower = query_terms.lower()
    canonical_spaces = []
    for topic, spaces in CANONICAL_SPACES.items():
        if topic in query_lower:
            canonical_spaces.extend(spaces)
            break
    
    def calculate_score(result):
        score = 0
        
        # Canonical space bonus (highest priority)
        space = result.get("space", "").upper()
        if space in canonical_spaces:
            score += 1000  # High priority for canonical spaces
        
        # Recency bonus based on version and last_updated
        version = result.get("version", 0) or 0
        if version:
            score += min(version * 10, 100)  # Cap version bonus at 100
        
        # Recent update bonus
        last_updated = result.get("last_updated", "")
        if last_updated:
            try:
                from datetime import datetime
                updated_date = datetime.fromisoformat(last_updated.replace('Z', '+00:00'))
                days_old = (datetime.now().astimezone() - updated_date).days
                # More recent = higher score, with diminishing returns
                recency_score = max(0, 50 - (days_old // 7))  # Lose points for each week old
                score += recency_score
            except:
                pass  # Skip if date parsing fails
        
        # Access penalty
        if result.get("access_restricted", False):
            score -= 500  # Penalize restricted access
        
        return score
    
    # Sort by calculated score (descending)
    ranked_results = sorted(results, key=calculate_score, reverse=True)
    return ranked_results

@tool("confluence_search", args_schema=CQLSearchArgs)
async def confluence_search(cql: str, limit: int = 25) -> dict:
    """Search Confluence using CQL. Returns ranked hits with enhanced metadata, prioritizing canonical spaces and recency."""
    try:
        hits = await confluence_client.search(cql, limit=limit)
        enhanced_results = []
        
        # Enhance top results with detailed metadata (limit to top 10 for performance)
        top_hits = hits[:min(10, len(hits))]
        for hit in top_hits:
            try:
                # Fetch detailed page info for enhanced metadata
                page_detail = await confluence_client.get_page(hit.id, expand="body.storage,version,space")
                enhanced_hit = {
                    "id": hit.id,
                    "title": hit.title,
                    "space": page_detail.space or hit.space,
                    "url": hit.url,
                    "version": page_detail.version,
                    "last_updated": page_detail.last_updated,
                    "excerpt": page_detail.excerpt or hit.excerpt,
                    "access_restricted": page_detail.access_restricted,
                }
                enhanced_results.append(enhanced_hit)
            except Exception as detail_error:
                logger.warning(f"Failed to enhance metadata for page {hit.id}: {detail_error}")
                # Fall back to basic search result with access restriction flag
                basic_result = hit.model_dump()
                basic_result["access_restricted"] = "permission" in str(detail_error).lower() or "404" in str(detail_error)
                enhanced_results.append(basic_result)
        
        # Add remaining results without enhancement to avoid too many API calls
        remaining_hits = hits[10:]
        for hit in remaining_hits:
            enhanced_results.append(hit.model_dump())
        
        # Rank results by relevance, canonical spaces, and recency
        ranked_results = _rank_confluence_results(enhanced_results, cql)
        
        return {
            "ok": True,
            "action": "search",
            "cql": cql,
            "count": len(hits),
            "results": ranked_results,
            "enhanced_count": len(top_hits),
            "ranked": True,
        }
    except Exception as e:
        logger.error("confluence_search error: %s", e)
        return {"ok": False, "action": "search", "cql": cql, "error": str(e)}

@tool("confluence_get_page", args_schema=GetPageArgs)
async def confluence_get_page(page_id: str, expand: str = "body.storage,version,space") -> dict:
    """Fetch a specific page by id, including HTML body (storage), version, and space if requested in expand."""
    try:
        page = await confluence_client.get_page(page_id, expand=expand)
        return {
            "ok": True,
            "action": "get_page",
            "page_id": page_id,
            "page": page.model_dump(),
        }
    except Exception as e:
        logger.error("confluence_get_page error: %s", e)
        return {"ok": False, "action": "get_page", "page_id": page_id, "error": str(e)}

@tool("confluence_get_children", args_schema=GetChildrenArgs)
async def confluence_get_children(page_id: str, expand: str = "version") -> dict:
    """List child pages for a page id. Returns normalized child pages."""
    try:
        children = await confluence_client.get_children(page_id, expand=expand)
        return {
            "ok": True,
            "action": "get_children",
            "page_id": page_id,
            "count": len(children),
            "children": [c.model_dump() for c in children],
        }
    except Exception as e:
        logger.error("confluence_get_children error: %s", e)
        return {"ok": False, "action": "get_children", "page_id": page_id, "error": str(e)}

@tool("confluence_get_attachments", args_schema=GetAttachmentsArgs)
async def confluence_get_attachments(page_id: str, limit: int = 50) -> dict:
    """List attachments for a page id (id, title, media_type, download_url)."""
    try:
        atts = await confluence_client.get_attachments(page_id, limit=limit)
        return {
            "ok": True,
            "action": "get_attachments",
            "page_id": page_id,
            "count": len(atts),
            "attachments": [a.model_dump() for a in atts],
        }
    except Exception as e:
        logger.error("confluence_get_attachments error: %s", e)
        return {"ok": False, "action": "get_attachments", "page_id": page_id, "error": str(e)}

# -------- Registry entries (optional convenience) --------

def get_confluence_entries():
    """Return factories + metadata dicts for your ToolRegistry."""
    from .metadata import ToolMetadata  # your existing struct/dataclass

    meta = {
        "capabilities": ["retrieval", "general"],
        "vendor": "atlassian",
        "rate_limit_per_minute": 60,
        "timeout_seconds": 30,
    }
    return [
        (lambda: confluence_search,        ToolMetadata(**meta)),
        (lambda: confluence_get_page,      ToolMetadata(**meta)),
        (lambda: confluence_get_children,  ToolMetadata(**meta)),
        (lambda: confluence_get_attachments, ToolMetadata(**meta)),
    ]