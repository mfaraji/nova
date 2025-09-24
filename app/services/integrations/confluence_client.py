from __future__ import annotations

import asyncio
import time
from typing import Any, Dict, List, Optional
from pydantic import BaseModel
from app.config import settings
from app.logging import get_logger

logger = get_logger(__name__)

DEFAULT_EXPAND = "body.storage,version,space"

class ConfluencePage(BaseModel):
    id: str
    title: str
    space: Optional[str] = None
    url: Optional[str] = None
    version: Optional[int] = None
    last_updated: Optional[str] = None
    body_html: Optional[str] = None
    excerpt: Optional[str] = None
    access_restricted: bool = False

class ConfluenceSearchHit(BaseModel):
    id: str
    title: str
    space: Optional[str] = None
    url: Optional[str] = None
    version: Optional[int] = None
    last_updated: Optional[str] = None
    excerpt: Optional[str] = None
    access_restricted: bool = False

class ConfluenceAttachment(BaseModel):
    id: str
    title: str
    media_type: Optional[str] = None
    download_url: Optional[str] = None

class ConfluenceClient:
    """Async wrapper around the official atlassian-python-api Confluence client with caching and rate limiting."""

    def __init__(self, timeout_s: float = 30, retries: int = 2, backoff: float = 0.5) -> None:
        self._conf: Optional[Any] = None
        self._timeout_s = timeout_s
        self._retries = retries
        self._backoff = backoff

        self._base = getattr(settings, "confluence_base_url", "").rstrip("/")
        self._email = getattr(settings, "confluence_email", None)
        self._token = getattr(settings, "confluence_token", None)
        
        # Caching
        self._page_cache: Dict[str, Dict[str, Any]] = {}
        self._cache_ttl = 300  # 5 minutes cache TTL
        
        # Rate limiting
        self._last_request_time = 0
        self._min_request_interval = 0.1  # Start with 100ms between requests
        self._rate_limit_backoff = 1.0  # Initial rate limit backoff
        self._max_rate_limit_backoff = 60.0  # Max 60 seconds between requests

    def _ensure(self):
        if self._conf is None:
            if not getattr(settings, "confluence_enabled", False):
                raise RuntimeError("Confluence not configured/enabled")
            from atlassian import Confluence  # lazy import
            self._conf = Confluence(
                url=self._base,
                username=self._email,
                password=self._token,
                cloud=True,
                timeout=self._timeout_s,
            )
        return self._conf

    def _get_cache_key(self, method: str, *args, **kwargs) -> str:
        """Generate cache key for method and arguments."""
        import hashlib
        key_data = f"{method}:{str(args)}:{str(sorted(kwargs.items()))}"
        return hashlib.md5(key_data.encode()).hexdigest()
    
    def _is_cache_valid(self, cache_entry: Dict[str, Any]) -> bool:
        """Check if cache entry is still valid."""
        return time.time() - cache_entry.get("timestamp", 0) < self._cache_ttl
    
    def _get_from_cache(self, cache_key: str) -> Optional[Any]:
        """Get data from cache if valid."""
        if cache_key in self._page_cache:
            entry = self._page_cache[cache_key]
            if self._is_cache_valid(entry):
                logger.debug(f"Cache hit for key: {cache_key}")
                return entry["data"]
            else:
                # Remove expired entry
                del self._page_cache[cache_key]
        return None
    
    def _set_cache(self, cache_key: str, data: Any) -> None:
        """Store data in cache."""
        self._page_cache[cache_key] = {
            "data": data,
            "timestamp": time.time()
        }
        logger.debug(f"Cached data for key: {cache_key}")
    
    async def _rate_limit_delay(self):
        """Apply rate limiting delay."""
        current_time = time.time()
        time_since_last = current_time - self._last_request_time
        
        if time_since_last < self._min_request_interval:
            delay = self._min_request_interval - time_since_last
            logger.debug(f"Rate limiting: waiting {delay:.2f}s")
            await asyncio.sleep(delay)
        
        self._last_request_time = time.time()

    async def _with_timeout(self, coro, timeout_s: Optional[float] = None):
        async with asyncio.timeout(timeout_s or self._timeout_s):
            return await coro

    async def _retry(self, fn, *args, **kwargs):
        last = None
        for i in range(self._retries + 1):
            try:
                # Apply rate limiting before each request
                await self._rate_limit_delay()
                result = await self._with_timeout(asyncio.to_thread(fn, *args, **kwargs))
                
                # Reset rate limit backoff on success
                self._rate_limit_backoff = 1.0
                self._min_request_interval = 0.1
                
                return result
            except Exception as e:
                last = e
                error_str = str(e).lower()
                
                # Handle rate limiting
                if "429" in error_str or "rate limit" in error_str:
                    self._rate_limit_backoff = min(self._rate_limit_backoff * 2, self._max_rate_limit_backoff)
                    self._min_request_interval = self._rate_limit_backoff
                    logger.warning(f"Rate limited by Confluence API. Backing off to {self._rate_limit_backoff}s")
                
                if i < self._retries:
                    delay = (i + 1) * self._backoff
                    # Use rate limit backoff if we hit rate limits
                    if "429" in error_str or "rate limit" in error_str:
                        delay = max(delay, self._rate_limit_backoff)
                    
                    logger.warning(
                        "Confluence op failed (%s/%s): %s — retrying in %.2fs",
                        i + 1, self._retries + 1, e, delay
                    )
                    await asyncio.sleep(delay)
        raise last

    # ---------- Normalizers ----------

    def _page_url(self, page_id: str) -> Optional[str]:
        if not self._base:
            return None
        # Cloud URL pattern (this produces a stable link even if title changes)
        return f"{self._base}/pages/{page_id}"

    def _clean_confluence_content(self, html_content: str) -> str:
        """Clean Confluence HTML content by removing macros and converting to plain text."""
        if not html_content:
            return ""
        
        import re
        
        # Remove Confluence macros (both self-closing and paired)
        # Examples: <ac:structured-macro>, <ac:parameter>, <ac:rich-text-body>, etc.
        html_content = re.sub(r'<ac:[^>]*/?>', '', html_content)
        html_content = re.sub(r'</ac:[^>]*>', '', html_content)
        
        # Remove other Confluence-specific elements
        html_content = re.sub(r'<ri:[^>]*/?>', '', html_content)
        html_content = re.sub(r'</ri:[^>]*>', '', html_content)
        
        # Remove HTML comments
        html_content = re.sub(r'<!--.*?-->', '', html_content, flags=re.DOTALL)
        
        # Convert common HTML entities
        html_content = html_content.replace('&nbsp;', ' ')
        html_content = html_content.replace('&lt;', '<')
        html_content = html_content.replace('&gt;', '>')
        html_content = html_content.replace('&amp;', '&')
        html_content = html_content.replace('&quot;', '"')
        html_content = html_content.replace('&#39;', "'")
        
        # Replace block elements with newlines
        html_content = re.sub(r'</?(div|p|br|h[1-6]|li|ul|ol)[^>]*>', '\n', html_content)
        
        # Remove remaining HTML tags
        html_content = re.sub(r'<[^>]+>', '', html_content)
        
        # Clean up whitespace
        html_content = re.sub(r'\n\s*\n', '\n\n', html_content)  # Multiple newlines to double
        html_content = re.sub(r'[ \t]+', ' ', html_content)       # Multiple spaces to single
        html_content = html_content.strip()
        
        return html_content

    def _norm_page(self, raw: Dict[str, Any]) -> ConfluencePage:
        body_html = None
        version = None
        space_key = None
        last_updated = None
        excerpt = None
        access_restricted = False
        
        try:
            body_html = (((raw.get("body") or {}).get("storage") or {}).get("value"))
            version_info = raw.get("version") or {}
            version = version_info.get("number")
            last_updated = version_info.get("when")
            space_key = ((raw.get("space") or {}).get("key"))
            
            # Create clean excerpt from body_html if available
            if body_html:
                clean_text = self._clean_confluence_content(body_html)
                excerpt = clean_text[:200] + "..." if len(clean_text) > 200 else clean_text
        except Exception as e:
            # Check for access restrictions
            if "permission" in str(e).lower() or "403" in str(e) or "404" in str(e):
                access_restricted = True

        return ConfluencePage(
            id=str(raw.get("id")),
            title=raw.get("title") or "",
            space=space_key,
            url=self._page_url(str(raw.get("id"))),
            version=version,
            last_updated=last_updated,
            body_html=body_html,
            excerpt=excerpt,
            access_restricted=access_restricted
        )

    def _norm_search_hit(self, raw: Dict[str, Any]) -> ConfluenceSearchHit:
        # The search endpoint returns "content" objects and sometimes "excerpt"
        content = raw.get("content") or {}
        page_id = str(content.get("id") or raw.get("id") or "")
        title = content.get("title") or raw.get("title") or ""
        space_key = ((content.get("space") or {}).get("key"))
        excerpt = raw.get("excerpt")
        
        # Extract version and last updated from content if available
        version = None
        last_updated = None
        try:
            version_info = content.get("version") or {}
            version = version_info.get("number")
            last_updated = version_info.get("when")
        except Exception:
            pass
        
        return ConfluenceSearchHit(
            id=page_id,
            title=title,
            space=space_key,
            url=self._page_url(page_id),
            version=version,
            last_updated=last_updated,
            excerpt=excerpt
        )

    def _norm_attachment(self, raw: Dict[str, Any]) -> ConfluenceAttachment:
        links = raw.get("_links") or {}
        return ConfluenceAttachment(
            id=str(raw.get("id")),
            title=raw.get("title") or "",
            media_type=raw.get("metadata", {}).get("mediaType"),
            download_url=(self._base + links.get("download")) if links.get("download") else None,
        )

    # ---------- READ APIs ----------

    async def search(self, cql: str, *, limit: int = 25) -> List[ConfluenceSearchHit]:
        """
        Full-text/CQL search. CQL example:
        'type=page AND text ~ "deployment" AND space=ENG'
        """
        conf = self._ensure()

        def _call():
            # atlassian-python-api: get_all_content_for_space / cql
            # Prefer cql() for flexible queries with expanded metadata:
            return conf.cql(cql, limit=limit, expand="version,space")  # returns dict with 'results'
        resp = await self._retry(_call)
        results = resp.get("results") or []
        return [self._norm_search_hit(r) for r in results]

    async def get_page(self, page_id: str, *, expand: str = DEFAULT_EXPAND) -> ConfluencePage:
        # Check cache first
        cache_key = self._get_cache_key("get_page", page_id, expand=expand)
        cached_result = self._get_from_cache(cache_key)
        if cached_result is not None:
            return self._norm_page(cached_result)
        
        conf = self._ensure()
        raw = await self._retry(conf.get_page_by_id, page_id, expand=expand)
        
        # Cache the raw result
        self._set_cache(cache_key, raw)
        
        return self._norm_page(raw)

    async def get_children(self, page_id: str, *, expand: str = "version") -> List[ConfluencePage]:
        conf = self._ensure()
        raw = await self._retry(conf.get_page_child_by_type, page_id, type="page", expand=expand)
        # returns list of pages (dicts)
        return [self._norm_page(r) for r in (raw or [])]

    async def get_attachments(self, page_id: str, *, limit: int = 50) -> List[ConfluenceAttachment]:
        conf = self._ensure()
        raw = await self._retry(conf.get_attachments_from_content, page_id, start=0, limit=limit)
        results = (raw or {}).get("results") or []
        return [self._norm_attachment(r) for r in results]


# Global instance (optional)
confluence_client = ConfluenceClient()