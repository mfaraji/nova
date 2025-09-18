"""Idempotency key management with LRU cache."""

import time
from typing import Any, Dict, Optional
from uuid import UUID

from app.logging import get_logger

logger = get_logger(__name__)


class IdempotencyCache:
    """LRU cache with TTL for idempotency keys."""
    
    def __init__(self, max_size: int = 1000, ttl_seconds: int = 3600):
        self.max_size = max_size
        self.ttl_seconds = ttl_seconds
        self._cache: Dict[str, Dict[str, Any]] = {}
        self._access_order: list[str] = []
    
    def get(self, key: str) -> Optional[Dict[str, Any]]:
        """Get value for idempotency key if not expired."""
        if key not in self._cache:
            return None
        
        entry = self._cache[key]
        
        # Check TTL
        if time.time() - entry["timestamp"] > self.ttl_seconds:
            self._remove(key)
            return None
        
        # Update access order (move to end for LRU)
        self._access_order.remove(key)
        self._access_order.append(key)
        
        logger.debug(f"Idempotency cache hit: {key}")
        return entry["data"]
    
    def set(self, key: str, data: Dict[str, Any]) -> None:
        """Set value for idempotency key."""
        # Remove if already exists
        if key in self._cache:
            self._access_order.remove(key)
        
        # Evict oldest if at capacity
        while len(self._cache) >= self.max_size:
            oldest_key = self._access_order.pop(0)
            del self._cache[oldest_key]
        
        # Add new entry
        self._cache[key] = {
            "data": data,
            "timestamp": time.time()
        }
        self._access_order.append(key)
        
        logger.debug(f"Idempotency cache set: {key}")
    
    def _remove(self, key: str) -> None:
        """Remove key from cache."""
        if key in self._cache:
            del self._cache[key]
            self._access_order.remove(key)
    
    def cleanup_expired(self) -> None:
        """Remove expired entries."""
        current_time = time.time()
        expired_keys = []
        
        for key, entry in self._cache.items():
            if current_time - entry["timestamp"] > self.ttl_seconds:
                expired_keys.append(key)
        
        for key in expired_keys:
            self._remove(key)
        
        if expired_keys:
            logger.debug(f"Cleaned up {len(expired_keys)} expired idempotency keys")
    
    def size(self) -> int:
        """Get current cache size."""
        return len(self._cache)


# Global idempotency cache instance
idempotency_cache = IdempotencyCache()
