# app/services/embedding_service.py
from __future__ import annotations
from abc import ABC, abstractmethod
from typing import List, Optional, Sequence

from app.config import settings
from app.logging import get_logger

logger = get_logger(__name__)

class EmbeddingProvider(ABC):
    @property
    @abstractmethod
    def model(self) -> str: ...
    @property
    @abstractmethod
    def dimensions(self) -> int: ...
    @abstractmethod
    async def embed_one(self, text: str) -> Optional[List[float]]: ...
    @abstractmethod
    async def embed_many(self, texts: Sequence[str]) -> List[Optional[List[float]]]: ...

# --- OpenAI via LangChain ---
class LCOpenAIProvider(EmbeddingProvider):
    def __init__(self, model: str = "text-embedding-3-small", dimensions: Optional[int] = None):
        from langchain_openai import OpenAIEmbeddings
        if not settings.openai_api_key:
            raise ValueError("OpenAI API key not configured")
        self._model = model
        self._dims = dimensions or (1536 if "small" in model else 3072)
        self._emb = OpenAIEmbeddings(
            model=model,
            dimensions=self._dims if "text-embedding-3" in model else None,
            api_key=settings.openai_api_key,
        )

    @property
    def model(self) -> str: return self._model
    @property
    def dimensions(self) -> int: return self._dims

    async def embed_one(self, text: str) -> Optional[List[float]]:
        try:
            return await self._emb.aembed_query(text)
        except Exception as e:
            logger.error("OpenAI aembed_query failed: %s", e)
            return None

    async def embed_many(self, texts: Sequence[str]) -> List[Optional[List[float]]]:
        if not texts: return []
        try:
            vecs = await self._emb.aembed_documents(list(texts))
            return vecs  # already aligned
        except Exception as e:
            logger.error("OpenAI aembed_documents failed: %s", e)
            return [None] * len(texts)

# --- Vertex via LangChain ---
class LCVertexProvider(EmbeddingProvider):
    """
    Model examples:
      - 'text-embedding-004' (3072 dims)
      - 'text-multilingual-embedding-002' (768 dims)
    """
    def __init__(self, model: str = "text-embedding-004", dimensions: Optional[int] = None):
        from langchain_google_vertexai import VertexAIEmbeddings
        if not (settings.gcp_project and settings.gcp_location):
            raise ValueError("Vertex AI project/location not configured")
        self._model = model
        self._dims = dimensions or (3072 if model == "text-embedding-004" else 768)
        self._emb = VertexAIEmbeddings(
            model_name=model,
            project=settings.gcp_project,
            location=settings.gcp_location,
        )

    @property
    def model(self) -> str: return self._model
    @property
    def dimensions(self) -> int: return self._dims

    async def embed_one(self, text: str) -> Optional[List[float]]:
        try:
            return await self._emb.aembed_query(text)
        except Exception as e:
            logger.error("Vertex aembed_query failed: %s", e)
            return None

    async def embed_many(self, texts: Sequence[str]) -> List[Optional[List[float]]]:
        if not texts: return []
        try:
            vecs = await self._emb.aembed_documents(list(texts))
            return vecs
        except Exception as e:
            logger.error("Vertex aembed_documents failed: %s", e)
            return [None] * len(texts)

# --- factory + façade (same as before, simplified) ---
def _make_provider() -> EmbeddingProvider:
    provider = (settings.embeddings_provider or "openai").lower()
    if provider == "openai":
        return LCOpenAIProvider(
            model=settings.embeddings_model or "text-embedding-3-small",
            dimensions=getattr(settings, "embeddings_dimensions", None),
        )
    if provider in ("vertex", "vertexai", "gcp"):
        return LCVertexProvider(
            model=settings.embeddings_model or "text-embedding-004",
            dimensions=getattr(settings, "embeddings_dimensions", None),
        )
    raise ValueError(f"Unsupported embeddings_provider: {provider}")

class EmbeddingService:
    def __init__(self):
        self._provider: Optional[EmbeddingProvider] = None
        self._enabled: bool = bool(getattr(settings, "embeddings_enabled", True))
        self._max_chars: int = getattr(settings, "embeddings_max_chars", 8000)
        self._batch_size: int = getattr(settings, "embeddings_batch_size", 128)

    @property
    def enabled(self) -> bool: return self._enabled
    @property
    def provider(self) -> EmbeddingProvider:
        if self._provider is None:
            self._provider = _make_provider()
        return self._provider
    
    @property
    def dimensions(self) -> int:
        """Get the embedding dimensions for the configured provider."""
        return self.provider.dimensions

    def _prep(self, s: str) -> str:
        s = (s or "").strip()
        return s[:self._max_chars]

    async def embed_text(self, text: str) -> Optional[List[float]]:
        if not self.enabled: return None
        t = self._prep(text)
        if not t: return None
        
        import time
        from app.logging import get_logger
        logger = get_logger(__name__)
        
        embed_start = time.time()
        try:
            result = await self.provider.embed_one(t)
            embed_time = (time.time() - embed_start) * 1000
            logger.info(f"🔧 EMBEDDING_TIMING: embed_text={embed_time:.1f}ms (chars={len(t)}, provider={self.provider.model})")
            return result
        except Exception as e:
            embed_time = (time.time() - embed_start) * 1000
            logger.warning(f"🔧 EMBEDDING_TIMING: embed_text={embed_time:.1f}ms -> FAILED: {e}")
            return None

    async def embed_batch(self, texts: List[str]) -> List[Optional[List[float]]]:
        if not self.enabled: return [None] * len(texts)
        if not texts: return []
        out: List[Optional[List[float]]] = [None] * len(texts)
        # chunk for very long lists
        for i in range(0, len(texts), self._batch_size):
            chunk = [self._prep(x) for x in texts[i:i+self._batch_size]]
            try:
                vecs = await self.provider.embed_many(chunk)
            except Exception:
                vecs = [None] * len(chunk)
            for j, v in enumerate(vecs):
                out[i + j] = v
        return out

embedding_service = EmbeddingService()