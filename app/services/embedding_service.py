"""Embedding service for semantic search."""

from __future__ import annotations

from typing import List, Optional

from openai import AsyncOpenAI

from app.config import settings
from app.logging import get_logger

logger = get_logger(__name__)


class EmbeddingService:
    """Service for generating embeddings using OpenAI."""

    def __init__(self):
        self._client: Optional[AsyncOpenAI] = None
        self._model = "text-embedding-ada-002"
        self._dimensions = 1536

    @property
    def client(self) -> AsyncOpenAI:
        """Lazy initialization of OpenAI client."""
        if self._client is None:
            if not settings.openai_api_key:
                raise ValueError("OpenAI API key not configured")
            self._client = AsyncOpenAI(api_key=settings.openai_api_key)
        return self._client

    @property
    def enabled(self) -> bool:
        """Check if embeddings are enabled."""
        return bool(settings.openai_api_key and settings.embeddings_enabled)

    async def embed_text(self, text: str) -> Optional[List[float]]:
        """Generate embedding for text."""
        if not self.enabled:
            logger.debug("Embeddings disabled, skipping embedding generation")
            return None

        if not text or not text.strip():
            return None

        try:
            response = await self.client.embeddings.create(
                model=self._model,
                input=text.strip(),
                encoding_format="float"
            )
            
            embedding = response.data[0].embedding
            logger.debug(f"Generated embedding for text: {text[:50]}...")
            return embedding

        except Exception as e:
            logger.error(f"Failed to generate embedding: {e}")
            return None

    async def embed_batch(self, texts: List[str]) -> List[Optional[List[float]]]:
        """Generate embeddings for multiple texts."""
        if not self.enabled:
            return [None] * len(texts)

        if not texts:
            return []

        # Filter out empty texts but preserve indices
        text_map = {}
        filtered_texts = []
        for i, text in enumerate(texts):
            if text and text.strip():
                text_map[len(filtered_texts)] = i
                filtered_texts.append(text.strip())

        if not filtered_texts:
            return [None] * len(texts)

        try:
            response = await self.client.embeddings.create(
                model=self._model,
                input=filtered_texts,
                encoding_format="float"
            )

            # Map results back to original indices
            results = [None] * len(texts)
            for j, embedding_data in enumerate(response.data):
                original_index = text_map[j]
                results[original_index] = embedding_data.embedding

            logger.debug(f"Generated {len(filtered_texts)} embeddings")
            return results

        except Exception as e:
            logger.error(f"Failed to generate batch embeddings: {e}")
            return [None] * len(texts)


# Global instance
embedding_service = EmbeddingService()
