"""
Embedding service supporting multiple sentence-transformer models.

Supports
--------
- sentence-transformers/all-MiniLM-L6-v2   (384d)
- BAAI/bge-small-en-v1.5                   (384d)
- BAAI/bge-base-en-v1.5                    (768d)

All models are cached in memory after first load.
"""

from __future__ import annotations

import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from typing import Any

import numpy as np

from app.core.config import get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)
settings = get_settings()

_SUPPORTED_MODELS: dict[str, int] = {
    "sentence-transformers/all-MiniLM-L6-v2": 384,
    "BAAI/bge-small-en-v1.5": 384,
    "BAAI/bge-base-en-v1.5": 768,
}

# BGE models need a query prefix for retrieval tasks
_BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class EmbeddingService:
    """
    Wraps sentence-transformers with async support, batching, and BGE prefix handling.
    """

    def __init__(
        self,
        model_name: str | None = None,
        batch_size: int | None = None,
        cache_dir: str | None = None,
    ) -> None:
        self.model_name = model_name or settings.default_embedding_model
        self.batch_size = batch_size or settings.embedding_batch_size
        self.cache_dir = cache_dir or settings.embedding_cache_dir
        self._model: Any = None
        self._executor = ThreadPoolExecutor(max_workers=2)

        if self.model_name not in _SUPPORTED_MODELS:
            logger.warning(
                "Embedding model not in known list; proceeding anyway",
                model=self.model_name,
            )
        self._embedding_dim = _SUPPORTED_MODELS.get(self.model_name, 384)

    @property
    def embedding_dim(self) -> int:
        return self._embedding_dim

    def _load_model(self) -> Any:
        """Lazy-load the sentence-transformers model."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading embedding model", model=self.model_name)
            start = time.perf_counter()
            self._model = SentenceTransformer(
                self.model_name, cache_folder=self.cache_dir
            )
            elapsed = time.perf_counter() - start
            logger.info(
                "Embedding model loaded",
                model=self.model_name,
                elapsed_s=round(elapsed, 2),
            )
        return self._model

    def _is_bge(self) -> bool:
        return "bge" in self.model_name.lower()

    def embed_texts(
        self, texts: list[str], is_query: bool = False
    ) -> np.ndarray:
        """
        Synchronously embed a list of texts.

        Parameters
        ----------
        texts     : List of strings to embed
        is_query  : If True and model is BGE, prepend query prefix

        Returns
        -------
        np.ndarray of shape (n, embedding_dim), dtype float32
        """
        if not texts:
            return np.empty((0, self._embedding_dim), dtype=np.float32)

        model = self._load_model()

        processed = texts
        if is_query and self._is_bge():
            processed = [_BGE_QUERY_PREFIX + t for t in texts]

        start = time.perf_counter()
        embeddings = model.encode(
            processed,
            batch_size=self.batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        elapsed_ms = (time.perf_counter() - start) * 1000

        logger.debug(
            "Texts embedded",
            count=len(texts),
            elapsed_ms=round(elapsed_ms, 1),
            model=self.model_name,
        )
        return embeddings.astype(np.float32)

    async def embed_texts_async(
        self, texts: list[str], is_query: bool = False
    ) -> np.ndarray:
        """Async wrapper – runs embedding in a thread pool to avoid blocking the event loop."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            self._executor, lambda: self.embed_texts(texts, is_query=is_query)
        )

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query string. Returns shape (1, dim)."""
        return self.embed_texts([query], is_query=True)

    async def embed_query_async(self, query: str) -> np.ndarray:
        """Async single-query embedding."""
        return await self.embed_texts_async([query], is_query=True)

    def get_model_info(self) -> dict:
        """Return metadata about the loaded model."""
        return {
            "model_name": self.model_name,
            "embedding_dim": self._embedding_dim,
            "batch_size": self.batch_size,
            "is_bge": self._is_bge(),
            "model_loaded": self._model is not None,
        }


@lru_cache(maxsize=4)
def get_embedding_service(model_name: str | None = None) -> EmbeddingService:
    """Return a cached EmbeddingService instance for the given model."""
    return EmbeddingService(model_name=model_name)
