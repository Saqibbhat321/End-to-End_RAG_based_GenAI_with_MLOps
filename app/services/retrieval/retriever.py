"""
Hybrid retriever combining dense (FAISS) and sparse (BM25-style keyword) search.

Dense-only mode is the default; hybrid mode fuses scores via Reciprocal Rank
Fusion (RRF) before returning the top-k candidates.
"""

from __future__ import annotations

import math
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from app.core.config import get_settings
from app.core.logging import get_logger
from app.services.embeddings.vector_store import SearchResult

if TYPE_CHECKING:
    from app.services.embeddings.embedding_service import EmbeddingService
    from app.services.embeddings.vector_store import FAISSVectorStore

logger = get_logger(__name__)
settings = get_settings()


@dataclass
class RetrievedChunk:
    """Unified representation after retrieval (before reranking)."""

    chunk_id: str
    content: str
    score: float
    document_id: str
    filename: str
    page_number: int | None
    chunk_index: int
    retrieval_method: str  # "dense" | "sparse" | "hybrid"
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "content": self.content,
            "score": self.score,
            "document_id": self.document_id,
            "filename": self.filename,
            "page_number": self.page_number,
            "chunk_index": self.chunk_index,
            "retrieval_method": self.retrieval_method,
        }


class BM25SparseRetriever:
    """
    Lightweight in-memory BM25 retriever over the FAISS metadata corpus.

    This is intentionally simple – production systems would use Elasticsearch
    or PostgreSQL full-text search. Here it gives the hybrid signal without
    an extra service dependency.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._corpus: list[dict] = []  # list of metadata dicts
        self._tf: list[dict[str, float]] = []
        self._df: dict[str, int] = defaultdict(int)
        self._avg_dl: float = 0.0

    def index(self, documents: list[dict]) -> None:
        """Build BM25 index from a list of metadata dicts with 'content' key."""
        self._corpus = documents
        self._tf = []
        self._df = defaultdict(int)
        total_len = 0

        for doc in documents:
            tokens = self._tokenize(doc.get("content", ""))
            total_len += len(tokens)
            freq: dict[str, float] = defaultdict(float)
            for t in tokens:
                freq[t] += 1.0
            self._tf.append(dict(freq))
            for t in set(tokens):
                self._df[t] += 1

        self._avg_dl = total_len / max(len(documents), 1)

    def search(self, query: str, top_k: int = 10) -> list[tuple[int, float]]:
        """Return (doc_index, bm25_score) tuples sorted by descending score."""
        if not self._corpus:
            return []

        q_tokens = self._tokenize(query)
        n = len(self._corpus)
        scores = np.zeros(n, dtype=np.float64)

        for token in q_tokens:
            if token not in self._df:
                continue
            idf = math.log((n - self._df[token] + 0.5) / (self._df[token] + 0.5) + 1)
            for i, tf_dict in enumerate(self._tf):
                if token not in tf_dict:
                    continue
                dl = sum(tf_dict.values())
                tf = tf_dict[token]
                numerator = tf * (self.k1 + 1)
                denominator = tf + self.k1 * (1 - self.b + self.b * dl / self._avg_dl)
                scores[i] += idf * numerator / denominator

        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(int(i), float(scores[i])) for i in top_indices if scores[i] > 0]

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        import re
        return re.findall(r"\b\w+\b", text.lower())


class HybridRetriever:
    """
    Retrieves candidates using dense (FAISS) + sparse (BM25) search,
    then fuses scores via Reciprocal Rank Fusion (RRF).
    """

    def __init__(
        self,
        embedding_service: "EmbeddingService",
        vector_store: "FAISSVectorStore",
        top_k: int | None = None,
        rrf_k: int = 60,
        hybrid_alpha: float = 0.7,  # weight for dense scores in hybrid
    ) -> None:
        self._embedding_service = embedding_service
        self._vector_store = vector_store
        self.top_k = top_k or settings.retrieval_top_k
        self.rrf_k = rrf_k
        self.hybrid_alpha = hybrid_alpha
        self._sparse = BM25SparseRetriever()
        self._sparse_indexed = False

    def _ensure_sparse_index(self) -> None:
        """Build BM25 index lazily from FAISS metadata store."""
        if not self._sparse_indexed:
            docs = list(self._vector_store._metadata.values())
            if docs:
                self._sparse.index(docs)
                self._sparse_indexed = True

    async def retrieve_dense(
        self,
        query: str,
        top_k: int | None = None,
        metadata_filter: dict | None = None,
    ) -> tuple[list[RetrievedChunk], float]:
        """
        Dense-only retrieval using FAISS.

        Returns (chunks, latency_ms)
        """
        k = top_k or self.top_k
        start = time.perf_counter()

        query_emb = await self._embedding_service.embed_query_async(query)
        results: list[SearchResult] = self._vector_store.search(
            query_emb, top_k=k, metadata_filter=metadata_filter
        )

        elapsed_ms = (time.perf_counter() - start) * 1000
        chunks = [self._result_to_chunk(r, "dense") for r in results]

        logger.debug(
            "Dense retrieval complete",
            query=query[:60],
            results=len(chunks),
            elapsed_ms=round(elapsed_ms, 1),
        )
        return chunks, elapsed_ms

    async def retrieve_hybrid(
        self,
        query: str,
        top_k: int | None = None,
        metadata_filter: dict | None = None,
    ) -> tuple[list[RetrievedChunk], float]:
        """
        Hybrid retrieval: dense + BM25, fused via RRF.

        Returns (chunks, latency_ms)
        """
        k = top_k or self.top_k
        start = time.perf_counter()

        # Dense
        query_emb = await self._embedding_service.embed_query_async(query)
        dense_results = self._vector_store.search(
            query_emb, top_k=k * 2, metadata_filter=metadata_filter
        )

        # Sparse
        self._ensure_sparse_index()
        sparse_results = self._sparse.search(query, top_k=k * 2)

        # RRF fusion
        rrf_scores: dict[str, float] = defaultdict(float)
        id_to_result: dict[str, SearchResult] = {}

        for rank, result in enumerate(dense_results):
            rrf_scores[result.id] += self.hybrid_alpha / (self.rrf_k + rank + 1)
            id_to_result[result.id] = result

        meta_list = list(self._vector_store._metadata.values())
        for rank, (idx, _) in enumerate(sparse_results):
            if idx < len(self._vector_store._ids):
                chunk_id = self._vector_store._ids[idx]
                rrf_scores[chunk_id] += (1 - self.hybrid_alpha) / (self.rrf_k + rank + 1)
                if chunk_id not in id_to_result and idx < len(meta_list):
                    id_to_result[chunk_id] = SearchResult(
                        id=chunk_id, score=0.0, metadata=meta_list[idx]
                    )

        fused = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:k]

        chunks: list[RetrievedChunk] = []
        for chunk_id, score in fused:
            if chunk_id in id_to_result:
                result = id_to_result[chunk_id]
                result.score = score
                chunks.append(self._result_to_chunk(result, "hybrid"))

        elapsed_ms = (time.perf_counter() - start) * 1000
        logger.debug(
            "Hybrid retrieval complete",
            query=query[:60],
            results=len(chunks),
            elapsed_ms=round(elapsed_ms, 1),
        )
        return chunks, elapsed_ms

    @staticmethod
    def _result_to_chunk(result: SearchResult, method: str) -> RetrievedChunk:
        meta = result.metadata
        return RetrievedChunk(
            chunk_id=result.id,
            content=meta.get("content", ""),
            score=result.score,
            document_id=meta.get("document_id", ""),
            filename=meta.get("filename", ""),
            page_number=meta.get("page_number"),
            chunk_index=meta.get("chunk_index", 0),
            retrieval_method=method,
            metadata=meta,
        )
