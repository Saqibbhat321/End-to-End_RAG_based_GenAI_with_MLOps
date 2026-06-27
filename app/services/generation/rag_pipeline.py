"""
End-to-end RAG pipeline orchestrator.

Pipeline stages
---------------
1.  Embed query
2.  Dense or hybrid retrieval (FAISS)
3.  Cross-encoder reranking
4.  Context building with source citations
5.  LLM generation
6.  Telemetry logging (PostgreSQL + MLflow)
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.logging import get_logger
from app.models.conversation import Query
from app.services.generation.llm_client import LLMClient, LLMResponse
from app.services.retrieval.retriever import HybridRetriever, RetrievedChunk

if TYPE_CHECKING:
    from app.services.embeddings.embedding_service import EmbeddingService
    from app.services.embeddings.vector_store import FAISSVectorStore
    from app.services.reranking.reranker import CrossEncoderReranker

logger = get_logger(__name__)
settings = get_settings()


@dataclass
class RAGSource:
    """A single document source cited in the answer."""

    document_id: str
    filename: str
    chunk_id: str
    chunk_index: int
    page_number: int | None
    relevance_score: float
    content_preview: str

    def to_dict(self) -> dict:
        return {
            "document_id": self.document_id,
            "filename": self.filename,
            "chunk_id": self.chunk_id,
            "chunk_index": self.chunk_index,
            "page_number": self.page_number,
            "relevance_score": round(self.relevance_score, 4),
            "content_preview": self.content_preview[:300],
        }


@dataclass
class RAGResponse:
    """Complete response from the RAG pipeline."""

    answer: str
    sources: list[RAGSource]
    question: str
    model_used: str
    embedding_model: str
    retrieval_method: str

    # Telemetry
    retrieval_latency_ms: float = 0.0
    reranking_latency_ms: float = 0.0
    generation_latency_ms: float = 0.0
    total_latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    top_k_retrieved: int = 0
    top_k_reranked: int = 0
    query_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    mlflow_run_id: str | None = None

    def to_dict(self) -> dict:
        return {
            "answer": self.answer,
            "sources": [s.to_dict() for s in self.sources],
            "question": self.question,
            "model_used": self.model_used,
            "embedding_model": self.embedding_model,
            "retrieval_method": self.retrieval_method,
            "query_id": self.query_id,
            "telemetry": {
                "retrieval_latency_ms": self.retrieval_latency_ms,
                "reranking_latency_ms": self.reranking_latency_ms,
                "generation_latency_ms": self.generation_latency_ms,
                "total_latency_ms": self.total_latency_ms,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "top_k_retrieved": self.top_k_retrieved,
                "top_k_reranked": self.top_k_reranked,
            },
        }


class RAGPipeline:
    """
    Orchestrates the complete Retrieve-Augment-Generate lifecycle.
    """

    def __init__(
        self,
        embedding_service: "EmbeddingService",
        vector_store: "FAISSVectorStore",
        reranker: "CrossEncoderReranker",
        llm_client: LLMClient,
        retrieval_top_k: int | None = None,
        reranker_top_k: int | None = None,
        use_hybrid: bool = True,
    ) -> None:
        self._retriever = HybridRetriever(
            embedding_service=embedding_service,
            vector_store=vector_store,
            top_k=retrieval_top_k or settings.retrieval_top_k,
        )
        self._reranker = reranker
        self._llm = llm_client
        self._retrieval_top_k = retrieval_top_k or settings.retrieval_top_k
        self._reranker_top_k = reranker_top_k or settings.reranker_top_k
        self._use_hybrid = use_hybrid
        self._embedding_service = embedding_service

    async def query(
        self,
        question: str,
        conversation_history: list[dict] | None = None,
        metadata_filter: dict | None = None,
        use_hybrid: bool | None = None,
        db: AsyncSession | None = None,
        user_id: str | None = None,
        conversation_id: str | None = None,
    ) -> RAGResponse:
        """
        Execute the full RAG pipeline for a user question.

        Parameters
        ----------
        question             : natural language question
        conversation_history : list of prior {role, content} messages
        metadata_filter      : optional document-level filter for retrieval
        use_hybrid           : override pipeline's hybrid setting
        db                   : SQLAlchemy session for telemetry persistence
        user_id              : for audit logging
        conversation_id      : for conversation threading

        Returns
        -------
        RAGResponse with answer, sources, and telemetry
        """
        pipeline_start = time.perf_counter()
        hybrid = use_hybrid if use_hybrid is not None else self._use_hybrid

        logger.info(
            "RAG pipeline invoked",
            question=question[:80],
            hybrid=hybrid,
            top_k_retrieve=self._retrieval_top_k,
            top_k_rerank=self._reranker_top_k,
        )

        # ── 1. Retrieval ───────────────────────────────────────────────────────
        if hybrid:
            candidates, retrieval_ms = await self._retriever.retrieve_hybrid(
                query=question,
                top_k=self._retrieval_top_k,
                metadata_filter=metadata_filter,
            )
            retrieval_method = "hybrid"
        else:
            candidates, retrieval_ms = await self._retriever.retrieve_dense(
                query=question,
                top_k=self._retrieval_top_k,
                metadata_filter=metadata_filter,
            )
            retrieval_method = "dense"

        logger.debug("Retrieval done", candidates=len(candidates), ms=retrieval_ms)

        # ── 2. Reranking ───────────────────────────────────────────────────────
        rerank_start = time.perf_counter()
        reranked = self._reranker.rerank(
            query=question,
            candidates=candidates,
            top_k=self._reranker_top_k,
        )
        reranking_ms = (time.perf_counter() - rerank_start) * 1000

        logger.debug("Reranking done", reranked=len(reranked), ms=reranking_ms)

        # ── 3. Context building ────────────────────────────────────────────────
        context, sources = self._build_context(reranked)

        # ── 4. LLM generation ─────────────────────────────────────────────────
        llm_response: LLMResponse = await self._llm.generate(
            question=question,
            context=context,
            conversation_history=conversation_history,
        )
        generation_ms = llm_response.latency_ms

        total_ms = (time.perf_counter() - pipeline_start) * 1000

        rag_response = RAGResponse(
            answer=llm_response.content,
            sources=sources,
            question=question,
            model_used=llm_response.model,
            embedding_model=self._embedding_service.model_name,
            retrieval_method=retrieval_method,
            retrieval_latency_ms=round(retrieval_ms, 1),
            reranking_latency_ms=round(reranking_ms, 1),
            generation_latency_ms=round(generation_ms, 1),
            total_latency_ms=round(total_ms, 1),
            prompt_tokens=llm_response.prompt_tokens,
            completion_tokens=llm_response.completion_tokens,
            top_k_retrieved=len(candidates),
            top_k_reranked=len(reranked),
        )

        # ── 5. Persist telemetry ───────────────────────────────────────────────
        if db:
            await self._persist_query(rag_response, db, user_id, conversation_id)

        logger.info(
            "RAG pipeline complete",
            total_ms=round(total_ms, 1),
            sources=len(sources),
            tokens=llm_response.total_tokens,
        )
        return rag_response

    def _build_context(
        self, chunks: list[RetrievedChunk]
    ) -> tuple[str, list[RAGSource]]:
        """Format retrieved chunks into a context string and source list."""
        context_parts: list[str] = []
        sources: list[RAGSource] = []

        for i, chunk in enumerate(chunks, 1):
            page_info = f" (page {chunk.page_number})" if chunk.page_number else ""
            header = f"[Source {i}] {chunk.filename}{page_info}"
            context_parts.append(f"{header}\n{chunk.content}")

            sources.append(
                RAGSource(
                    document_id=chunk.document_id,
                    filename=chunk.filename,
                    chunk_id=chunk.chunk_id,
                    chunk_index=chunk.chunk_index,
                    page_number=chunk.page_number,
                    relevance_score=chunk.score,
                    content_preview=chunk.content[:500],
                )
            )

        return "\n\n---\n\n".join(context_parts), sources

    async def _persist_query(
        self,
        rag_response: RAGResponse,
        db: AsyncSession,
        user_id: str | None,
        conversation_id: str | None,
    ) -> None:
        """Persist query telemetry to the queries table."""
        try:
            query_record = Query(
                id=uuid.UUID(rag_response.query_id),
                conversation_id=uuid.UUID(conversation_id) if conversation_id else None,
                user_id=uuid.UUID(user_id) if user_id else None,
                question=rag_response.question,
                answer=rag_response.answer,
                sources=[s.to_dict() for s in rag_response.sources],
                retrieved_chunks=[
                    {"chunk_id": s.chunk_id, "score": s.relevance_score}
                    for s in rag_response.sources
                ],
                embedding_model=rag_response.embedding_model,
                llm_model=rag_response.model_used,
                retrieval_latency_ms=rag_response.retrieval_latency_ms,
                reranking_latency_ms=rag_response.reranking_latency_ms,
                generation_latency_ms=rag_response.generation_latency_ms,
                total_latency_ms=rag_response.total_latency_ms,
                prompt_tokens=rag_response.prompt_tokens,
                completion_tokens=rag_response.completion_tokens,
                top_k_retrieved=rag_response.top_k_retrieved,
                top_k_reranked=rag_response.top_k_reranked,
                mlflow_run_id=rag_response.mlflow_run_id,
            )
            db.add(query_record)
            await db.flush()
        except Exception as exc:
            logger.warning("Failed to persist query telemetry", error=str(exc))
