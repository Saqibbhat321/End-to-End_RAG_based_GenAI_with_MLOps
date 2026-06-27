"""
Integration tests for the end-to-end RAG pipeline.

These tests use mock embedding and LLM services to avoid external API calls,
but exercise the full pipeline from retrieval through generation.
"""

from __future__ import annotations

import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest

from app.services.generation.llm_client import LLMResponse
from app.services.generation.rag_pipeline import RAGPipeline, RAGResponse
from app.services.retrieval.retriever import RetrievedChunk


def _make_fake_chunk(i: int = 0) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=str(uuid.uuid4()),
        content=f"RAG combines retrieval and generation for grounded answers. Passage {i}.",
        score=0.9 - i * 0.05,
        document_id=str(uuid.uuid4()),
        filename=f"enterprise_doc_{i}.pdf",
        page_number=i + 1,
        chunk_index=i,
        retrieval_method="hybrid",
    )


class FakeEmbeddingService:
    model_name = "all-MiniLM-L6-v2"
    embedding_dim = 384

    async def embed_query_async(self, query: str):
        vec = np.random.randn(1, 384).astype(np.float32)
        return vec / np.linalg.norm(vec)


class FakeVectorStore:
    def search(self, query_embedding, top_k=10, metadata_filter=None):
        from app.services.embeddings.vector_store import SearchResult
        return [
            SearchResult(
                id=str(uuid.uuid4()),
                score=0.9 - i * 0.1,
                metadata={
                    "document_id": str(uuid.uuid4()),
                    "filename": f"doc{i}.pdf",
                    "content": f"This document discusses RAG architecture. Section {i}.",
                    "chunk_index": i,
                    "page_number": i + 1,
                    "source": f"doc{i}.pdf",
                },
            )
            for i in range(top_k)
        ]

    _metadata = {}
    _ids = []


class FakeReranker:
    top_k = 5

    def rerank(self, query, candidates, top_k=None):
        k = top_k or self.top_k
        return candidates[:k]


class FakeLLMClient:
    async def generate(self, question, context, conversation_history=None, system_prompt=None):
        return LLMResponse(
            content=f"Based on the provided context, RAG (Retrieval Augmented Generation) is a technique that combines vector search with LLM generation to answer questions from enterprise documents.",
            model="gpt-4o-mini",
            prompt_tokens=500,
            completion_tokens=75,
            total_tokens=575,
            latency_ms=820.0,
            finish_reason="stop",
        )


@pytest.fixture
def rag_pipeline():
    embedding_svc = FakeEmbeddingService()
    vector_store = FakeVectorStore()
    reranker = FakeReranker()
    llm_client = FakeLLMClient()

    pipeline = RAGPipeline(
        embedding_service=embedding_svc,
        vector_store=vector_store,
        reranker=reranker,
        llm_client=llm_client,
        retrieval_top_k=10,
        reranker_top_k=5,
        use_hybrid=False,  # disable hybrid to avoid BM25 index build
    )
    return pipeline


@pytest.mark.asyncio
async def test_pipeline_returns_rag_response(rag_pipeline: RAGPipeline):
    response = await rag_pipeline.query(question="What is RAG?")
    assert isinstance(response, RAGResponse)
    assert len(response.answer) > 20
    assert len(response.sources) > 0


@pytest.mark.asyncio
async def test_pipeline_populates_telemetry(rag_pipeline: RAGPipeline):
    response = await rag_pipeline.query(question="Explain the reranking step")
    assert response.total_latency_ms > 0
    assert response.top_k_retrieved > 0
    assert response.top_k_reranked > 0
    assert response.prompt_tokens > 0


@pytest.mark.asyncio
async def test_pipeline_returns_sources(rag_pipeline: RAGPipeline):
    response = await rag_pipeline.query(question="How does FAISS work?")
    assert len(response.sources) <= 5  # reranker_top_k
    for source in response.sources:
        assert source.document_id
        assert source.filename
        assert source.chunk_id


@pytest.mark.asyncio
async def test_pipeline_with_conversation_history(rag_pipeline: RAGPipeline):
    history = [
        {"role": "user", "content": "What is retrieval?"},
        {"role": "assistant", "content": "Retrieval finds relevant passages from a knowledge base."},
    ]
    response = await rag_pipeline.query(
        question="How does reranking improve it?",
        conversation_history=history,
    )
    assert isinstance(response, RAGResponse)
    assert response.answer


@pytest.mark.asyncio
async def test_pipeline_query_id_is_valid_uuid(rag_pipeline: RAGPipeline):
    response = await rag_pipeline.query(question="Test query")
    assert uuid.UUID(response.query_id)  # should not raise
