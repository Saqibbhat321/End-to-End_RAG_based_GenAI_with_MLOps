"""
End-to-end tests simulating the full RAG user journey.

Journey: Upload document → Process → Query → Feedback
All external services (LLM, embedding) are mocked.
"""

from __future__ import annotations

import io
import uuid

import numpy as np
import pytest
from httpx import AsyncClient

from app.api.dependencies import (
    get_embedding_service,
    get_evaluator,
    get_llm_client,
    get_mlflow_service,
    get_rag_pipeline,
    get_reranker,
    get_vector_store,
)
from app.main import app
from app.services.generation.llm_client import LLMResponse
from app.services.generation.rag_pipeline import RAGPipeline, RAGResponse, RAGSource


class E2EFakeEmbedding:
    model_name = "all-MiniLM-L6-v2"
    embedding_dim = 384

    def embed_texts(self, texts, is_query=False):
        n = len(texts)
        v = np.random.randn(n, 384).astype(np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    async def embed_texts_async(self, texts, is_query=False):
        return self.embed_texts(texts)

    async def embed_query_async(self, query):
        return self.embed_texts([query])

    def get_model_info(self):
        return {"model_name": self.model_name}


class E2EVectorStore:
    _store: list = []
    _metadata = {}
    _ids = []

    def add_embeddings(self, embeddings, metadata, ids):
        for i, (id_, meta) in enumerate(zip(ids, metadata)):
            pos = len(self._ids)
            self._ids.append(id_)
            self._metadata[pos] = meta

    def search(self, query_embedding, top_k=10, metadata_filter=None):
        from app.services.embeddings.vector_store import SearchResult
        return [
            SearchResult(
                id=str(uuid.uuid4()),
                score=0.9,
                metadata={
                    "document_id": str(uuid.uuid4()),
                    "filename": "uploaded_doc.txt",
                    "content": "RAG is Retrieval Augmented Generation, a technique combining search and generation.",
                    "chunk_index": 0,
                    "page_number": 1,
                    "source": "uploaded_doc.txt",
                },
            )
            for _ in range(min(top_k, 5))
        ]

    def delete_by_document_id(self, doc_id):
        return 0

    def get_stats(self):
        return {"total_vectors": len(self._ids), "embedding_dim": 384, "index_type": "Flat"}


class E2EReranker:
    top_k = 5
    def rerank(self, query, candidates, top_k=None):
        return candidates[:top_k or self.top_k]
    def get_model_info(self):
        return {"model_name": "cross-encoder/ms-marco-MiniLM"}


class E2EMLflowService:
    def setup_experiment(self):
        return "1"
    def start_run(self, *a, **kw):
        import contextlib
        @contextlib.contextmanager
        def _cm():
            yield MagicMock()
        return _cm()
    def log_retrieval_metrics(self, **kw): pass
    def log_generation_metrics(self, **kw): pass
    def get_experiment_info(self):
        return {"tracking_uri": "http://localhost:5000"}


class E2EEvaluator:
    def evaluate(self, rag_response):
        from app.services.evaluation.evaluator import EvaluationResult
        return EvaluationResult(
            query_id=rag_response.query_id,
            question=rag_response.question,
            answer=rag_response.answer,
            context_precision=0.85,
            context_recall=0.80,
            answer_relevance=0.90,
            groundedness=0.88,
            faithfulness=0.92,
            hallucination_rate=0.08,
            response_quality=0.87,
            retrieval_latency_ms=rag_response.retrieval_latency_ms,
            reranking_latency_ms=rag_response.reranking_latency_ms,
            generation_latency_ms=rag_response.generation_latency_ms,
            total_latency_ms=rag_response.total_latency_ms,
            prompt_tokens=rag_response.prompt_tokens,
            completion_tokens=rag_response.completion_tokens,
        )


async def fake_query(*args, **kwargs):
    return RAGResponse(
        answer="RAG is Retrieval Augmented Generation. It retrieves relevant context and generates grounded answers.",
        sources=[
            RAGSource(
                document_id=str(uuid.uuid4()),
                filename="uploaded_doc.txt",
                chunk_id=str(uuid.uuid4()),
                chunk_index=0,
                page_number=1,
                relevance_score=0.92,
                content_preview="RAG is Retrieval Augmented Generation...",
            )
        ],
        question=kwargs.get("question", "What is RAG?"),
        model_used="gpt-4o-mini",
        embedding_model="all-MiniLM-L6-v2",
        retrieval_method="dense",
        retrieval_latency_ms=120.0,
        reranking_latency_ms=40.0,
        generation_latency_ms=850.0,
        total_latency_ms=1010.0,
        prompt_tokens=480,
        completion_tokens=90,
        top_k_retrieved=10,
        top_k_reranked=5,
    )


from unittest.mock import MagicMock


@pytest.fixture
def e2e_overrides(db_session):
    from app.database.base import get_db
    pipeline = MagicMock()
    pipeline.query = fake_query

    app.dependency_overrides[get_db] = lambda: db_session
    app.dependency_overrides[get_embedding_service] = lambda: E2EFakeEmbedding()
    app.dependency_overrides[get_vector_store] = lambda: E2EVectorStore()
    app.dependency_overrides[get_reranker] = lambda: E2EReranker()
    app.dependency_overrides[get_rag_pipeline] = lambda: pipeline
    app.dependency_overrides[get_mlflow_service] = lambda: E2EMLflowService()
    app.dependency_overrides[get_evaluator] = lambda: E2EEvaluator()
    yield
    app.dependency_overrides.clear()


@pytest.fixture
async def e2e_client(e2e_overrides) -> AsyncClient:
    from httpx import ASGITransport
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        yield ac


@pytest.mark.asyncio
async def test_e2e_upload_document(e2e_client: AsyncClient):
    content = b"This document contains information about RAG systems and enterprise AI."
    response = await e2e_client.post(
        "/api/v1/documents/upload",
        files={"file": ("enterprise_doc.txt", io.BytesIO(content), "text/plain")},
    )
    assert response.status_code == 201
    data = response.json()
    assert data["status"] == "pending"
    return data["id"]


@pytest.mark.asyncio
async def test_e2e_single_query(e2e_client: AsyncClient):
    response = await e2e_client.post(
        "/api/v1/chat/query",
        json={
            "question": "What is Retrieval Augmented Generation?",
            "use_hybrid": False,
            "top_k": 5,
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert "answer" in data
    assert "sources" in data
    assert "telemetry" in data
    assert len(data["answer"]) > 10
    assert data["telemetry"]["total_latency_ms"] > 0


@pytest.mark.asyncio
async def test_e2e_conversation_creates_session(e2e_client: AsyncClient):
    response = await e2e_client.post(
        "/api/v1/chat/conversation",
        json={
            "question": "What is RAG?",
            "title": "RAG intro conversation",
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert "conversation_id" in data
    assert uuid.UUID(data["conversation_id"])


@pytest.mark.asyncio
async def test_e2e_feedback_submission(e2e_client: AsyncClient, db_session):
    # Create a fake query record first
    from app.models.conversation import Query
    query = Query(
        question="What is RAG?",
        answer="RAG is Retrieval Augmented Generation.",
        llm_model="gpt-4o-mini",
    )
    db_session.add(query)
    await db_session.flush()

    response = await e2e_client.post(
        "/api/v1/feedback",
        json={
            "query_id": str(query.id),
            "rating": "thumbs_up",
            "comment": "Very helpful answer!",
            "is_helpful": True,
        },
    )
    assert response.status_code == 201
    data = response.json()
    assert data["rating"] == "thumbs_up"


@pytest.mark.asyncio
async def test_e2e_list_documents(e2e_client: AsyncClient):
    response = await e2e_client.get("/api/v1/documents")
    assert response.status_code == 200
    data = response.json()
    assert "documents" in data
    assert "total" in data


@pytest.mark.asyncio
async def test_e2e_analytics(e2e_client: AsyncClient):
    response = await e2e_client.get("/api/v1/analytics")
    assert response.status_code == 200
    data = response.json()
    assert "total_queries" in data
    assert "total_documents" in data
    assert "latency_p50_ms" in data
