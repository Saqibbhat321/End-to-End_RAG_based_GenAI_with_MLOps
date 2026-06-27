"""
Shared pytest fixtures for all test modules.

Uses an in-memory SQLite engine for database tests so no external PostgreSQL
is required during CI/CD.
"""

from __future__ import annotations

import asyncio
import uuid
from pathlib import Path
from typing import AsyncGenerator

import numpy as np
import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.database.base import Base, get_db
from app.main import app
from app.models.document import Document, DocumentStatus, DocumentType
from app.models.conversation import Conversation, MessageRole
from app.services.chunking.strategies import RecursiveChunker, TextChunk
from app.services.embeddings.embedding_service import EmbeddingService
from app.services.embeddings.vector_store import FAISSVectorStore

# ── Event loop ─────────────────────────────────────────────────────────────────
@pytest.fixture(scope="session")
def event_loop():
    policy = asyncio.get_event_loop_policy()
    loop = policy.new_event_loop()
    yield loop
    loop.close()


# ── In-memory async SQLite engine ─────────────────────────────────────────────
@pytest.fixture(scope="session")
async def async_engine():
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        echo=False,
    )
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield engine
    await engine.dispose()


@pytest.fixture
async def db_session(async_engine) -> AsyncGenerator[AsyncSession, None]:
    factory = async_sessionmaker(
        bind=async_engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autoflush=False,
    )
    async with factory() as session:
        yield session
        await session.rollback()


# ── FastAPI test client ────────────────────────────────────────────────────────
@pytest.fixture
async def client(db_session: AsyncSession) -> AsyncGenerator[AsyncClient, None]:
    app.dependency_overrides[get_db] = lambda: db_session
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as ac:
        yield ac
    app.dependency_overrides.clear()


# ── Sample document fixture ────────────────────────────────────────────────────
@pytest.fixture
def sample_document(tmp_path: Path) -> Path:
    """Create a temporary text document for testing."""
    content = (
        "Artificial Intelligence is transforming enterprise workflows.\n\n"
        "Retrieval Augmented Generation (RAG) combines retrieval and generation to produce "
        "accurate, grounded answers from enterprise documents.\n\n"
        "The system uses FAISS for vector similarity search and cross-encoders for reranking.\n\n"
        "MLflow tracks all experiments, including embedding models, chunking strategies, "
        "and evaluation metrics such as faithfulness and hallucination rate.\n\n"
        "FastAPI provides the REST interface, backed by PostgreSQL for persistent storage."
    )
    doc_path = tmp_path / "sample.txt"
    doc_path.write_text(content)
    return doc_path


@pytest.fixture
def sample_pdf(tmp_path: Path) -> Path:
    """Create a minimal PDF file for loader testing."""
    try:
        from reportlab.pdfgen import canvas  # type: ignore
        pdf_path = tmp_path / "sample.pdf"
        c = canvas.Canvas(str(pdf_path))
        c.drawString(100, 750, "RAG System Test Document")
        c.drawString(100, 700, "This is a test PDF for unit testing the PDF loader.")
        c.save()
        return pdf_path
    except ImportError:
        # reportlab not available; create a dummy file
        pdf_path = tmp_path / "sample.pdf"
        pdf_path.write_bytes(b"%PDF-1.4\n%EOF")
        return pdf_path


# ── Embedding service mock ─────────────────────────────────────────────────────
@pytest.fixture
def mock_embedding_service(monkeypatch):
    """Return an EmbeddingService that generates random vectors without loading a model."""

    class FakeEmbeddingService:
        model_name = "sentence-transformers/all-MiniLM-L6-v2"
        embedding_dim = 384

        def embed_texts(self, texts, is_query=False):
            n = len(texts)
            vecs = np.random.randn(n, 384).astype(np.float32)
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            return vecs / norms

        async def embed_texts_async(self, texts, is_query=False):
            return self.embed_texts(texts, is_query=is_query)

        def embed_query(self, query):
            return self.embed_texts([query], is_query=True)

        async def embed_query_async(self, query):
            return self.embed_texts([query], is_query=True)

        def get_model_info(self):
            return {"model_name": self.model_name, "embedding_dim": self.embedding_dim}

    return FakeEmbeddingService()


# ── FAISS vector store fixture ─────────────────────────────────────────────────
@pytest.fixture
def tmp_vector_store(tmp_path):
    """FAISS vector store backed by a temp directory."""
    return FAISSVectorStore(
        index_path=str(tmp_path / "faiss"),
        embedding_dim=384,
        index_type="Flat",
    )


# ── DB document fixture ────────────────────────────────────────────────────────
@pytest.fixture
async def db_document(db_session: AsyncSession, sample_document: Path) -> Document:
    doc = Document(
        owner_id=uuid.UUID("00000000-0000-0000-0000-000000000001"),
        filename="test_sample.txt",
        original_filename="sample.txt",
        file_path=str(sample_document),
        file_size=sample_document.stat().st_size,
        file_type=DocumentType.TXT,
        status=DocumentStatus.PENDING,
    )
    db_session.add(doc)
    await db_session.flush()
    return doc
