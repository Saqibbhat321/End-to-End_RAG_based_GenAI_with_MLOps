"""API tests for the document endpoints."""

from __future__ import annotations

import io
import uuid
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from httpx import AsyncClient

from app.api.dependencies import get_embedding_service, get_vector_store
from app.main import app
from app.models.document import DocumentStatus


class FakeEmbedding:
    model_name = "test-model"
    embedding_dim = 384

    def embed_texts(self, texts, is_query=False):
        import numpy as np
        n = len(texts)
        return np.random.randn(n, 384).astype("float32")

    async def embed_texts_async(self, texts, is_query=False):
        return self.embed_texts(texts)


class FakeVectorStore:
    def add_embeddings(self, embeddings, metadata, ids):
        pass

    def delete_by_document_id(self, doc_id):
        return 5

    def get_stats(self):
        return {"total_vectors": 0, "embedding_dim": 384, "index_type": "Flat"}

    _metadata = {}
    _ids = []


@pytest.fixture
def mocked_services(db_session):
    app.dependency_overrides[get_embedding_service] = lambda: FakeEmbedding()
    app.dependency_overrides[get_vector_store] = lambda: FakeVectorStore()
    from app.database.base import get_db
    app.dependency_overrides[get_db] = lambda: db_session
    yield
    app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_upload_txt_document(mocked_services, client: AsyncClient):
    content = b"This is a test document for the RAG system."
    response = await client.post(
        "/api/v1/documents/upload",
        files={"file": ("test.txt", io.BytesIO(content), "text/plain")},
    )
    assert response.status_code == 201
    data = response.json()
    assert data["filename"].endswith(".txt") or "txt" in data["filename"]
    assert data["status"] == "pending"
    assert data["file_size"] == len(content)


@pytest.mark.asyncio
async def test_upload_unsupported_type_rejected(client: AsyncClient):
    response = await client.post(
        "/api/v1/documents/upload",
        files={"file": ("test.xyz", io.BytesIO(b"data"), "application/octet-stream")},
    )
    assert response.status_code == 415


@pytest.mark.asyncio
async def test_list_documents_returns_list(client: AsyncClient):
    response = await client.get("/api/v1/documents")
    assert response.status_code == 200
    data = response.json()
    assert "documents" in data
    assert "total" in data
    assert isinstance(data["documents"], list)


@pytest.mark.asyncio
async def test_get_nonexistent_document_returns_404(client: AsyncClient):
    fake_id = str(uuid.uuid4())
    response = await client.get(f"/api/v1/documents/{fake_id}")
    assert response.status_code == 404


@pytest.mark.asyncio
async def test_delete_nonexistent_document_returns_404(client: AsyncClient):
    fake_id = str(uuid.uuid4())
    response = await client.delete(f"/api/v1/documents/{fake_id}")
    assert response.status_code == 404
