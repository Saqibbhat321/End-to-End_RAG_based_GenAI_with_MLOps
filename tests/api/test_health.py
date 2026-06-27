"""API tests for the health endpoint."""

from __future__ import annotations

import pytest
from httpx import AsyncClient

from app.api.dependencies import (
    get_embedding_service,
    get_mlflow_service,
    get_vector_store,
)
from app.main import app


class MockVectorStore:
    def get_stats(self):
        return {"total_vectors": 42, "embedding_dim": 384, "index_type": "Flat"}


class MockEmbeddingService:
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dim = 384


class MockMLflowService:
    def setup_experiment(self):
        return "1"
    tracking_uri = "http://localhost:5000"
    experiment_name = "test"
    _experiment_id = "1"


@pytest.fixture
def app_with_mocks():
    app.dependency_overrides[get_vector_store] = lambda: MockVectorStore()
    app.dependency_overrides[get_embedding_service] = lambda: MockEmbeddingService()
    app.dependency_overrides[get_mlflow_service] = lambda: MockMLflowService()
    yield app
    app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_health_endpoint_returns_200(client: AsyncClient):
    response = await client.get("/api/v1/health")
    assert response.status_code == 200


@pytest.mark.asyncio
async def test_health_response_structure(client: AsyncClient):
    response = await client.get("/api/v1/health")
    data = response.json()
    required_fields = {
        "status", "version", "environment", "database",
        "faiss_index", "embedding_model", "llm_provider", "uptime_seconds"
    }
    assert required_fields.issubset(data.keys())


@pytest.mark.asyncio
async def test_root_endpoint(client: AsyncClient):
    response = await client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert "name" in data
    assert "version" in data
    assert "docs" in data
