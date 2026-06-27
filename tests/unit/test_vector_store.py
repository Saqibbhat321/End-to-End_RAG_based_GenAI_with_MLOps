"""Unit tests for FAISS vector store."""

from __future__ import annotations

import uuid

import numpy as np
import pytest

from app.services.embeddings.vector_store import FAISSVectorStore, SearchResult


def _random_embeddings(n: int, dim: int = 384) -> np.ndarray:
    vecs = np.random.randn(n, dim).astype(np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return vecs / norms


class TestFAISSVectorStore:
    def test_empty_store_returns_no_results(self, tmp_vector_store: FAISSVectorStore):
        query = _random_embeddings(1)
        results = tmp_vector_store.search(query, top_k=5)
        assert results == []

    def test_add_and_search(self, tmp_vector_store: FAISSVectorStore):
        embeddings = _random_embeddings(10)
        ids = [str(uuid.uuid4()) for _ in range(10)]
        metadata = [{"document_id": "doc1", "content": f"chunk {i}"} for i in range(10)]

        tmp_vector_store.add_embeddings(embeddings, metadata, ids)
        assert tmp_vector_store._index.ntotal == 10

        query = embeddings[0:1]
        results = tmp_vector_store.search(query, top_k=3)
        assert len(results) <= 3
        assert isinstance(results[0], SearchResult)

    def test_top_result_matches_query_vector(self, tmp_vector_store: FAISSVectorStore):
        target_vec = _random_embeddings(1)
        others = _random_embeddings(9)
        all_vecs = np.vstack([target_vec, others])
        ids = [str(uuid.uuid4()) for _ in range(10)]
        meta = [{"document_id": "doc", "content": f"text {i}"} for i in range(10)]

        tmp_vector_store.add_embeddings(all_vecs, meta, ids)
        results = tmp_vector_store.search(target_vec, top_k=1)
        assert len(results) == 1
        assert results[0].id == ids[0]

    def test_delete_by_document_id(self, tmp_vector_store: FAISSVectorStore):
        embeddings = _random_embeddings(5)
        ids = [str(uuid.uuid4()) for _ in range(5)]
        metadata = [{"document_id": "doc-to-delete", "content": f"chunk {i}"} for i in range(5)]

        tmp_vector_store.add_embeddings(embeddings, metadata, ids)
        count = tmp_vector_store.delete_by_document_id("doc-to-delete")

        assert count == 5
        assert tmp_vector_store._index.ntotal == 0

    def test_metadata_filter(self, tmp_vector_store: FAISSVectorStore):
        embs = _random_embeddings(6)
        ids = [str(uuid.uuid4()) for _ in range(6)]
        meta = [
            {"document_id": "doc-A" if i < 3 else "doc-B", "content": f"chunk {i}"}
            for i in range(6)
        ]
        tmp_vector_store.add_embeddings(embs, meta, ids)

        results = tmp_vector_store.search(embs[0:1], top_k=6, metadata_filter={"document_id": "doc-A"})
        for r in results:
            assert r.metadata["document_id"] == "doc-A"

    def test_get_stats(self, tmp_vector_store: FAISSVectorStore):
        stats = tmp_vector_store.get_stats()
        assert "total_vectors" in stats
        assert "embedding_dim" in stats
        assert stats["embedding_dim"] == 384

    def test_persistence(self, tmp_path):
        store1 = FAISSVectorStore(
            index_path=str(tmp_path / "persist"),
            embedding_dim=384,
            index_type="Flat",
        )
        embs = _random_embeddings(3)
        ids = [str(uuid.uuid4()) for _ in range(3)]
        meta = [{"document_id": "d", "content": f"c{i}"} for i in range(3)]
        store1.add_embeddings(embs, meta, ids)

        # Reload from disk
        store2 = FAISSVectorStore(
            index_path=str(tmp_path / "persist"),
            embedding_dim=384,
            index_type="Flat",
        )
        assert store2._index.ntotal == 3
