"""
Integration tests for the document ingestion pipeline.

Tests the flow: load file → chunk → embed → store in FAISS
without touching external services.
"""

from __future__ import annotations

import uuid
from pathlib import Path

import numpy as np
import pytest

from app.services.chunking.strategies import RecursiveChunker
from app.services.ingestion.loaders import DocumentLoaderFactory


class TestIngestionFlow:
    def test_txt_load_and_chunk(self, sample_document: Path):
        """Text document can be loaded and chunked into non-empty chunks."""
        raw_doc = DocumentLoaderFactory.load(sample_document)
        assert raw_doc.word_count > 10

        chunker = RecursiveChunker(chunk_size=200, overlap=50, min_chunk_size=50)
        chunks = chunker.chunk(raw_doc.content, raw_doc.metadata)
        assert len(chunks) >= 1
        for chunk in chunks:
            assert chunk.content.strip()
            assert chunk.char_count >= 50

    def test_chunks_cover_full_document(self, sample_document: Path):
        """All significant content should appear in at least one chunk."""
        raw_doc = DocumentLoaderFactory.load(sample_document)
        chunker = RecursiveChunker(chunk_size=300, overlap=64)
        chunks = chunker.chunk(raw_doc.content)

        all_chunk_text = " ".join(c.content for c in chunks)
        # Check that key phrases from the document appear in chunks
        key_phrases = ["Artificial Intelligence", "FAISS", "MLflow"]
        for phrase in key_phrases:
            assert phrase in all_chunk_text, f"'{phrase}' not found in any chunk"

    def test_embedding_and_vector_store(self, sample_document: Path, tmp_vector_store, mock_embedding_service):
        """Embeddings can be generated and stored in FAISS, then retrieved."""
        raw_doc = DocumentLoaderFactory.load(sample_document)
        chunker = RecursiveChunker(chunk_size=300, overlap=64, min_chunk_size=50)
        chunks = chunker.chunk(raw_doc.content)

        contents = [c.content for c in chunks]
        embeddings = mock_embedding_service.embed_texts(contents)
        assert embeddings.shape == (len(chunks), 384)

        ids = [str(uuid.uuid4()) for _ in chunks]
        metadata = [
            {
                "document_id": "test-doc",
                "chunk_id": ids[i],
                "chunk_index": c.chunk_index,
                "filename": "sample.txt",
                "content": c.content[:500],
                "page_number": None,
                "source": "sample.txt",
            }
            for i, c in enumerate(chunks)
        ]
        tmp_vector_store.add_embeddings(embeddings, metadata, ids)

        # Search should return results
        query_emb = mock_embedding_service.embed_texts(["What is RAG?"])
        results = tmp_vector_store.search(query_emb, top_k=3)
        assert len(results) <= 3
        assert len(results) > 0

    def test_chunk_metadata_preserved(self, sample_document: Path):
        raw_doc = DocumentLoaderFactory.load(sample_document)
        chunker = RecursiveChunker(chunk_size=300)
        chunks = chunker.chunk(raw_doc.content, metadata={"source": str(sample_document)})
        for chunk in chunks:
            assert chunk.metadata.get("source") == str(sample_document)
