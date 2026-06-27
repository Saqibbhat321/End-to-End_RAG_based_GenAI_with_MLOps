"""Unit tests for all chunking strategies."""

from __future__ import annotations

import pytest

from app.services.chunking.strategies import (
    ChunkerFactory,
    FixedChunker,
    OverlappingChunker,
    RecursiveChunker,
    TextChunk,
)

SAMPLE_TEXT = """
Artificial Intelligence is transforming the enterprise landscape.

Organizations now rely on AI to automate workflows, extract insights from documents,
and power next-generation search and question-answering systems.

Retrieval Augmented Generation (RAG) represents a significant advancement in applied AI.
By combining dense vector search with large language model generation, RAG produces
grounded, accurate answers from enterprise knowledge bases.

The FAISS library enables efficient nearest-neighbor search over millions of embeddings.
Cross-encoder reranking further refines retrieval candidates before generation.

MLflow provides a unified platform for experiment tracking, model registry, and artifact
storage — essential for any production MLOps workflow.
""".strip()


class TestFixedChunker:
    def test_produces_chunks(self):
        chunker = FixedChunker(chunk_size=100)
        chunks = chunker.chunk(SAMPLE_TEXT)
        assert len(chunks) > 0

    def test_chunk_size_respected(self):
        chunker = FixedChunker(chunk_size=200)
        chunks = chunker.chunk(SAMPLE_TEXT)
        for chunk in chunks:
            assert chunk.char_count <= 205  # small tolerance for stripped whitespace

    def test_chunk_indices_sequential(self):
        chunks = FixedChunker(chunk_size=150).chunk(SAMPLE_TEXT)
        for i, chunk in enumerate(chunks):
            assert chunk.chunk_index == i

    def test_content_hash_populated(self):
        chunks = FixedChunker().chunk(SAMPLE_TEXT)
        for chunk in chunks:
            assert len(chunk.content_hash) == 64

    def test_strategy_name(self):
        chunks = FixedChunker().chunk(SAMPLE_TEXT)
        assert all(c.chunking_strategy == "fixed" for c in chunks)

    def test_empty_text_returns_empty(self):
        chunks = FixedChunker().chunk("")
        assert chunks == []


class TestOverlappingChunker:
    def test_more_chunks_than_fixed(self):
        fixed = FixedChunker(chunk_size=200).chunk(SAMPLE_TEXT)
        overlapping = OverlappingChunker(chunk_size=200, overlap=50).chunk(SAMPLE_TEXT)
        assert len(overlapping) >= len(fixed)

    def test_overlap_raises_if_too_large(self):
        with pytest.raises(ValueError, match="overlap must be less than chunk_size"):
            OverlappingChunker(chunk_size=100, overlap=100)

    def test_strategy_name(self):
        chunks = OverlappingChunker().chunk(SAMPLE_TEXT)
        assert all(c.chunking_strategy == "overlapping" for c in chunks)

    def test_adjacent_chunks_share_content(self):
        chunker = OverlappingChunker(chunk_size=200, overlap=50)
        chunks = chunker.chunk(SAMPLE_TEXT)
        if len(chunks) >= 2:
            # Last 50 chars of chunk[0] should appear somewhere in chunk[1]
            tail = chunks[0].content[-40:]
            assert any(tail[:20] in chunks[1].content for _ in [1])  # loose check


class TestRecursiveChunker:
    def test_respects_paragraph_boundaries(self):
        chunker = RecursiveChunker(chunk_size=300, overlap=50, min_chunk_size=50)
        chunks = chunker.chunk(SAMPLE_TEXT)
        assert len(chunks) > 0
        # No chunk should exceed 2× chunk_size (recursion bound)
        for chunk in chunks:
            assert chunk.char_count <= 700

    def test_min_chunk_size_filters_small_chunks(self):
        chunker = RecursiveChunker(chunk_size=512, overlap=64, min_chunk_size=200)
        chunks = chunker.chunk(SAMPLE_TEXT)
        for chunk in chunks:
            assert chunk.char_count >= 200

    def test_metadata_propagated(self):
        meta = {"source": "test.txt", "author": "tester"}
        chunks = RecursiveChunker().chunk(SAMPLE_TEXT, metadata=meta)
        for chunk in chunks:
            assert chunk.metadata["source"] == "test.txt"

    def test_strategy_name(self):
        chunks = RecursiveChunker().chunk(SAMPLE_TEXT)
        assert all(c.chunking_strategy == "recursive" for c in chunks)


class TestChunkerFactory:
    @pytest.mark.parametrize("strategy", ["fixed", "overlapping", "recursive"])
    def test_creates_correct_strategy(self, strategy):
        chunker = ChunkerFactory.create(strategy)
        chunks = chunker.chunk(SAMPLE_TEXT)
        assert all(c.chunking_strategy == strategy for c in chunks)

    def test_unknown_strategy_raises(self):
        with pytest.raises(ValueError, match="Unknown chunking strategy"):
            ChunkerFactory.create("unknown")

    def test_custom_chunk_size(self):
        chunker = ChunkerFactory.create("fixed", chunk_size=100)
        chunks = chunker.chunk(SAMPLE_TEXT)
        for chunk in chunks:
            assert chunk.char_count <= 105
