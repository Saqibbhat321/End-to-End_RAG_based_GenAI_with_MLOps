"""
Chunking strategies for RAG document preprocessing.

Strategies
----------
- FixedChunker       : splits by character count, no overlap awareness
- OverlappingChunker : fixed-size windows with configurable overlap
- RecursiveChunker   : splits on paragraph → sentence → word boundaries
- SemanticChunker    : groups sentences by cosine-similarity threshold
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from app.core.logging import get_logger

logger = get_logger(__name__)


@dataclass
class TextChunk:
    """A single text chunk with position and metadata."""

    content: str
    chunk_index: int
    start_char: int
    end_char: int
    page_number: int | None = None
    chunking_strategy: str = "unknown"
    metadata: dict = field(default_factory=dict)
    content_hash: str = field(init=False)
    char_count: int = field(init=False)

    def __post_init__(self) -> None:
        self.content_hash = hashlib.sha256(self.content.encode()).hexdigest()
        self.char_count = len(self.content)


class ChunkingStrategy(Protocol):
    """Interface for all chunking strategies."""

    def chunk(self, text: str, metadata: dict | None = None) -> list[TextChunk]:
        """Split text into ordered TextChunks."""
        ...


class FixedChunker:
    """
    Fixed-size character chunker.

    Splits text into chunks of exactly `chunk_size` characters, advancing
    by `chunk_size` each step (no overlap).
    """

    strategy_name = "fixed"

    def __init__(self, chunk_size: int = 512) -> None:
        self.chunk_size = chunk_size

    def chunk(self, text: str, metadata: dict | None = None) -> list[TextChunk]:
        meta = metadata or {}
        chunks: list[TextChunk] = []
        idx = 0
        pos = 0

        while pos < len(text):
            end = min(pos + self.chunk_size, len(text))
            content = text[pos:end].strip()
            if content:
                chunks.append(
                    TextChunk(
                        content=content,
                        chunk_index=idx,
                        start_char=pos,
                        end_char=end,
                        chunking_strategy=self.strategy_name,
                        metadata=dict(meta),
                    )
                )
                idx += 1
            pos = end

        logger.debug("FixedChunker", total_chunks=len(chunks), chunk_size=self.chunk_size)
        return chunks


class OverlappingChunker:
    """
    Sliding-window chunker with configurable overlap.

    Produces chunks of `chunk_size` characters, advancing by
    `(chunk_size - overlap)` each step to preserve context across boundaries.
    """

    strategy_name = "overlapping"

    def __init__(self, chunk_size: int = 512, overlap: int = 64) -> None:
        if overlap >= chunk_size:
            raise ValueError("overlap must be less than chunk_size")
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.step = chunk_size - overlap

    def chunk(self, text: str, metadata: dict | None = None) -> list[TextChunk]:
        meta = metadata or {}
        chunks: list[TextChunk] = []
        idx = 0
        pos = 0

        while pos < len(text):
            end = min(pos + self.chunk_size, len(text))
            content = text[pos:end].strip()
            if content:
                chunks.append(
                    TextChunk(
                        content=content,
                        chunk_index=idx,
                        start_char=pos,
                        end_char=end,
                        chunking_strategy=self.strategy_name,
                        metadata=dict(meta),
                    )
                )
                idx += 1
            if end == len(text):
                break
            pos += self.step

        logger.debug(
            "OverlappingChunker",
            total_chunks=len(chunks),
            chunk_size=self.chunk_size,
            overlap=self.overlap,
        )
        return chunks


class RecursiveChunker:
    """
    Hierarchical chunker that respects document structure.

    Splitting priority: paragraph breaks → sentence breaks → word breaks → characters.
    Recursively splits until all chunks fit within `chunk_size`, then merges
    adjacent small chunks up to `chunk_size` with `overlap` carry-over.
    """

    strategy_name = "recursive"

    _SEPARATORS = ["\n\n", "\n", ". ", "! ", "? ", "; ", ", ", " ", ""]

    def __init__(
        self, chunk_size: int = 512, overlap: int = 64, min_chunk_size: int = 100
    ) -> None:
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.min_chunk_size = min_chunk_size

    def chunk(self, text: str, metadata: dict | None = None) -> list[TextChunk]:
        meta = metadata or {}
        raw_chunks = self._split(text)
        merged = self._merge(raw_chunks, text)

        result: list[TextChunk] = []
        for idx, (content, start, end) in enumerate(merged):
            if len(content.strip()) >= self.min_chunk_size:
                result.append(
                    TextChunk(
                        content=content.strip(),
                        chunk_index=idx,
                        start_char=start,
                        end_char=end,
                        chunking_strategy=self.strategy_name,
                        metadata=dict(meta),
                    )
                )

        # Re-index after filtering
        for new_idx, chunk in enumerate(result):
            chunk.chunk_index = new_idx

        logger.debug("RecursiveChunker", total_chunks=len(result))
        return result

    def _split(self, text: str) -> list[str]:
        """Recursively split text using the separator hierarchy."""
        for sep in self._SEPARATORS:
            if sep and sep in text:
                parts = text.split(sep)
                result: list[str] = []
                for part in parts:
                    if len(part) > self.chunk_size:
                        result.extend(self._split(part))
                    elif part.strip():
                        result.append(part)
                return result
        # Fall back: split by character
        return [text[i : i + self.chunk_size] for i in range(0, len(text), self.chunk_size)]

    def _merge(
        self, pieces: list[str], original: str
    ) -> list[tuple[str, int, int]]:
        """Merge small pieces into chunks up to chunk_size, tracking positions."""
        merged: list[tuple[str, int, int]] = []
        current = ""
        current_start = 0
        search_pos = 0

        for piece in pieces:
            if len(current) + len(piece) + 1 <= self.chunk_size:
                current = (current + " " + piece).strip() if current else piece
            else:
                if current:
                    start = original.find(current[:30], max(0, search_pos - 10))
                    if start == -1:
                        start = search_pos
                    end = start + len(current)
                    merged.append((current, start, end))
                    search_pos = max(0, end - self.overlap)
                current = piece

        if current:
            start = original.find(current[:30], max(0, search_pos - 10))
            if start == -1:
                start = search_pos
            end = start + len(current)
            merged.append((current, start, end))

        return merged


class SemanticChunker:
    """
    Sentence-level chunker that groups semantically similar sentences.

    Encodes each sentence with a lightweight embedding model and merges
    adjacent sentences whose cosine similarity exceeds `similarity_threshold`.
    Groups are capped at `max_chunk_size` characters.
    """

    strategy_name = "semantic"

    def __init__(
        self,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        similarity_threshold: float = 0.75,
        max_chunk_size: int = 1024,
        min_chunk_size: int = 100,
    ) -> None:
        self.embedding_model_name = embedding_model
        self.similarity_threshold = similarity_threshold
        self.max_chunk_size = max_chunk_size
        self.min_chunk_size = min_chunk_size
        self._model = None  # lazy-loaded

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.embedding_model_name)
        return self._model

    def _split_sentences(self, text: str) -> list[str]:
        sentence_endings = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
        sentences = sentence_endings.split(text)
        return [s.strip() for s in sentences if s.strip()]

    @staticmethod
    def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(np.dot(a, b) / (norm_a * norm_b))

    def chunk(self, text: str, metadata: dict | None = None) -> list[TextChunk]:
        meta = metadata or {}
        sentences = self._split_sentences(text)

        if not sentences:
            return []

        model = self._get_model()
        embeddings = model.encode(sentences, show_progress_bar=False)

        # Group sentences by similarity
        groups: list[list[int]] = [[0]]
        for i in range(1, len(sentences)):
            sim = self._cosine_similarity(embeddings[i - 1], embeddings[i])
            current_group_text = " ".join(sentences[j] for j in groups[-1])
            if sim >= self.similarity_threshold and (
                len(current_group_text) + len(sentences[i]) < self.max_chunk_size
            ):
                groups[-1].append(i)
            else:
                groups.append([i])

        # Build TextChunk objects
        chunks: list[TextChunk] = []
        pos = 0
        for idx, group in enumerate(groups):
            content = " ".join(sentences[i] for i in group).strip()
            if len(content) < self.min_chunk_size:
                continue

            start = text.find(content[:40], pos)
            if start == -1:
                start = pos
            end = start + len(content)

            chunks.append(
                TextChunk(
                    content=content,
                    chunk_index=idx,
                    start_char=start,
                    end_char=end,
                    chunking_strategy=self.strategy_name,
                    metadata=dict(meta),
                )
            )
            pos = end

        for new_idx, chunk in enumerate(chunks):
            chunk.chunk_index = new_idx

        logger.debug("SemanticChunker", total_chunks=len(chunks))
        return chunks


class ChunkerFactory:
    """Instantiates the correct chunking strategy from a string name."""

    _registry: dict[str, type] = {
        "fixed": FixedChunker,
        "overlapping": OverlappingChunker,
        "recursive": RecursiveChunker,
        "semantic": SemanticChunker,
    }

    @classmethod
    def create(
        cls,
        strategy: str,
        chunk_size: int = 512,
        overlap: int = 64,
        min_chunk_size: int = 100,
        **kwargs,
    ) -> ChunkingStrategy:
        strategy = strategy.lower()
        if strategy not in cls._registry:
            raise ValueError(
                f"Unknown chunking strategy '{strategy}'. "
                f"Choose from: {list(cls._registry)}"
            )
        klass = cls._registry[strategy]
        if strategy == "fixed":
            return klass(chunk_size=chunk_size)
        if strategy == "overlapping":
            return klass(chunk_size=chunk_size, overlap=overlap)
        if strategy == "recursive":
            return klass(chunk_size=chunk_size, overlap=overlap, min_chunk_size=min_chunk_size)
        if strategy == "semantic":
            return klass(min_chunk_size=min_chunk_size, **kwargs)
        return klass()
