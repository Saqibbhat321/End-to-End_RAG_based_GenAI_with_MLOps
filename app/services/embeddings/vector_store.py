"""
FAISS vector store with persistence, metadata storage, and hybrid retrieval.

Index types
-----------
- Flat     : Exact L2 search, best for small corpora (< 10k vectors)
- IVFFlat  : Approximate search with inverted file index, scalable
- HNSW     : Hierarchical navigable small-world graph, fast ANN
"""

from __future__ import annotations

import json
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np

from app.core.config import get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)
settings = get_settings()


class SearchResult:
    """Single result from a FAISS similarity search."""

    __slots__ = ("id", "score", "metadata")

    def __init__(self, id: str, score: float, metadata: dict) -> None:
        self.id = id
        self.score = score
        self.metadata = metadata

    def to_dict(self) -> dict:
        return {"id": self.id, "score": self.score, "metadata": self.metadata}

    def __repr__(self) -> str:
        doc = self.metadata.get("filename", "?")
        return f"<SearchResult id={self.id} score={self.score:.4f} doc={doc}>"


class FAISSVectorStore:
    """
    Persistent FAISS index with companion metadata store.

    The index itself stores float32 vectors; metadata (document_id, chunk_id,
    content preview, etc.) is maintained in a parallel dict keyed by FAISS row
    position and persisted alongside the index.
    """

    INDEX_FILE = "faiss.index"
    META_FILE = "faiss_meta.pkl"
    IDS_FILE = "faiss_ids.json"

    def __init__(
        self,
        index_path: str | None = None,
        embedding_dim: int | None = None,
        index_type: str | None = None,
        nlist: int | None = None,
        nprobe: int | None = None,
    ) -> None:
        self.index_path = Path(index_path or settings.faiss_index_path)
        self.index_path.mkdir(parents=True, exist_ok=True)

        self.embedding_dim = embedding_dim or settings.embedding_dimension
        self.index_type = index_type or settings.faiss_index_type
        self.nlist = nlist or settings.faiss_nlist
        self.nprobe = nprobe or settings.faiss_nprobe

        self._index: Any = None          # faiss.Index
        self._metadata: dict[int, dict] = {}   # row_position → metadata
        self._ids: list[str] = []              # row_position → chunk id
        self._id_to_pos: dict[str, int] = {}   # chunk_id → row_position

        self._load_or_create()

    # ── Index lifecycle ────────────────────────────────────────────────────────

    def _create_index(self) -> Any:
        """Instantiate a new FAISS index according to configured index_type."""
        import faiss

        d = self.embedding_dim

        if self.index_type == "Flat":
            index = faiss.IndexFlatIP(d)  # Inner Product (cosine after normalisation)
        elif self.index_type == "IVFFlat":
            quantizer = faiss.IndexFlatIP(d)
            index = faiss.IndexIVFFlat(quantizer, d, self.nlist, faiss.METRIC_INNER_PRODUCT)
        elif self.index_type == "HNSW":
            index = faiss.IndexHNSWFlat(d, 32, faiss.METRIC_INNER_PRODUCT)
        else:
            raise ValueError(f"Unknown index_type '{self.index_type}'")

        logger.info(
            "FAISS index created",
            index_type=self.index_type,
            embedding_dim=d,
        )
        return index

    def _load_or_create(self) -> None:
        """Load persisted index + metadata, or initialise from scratch."""
        import faiss

        idx_file = self.index_path / self.INDEX_FILE
        meta_file = self.index_path / self.META_FILE
        ids_file = self.index_path / self.IDS_FILE

        if idx_file.exists() and meta_file.exists() and ids_file.exists():
            try:
                self._index = faiss.read_index(str(idx_file))
                with open(meta_file, "rb") as f:
                    self._metadata = pickle.load(f)
                with open(ids_file) as f:
                    self._ids = json.load(f)
                self._id_to_pos = {v: k for k, v in enumerate(self._ids)}

                if self.index_type == "IVFFlat":
                    self._index.nprobe = self.nprobe

                logger.info(
                    "FAISS index loaded from disk",
                    vectors=self._index.ntotal,
                    path=str(self.index_path),
                )
                return
            except Exception as exc:
                logger.warning(
                    "Failed to load FAISS index; rebuilding", error=str(exc)
                )

        self._index = self._create_index()
        self._metadata = {}
        self._ids = []
        self._id_to_pos = {}

    def save(self) -> None:
        """Persist index and metadata to disk."""
        import faiss

        idx_file = self.index_path / self.INDEX_FILE
        meta_file = self.index_path / self.META_FILE
        ids_file = self.index_path / self.IDS_FILE

        faiss.write_index(self._index, str(idx_file))
        with open(meta_file, "wb") as f:
            pickle.dump(self._metadata, f)
        with open(ids_file, "w") as f:
            json.dump(self._ids, f)

        logger.info("FAISS index saved", vectors=self._index.ntotal)

    # ── Add / delete ───────────────────────────────────────────────────────────

    def _train_if_needed(self, embeddings: np.ndarray) -> None:
        """Train IVF index if not yet trained (requires nlist vectors minimum)."""
        if hasattr(self._index, "is_trained") and not self._index.is_trained:
            if len(embeddings) < self.nlist:
                import faiss
                # Fall back to Flat until we have enough vectors
                logger.warning(
                    "Not enough vectors to train IVFFlat; falling back to Flat",
                    have=len(embeddings),
                    need=self.nlist,
                )
                self._index = faiss.IndexFlatIP(self.embedding_dim)
            else:
                self._index.train(embeddings)
                logger.info("IVFFlat index trained", vectors=len(embeddings))

    def add_embeddings(
        self,
        embeddings: np.ndarray,
        metadata: list[dict],
        ids: list[str],
    ) -> None:
        """
        Add embeddings to the index.

        Parameters
        ----------
        embeddings : float32 array of shape (n, embedding_dim)
        metadata   : list of n metadata dicts
        ids        : list of n unique string identifiers
        """
        if len(embeddings) == 0:
            return

        emb = np.array(embeddings, dtype=np.float32)
        self._train_if_needed(emb)

        start_pos = len(self._ids)
        self._index.add(emb)

        for i, (id_, meta) in enumerate(zip(ids, metadata)):
            pos = start_pos + i
            self._ids.append(id_)
            self._metadata[pos] = meta
            self._id_to_pos[id_] = pos

        self.save()
        logger.debug("Embeddings added to FAISS", count=len(ids), total=self._index.ntotal)

    def delete_by_document_id(self, document_id: str) -> int:
        """Remove all vectors belonging to a document. Returns count removed."""
        positions_to_remove = [
            pos
            for pos, meta in self._metadata.items()
            if meta.get("document_id") == document_id
        ]
        if not positions_to_remove:
            return 0

        ids_to_remove = [self._ids[pos] for pos in positions_to_remove]

        # Remove from FAISS (requires IDMap or full rebuild)
        # For simplicity we rebuild the index minus the deleted vectors
        self._rebuild_without(set(positions_to_remove))

        count = len(positions_to_remove)
        logger.info("Vectors deleted", document_id=document_id, count=count)
        return count

    def _rebuild_without(self, skip_positions: set[int]) -> None:
        """Rebuild FAISS index excluding given row positions."""
        import faiss

        all_vectors = self._index.reconstruct_n(0, self._index.ntotal)
        new_index = self._create_index()
        new_meta: dict[int, dict] = {}
        new_ids: list[str] = []

        keep_rows = [
            (pos, self._ids[pos], self._metadata[pos])
            for pos in range(len(self._ids))
            if pos not in skip_positions
        ]

        if keep_rows:
            keep_vecs = np.array([all_vectors[pos] for pos, _, _ in keep_rows], dtype=np.float32)
            self._train_if_needed(keep_vecs)
            new_index.add(keep_vecs)

        for new_pos, (_, id_, meta) in enumerate(keep_rows):
            new_meta[new_pos] = meta
            new_ids.append(id_)

        self._index = new_index
        self._metadata = new_meta
        self._ids = new_ids
        self._id_to_pos = {v: k for k, v in enumerate(new_ids)}
        self.save()

    # ── Search ─────────────────────────────────────────────────────────────────

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 10,
        metadata_filter: dict | None = None,
    ) -> list[SearchResult]:
        """
        Similarity search over all indexed vectors.

        Parameters
        ----------
        query_embedding : float32 array of shape (1, dim) or (dim,)
        top_k           : number of candidates to return before filtering
        metadata_filter : optional key→value filter applied post-search

        Returns
        -------
        List of SearchResult ordered by descending similarity score
        """
        if self._index.ntotal == 0:
            logger.warning("FAISS index is empty; returning no results")
            return []

        q = np.array(query_embedding, dtype=np.float32)
        if q.ndim == 1:
            q = q[np.newaxis, :]

        start = time.perf_counter()
        # Fetch extra candidates to allow for post-filter attrition
        fetch_k = min(top_k * 4, self._index.ntotal)
        scores, indices = self._index.search(q, fetch_k)
        elapsed_ms = (time.perf_counter() - start) * 1000

        results: list[SearchResult] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            if idx >= len(self._ids):
                continue
            meta = self._metadata.get(int(idx), {})

            # Apply metadata filter
            if metadata_filter:
                if not all(meta.get(k) == v for k, v in metadata_filter.items()):
                    continue

            results.append(
                SearchResult(
                    id=self._ids[int(idx)],
                    score=float(score),
                    metadata=meta,
                )
            )
            if len(results) == top_k:
                break

        logger.debug(
            "FAISS search complete",
            top_k=top_k,
            results=len(results),
            elapsed_ms=round(elapsed_ms, 1),
        )
        return results

    def get_stats(self) -> dict:
        """Return index statistics."""
        return {
            "total_vectors": self._index.ntotal,
            "embedding_dim": self.embedding_dim,
            "index_type": self.index_type,
            "index_path": str(self.index_path),
            "is_trained": getattr(self._index, "is_trained", True),
        }
