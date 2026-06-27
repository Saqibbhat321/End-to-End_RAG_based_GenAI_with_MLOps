"""
Cross-encoder reranking service.

Takes the top-k candidates from the retriever and re-scores them using a
cross-encoder model that jointly encodes the (query, passage) pair.

Default model : cross-encoder/ms-marco-MiniLM-L-6-v2
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from app.core.config import get_settings
from app.core.logging import get_logger

if TYPE_CHECKING:
    from app.services.retrieval.retriever import RetrievedChunk

logger = get_logger(__name__)
settings = get_settings()


class CrossEncoderReranker:
    """
    Reranks retrieval candidates using a cross-encoder relevance model.

    The cross-encoder scores each (query, passage) pair jointly, which is more
    accurate than bi-encoder cosine similarity but slower – this is why
    reranking is applied to a small candidate set (top-k from retrieval).
    """

    def __init__(
        self,
        model_name: str | None = None,
        top_k: int | None = None,
        batch_size: int = 32,
        max_length: int = 512,
    ) -> None:
        self.model_name = model_name or settings.reranker_model
        self.top_k = top_k or settings.reranker_top_k
        self.batch_size = batch_size
        self.max_length = max_length
        self._model = None  # lazy-loaded

    def _load_model(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder

            logger.info("Loading cross-encoder reranker", model=self.model_name)
            start = time.perf_counter()
            self._model = CrossEncoder(
                self.model_name,
                max_length=self.max_length,
            )
            logger.info(
                "Cross-encoder loaded",
                model=self.model_name,
                elapsed_s=round(time.perf_counter() - start, 2),
            )
        return self._model

    def rerank(
        self,
        query: str,
        candidates: list["RetrievedChunk"],
        top_k: int | None = None,
    ) -> list["RetrievedChunk"]:
        """
        Re-score candidates and return the top-k by cross-encoder score.

        Parameters
        ----------
        query      : original user query
        candidates : list of RetrievedChunk from the retriever
        top_k      : number of chunks to return (defaults to self.top_k)

        Returns
        -------
        Sorted list of RetrievedChunk with updated .score (cross-encoder logit)
        """
        if not candidates:
            return []

        k = top_k or self.top_k
        model = self._load_model()

        pairs = [(query, chunk.content) for chunk in candidates]

        start = time.perf_counter()
        scores = model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False)
        elapsed_ms = (time.perf_counter() - start) * 1000

        # Attach scores to candidates
        scored: list[tuple[float, "RetrievedChunk"]] = []
        for score, chunk in zip(scores, candidates):
            chunk.score = float(score)
            scored.append((float(score), chunk))

        # Sort descending by cross-encoder score
        scored.sort(key=lambda x: x[0], reverse=True)
        reranked = [chunk for _, chunk in scored[:k]]

        logger.debug(
            "Reranking complete",
            input_candidates=len(candidates),
            output_chunks=len(reranked),
            elapsed_ms=round(elapsed_ms, 1),
            model=self.model_name,
        )
        return reranked

    def get_model_info(self) -> dict:
        return {
            "model_name": self.model_name,
            "top_k": self.top_k,
            "batch_size": self.batch_size,
            "max_length": self.max_length,
            "model_loaded": self._model is not None,
        }
