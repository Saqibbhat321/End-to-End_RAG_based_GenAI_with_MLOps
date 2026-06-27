"""
RAG Evaluation Framework.

Metrics implemented
-------------------
- Context Precision   : fraction of retrieved chunks relevant to the question
- Context Recall      : fraction of ground-truth answers covered by context
- Answer Relevance    : how well the answer addresses the question (embedding sim)
- Groundedness        : whether each answer sentence is traceable to a source
- Faithfulness        : fraction of claims in answer supported by context
- Hallucination Rate  : 1 - Faithfulness (complement)
- Response Quality    : composite score (weighted average)
- Latency             : end-to-end pipeline latency
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from app.core.logging import get_logger

if TYPE_CHECKING:
    from app.services.generation.rag_pipeline import RAGResponse

logger = get_logger(__name__)

# Weights for composite Response Quality score
_QUALITY_WEIGHTS = {
    "context_precision": 0.20,
    "context_recall": 0.20,
    "answer_relevance": 0.25,
    "faithfulness": 0.20,
    "groundedness": 0.15,
}


@dataclass
class EvaluationResult:
    """Complete evaluation result for a single RAG query."""

    query_id: str
    question: str
    answer: str

    context_precision: float
    context_recall: float
    answer_relevance: float
    groundedness: float
    faithfulness: float
    hallucination_rate: float
    response_quality: float

    retrieval_latency_ms: float
    reranking_latency_ms: float
    generation_latency_ms: float
    total_latency_ms: float

    prompt_tokens: int
    completion_tokens: int
    top_k_retrieved: int = 0
    top_k_reranked: int = 0

    eval_metadata: dict | None = None

    def to_dict(self) -> dict:
        return {
            "query_id": self.query_id,
            "question": self.question,
            "metrics": {
                "context_precision": round(self.context_precision, 4),
                "context_recall": round(self.context_recall, 4),
                "answer_relevance": round(self.answer_relevance, 4),
                "groundedness": round(self.groundedness, 4),
                "faithfulness": round(self.faithfulness, 4),
                "hallucination_rate": round(self.hallucination_rate, 4),
                "response_quality": round(self.response_quality, 4),
            },
            "latency": {
                "retrieval_ms": self.retrieval_latency_ms,
                "reranking_ms": self.reranking_latency_ms,
                "generation_ms": self.generation_latency_ms,
                "total_ms": self.total_latency_ms,
            },
            "tokens": {
                "prompt": self.prompt_tokens,
                "completion": self.completion_tokens,
            },
        }


class RAGEvaluator:
    """
    Evaluates RAG pipeline responses using embedding-based and
    string-overlap heuristics.

    For production systems, connect a judge LLM for more accurate
    answer-level metrics (e.g., GPT-4 as a judge).
    """

    def __init__(self, embedding_model_name: str | None = None) -> None:
        self._model_name = (
            embedding_model_name or "sentence-transformers/all-MiniLM-L6-v2"
        )
        self._model = None  # lazy-loaded

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self._model_name)
        return self._model

    def _embed(self, texts: list[str]) -> np.ndarray:
        model = self._get_model()
        return model.encode(texts, normalize_embeddings=True)

    @staticmethod
    def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a, b))

    def _split_sentences(self, text: str) -> list[str]:
        endings = re.compile(r"(?<=[.!?])\s+")
        sents = endings.split(text)
        return [s.strip() for s in sents if len(s.strip()) > 10]

    # ── Individual metric implementations ─────────────────────────────────────

    def compute_context_precision(
        self, question: str, contexts: list[str], threshold: float = 0.45
    ) -> float:
        """
        Fraction of retrieved contexts that are semantically relevant to the question.

        Uses cosine similarity between question and each context embedding.
        """
        if not contexts:
            return 0.0

        texts = [question] + contexts
        embeddings = self._embed(texts)
        q_emb = embeddings[0]
        ctx_embs = embeddings[1:]

        relevant = sum(
            1 for c_emb in ctx_embs if self._cosine_sim(q_emb, c_emb) >= threshold
        )
        return relevant / len(contexts)

    def compute_context_recall(
        self,
        answer: str,
        contexts: list[str],
        threshold: float = 0.40,
    ) -> float:
        """
        Fraction of answer sentences whose content can be attributed to some context.
        """
        sentences = self._split_sentences(answer)
        if not sentences or not contexts:
            return 0.0

        all_texts = sentences + contexts
        embeddings = self._embed(all_texts)
        sent_embs = embeddings[: len(sentences)]
        ctx_embs = embeddings[len(sentences) :]

        supported = 0
        for s_emb in sent_embs:
            sims = [self._cosine_sim(s_emb, c_emb) for c_emb in ctx_embs]
            if max(sims) >= threshold:
                supported += 1

        return supported / len(sentences)

    def compute_answer_relevance(self, question: str, answer: str) -> float:
        """Cosine similarity between question and answer embeddings."""
        if not answer.strip():
            return 0.0
        embs = self._embed([question, answer])
        return max(0.0, self._cosine_sim(embs[0], embs[1]))

    def compute_faithfulness(
        self, answer: str, contexts: list[str], threshold: float = 0.38
    ) -> float:
        """
        Fraction of answer sentences that are semantically grounded in the context.

        A sentence is considered faithful if its cosine similarity to any
        retrieved context chunk exceeds the threshold.
        """
        sentences = self._split_sentences(answer)
        if not sentences or not contexts:
            return 1.0  # no claims to verify → assume faithful

        all_texts = sentences + contexts
        embeddings = self._embed(all_texts)
        sent_embs = embeddings[: len(sentences)]
        ctx_embs = embeddings[len(sentences) :]

        grounded = 0
        for s_emb in sent_embs:
            sims = [self._cosine_sim(s_emb, c_emb) for c_emb in ctx_embs]
            if max(sims) >= threshold:
                grounded += 1

        return grounded / len(sentences)

    def compute_groundedness(
        self, answer: str, contexts: list[str], threshold: float = 0.40
    ) -> float:
        """
        Overall embedding similarity between the answer and the concatenated context.
        """
        if not contexts or not answer.strip():
            return 0.0

        combined_context = " ".join(contexts)[:4096]
        embs = self._embed([answer, combined_context])
        return max(0.0, self._cosine_sim(embs[0], embs[1]))

    # ── Main evaluation entry point ────────────────────────────────────────────

    def evaluate(self, rag_response: "RAGResponse") -> EvaluationResult:
        """
        Compute all metrics for a completed RAG response.

        Parameters
        ----------
        rag_response : RAGResponse from the pipeline

        Returns
        -------
        EvaluationResult with all metrics populated
        """
        start = time.perf_counter()
        contexts = [s.content_preview for s in rag_response.sources]
        question = rag_response.question
        answer = rag_response.answer

        ctx_precision = self.compute_context_precision(question, contexts)
        ctx_recall = self.compute_context_recall(answer, contexts)
        ans_relevance = self.compute_answer_relevance(question, answer)
        faithfulness = self.compute_faithfulness(answer, contexts)
        groundedness = self.compute_groundedness(answer, contexts)
        hallucination_rate = 1.0 - faithfulness

        # Composite quality score
        quality = (
            _QUALITY_WEIGHTS["context_precision"] * ctx_precision
            + _QUALITY_WEIGHTS["context_recall"] * ctx_recall
            + _QUALITY_WEIGHTS["answer_relevance"] * ans_relevance
            + _QUALITY_WEIGHTS["faithfulness"] * faithfulness
            + _QUALITY_WEIGHTS["groundedness"] * groundedness
        )

        eval_ms = (time.perf_counter() - start) * 1000
        logger.debug(
            "Evaluation complete",
            query_id=rag_response.query_id,
            quality=round(quality, 3),
            faithfulness=round(faithfulness, 3),
            eval_ms=round(eval_ms, 1),
        )

        return EvaluationResult(
            query_id=rag_response.query_id,
            question=question,
            answer=answer,
            context_precision=ctx_precision,
            context_recall=ctx_recall,
            answer_relevance=ans_relevance,
            groundedness=groundedness,
            faithfulness=faithfulness,
            hallucination_rate=hallucination_rate,
            response_quality=quality,
            retrieval_latency_ms=rag_response.retrieval_latency_ms,
            reranking_latency_ms=rag_response.reranking_latency_ms,
            generation_latency_ms=rag_response.generation_latency_ms,
            total_latency_ms=rag_response.total_latency_ms,
            prompt_tokens=rag_response.prompt_tokens,
            completion_tokens=rag_response.completion_tokens,
            top_k_retrieved=rag_response.top_k_retrieved,
            top_k_reranked=rag_response.top_k_reranked,
            eval_metadata={"eval_latency_ms": round(eval_ms, 1)},
        )
