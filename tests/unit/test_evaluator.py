"""Unit tests for the RAG evaluation framework."""

from __future__ import annotations

import uuid
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from app.services.evaluation.evaluator import EvaluationResult, RAGEvaluator
from app.services.generation.rag_pipeline import RAGResponse, RAGSource


def _make_rag_response(
    question: str = "What is RAG?",
    answer: str = "RAG is Retrieval Augmented Generation. It combines retrieval and generation.",
    num_sources: int = 3,
) -> RAGResponse:
    sources = [
        RAGSource(
            document_id=str(uuid.uuid4()),
            filename=f"doc{i}.pdf",
            chunk_id=str(uuid.uuid4()),
            chunk_index=i,
            page_number=i + 1,
            relevance_score=0.9 - i * 0.1,
            content_preview=(
                "RAG stands for Retrieval Augmented Generation, a technique that combines "
                "vector search with language model generation to produce grounded answers."
            ),
        )
        for i in range(num_sources)
    ]
    return RAGResponse(
        answer=answer,
        sources=sources,
        question=question,
        model_used="gpt-4o-mini",
        embedding_model="sentence-transformers/all-MiniLM-L6-v2",
        retrieval_method="hybrid",
        retrieval_latency_ms=120.0,
        reranking_latency_ms=45.0,
        generation_latency_ms=800.0,
        total_latency_ms=965.0,
        prompt_tokens=500,
        completion_tokens=100,
        top_k_retrieved=10,
        top_k_reranked=5,
    )


class TestRAGEvaluator:
    @pytest.fixture
    def evaluator_with_mock_model(self):
        evaluator = RAGEvaluator()
        # Patch _embed to return deterministic vectors
        def _fake_embed(texts):
            n = len(texts)
            vecs = np.random.randn(n, 384).astype(np.float32)
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            return vecs / (norms + 1e-9)
        evaluator._embed = _fake_embed
        return evaluator

    def test_evaluate_returns_evaluation_result(self, evaluator_with_mock_model):
        response = _make_rag_response()
        result = evaluator_with_mock_model.evaluate(response)
        assert isinstance(result, EvaluationResult)

    def test_all_metrics_in_range(self, evaluator_with_mock_model):
        response = _make_rag_response()
        result = evaluator_with_mock_model.evaluate(response)
        for metric in [
            result.context_precision,
            result.context_recall,
            result.answer_relevance,
            result.groundedness,
            result.faithfulness,
            result.hallucination_rate,
            result.response_quality,
        ]:
            assert 0.0 <= metric <= 1.0, f"Metric out of range: {metric}"

    def test_hallucination_rate_equals_one_minus_faithfulness(self, evaluator_with_mock_model):
        response = _make_rag_response()
        result = evaluator_with_mock_model.evaluate(response)
        assert abs(result.hallucination_rate - (1.0 - result.faithfulness)) < 1e-6

    def test_latency_propagated(self, evaluator_with_mock_model):
        response = _make_rag_response()
        result = evaluator_with_mock_model.evaluate(response)
        assert result.total_latency_ms == 965.0
        assert result.prompt_tokens == 500

    def test_empty_sources_graceful(self, evaluator_with_mock_model):
        response = _make_rag_response(num_sources=0)
        result = evaluator_with_mock_model.evaluate(response)
        assert result.context_precision == 0.0

    def test_to_dict_structure(self, evaluator_with_mock_model):
        response = _make_rag_response()
        result = evaluator_with_mock_model.evaluate(response)
        d = result.to_dict()
        assert "metrics" in d
        assert "latency" in d
        assert "tokens" in d
        assert set(d["metrics"].keys()) >= {
            "context_precision",
            "faithfulness",
            "hallucination_rate",
            "response_quality",
        }
