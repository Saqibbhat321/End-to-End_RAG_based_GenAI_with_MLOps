"""
FastAPI dependency injection container.

All heavy services are initialised once at startup and reused across requests
via module-level singletons exposed as FastAPI dependencies.
"""

from __future__ import annotations

from functools import lru_cache

from app.core.config import get_settings
from app.core.logging import get_logger
from app.services.embeddings.embedding_service import EmbeddingService
from app.services.embeddings.vector_store import FAISSVectorStore
from app.services.evaluation.evaluator import RAGEvaluator
from app.services.generation.llm_client import LLMClient
from app.services.generation.rag_pipeline import RAGPipeline
from app.services.mlops.mlflow_service import MLflowService
from app.services.reranking.reranker import CrossEncoderReranker

logger = get_logger(__name__)
settings = get_settings()


@lru_cache(maxsize=1)
def get_embedding_service() -> EmbeddingService:
    """Singleton embedding service."""
    return EmbeddingService(
        model_name=settings.default_embedding_model,
        batch_size=settings.embedding_batch_size,
        cache_dir=settings.embedding_cache_dir,
    )


@lru_cache(maxsize=1)
def get_vector_store() -> FAISSVectorStore:
    """Singleton FAISS vector store."""
    return FAISSVectorStore(
        index_path=settings.faiss_index_path,
        embedding_dim=settings.embedding_dimension,
        index_type=settings.faiss_index_type,
        nlist=settings.faiss_nlist,
        nprobe=settings.faiss_nprobe,
    )


@lru_cache(maxsize=1)
def get_reranker() -> CrossEncoderReranker:
    """Singleton cross-encoder reranker."""
    return CrossEncoderReranker(
        model_name=settings.reranker_model,
        top_k=settings.reranker_top_k,
    )


@lru_cache(maxsize=1)
def get_llm_client() -> LLMClient:
    """Singleton LLM client."""
    return LLMClient(provider=settings.llm_provider)


@lru_cache(maxsize=1)
def get_rag_pipeline() -> RAGPipeline:
    """Singleton RAG pipeline that wires together all services."""
    return RAGPipeline(
        embedding_service=get_embedding_service(),
        vector_store=get_vector_store(),
        reranker=get_reranker(),
        llm_client=get_llm_client(),
        retrieval_top_k=settings.retrieval_top_k,
        reranker_top_k=settings.reranker_top_k,
    )


@lru_cache(maxsize=1)
def get_mlflow_service() -> MLflowService:
    """Singleton MLflow service."""
    return MLflowService(
        tracking_uri=settings.mlflow_tracking_uri,
        experiment_name=settings.mlflow_experiment_name,
    )


@lru_cache(maxsize=1)
def get_evaluator() -> RAGEvaluator:
    """Singleton RAG evaluator."""
    return RAGEvaluator(embedding_model_name=settings.default_embedding_model)
