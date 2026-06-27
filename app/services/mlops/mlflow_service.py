"""
MLflow integration service for experiment tracking, model registry,
and artifact storage.

Tracks
------
- Embedding model experiments
- Chunking strategy experiments
- Retrieval experiments
- Prompt version experiments
- Per-query evaluation metrics
- System latency and token usage
"""

from __future__ import annotations

import contextlib
import time
from typing import Any

from app.core.config import get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)
settings = get_settings()


class MLflowService:
    """
    Thin wrapper around mlflow providing context managers for experiment runs
    and helpers for logging RAG-specific metrics and artifacts.
    """

    def __init__(
        self,
        tracking_uri: str | None = None,
        experiment_name: str | None = None,
    ) -> None:
        self.tracking_uri = tracking_uri or settings.mlflow_tracking_uri
        self.experiment_name = experiment_name or settings.mlflow_experiment_name
        self._experiment_id: str | None = None
        self._active_run = None

    def _get_mlflow(self):
        import mlflow
        mlflow.set_tracking_uri(self.tracking_uri)
        return mlflow

    def setup_experiment(self) -> str:
        """Create or retrieve the MLflow experiment; return its ID."""
        mlflow = self._get_mlflow()
        experiment = mlflow.get_experiment_by_name(self.experiment_name)
        if experiment is None:
            self._experiment_id = mlflow.create_experiment(
                self.experiment_name,
                artifact_location=settings.mlflow_artifact_root,
            )
            logger.info(
                "MLflow experiment created",
                name=self.experiment_name,
                id=self._experiment_id,
            )
        else:
            self._experiment_id = experiment.experiment_id
            logger.info(
                "MLflow experiment retrieved",
                name=self.experiment_name,
                id=self._experiment_id,
            )
        return self._experiment_id

    @contextlib.contextmanager
    def start_run(
        self,
        run_name: str | None = None,
        tags: dict[str, str] | None = None,
        nested: bool = False,
    ):
        """Context manager that starts an MLflow run and always ends it."""
        mlflow = self._get_mlflow()
        if not self._experiment_id:
            self.setup_experiment()

        mlflow.set_experiment(self.experiment_name)
        run_tags = {
            "app": "rag-genai-system",
            "version": settings.app_version,
            "env": settings.app_env,
        }
        if tags:
            run_tags.update(tags)

        with mlflow.start_run(
            run_name=run_name, tags=run_tags, nested=nested
        ) as run:
            self._active_run = run
            try:
                yield run
            finally:
                self._active_run = None

    def log_rag_config(
        self,
        embedding_model: str,
        chunking_strategy: str,
        chunk_size: int,
        chunk_overlap: int,
        retrieval_top_k: int,
        reranker_model: str,
        llm_model: str,
        prompt_version: str = "v1",
    ) -> None:
        """Log RAG pipeline configuration as MLflow parameters."""
        import mlflow

        mlflow.log_params(
            {
                "embedding_model": embedding_model,
                "chunking_strategy": chunking_strategy,
                "chunk_size": chunk_size,
                "chunk_overlap": chunk_overlap,
                "retrieval_top_k": retrieval_top_k,
                "reranker_model": reranker_model,
                "llm_model": llm_model,
                "prompt_version": prompt_version,
            }
        )

    def log_retrieval_metrics(
        self,
        context_precision: float | None = None,
        context_recall: float | None = None,
        retrieval_latency_ms: float | None = None,
        reranking_latency_ms: float | None = None,
        top_k_retrieved: int | None = None,
        top_k_reranked: int | None = None,
    ) -> None:
        """Log retrieval-specific evaluation metrics."""
        import mlflow

        metrics: dict[str, float] = {}
        if context_precision is not None:
            metrics["context_precision"] = context_precision
        if context_recall is not None:
            metrics["context_recall"] = context_recall
        if retrieval_latency_ms is not None:
            metrics["retrieval_latency_ms"] = retrieval_latency_ms
        if reranking_latency_ms is not None:
            metrics["reranking_latency_ms"] = reranking_latency_ms
        if top_k_retrieved is not None:
            metrics["top_k_retrieved"] = float(top_k_retrieved)
        if top_k_reranked is not None:
            metrics["top_k_reranked"] = float(top_k_reranked)

        if metrics:
            mlflow.log_metrics(metrics)

    def log_generation_metrics(
        self,
        answer_relevance: float | None = None,
        faithfulness: float | None = None,
        groundedness: float | None = None,
        hallucination_rate: float | None = None,
        response_quality: float | None = None,
        generation_latency_ms: float | None = None,
        total_latency_ms: float | None = None,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
    ) -> None:
        """Log generation quality and performance metrics."""
        import mlflow

        metrics: dict[str, float] = {}
        if answer_relevance is not None:
            metrics["answer_relevance"] = answer_relevance
        if faithfulness is not None:
            metrics["faithfulness"] = faithfulness
        if groundedness is not None:
            metrics["groundedness"] = groundedness
        if hallucination_rate is not None:
            metrics["hallucination_rate"] = hallucination_rate
        if response_quality is not None:
            metrics["response_quality"] = response_quality
        if generation_latency_ms is not None:
            metrics["generation_latency_ms"] = generation_latency_ms
        if total_latency_ms is not None:
            metrics["total_latency_ms"] = total_latency_ms
        if prompt_tokens is not None:
            metrics["prompt_tokens"] = float(prompt_tokens)
        if completion_tokens is not None:
            metrics["completion_tokens"] = float(completion_tokens)

        if metrics:
            mlflow.log_metrics(metrics)

    def log_artifact_dict(self, data: dict, filename: str) -> None:
        """Log a dictionary as a JSON artifact."""
        import json
        import tempfile
        from pathlib import Path
        import mlflow

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        ) as f:
            json.dump(data, f, indent=2, default=str)
            tmp_path = f.name

        mlflow.log_artifact(tmp_path, artifact_path="artifacts")
        Path(tmp_path).unlink(missing_ok=True)

    def register_embedding_model(
        self,
        model_name: str,
        run_id: str,
        description: str = "",
    ) -> None:
        """Register an embedding model in the MLflow Model Registry."""
        import mlflow

        model_uri = f"runs:/{run_id}/embedding_model"
        try:
            mlflow.register_model(
                model_uri=model_uri,
                name=model_name,
                tags={"type": "embedding", "framework": "sentence-transformers"},
            )
            logger.info("Embedding model registered", model=model_name)
        except Exception as exc:
            logger.warning("Model registration skipped", error=str(exc))

    def get_active_run_id(self) -> str | None:
        """Return the current MLflow run ID if a run is active."""
        if self._active_run:
            return self._active_run.info.run_id
        return None

    def get_experiment_info(self) -> dict:
        """Return experiment metadata."""
        return {
            "tracking_uri": self.tracking_uri,
            "experiment_name": self.experiment_name,
            "experiment_id": self._experiment_id,
        }
