"""
Feedback and analytics API routes.

POST /feedback    – Submit user feedback on a RAG response
GET  /analytics   – Retrieve system-wide analytics
GET  /health      – System health check
"""

from __future__ import annotations

import time
import uuid
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_embedding_service, get_mlflow_service, get_vector_store
from app.core.config import get_settings
from app.core.logging import get_logger
from app.database.base import get_db
from app.models.conversation import Query
from app.models.document import Chunk, Document
from app.models.evaluation import Evaluation, Feedback as FeedbackModel, FeedbackRating
from app.schemas.feedback import (
    AnalyticsResponse,
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
)

router = APIRouter(tags=["Feedback & Analytics"])
logger = get_logger(__name__)
settings = get_settings()

_APP_START_TIME = time.time()


@router.post(
    "/feedback",
    response_model=FeedbackResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Submit feedback on a RAG response",
)
async def submit_feedback(
    request: FeedbackRequest,
    db: AsyncSession = Depends(get_db),
) -> FeedbackResponse:
    """Record thumbs up/down or 1–5 star feedback for a query."""
    feedback = FeedbackModel(
        query_id=request.query_id,
        rating=FeedbackRating(request.rating),
        comment=request.comment,
        is_helpful=request.is_helpful,
        correction=request.correction,
    )
    db.add(feedback)
    await db.flush()

    logger.info(
        "Feedback recorded",
        feedback_id=str(feedback.id),
        query_id=str(request.query_id),
        rating=request.rating,
    )
    return FeedbackResponse.model_validate(feedback)


@router.get(
    "/analytics",
    response_model=AnalyticsResponse,
    summary="System-wide usage and quality analytics",
)
async def get_analytics(
    days: int = 7,
    db: AsyncSession = Depends(get_db),
    vector_store=Depends(get_vector_store),
) -> AnalyticsResponse:
    """
    Return aggregate metrics over the last N days.

    Includes query volumes, latency percentiles, quality scores,
    and top accessed documents.
    """
    since = datetime.now(timezone.utc) - timedelta(days=days)

    # Counts
    total_queries = (await db.execute(select(func.count(Query.id)))).scalar_one()
    total_documents = (await db.execute(select(func.count(Document.id)))).scalar_one()
    total_chunks = (await db.execute(select(func.count(Chunk.id)))).scalar_one()

    # Latency aggregates from queries table
    latency_result = await db.execute(
        select(
            func.avg(Query.total_latency_ms),
            func.avg(Query.retrieval_latency_ms),
            func.avg(Query.generation_latency_ms),
        ).where(Query.created_at >= since)
    )
    lat_row = latency_result.one()
    avg_total = float(lat_row[0] or 0.0)
    avg_retrieval = float(lat_row[1] or 0.0)
    avg_generation = float(lat_row[2] or 0.0)

    # Quality averages from evaluations table
    eval_result = await db.execute(
        select(
            func.avg(Evaluation.context_precision),
            func.avg(Evaluation.faithfulness),
            func.avg(Evaluation.response_quality),
        ).where(Evaluation.created_at >= since)
    )
    eval_row = eval_result.one()
    avg_ctx_prec = float(eval_row[0]) if eval_row[0] is not None else None
    avg_faith = float(eval_row[1]) if eval_row[1] is not None else None
    avg_quality = float(eval_row[2]) if eval_row[2] is not None else None

    # Feedback helpful rate
    total_fb = (await db.execute(select(func.count(FeedbackModel.id)))).scalar_one()
    helpful_fb = (
        await db.execute(
            select(func.count(FeedbackModel.id)).where(FeedbackModel.is_helpful == True)  # noqa: E712
        )
    ).scalar_one()
    helpful_rate = helpful_fb / total_fb if total_fb > 0 else None

    # Latency percentiles (simple approximation via all latencies)
    all_lat_result = await db.execute(
        select(Query.total_latency_ms)
        .where(Query.total_latency_ms.isnot(None))
        .order_by(Query.total_latency_ms)
    )
    latencies = [row[0] for row in all_lat_result.all()]
    if latencies:
        n = len(latencies)
        p50 = latencies[int(n * 0.50)]
        p95 = latencies[min(int(n * 0.95), n - 1)]
        p99 = latencies[min(int(n * 0.99), n - 1)]
    else:
        p50 = p95 = p99 = 0.0

    return AnalyticsResponse(
        total_queries=total_queries,
        total_documents=total_documents,
        total_chunks=total_chunks,
        avg_total_latency_ms=round(avg_total, 1),
        avg_retrieval_latency_ms=round(avg_retrieval, 1),
        avg_generation_latency_ms=round(avg_generation, 1),
        avg_context_precision=round(avg_ctx_prec, 4) if avg_ctx_prec else None,
        avg_faithfulness=round(avg_faith, 4) if avg_faith else None,
        avg_response_quality=round(avg_quality, 4) if avg_quality else None,
        helpful_feedback_rate=round(helpful_rate, 4) if helpful_rate else None,
        top_documents=[],    # extend: join queries.sources with documents
        query_volume_by_day=[],  # extend: group-by day
        latency_p50_ms=round(p50, 1),
        latency_p95_ms=round(p95, 1),
        latency_p99_ms=round(p99, 1),
    )


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="System health check",
)
async def health_check(
    db: AsyncSession = Depends(get_db),
    vector_store=Depends(get_vector_store),
    embedding_service=Depends(get_embedding_service),
    mlflow_service=Depends(get_mlflow_service),
) -> HealthResponse:
    """
    Return health status of all system components.

    Checks database connectivity, FAISS index state, embedding model,
    and MLflow availability.
    """
    # Database
    try:
        await db.execute(select(func.now()))
        db_status = "healthy"
    except Exception as exc:
        db_status = f"unhealthy: {exc}"

    # FAISS
    try:
        stats = vector_store.get_stats()
        faiss_status = f"healthy ({stats['total_vectors']} vectors)"
    except Exception as exc:
        faiss_status = f"unhealthy: {exc}"

    # MLflow
    try:
        mlflow_service.setup_experiment()
        mlflow_status = "healthy"
    except Exception as exc:
        mlflow_status = f"degraded: {exc}"

    overall = "healthy" if all(
        "healthy" in s for s in [db_status, faiss_status]
    ) else "degraded"

    uptime = time.time() - _APP_START_TIME

    return HealthResponse(
        status=overall,
        version=settings.app_version,
        environment=settings.app_env,
        database=db_status,
        faiss_index=faiss_status,
        embedding_model=embedding_service.model_name,
        llm_provider=settings.llm_provider,
        mlflow=mlflow_status,
        uptime_seconds=round(uptime, 1),
    )
