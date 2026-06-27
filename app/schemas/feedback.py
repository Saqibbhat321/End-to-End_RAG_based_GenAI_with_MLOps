"""Pydantic schemas for feedback and analytics."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class FeedbackRequest(BaseModel):
    query_id: uuid.UUID
    rating: str = Field(..., pattern="^(thumbs_up|thumbs_down|1|2|3|4|5)$")
    comment: str | None = Field(default=None, max_length=2000)
    is_helpful: bool | None = None
    correction: str | None = Field(default=None, max_length=4096)


class FeedbackResponse(BaseModel):
    id: uuid.UUID
    query_id: uuid.UUID | None
    rating: str
    comment: str | None
    is_helpful: bool | None
    created_at: datetime

    model_config = {"from_attributes": True}


class AnalyticsResponse(BaseModel):
    total_queries: int
    total_documents: int
    total_chunks: int
    avg_total_latency_ms: float
    avg_retrieval_latency_ms: float
    avg_generation_latency_ms: float
    avg_context_precision: float | None
    avg_faithfulness: float | None
    avg_response_quality: float | None
    helpful_feedback_rate: float | None
    top_documents: list[dict[str, Any]]
    query_volume_by_day: list[dict[str, Any]]
    latency_p50_ms: float
    latency_p95_ms: float
    latency_p99_ms: float


class HealthResponse(BaseModel):
    status: str
    version: str
    environment: str
    database: str
    faiss_index: str
    embedding_model: str
    llm_provider: str
    mlflow: str
    uptime_seconds: float
