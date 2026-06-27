"""Pydantic schemas for chat / RAG query API."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=4096)
    use_hybrid: bool = Field(default=True)
    top_k: int = Field(default=10, ge=1, le=50)
    metadata_filter: dict[str, Any] | None = None
    conversation_id: uuid.UUID | None = None
    stream: bool = Field(default=False)


class SourceCitation(BaseModel):
    document_id: str
    filename: str
    chunk_id: str
    chunk_index: int
    page_number: int | None
    relevance_score: float
    content_preview: str


class TelemetryInfo(BaseModel):
    retrieval_latency_ms: float
    reranking_latency_ms: float
    generation_latency_ms: float
    total_latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    top_k_retrieved: int
    top_k_reranked: int


class QueryResponse(BaseModel):
    query_id: str
    answer: str
    sources: list[SourceCitation]
    question: str
    model_used: str
    embedding_model: str
    retrieval_method: str
    telemetry: TelemetryInfo


class ConversationRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=4096)
    conversation_id: uuid.UUID | None = None
    title: str | None = None
    use_hybrid: bool = Field(default=True)


class ConversationResponse(BaseModel):
    conversation_id: uuid.UUID
    query_id: str
    answer: str
    sources: list[SourceCitation]
    question: str
    message_count: int
    model_used: str
    telemetry: TelemetryInfo


class MessageResponse(BaseModel):
    id: uuid.UUID
    role: str
    content: str
    sources: list | None
    created_at: datetime

    model_config = {"from_attributes": True}


class ConversationHistoryResponse(BaseModel):
    conversation_id: uuid.UUID
    title: str | None
    messages: list[MessageResponse]
    message_count: int
    created_at: datetime
