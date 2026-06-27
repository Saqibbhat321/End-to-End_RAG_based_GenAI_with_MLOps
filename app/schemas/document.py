"""Pydantic schemas for document-related API requests and responses."""

from __future__ import annotations

import uuid
from datetime import datetime

from pydantic import BaseModel, Field, field_validator

from app.models.document import DocumentStatus, DocumentType


class DocumentUploadResponse(BaseModel):
    id: uuid.UUID
    filename: str
    original_filename: str
    file_size: int
    file_type: DocumentType
    status: DocumentStatus
    created_at: datetime

    model_config = {"from_attributes": True}


class DocumentProcessRequest(BaseModel):
    document_id: uuid.UUID
    chunking_strategy: str = Field(default="recursive", pattern="^(fixed|recursive|overlapping|semantic)$")
    chunk_size: int = Field(default=512, ge=100, le=4096)
    chunk_overlap: int = Field(default=64, ge=0, le=512)
    embedding_model: str | None = None


class DocumentResponse(BaseModel):
    id: uuid.UUID
    filename: str
    original_filename: str
    file_size: int
    file_type: DocumentType
    mime_type: str | None
    status: DocumentStatus
    title: str | None
    author: str | None
    page_count: int | None
    word_count: int | None
    chunk_count: int
    embedding_model: str | None
    error_message: str | None
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}


class DocumentListResponse(BaseModel):
    documents: list[DocumentResponse]
    total: int
    page: int
    page_size: int
