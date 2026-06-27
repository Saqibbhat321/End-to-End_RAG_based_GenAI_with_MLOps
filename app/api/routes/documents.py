"""
Document management API routes.

POST /documents/upload   – Upload a document file
POST /documents/process  – Trigger processing pipeline on an uploaded doc
GET  /documents          – List all documents
DELETE /documents/{id}   – Delete document and its embeddings
"""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, UploadFile, status
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_embedding_service, get_rag_pipeline, get_vector_store
from app.core.config import get_settings
from app.core.logging import get_logger
from app.database.base import get_db
from app.models.document import Document, DocumentStatus, DocumentType
from app.schemas.document import (
    DocumentListResponse,
    DocumentProcessRequest,
    DocumentResponse,
    DocumentUploadResponse,
)
from app.services.ingestion.document_processor import DocumentProcessor

router = APIRouter(prefix="/documents", tags=["Documents"])
logger = get_logger(__name__)
settings = get_settings()


def _detect_document_type(filename: str) -> DocumentType:
    ext = Path(filename).suffix.lower().lstrip(".")
    return DocumentType(ext) if ext in DocumentType._value2member_map_ else DocumentType.UNKNOWN


@router.post(
    "/upload",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload a document for ingestion",
)
async def upload_document(
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db),
) -> DocumentUploadResponse:
    """
    Upload a PDF, DOCX, or TXT document.

    The document is saved to disk and a database record is created with
    status=pending. Call POST /documents/process to trigger embedding generation.
    """
    # Validate extension
    suffix = Path(file.filename or "").suffix.lower().lstrip(".")
    if suffix not in settings.allowed_extensions_list:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"File type '.{suffix}' not supported. Allowed: {settings.allowed_extensions_list}",
        )

    # Validate size
    content = await file.read()
    size_mb = len(content) / (1024 * 1024)
    if size_mb > settings.max_upload_size_mb:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File size {size_mb:.1f} MB exceeds limit of {settings.max_upload_size_mb} MB",
        )

    # Persist to disk
    unique_name = f"{uuid.uuid4()}_{file.filename}"
    save_path = settings.upload_path / unique_name
    save_path.write_bytes(content)

    # Create DB record
    doc = Document(
        owner_id=uuid.UUID("00000000-0000-0000-0000-000000000001"),  # system user
        filename=unique_name,
        original_filename=file.filename or unique_name,
        file_path=str(save_path),
        file_size=len(content),
        file_type=_detect_document_type(file.filename or "").value,
        mime_type=file.content_type,
        status=DocumentStatus.PENDING.value,
    )
    db.add(doc)
    await db.flush()

    logger.info(
        "Document uploaded",
        document_id=str(doc.id),
        filename=doc.original_filename,
        size_mb=round(size_mb, 2),
    )
    return DocumentUploadResponse.model_validate(doc)


@router.post(
    "/process",
    response_model=DocumentResponse,
    summary="Process an uploaded document",
)
async def process_document(
    request: DocumentProcessRequest,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db),
    embedding_service=Depends(get_embedding_service),
    vector_store=Depends(get_vector_store),
) -> DocumentResponse:
    """
    Trigger the full ingestion pipeline: parse → chunk → embed → index.

    Processing runs in the background; poll GET /documents/{id} for status.
    """
    result = await db.execute(
        select(Document).where(Document.id == request.document_id)
    )
    doc = result.scalar_one_or_none()

    if doc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document {request.document_id} not found",
        )

    if doc.status == DocumentStatus.PROCESSING:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Document is already being processed",
        )

    processor = DocumentProcessor(
        embedding_service=embedding_service,
        vector_store=vector_store,
    )

    async def _run_processing() -> None:
        async with db.begin():
            await processor.process(
                document=doc,
                db=db,
                chunking_strategy=request.chunking_strategy,
                chunk_size=request.chunk_size,
                chunk_overlap=request.chunk_overlap,
            )

    background_tasks.add_task(_run_processing)

    logger.info("Document processing scheduled", document_id=str(doc.id))
    return DocumentResponse.model_validate(doc)


@router.get(
    "",
    response_model=DocumentListResponse,
    summary="List all documents",
)
async def list_documents(
    page: int = 1,
    page_size: int = 20,
    status_filter: DocumentStatus | None = None,
    db: AsyncSession = Depends(get_db),
) -> DocumentListResponse:
    """Return a paginated list of all documents."""
    query = select(Document)
    if status_filter:
        query = query.where(Document.status == status_filter)

    count_result = await db.execute(select(func.count()).select_from(Document))
    total = count_result.scalar_one()

    query = query.offset((page - 1) * page_size).limit(page_size)
    result = await db.execute(query)
    docs = result.scalars().all()

    return DocumentListResponse(
        documents=[DocumentResponse.model_validate(d) for d in docs],
        total=total,
        page=page,
        page_size=page_size,
    )


@router.get(
    "/{document_id}",
    response_model=DocumentResponse,
    summary="Get document by ID",
)
async def get_document(
    document_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
) -> DocumentResponse:
    """Retrieve a single document by its UUID."""
    result = await db.execute(select(Document).where(Document.id == document_id))
    doc = result.scalar_one_or_none()
    if doc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document {document_id} not found",
        )
    return DocumentResponse.model_validate(doc)


@router.delete(
    "/{document_id}",
    status_code=status.HTTP_200_OK,
    summary="Delete a document and its embeddings",
)
async def delete_document(
    document_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
    vector_store=Depends(get_vector_store),
) -> None:
    """
    Delete a document, its chunks, and all associated FAISS vectors.
    """
    result = await db.execute(select(Document).where(Document.id == document_id))
    doc = result.scalar_one_or_none()

    if doc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document {document_id} not found",
        )

    # Remove FAISS embeddings
    removed = vector_store.delete_by_document_id(str(document_id))
    logger.info("FAISS vectors removed", document_id=str(document_id), count=removed)

    # Remove file from disk
    try:
        Path(doc.file_path).unlink(missing_ok=True)
    except Exception as exc:
        logger.warning("Could not delete file", path=doc.file_path, error=str(exc))

    await db.delete(doc)
    logger.info("Document deleted", document_id=str(document_id))
