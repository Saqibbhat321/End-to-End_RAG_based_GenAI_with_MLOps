"""
High-level document processing service.

Orchestrates: load → clean → chunk → embed → store in FAISS + PostgreSQL.
"""

from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.logging import get_logger
from app.models.document import Chunk, Document, DocumentStatus, DocumentType
from app.services.chunking.strategies import ChunkerFactory, TextChunk
from app.services.ingestion.loaders import DocumentLoaderFactory, RawDocument

if TYPE_CHECKING:
    from app.services.embeddings.embedding_service import EmbeddingService
    from app.services.embeddings.vector_store import FAISSVectorStore

logger = get_logger(__name__)
settings = get_settings()


class DocumentProcessor:
    """
    Processes a single document through the full ingestion pipeline.

    Steps
    -----
    1. Parse the file (PDF / DOCX / TXT)
    2. Chunk the text using the configured strategy
    3. Generate embeddings for each chunk
    4. Persist chunks to PostgreSQL
    5. Upsert embeddings into FAISS
    """

    def __init__(
        self,
        embedding_service: "EmbeddingService",
        vector_store: "FAISSVectorStore",
    ) -> None:
        self._embedding_service = embedding_service
        self._vector_store = vector_store

    async def process(
        self,
        document: Document,
        db: AsyncSession,
        chunking_strategy: str | None = None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> Document:
        """
        Full ingestion pipeline for a document that is already persisted in DB.

        Updates the document status as processing progresses.
        """
        start = time.perf_counter()
        strategy = chunking_strategy or settings.chunking_strategy
        c_size = chunk_size or settings.chunk_size
        c_overlap = chunk_overlap or settings.chunk_overlap

        logger.info(
            "Starting document processing",
            document_id=str(document.id),
            filename=document.filename,
            strategy=strategy,
        )

        # Mark as processing
        document.status = DocumentStatus.PROCESSING
        await db.flush()

        try:
            # 1. Load raw text
            raw_doc = DocumentLoaderFactory.load(Path(document.file_path))

            # Populate metadata back into the DB record
            document.title = document.title or raw_doc.metadata.get("title") or document.original_filename
            document.author = raw_doc.metadata.get("author")
            document.page_count = raw_doc.page_count or None
            document.word_count = raw_doc.word_count
            document.doc_metadata = raw_doc.metadata

            # 2. Chunk
            chunker = ChunkerFactory.create(
                strategy=strategy,
                chunk_size=c_size,
                overlap=c_overlap,
                min_chunk_size=settings.min_chunk_size,
            )
            text_chunks: list[TextChunk] = chunker.chunk(
                raw_doc.content, metadata=raw_doc.metadata
            )

            if not text_chunks:
                raise ValueError("Document produced zero chunks after processing")

            logger.info(
                "Document chunked",
                document_id=str(document.id),
                total_chunks=len(text_chunks),
                strategy=strategy,
            )

            # 3. Generate embeddings (batched)
            contents = [tc.content for tc in text_chunks]
            embeddings = await self._embedding_service.embed_texts_async(contents)

            # 4. Persist Chunk rows to PostgreSQL
            chunk_ids: list[str] = []
            db_chunks: list[Chunk] = []
            for tc, embedding in zip(text_chunks, embeddings):
                embedding_id = str(uuid.uuid4())
                chunk_ids.append(embedding_id)

                db_chunk = Chunk(
                    document_id=document.id,
                    chunk_index=tc.chunk_index,
                    content=tc.content,
                    content_hash=tc.content_hash,
                    char_count=tc.char_count,
                    page_number=tc.page_number,
                    start_char=tc.start_char,
                    end_char=tc.end_char,
                    chunking_strategy=tc.chunking_strategy,
                    chunk_metadata=tc.metadata,
                    embedding_id=embedding_id,
                    embedding_model=self._embedding_service.model_name,
                )
                db_chunks.append(db_chunk)
                db.add(db_chunk)

            # 5. Upsert into FAISS
            faiss_metadata = [
                {
                    "document_id": str(document.id),
                    "chunk_id": cid,
                    "chunk_index": tc.chunk_index,
                    "filename": document.filename,
                    "content": tc.content[:500],  # first 500 chars for context
                    "page_number": tc.page_number,
                    "source": document.original_filename,
                }
                for tc, cid in zip(text_chunks, chunk_ids)
            ]
            self._vector_store.add_embeddings(
                embeddings=embeddings,
                metadata=faiss_metadata,
                ids=chunk_ids,
            )

            # 6. Finalise document record
            document.status = DocumentStatus.COMPLETED
            document.chunk_count = len(db_chunks)
            document.embedding_model = self._embedding_service.model_name
            await db.flush()

            elapsed_ms = (time.perf_counter() - start) * 1000
            logger.info(
                "Document processing complete",
                document_id=str(document.id),
                chunks=len(db_chunks),
                elapsed_ms=round(elapsed_ms, 1),
            )

        except Exception as exc:
            document.status = DocumentStatus.FAILED
            document.error_message = str(exc)
            await db.flush()
            logger.error(
                "Document processing failed",
                document_id=str(document.id),
                error=str(exc),
                exc_info=True,
            )
            raise

        return document
