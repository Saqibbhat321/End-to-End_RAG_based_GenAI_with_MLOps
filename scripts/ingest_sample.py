"""
Sample document ingestion script.

Usage:
    python scripts/ingest_sample.py --file path/to/document.pdf
    python scripts/ingest_sample.py --dir path/to/documents/
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


async def ingest_file(file_path: Path) -> None:
    from app.core.logging import setup_logging
    from app.services.ingestion.loaders import DocumentLoaderFactory
    from app.services.chunking.strategies import ChunkerFactory
    from app.services.embeddings.embedding_service import EmbeddingService
    from app.services.embeddings.vector_store import FAISSVectorStore

    setup_logging(log_level="INFO", log_format="text")

    print(f"Loading: {file_path}")
    raw_doc = DocumentLoaderFactory.load(file_path)
    print(f"  Words: {raw_doc.word_count}, Pages: {raw_doc.page_count}")

    chunker = ChunkerFactory.create("recursive", chunk_size=512, overlap=64)
    chunks = chunker.chunk(raw_doc.content, raw_doc.metadata)
    print(f"  Chunks: {len(chunks)}")

    embedding_svc = EmbeddingService()
    contents = [c.content for c in chunks]
    embeddings = embedding_svc.embed_texts(contents)
    print(f"  Embeddings shape: {embeddings.shape}")

    vector_store = FAISSVectorStore()
    import uuid
    ids = [str(uuid.uuid4()) for _ in chunks]
    metadata = [
        {
            "document_id": "sample-doc",
            "chunk_id": ids[i],
            "chunk_index": c.chunk_index,
            "filename": file_path.name,
            "content": c.content[:500],
            "page_number": c.page_number,
            "source": str(file_path),
        }
        for i, c in enumerate(chunks)
    ]
    vector_store.add_embeddings(embeddings=embeddings, metadata=metadata, ids=ids)
    stats = vector_store.get_stats()
    print(f"  FAISS index: {stats['total_vectors']} total vectors")
    print("Done.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest documents into the RAG system")
    parser.add_argument("--file", type=Path, help="Single file to ingest")
    parser.add_argument("--dir", type=Path, help="Directory of files to ingest")
    args = parser.parse_args()

    if args.file:
        asyncio.run(ingest_file(args.file))
    elif args.dir:
        for p in sorted(args.dir.rglob("*")):
            if p.suffix.lower() in {".pdf", ".docx", ".txt", ".md"}:
                asyncio.run(ingest_file(p))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
