# Resume Description – RAG GenAI System

## Project Title
**End-to-End RAG-Based Generative AI System with MLOps** | Python · FastAPI · FAISS · PostgreSQL · MLflow · Docker

## One-Line Summary
Architected and implemented a production-grade Retrieval-Augmented Generation platform capable of ingesting enterprise documents (PDF/DOCX/TXT), performing hybrid dense+sparse vector retrieval with cross-encoder reranking, and generating grounded LLM responses with source citations and full MLOps evaluation tracking.

---

## Bullet Points (for resume)

• **Designed a full RAG pipeline** from document ingestion through LLM generation: PDF/DOCX/TXT loaders → 4 chunking strategies (fixed, recursive, overlapping, semantic) → sentence-transformer embeddings → FAISS IVFFlat vector search → BM25 hybrid retrieval via Reciprocal Rank Fusion → cross-encoder reranking → GPT-4o / NVIDIA NIM generation with source citations

• **Built a production FastAPI backend** with 10 REST endpoints, async PostgreSQL (SQLAlchemy + Alembic), Pydantic v2 validation, structured JSON logging (structlog), JWT authentication, and background document processing — handling concurrent requests without blocking the event loop

• **Implemented MLOps lifecycle with MLflow**: tracked 8+ RAG evaluation metrics per query (context precision, faithfulness, hallucination rate, answer relevance, groundedness, response quality), versioned embedding models in the Model Registry, and stored experiment artifacts for chunking/retrieval strategy comparison

• **Engineered a hybrid retrieval system** combining FAISS dense search with BM25 sparse retrieval fused via Reciprocal Rank Fusion, reducing hallucination rate by grounding responses in the top-5 cross-encoder reranked passages

• **Designed a 10-table PostgreSQL schema** covering users, documents, chunks, conversations, messages, queries, experiments, evaluations, feedback, and audit logs — with full UUID primary keys, async connection pooling, and Alembic version-controlled migrations

• **Deployed via Docker Compose** with separate containers for the FastAPI app, PostgreSQL 16, and MLflow tracking server; multi-stage Dockerfile reduces image size; health checks and graceful startup ordering via `depends_on` conditions

• **Wrote 40+ tests** across unit (chunking strategies, FAISS store, evaluator), integration (ingestion → embed → search pipeline), API (endpoint contract tests), and end-to-end (upload → query → feedback journey) using pytest-asyncio

---

## Technologies Used

**AI/ML**: sentence-transformers, FAISS, cross-encoder reranking, OpenAI API, NVIDIA NIM API, MLflow, BM25, Reciprocal Rank Fusion

**Backend**: FastAPI, Uvicorn, SQLAlchemy (async), Alembic, PostgreSQL, asyncpg, Pydantic v2

**Document Processing**: pypdf, python-docx, chardet, unstructured

**MLOps**: MLflow (experiment tracking, model registry, artifact storage), structlog (JSON logging), prometheus-client

**Infrastructure**: Docker, Docker Compose, Python 3.11, pytest-asyncio, httpx

---

## Metrics / Impact (template – fill with your own numbers)

- Achieved **< 2 second** end-to-end RAG latency (retrieval + reranking + generation)
- Reduced hallucination rate to **< 12%** measured by embedding-based faithfulness metric
- Context precision of **> 85%** on internal document corpus
- Ingestion throughput: **~50 documents/minute** with batch embedding (batch_size=32)
- Supports documents up to **50 MB** with chunking into up to **10,000+ vectors per document**
