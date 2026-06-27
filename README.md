# End-to-End RAG-Based Generative AI System with MLOps

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-green.svg)](https://fastapi.tiangolo.com)
[![MLflow](https://img.shields.io/badge/MLflow-2.13-orange.svg)](https://mlflow.org)
[![FAISS](https://img.shields.io/badge/FAISS-1.8-red.svg)](https://github.com/facebookresearch/faiss)

A **production-grade** Retrieval-Augmented Generation (RAG) platform for enterprise document intelligence. Supports PDF, DOCX, and TXT ingestion; multi-model embeddings; FAISS vector search; cross-encoder reranking; OpenAI/NVIDIA NIM generation; MLflow experiment tracking; and a full evaluation dashboard.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        RAG GenAI System                                  │
│                                                                           │
│  ┌──────────┐    ┌──────────┐    ┌─────────────┐    ┌──────────────┐   │
│  │ Document  │    │ Chunking │    │  Embedding  │    │    FAISS     │   │
│  │  Upload   │───▶│ Strategy │───▶│  Generator  │───▶│ Vector Store │   │
│  │(PDF/DOCX  │    │(Recursive│    │(MiniLM/BGE) │    │(IVFFlat/HNSW)│  │
│  │  /TXT)    │    │/Semantic)│    │             │    │              │   │
│  └──────────┘    └──────────┘    └─────────────┘    └──────────────┘   │
│                                                              │            │
│  ┌──────────────────────────────────────────────────────────▼────────┐  │
│  │                         Query Pipeline                             │  │
│  │                                                                     │  │
│  │  User Query ──▶ Embed ──▶ FAISS Search ──▶ BM25 Sparse ──▶ RRF   │  │
│  │                                                          Fusion    │  │
│  │                              Cross-Encoder Reranker ◀────────────  │  │
│  │                                      │                             │  │
│  │                            Context Builder + Citations             │  │
│  │                                      │                             │  │
│  │                         LLM (GPT-4o-mini / NIM)                   │  │
│  │                                      │                             │  │
│  │                              Grounded Answer + Sources             │  │
│  └────────────────────────────────────────────────────────────────────┘  │
│                                                                           │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────────────────┐   │
│  │  PostgreSQL  │    │    MLflow    │    │    Evaluation Framework   │   │
│  │  (10 tables) │    │(Experiments) │    │(Precision/Recall/Faith.) │   │
│  └──────────────┘    └──────────────┘    └──────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## Quick Start

### 1. Clone and configure

```bash
git clone https://github.com/your-org/rag-genai-system.git
cd rag-genai-system
cp .env.example .env
# Edit .env: set OPENAI_API_KEY (or NVIDIA_API_KEY)
```

### 2. Docker Compose (recommended)

```bash
docker compose up -d --build
# API:    http://localhost:8000/docs
# MLflow: http://localhost:5000
```

### 3. Local development

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
alembic upgrade head
uvicorn app.main:app --reload
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/v1/documents/upload` | Upload PDF/DOCX/TXT |
| `POST` | `/api/v1/documents/process` | Trigger ingestion pipeline |
| `GET` | `/api/v1/documents` | List all documents |
| `DELETE` | `/api/v1/documents/{id}` | Delete document + embeddings |
| `POST` | `/api/v1/chat/query` | Single-turn RAG query |
| `POST` | `/api/v1/chat/conversation` | Multi-turn conversation |
| `GET` | `/api/v1/chat/history` | Conversation history |
| `POST` | `/api/v1/feedback` | Submit response feedback |
| `GET` | `/api/v1/analytics` | System analytics |
| `GET` | `/api/v1/health` | Health check |

Full interactive docs: `http://localhost:8000/docs`

---

## System Components

### Document Ingestion
- **PDF Loader** – `pypdf` with metadata extraction (title, author, page count)
- **DOCX Loader** – `python-docx` with table and paragraph extraction
- **Text Loader** – encoding detection via `chardet`, supports UTF-8/Latin-1/etc.

### Chunking Strategies
| Strategy | Description |
|----------|-------------|
| `fixed` | Fixed character count, no overlap |
| `overlapping` | Sliding window with configurable overlap |
| `recursive` | Hierarchy-aware: paragraph → sentence → word |
| `semantic` | Sentence-level grouping by embedding cosine similarity |

### Embedding Models
| Model | Dimensions | Use Case |
|-------|-----------|----------|
| `sentence-transformers/all-MiniLM-L6-v2` | 384 | Fast, general purpose |
| `BAAI/bge-small-en-v1.5` | 384 | BEIR benchmark optimised |
| `BAAI/bge-base-en-v1.5` | 768 | Higher accuracy |

### Retrieval
- **Dense retrieval** – FAISS IVFFlat / HNSW with cosine similarity
- **Sparse retrieval** – BM25 keyword search
- **Hybrid fusion** – Reciprocal Rank Fusion (RRF)
- **Cross-encoder reranking** – `cross-encoder/ms-marco-MiniLM-L-6-v2`

### LLM Providers
Set `LLM_PROVIDER` in `.env`:
- `openai` – GPT-4o-mini, GPT-4o via OpenAI API
- `nvidia` – Llama 3.1 70B via NVIDIA NIM API (OpenAI-compatible)
- `ollama` – Any local model via Ollama

### Evaluation Metrics
All metrics are computed per-query and logged to MLflow:

| Metric | Range | Description |
|--------|-------|-------------|
| Context Precision | 0–1 | Fraction of retrieved chunks relevant to the question |
| Context Recall | 0–1 | Fraction of answer sentences traceable to context |
| Answer Relevance | 0–1 | Embedding similarity of question ↔ answer |
| Faithfulness | 0–1 | Fraction of claims supported by context |
| Hallucination Rate | 0–1 | 1 – Faithfulness |
| Response Quality | 0–1 | Weighted composite of all metrics |
| Total Latency | ms | End-to-end pipeline latency |

---

## MLOps with MLflow

```bash
# View experiment dashboard
open http://localhost:5000

# Experiments tracked:
# - embedding_model, chunking_strategy, chunk_size, chunk_overlap
# - retrieval_top_k, reranker_model, llm_model, prompt_version
# - All 8 evaluation metrics per query
# - Latency breakdowns (retrieval / reranking / generation)
```

---

## Running Tests

```bash
# All tests
pytest tests/ -v --cov=app --cov-report=term-missing

# Unit tests only
pytest tests/unit/ -v

# Integration tests
pytest tests/integration/ -v

# End-to-end tests
pytest tests/e2e/ -v
```

---

## Database Schema

10 PostgreSQL tables with full UUID primary keys and audit trails:

```
users          → system users
documents      → uploaded documents + metadata
chunks         → text chunks with embedding references
conversations  → multi-turn conversation sessions
messages       → individual messages (user / assistant / system)
queries        → RAG queries with full telemetry
experiments    → MLflow experiment metadata (PostgreSQL mirror)
evaluations    → per-query RAG evaluation metrics
feedback       → user thumbs-up/down and star ratings
audit_logs     → immutable event audit trail
```

---

## Project Structure

```
.
├── app/
│   ├── api/
│   │   ├── middleware/       # Request logging, auth
│   │   └── routes/           # documents, chat, feedback
│   ├── core/
│   │   ├── config/           # Pydantic settings
│   │   ├── security/         # JWT auth
│   │   └── logging.py        # Structlog JSON logging
│   ├── database/             # SQLAlchemy async engine
│   ├── models/               # ORM models (10 tables)
│   ├── schemas/              # Pydantic request/response schemas
│   └── services/
│       ├── ingestion/        # PDF/DOCX/TXT loaders + processor
│       ├── chunking/         # 4 chunking strategies
│       ├── embeddings/       # Embedding service + FAISS store
│       ├── retrieval/        # Hybrid retriever (dense + BM25 + RRF)
│       ├── reranking/        # Cross-encoder reranker
│       ├── generation/       # LLM client + RAG pipeline
│       ├── evaluation/       # RAG metrics evaluator
│       └── mlops/            # MLflow integration
├── tests/
│   ├── unit/                 # Chunking, loaders, vector store, evaluator
│   ├── integration/          # RAG pipeline, document ingestion
│   ├── api/                  # HTTP endpoint tests
│   └── e2e/                  # Full user journey tests
├── alembic/                  # Database migrations
├── docker/
├── scripts/                  # DB init, ingestion scripts
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

---

## Environment Variables

See `.env.example` for the full list. Key variables:

```bash
DATABASE_URL=postgresql+asyncpg://raguser:ragpassword@localhost:5432/ragdb
OPENAI_API_KEY=sk-your-key
LLM_PROVIDER=openai              # openai | nvidia | ollama
DEFAULT_EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
MLFLOW_TRACKING_URI=http://localhost:5000
CHUNKING_STRATEGY=recursive
RETRIEVAL_TOP_K=10
RERANKER_TOP_K=5
```
