# RAG GenAI System – Interview Guide

This guide prepares you to discuss every component of this system in AI/ML/MLOps engineering interviews.

---

## 1. What is RAG and why does it matter?

**RAG (Retrieval-Augmented Generation)** addresses a fundamental limitation of LLMs: they have a fixed knowledge cutoff and cannot access proprietary data. RAG solves this by:

1. **Retrieving** relevant passages from a private knowledge base at inference time
2. **Augmenting** the LLM prompt with that context
3. **Generating** an answer grounded in the retrieved evidence

**Benefits over fine-tuning:**
- No expensive retraining; knowledge can be updated by re-ingesting documents
- Answers are traceable to specific sources (citations)
- Hallucination rate is significantly lower when context is provided
- Works with any LLM provider (OpenAI, NVIDIA NIM, open-source)

---

## 2. System Architecture (Design Interview)

### Document Ingestion Pipeline
```
Upload → Parse (PDF/DOCX/TXT) → Clean → Chunk → Embed → FAISS + PostgreSQL
```

**Key design decisions:**
- **Async processing** with FastAPI `BackgroundTasks` so uploads return immediately
- **Content hashing** (`SHA-256`) deduplicates chunks across re-ingests
- **Metadata extraction** stores author, page count, language for filtering

### Chunking Strategy Trade-offs
| Strategy | Pros | Cons |
|----------|------|------|
| Fixed | Simple, fast | Breaks semantic units |
| Recursive | Respects structure | Slightly slower |
| Overlapping | Preserves context at boundaries | More chunks, higher cost |
| Semantic | Best semantic coherence | Requires embedding model at index time |

**Default choice:** Recursive (paragraph → sentence → word hierarchy)

### Embedding Models
- **all-MiniLM-L6-v2** (384d): fastest, good for most enterprise use cases
- **BGE-small/base**: higher BEIR scores, need query prefix (`"Represent this sentence..."`)
- Embeddings are **normalized** (unit vectors) so inner product = cosine similarity

### FAISS Index Types
| Type | Best For | Trade-off |
|------|----------|-----------|
| `Flat` | <10K vectors, exact search | Slow at scale |
| `IVFFlat` | 10K–10M vectors | Requires training, tunable nprobe |
| `HNSW` | High-throughput ANN | Memory intensive, no re-training |

### Hybrid Retrieval via RRF
Dense search captures semantic meaning; sparse BM25 captures exact keywords. **Reciprocal Rank Fusion** combines ranked lists without needing score normalization:

```
RRF_score(d) = Σ 1/(k + rank_i(d))   where k=60 (smoothing constant)
```

### Cross-Encoder Reranking
The bi-encoder (FAISS) scores (query, passage) independently → fast but less accurate.
The cross-encoder (`ms-marco-MiniLM-L-6-v2`) encodes the pair jointly → much more accurate but slower.
Solution: retrieve top-20 with FAISS, rerank to top-5 with cross-encoder.

---

## 3. MLOps Design (MLOps Interview)

### Experiment Tracking with MLflow
Every query and ingestion run is logged as an MLflow experiment run:
- **Parameters**: embedding_model, chunk_size, chunking_strategy, reranker_model, prompt_version
- **Metrics**: all 8 evaluation metrics + latency breakdowns
- **Artifacts**: retrieved chunks JSON, evaluation reports

### Evaluation Metrics Explained
| Metric | Formula | Threshold |
|--------|---------|-----------|
| Context Precision | #relevant_retrieved / #retrieved | >0.7 |
| Context Recall | #answer_sents_in_ctx / #answer_sents | >0.6 |
| Answer Relevance | cosine_sim(question, answer) | >0.7 |
| Faithfulness | #grounded_sents / #sents | >0.8 |
| Hallucination Rate | 1 - Faithfulness | <0.2 |
| Response Quality | Weighted composite | >0.75 |

### Evaluation Implementation
This system uses **embedding-based evaluation** (no judge LLM required):
- Cosine similarity between question/answer/context embeddings
- Sentence-level attribution checking
- Production systems can add GPT-4-as-a-judge for higher accuracy

### Model Registry
```python
mlflow.register_model(
    model_uri=f"runs:/{run_id}/embedding_model",
    name="rag-embedding-model",
    tags={"type": "embedding", "framework": "sentence-transformers"}
)
```

---

## 4. FastAPI Backend Design

### Why FastAPI?
- Native async support via `asyncio` + `asyncpg`
- Automatic OpenAPI/Swagger documentation
- Pydantic v2 validation with zero extra code
- BackgroundTasks for async document processing

### Dependency Injection Pattern
```python
@lru_cache(maxsize=1)
def get_rag_pipeline() -> RAGPipeline:
    """Singleton RAG pipeline – all services wired here."""
    ...

@router.post("/chat/query")
async def query(pipeline=Depends(get_rag_pipeline)):
    ...
```
All heavy services (embedding model, FAISS index, reranker) are singletons loaded once at startup.

### Error Handling Strategy
1. Pydantic validates all inputs (HTTP 422 on schema violation)
2. Custom HTTP exceptions for business logic (404, 409, 413, 415)
3. Global exception handler catches unhandled errors (HTTP 500 with structured JSON)
4. Tenacity retry logic on LLM API calls (3 retries, exponential backoff)

---

## 5. Database Design

### Why PostgreSQL?
- ACID compliance for audit trails
- JSON columns for flexible metadata without schema changes
- Full-text search (`pg_trgm`) for sparse retrieval fallback
- Native UUID support

### Why FAISS for vectors (not PostgreSQL)?
- FAISS is orders of magnitude faster for ANN search at scale
- PostgreSQL `pgvector` is viable for <1M vectors but FAISS scales to billions
- FAISS supports GPU acceleration and distributed indexes

### Table Design Highlights
- **Chunks** store `embedding_id` → allows updating embeddings without rewriting chunks
- **Queries** capture complete telemetry (latency per stage, token counts) for analytics
- **AuditLogs** are append-only with `request_id` for request correlation

---

## 6. Production Considerations

### Scalability
- **Horizontal scaling**: stateless FastAPI app; run N workers behind a load balancer
- **FAISS**: use FAISS-GPU or Milvus/Weaviate for >100M vectors
- **Async DB**: `asyncpg` connection pool with configurable `pool_size`

### Observability
- **Structured JSON logging** via `structlog` – every log has `request_id`, `method`, `path`
- **Latency tracking**: per-stage breakdowns stored in `queries` table
- **Prometheus metrics**: enabled via `prometheus-client` (scrape port 9090)

### Security
- JWT authentication (`python-jose`, `bcrypt` password hashing)
- File upload validation (extension allowlist + size limit)
- Input sanitization (Pydantic validators on all user inputs)
- Non-root Docker container

### Hallucination Reduction
1. System prompt instructs model to only use provided context
2. High-quality reranking ensures only truly relevant chunks are included
3. Source citations make hallucinations auditable
4. Faithfulness metric monitors hallucination rate per query

---

## 7. Sample Interview Questions & Answers

**Q: How do you handle documents that are too large to fit in the LLM context window?**
A: Chunking ensures only relevant passages are included. The reranker selects the top-5 most relevant chunks (typically ~2,500 tokens) which comfortably fits in any modern LLM context window. For very long answers, I'd implement streaming generation.

**Q: How do you evaluate RAG quality without a human labeler?**
A: I use embedding-based metrics (cosine similarity between question, answer, and context embeddings) as a proxy. For production, I'd add user feedback collection (thumbs up/down, corrections) as a ground-truth signal, and periodically run a sample through a judge LLM.

**Q: What would you change to scale to 10M documents?**
A: Replace FAISS IVFFlat with FAISS HNSW + GPU, or move to Milvus/Weaviate. Add a document processing queue (Celery + Redis) for high-throughput ingestion. Implement multi-tenancy at the FAISS partition level.

**Q: How do you handle multi-turn conversation context?**
A: Each conversation stores messages in PostgreSQL. On each turn, the last 10 messages (5 turns) are retrieved and injected into the LLM system prompt as conversation history. This gives the LLM context for follow-up questions.

**Q: Explain the BM25 + dense hybrid retrieval.**
A: Dense embeddings capture semantic meaning but miss exact keyword matches. BM25 captures term frequency/IDF but misses paraphrases. Hybrid search via RRF combines ranked lists from both – documents appearing high in both lists get the best combined score. Controlled by `hybrid_alpha` (default 0.7 weight to dense).
