# Deployment Guide

## Prerequisites
- Docker 24+ and Docker Compose v2
- 8 GB RAM minimum (16 GB recommended for large embedding models)
- OpenAI API key OR NVIDIA NIM API key

---

## 1. Docker Compose (Production)

```bash
# Clone and configure
git clone https://github.com/your-org/rag-genai-system.git
cd rag-genai-system
cp .env.example .env

# Set required secrets in .env
OPENAI_API_KEY=sk-your-actual-key
SECRET_KEY=your-32-char-secret-key-here!!

# Build and start all services
docker compose up -d --build

# Run database migrations
docker compose run --rm migrator

# Verify health
curl http://localhost:8000/api/v1/health
```

**Services:**
- API: http://localhost:8000 (Swagger: /docs)
- MLflow: http://localhost:5000
- PostgreSQL: localhost:5432

---

## 2. Local Development

```bash
# Environment
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# PostgreSQL (via Docker)
docker run -d --name rag_pg \
  -e POSTGRES_DB=ragdb \
  -e POSTGRES_USER=raguser \
  -e POSTGRES_PASSWORD=ragpassword \
  -p 5432:5432 postgres:16-alpine

# Migrations
alembic upgrade head

# Start API with hot reload
uvicorn app.main:app --reload --port 8000
```

---

## 3. MLflow Setup

```bash
# Local MLflow server
pip install mlflow
mlflow server \
  --host 0.0.0.0 \
  --port 5000 \
  --backend-store-uri postgresql://raguser:ragpassword@localhost:5432/ragdb \
  --default-artifact-root ./mlflow_artifacts
```

---

## 4. Ingest Documents

```bash
# Single file
python scripts/ingest_sample.py --file /path/to/document.pdf

# Directory of documents
python scripts/ingest_sample.py --dir /path/to/documents/

# Via API
curl -X POST http://localhost:8000/api/v1/documents/upload \
  -F "file=@document.pdf"

curl -X POST http://localhost:8000/api/v1/documents/process \
  -H "Content-Type: application/json" \
  -d '{"document_id": "<id>", "chunking_strategy": "recursive"}'
```

---

## 5. Query the System

```bash
# Single query
curl -X POST http://localhost:8000/api/v1/chat/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What are the main components of RAG?",
    "use_hybrid": true,
    "top_k": 10
  }'

# Multi-turn conversation
curl -X POST http://localhost:8000/api/v1/chat/conversation \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Explain the retrieval step",
    "title": "RAG Architecture Discussion"
  }'
```

---

## 6. Switch LLM Provider

```bash
# OpenAI (default)
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4o-mini

# NVIDIA NIM
LLM_PROVIDER=nvidia
NVIDIA_API_KEY=nvapi-...
NVIDIA_MODEL=meta/llama-3.1-70b-instruct
NVIDIA_API_BASE=https://integrate.api.nvidia.com/v1

# Ollama (local)
LLM_PROVIDER=ollama
OPENAI_API_BASE=http://localhost:11434/v1
OPENAI_MODEL=llama3
```

---

## 7. Monitoring

```bash
# View application logs
docker compose logs -f app

# Check system analytics
curl http://localhost:8000/api/v1/analytics?days=7

# MLflow experiment dashboard
open http://localhost:5000
```

---

## 8. Production Hardening Checklist

- [ ] Set `SECRET_KEY` to a random 32+ character string
- [ ] Set `APP_ENV=production` and `DEBUG=false`
- [ ] Configure `CORS_ORIGINS` to specific allowed domains
- [ ] Enable HTTPS via reverse proxy (Nginx / Traefik)
- [ ] Set up PostgreSQL with SSL and strong password
- [ ] Configure log shipping (Datadog / CloudWatch / ELK)
- [ ] Set up alerting on `health` endpoint and error rates
- [ ] Backup FAISS index (`data/faiss_index/`) to object storage daily
- [ ] Pin Docker image tags to specific digests in production
