#!/usr/bin/env bash
# Production startup script: run migrations then start the application server

set -euo pipefail

echo "==> Running Alembic migrations..."
alembic upgrade head

echo "==> Starting RAG GenAI System on port ${PORT:-8000}..."
exec uvicorn app.main:app \
  --host "${HOST:-0.0.0.0}" \
  --port "${PORT:-8000}" \
  --workers "${WORKERS:-4}" \
  --log-level warning \
  --access-log
