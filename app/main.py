"""
FastAPI application factory.

Wires together all routes, middleware, lifecycle hooks,
and the OpenAPI documentation.
"""

from __future__ import annotations

import time
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.middleware.logging_middleware import RequestLoggingMiddleware
from app.api.routes import chat, documents, feedback
from app.core.config import get_settings
from app.core.logging import get_logger, setup_logging

settings = get_settings()
setup_logging(log_level=settings.log_level, log_format=settings.log_format)
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Application startup and shutdown lifecycle."""
    logger.info(
        "RAG GenAI System starting",
        version=settings.app_version,
        env=settings.app_env,
        llm_provider=settings.llm_provider,
    )

    # Ensure data directories exist
    settings.upload_path.mkdir(parents=True, exist_ok=True)
    settings.processed_path.mkdir(parents=True, exist_ok=True)
    settings.faiss_index_path_obj.mkdir(parents=True, exist_ok=True)

    # Seed system user
    try:
        from app.database.base import seed_system_user
        await seed_system_user()
        logger.info("System user ready")
    except Exception as exc:
        logger.warning("System user seed skipped", error=str(exc))

    # Pre-warm embedding service (loads model into memory)
    try:
        from app.api.dependencies import get_embedding_service
        svc = get_embedding_service()
        svc._load_model()
        logger.info("Embedding model pre-loaded", model=svc.model_name)
    except Exception as exc:
        logger.warning("Embedding pre-warm failed", error=str(exc))

    # Setup MLflow experiment
    try:
        from app.api.dependencies import get_mlflow_service
        mlflow_svc = get_mlflow_service()
        mlflow_svc.setup_experiment()
    except Exception as exc:
        logger.warning("MLflow setup skipped", error=str(exc))

    logger.info("Application ready")
    yield

    logger.info("Application shutting down")


def create_app() -> FastAPI:
    """Construct and configure the FastAPI application."""
    app = FastAPI(
        title="RAG GenAI System",
        description=(
            "Production-grade End-to-End Retrieval-Augmented Generation platform "
            "with MLOps, multi-format document ingestion, FAISS vector search, "
            "cross-encoder reranking, and evaluation dashboards."
        ),
        version=settings.app_version,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )

    # ── CORS ──────────────────────────────────────────────────────────────────
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── Request logging ────────────────────────────────────────────────────────
    app.add_middleware(RequestLoggingMiddleware)

    # ── Global exception handler ───────────────────────────────────────────────
    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.error(
            "Unhandled exception",
            path=request.url.path,
            method=request.method,
            error=str(exc),
            exc_info=True,
        )
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error", "type": type(exc).__name__},
        )

    # ── Routers ────────────────────────────────────────────────────────────────
    prefix = settings.api_v1_prefix
    app.include_router(documents.router, prefix=prefix)
    app.include_router(chat.router, prefix=prefix)
    app.include_router(feedback.router, prefix=prefix)

    # ── Root endpoint ──────────────────────────────────────────────────────────
    @app.get("/", tags=["Root"])
    async def root() -> dict:
        return {
            "name": settings.app_name,
            "version": settings.app_version,
            "environment": settings.app_env,
            "docs": "/docs",
            "health": f"{prefix}/health",
        }

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.reload,
        workers=1 if settings.reload else settings.workers,
        log_level=settings.log_level.lower(),
    )
