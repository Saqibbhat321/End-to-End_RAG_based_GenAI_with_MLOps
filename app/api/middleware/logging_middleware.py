"""Request/response logging and telemetry middleware."""

from __future__ import annotations

import time
import uuid
from typing import Callable

import structlog
from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware

from app.core.logging import get_logger

logger = get_logger(__name__)


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """
    Logs every HTTP request with method, path, status code, and latency.

    Also binds a request_id to the structlog context for the duration of
    the request so all log records within that request are correlated.
    """

    SKIP_PATHS = {"/health", "/metrics", "/favicon.ico"}

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        if request.url.path in self.SKIP_PATHS:
            return await call_next(request)

        request_id = str(uuid.uuid4())
        start = time.perf_counter()

        structlog.contextvars.bind_contextvars(
            request_id=request_id,
            method=request.method,
            path=request.url.path,
            client_ip=request.client.host if request.client else "unknown",
        )

        logger.info(
            "Request started",
            user_agent=request.headers.get("user-agent", ""),
        )

        response: Response | None = None
        try:
            response = await call_next(request)
            return response
        except Exception as exc:
            logger.error("Request failed with unhandled exception", error=str(exc), exc_info=True)
            raise
        finally:
            elapsed_ms = (time.perf_counter() - start) * 1000
            status_code = response.status_code if response else 500
            logger.info(
                "Request complete",
                status_code=status_code,
                elapsed_ms=round(elapsed_ms, 1),
            )
            structlog.contextvars.unbind_contextvars(
                "request_id", "method", "path", "client_ip"
            )
