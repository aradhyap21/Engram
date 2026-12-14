"""
Engram — operations: structured logs, request ids and metrics.

    ENGRAM_LOG_FORMAT   "json" (one JSON object per line, for log collectors) or "text" (default)
    ENGRAM_LOG_LEVEL    INFO by default

Every response carries an X-Request-ID header (the caller's, if it sent one),
and every log line written while handling it includes the same id.
GET /metrics serves Prometheus metrics: request counts and latency by route,
and job outcomes.
"""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from contextvars import ContextVar

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

request_id: ContextVar[str] = ContextVar("engram_request_id", default="-")

HTTP_REQUESTS = Counter("engram_http_requests_total", "HTTP requests", ["method", "route", "status"])
HTTP_LATENCY = Histogram("engram_http_request_seconds", "HTTP request latency", ["method", "route"],
                         buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60))
JOBS = Counter("engram_jobs_total", "Background jobs finished", ["kind", "status"])


class _RequestIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id.get()
        return True


class JsonFormatter(logging.Formatter):
    _skip = set(vars(logging.LogRecord("", 0, "", 0, "", None, None))) | {"message", "asctime"}

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "time": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": getattr(record, "request_id", "-"),
        }
        payload.update({k: v for k, v in vars(record).items() if k not in self._skip and k != "request_id"})
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging() -> None:
    root = logging.getLogger()
    if getattr(root, "_engram_configured", False):
        return
    handler = logging.StreamHandler()
    handler.addFilter(_RequestIdFilter())
    if os.getenv("ENGRAM_LOG_FORMAT", "text").lower() == "json":
        handler.setFormatter(JsonFormatter())
    else:
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s [%(request_id)s] %(message)s"))
    root.handlers = [handler]
    root.setLevel(os.getenv("ENGRAM_LOG_LEVEL", "INFO").upper())
    root._engram_configured = True  # type: ignore[attr-defined]


def new_request_id(incoming: str | None) -> str:
    rid = (incoming or "").strip()
    return rid[:100] if rid else uuid.uuid4().hex[:16]


def observe(method: str, route: str, status: int, started: float) -> None:
    HTTP_REQUESTS.labels(method, route, str(status)).inc()
    HTTP_LATENCY.labels(method, route).observe(time.perf_counter() - started)


def metrics_payload() -> tuple[bytes, str]:
    return generate_latest(), CONTENT_TYPE_LATEST
