"""
Engram — logs and metrics.

* **Structured logs**: ``ENGRAM_LOG_FORMAT=json`` (the Docker image's
  default) writes one JSON object per line; ``text`` (default) stays
  readable in a terminal. ``ENGRAM_LOG_LEVEL`` sets the level (INFO).
  Every API request is logged once on the ``engram.http`` logger with its
  request id, method, route, status, duration, workspace and actor. The id
  is returned in the ``X-Request-ID`` header (or taken from it, if the
  caller sent one).
* **Metrics**: ``GET /metrics`` in Prometheus text format: request counts
  and durations by route and status, and background jobs by status.
  Set ``ENGRAM_METRICS_TOKEN`` and scrape with
  ``Authorization: Bearer <token>``; without it the endpoint answers only
  while ``ENGRAM_API_KEY`` is unset (local use).
"""

from __future__ import annotations

import hmac
import json
import logging
import os
import re
import sys
import time
import uuid
from contextvars import ContextVar
from datetime import datetime, timezone

from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Gauge, Histogram, generate_latest

request_id: ContextVar[str | None] = ContextVar("engram_request_id", default=None)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

_STANDARD = set(vars(logging.makeLogRecord({}))) | {"message", "asctime"}


class JsonFormatter(logging.Formatter):
    """One JSON object per line: time, level, logger, message, request id and any extra fields."""

    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "time": datetime.fromtimestamp(record.created, timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        rid = request_id.get()
        if rid:
            entry["request_id"] = rid
        entry.update({k: v for k, v in vars(record).items() if k not in _STANDARD and not k.startswith("_")})
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry, default=str)


def configure_logging() -> None:
    """Set up the root logger once, from ENGRAM_LOG_FORMAT and ENGRAM_LOG_LEVEL."""
    root = logging.getLogger()
    if getattr(root, "_engram_configured", False):
        return
    handler = logging.StreamHandler(sys.stdout)
    if os.getenv("ENGRAM_LOG_FORMAT", "text").lower() == "json":
        handler.setFormatter(JsonFormatter())
    else:
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root.handlers = [handler]
    root.setLevel(os.getenv("ENGRAM_LOG_LEVEL", "INFO").upper())
    root._engram_configured = True  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

registry = CollectorRegistry()
HTTP_REQUESTS = Counter(
    "engram_http_requests_total", "HTTP requests handled", ["method", "route", "status"], registry=registry
)
HTTP_DURATION = Histogram(
    "engram_http_request_duration_seconds", "HTTP request duration", ["method", "route"], registry=registry,
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60),
)
JOBS = Gauge("engram_jobs", "Background jobs by status", ["status"], registry=registry)
JOB_STATUSES = ("queued", "running", "succeeded", "failed", "cancelled")

_UUID = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")


def route_of(request) -> str:
    """The matched route template (/jobs/{job_id}), so metrics don't explode per id."""
    route = request.scope.get("route")
    path = getattr(route, "path", None)
    if path and path != "/":
        return path
    if request.url.path.startswith(("/memory", "/graph", "/review", "/rlm", "/audit", "/workspace", "/jobs")):
        return _UUID.sub("{id}", request.url.path)
    return "static"


def metrics_allowed(request) -> bool:
    token = os.getenv("ENGRAM_METRICS_TOKEN", "")
    if not token:
        return not os.getenv("ENGRAM_API_KEY")
    auth = request.headers.get("authorization", "")
    sent = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
    return hmac.compare_digest(sent.encode(), token.encode())


def render_metrics(job_counts: dict[str, int]) -> tuple[bytes, str]:
    for status in JOB_STATUSES:
        JOBS.labels(status).set(job_counts.get(status, 0))
    return generate_latest(registry), CONTENT_TYPE_LATEST


def new_request_id(sent: str | None) -> str:
    if sent and re.fullmatch(r"[A-Za-z0-9._-]{1,100}", sent):
        return sent
    return uuid.uuid4().hex


def now() -> float:
    return time.perf_counter()
