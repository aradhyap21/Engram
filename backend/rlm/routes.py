"""
RLM API route: POST /rlm/query.

Callers may lower the safety caps but never raise them past the server
maximums below, and only a few queries run at once.
"""

import os
import threading

from fastapi import APIRouter
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .. import auth
from .engine import RLMConfig, RLMEngine

router = APIRouter()

# Server-side ceilings: a request can ask for less, never for more.
MAX_RECURSION_DEPTH = 10
MAX_LLM_SUBCALLS = 50
MAX_WALL_CLOCK_SECONDS = 300.0
MAX_TOTAL_TOKENS = 500_000
MAX_CONTEXT_CHARS = 2_000_000
MAX_QUERY_CHARS = 4_000

#: How many RLM queries may run at the same time (each one ties up a worker).
MAX_CONCURRENT_QUERIES = int(os.environ.get("ENGRAM_RLM_MAX_CONCURRENT", "2"))
_slots = threading.BoundedSemaphore(max(1, MAX_CONCURRENT_QUERIES))


class RLMQueryRequest(BaseModel):
    context: str = Field(max_length=MAX_CONTEXT_CHARS)
    query: str = Field(min_length=1, max_length=MAX_QUERY_CHARS)
    max_recursion_depth: int | None = Field(default=None, ge=1, le=MAX_RECURSION_DEPTH)
    max_total_llm_subcalls: int | None = Field(default=None, ge=1, le=MAX_LLM_SUBCALLS)
    max_wall_clock_seconds: float | None = Field(default=None, gt=0, le=MAX_WALL_CLOCK_SECONDS)
    max_total_tokens: int | None = Field(default=None, ge=1_000, le=MAX_TOTAL_TOKENS)


class RLMQueryResponse(BaseModel):
    answer: str
    stats: dict


def rlm_enabled() -> bool:
    """The endpoint can be switched off with ENGRAM_RLM_ENABLED=0."""
    return os.environ.get("ENGRAM_RLM_ENABLED", "1").strip().lower() not in {"0", "false", "no", "off"}


@router.post("/query", response_model=RLMQueryResponse)
def rlm_query(request: RLMQueryRequest):
    auth.need("editor")  # each query spends LLM calls
    if not rlm_enabled():
        return JSONResponse(status_code=403, content={"error": "Deep query (RLM) is disabled on this server."})

    if not _slots.acquire(blocking=False):
        return JSONResponse(
            status_code=429,
            content={"error": "Too many deep queries are running. Try again when one finishes."},
        )
    try:
        overrides = {
            name: value
            for name in ("max_recursion_depth", "max_total_llm_subcalls", "max_wall_clock_seconds", "max_total_tokens")
            if (value := getattr(request, name)) is not None
        }
        answer, stats = RLMEngine(RLMConfig(**overrides)).query(request.context, request.query)
    finally:
        _slots.release()

    return RLMQueryResponse(
        answer=answer,
        stats={
            "subcalls_made": stats.subcalls_made,
            "recursion_depth_reached": stats.recursion_depth_reached,
            "tokens_used": stats.tokens_used,
            "elapsed_seconds": stats.elapsed_seconds,
            "capped": stats.capped,
        },
    )
