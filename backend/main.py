"""
Engram — FastAPI application entry point.

Mounts CORS middleware, loads environment variables, and registers
all HTTP route handlers for memory storage, retrieval, and synthesis.

Run from the repository root:
    uvicorn backend.main:app --reload
"""

import os
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from urllib.parse import urlencode

import httpx

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Bootstrap: env loading and validation
# ---------------------------------------------------------------------------

load_dotenv()

from . import access
from . import sso
from . import collections_
from . import ai
from . import db
from . import memory
from . import migrate
from . import observability
from . import graph
from . import jobs
from . import upload
from .rlm.routes import router as rlm_router
from .entity_resolution_v2 import resolve_entity, EntityCandidate
from .conflict_detection import detect_conflicts
from . import normalize
from .models import CHAT_MODEL
import logging
import json
from datetime import datetime, timezone

observability.configure_logging()
logger = logging.getLogger("engram.ingest")
http_logger = logging.getLogger("engram.http")

RELATION_CLASSIFICATION = {
    "causes": "cumulative",
    "developed": "cumulative",
    "related_to": "cumulative",
    "subentity_of": "cumulative",
    "lives_in": "exclusive",
    "current_employer": "exclusive",
    "marital_status": "exclusive",
    "married_to": "exclusive",
    "job_title": "exclusive",
    "worked_at": "cumulative",
    "friend_of": "cumulative",
    "visited": "cumulative",
    "knows": "cumulative",
}

_NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY")

if not _NVIDIA_API_KEY:
    raise RuntimeError(
        "NVIDIA_API_KEY is not set. "
        "Add it to your .env file or set it as an environment variable."
    )

# ---------------------------------------------------------------------------
# App creation and CORS
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(_app):
    """Bring the database schema up to date before serving (ENGRAM_AUTO_MIGRATE=0 skips it)."""
    if os.getenv("ENGRAM_AUTO_MIGRATE", "1") != "0":
        applied = await run_in_threadpool(migrate.upgrade)
        if applied:
            logging.getLogger("engram.db").info("Applied migrations: %s", ", ".join(applied))
    jobs.start_workers()  # ENGRAM_WORKERS, default 1
    yield
    await run_in_threadpool(jobs.stop_workers)
    db.close_pool()


app = FastAPI(title="Engram", version="1.0.0", lifespan=lifespan)

# ---------------------------------------------------------------------------
# Access control
#
#   API keys             Every data route needs a key in "X-API-Key: <key>" (or
#                        "Authorization: Bearer <key>"): a workspace key
#                        (backend/access.py) scopes the request to its
#                        workspace and scopes (read / write / admin).
#   ENGRAM_API_KEY       A single key for the default workspace with every
#                        scope. While it is unset, requests without a key are
#                        allowed (local use) and act in the default workspace.
#   ENGRAM_CORS_ORIGINS  Comma-separated extra origins allowed to call the API
#                        from a browser. localhost / 127.0.0.1 on any port are
#                        always allowed; add "null" to allow file:// pages.
#
# Requests that carry an Origin header from any other site are refused, so a
# web page you happen to visit cannot use your local Engram (including the
# RLM endpoint) through your browser.
# ---------------------------------------------------------------------------

_LOCAL_ORIGIN = re.compile(r"^https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$")
_PROTECTED_PREFIXES = ("/memory", "/graph", "/review", "/rlm", "/audit", "/workspace", "/jobs", "/collections")


def _extra_origins() -> list[str]:
    return [o.strip().rstrip("/") for o in os.getenv("ENGRAM_CORS_ORIGINS", "").split(",") if o.strip()]


def _origin_allowed(origin: str, request) -> bool:
    if origin in _extra_origins() or _LOCAL_ORIGIN.match(origin):
        return True
    # Same-origin requests (the UI served by this API at its public address).
    return origin == f"{request.url.scheme}://{request.headers.get('host', '')}"


def _sent_key(request) -> str:
    provided = request.headers.get("x-api-key", "")
    auth = request.headers.get("authorization", "")
    if not provided and auth.lower().startswith("bearer "):
        provided = auth[7:]
    return provided.strip()


def _required_scope(method: str, path: str) -> str:
    """read for looking, write for changing memory, admin for managing the workspace."""
    if path.startswith("/workspace/"):
        return "admin"
    return "read" if method in ("GET", "HEAD") else "write"


@app.middleware("http")
async def access_control(request, call_next):
    if request.method == "OPTIONS":  # CORS preflight: handled by CORSMiddleware
        return await call_next(request)
    origin = request.headers.get("origin")
    if origin and not _origin_allowed(origin, request):
        return JSONResponse(status_code=403, content={"error": f"Origin '{origin}' is not allowed."})
    if not request.url.path.startswith(_PROTECTED_PREFIXES):
        return await call_next(request)
    try:
        key = _sent_key(request)
        if not key and request.cookies.get(sso.SESSION_COOKIE):
            principal = await run_in_threadpool(sso.principal_for, request.cookies[sso.SESSION_COOKIE])
        else:
            principal = await run_in_threadpool(access.authenticate, key, allow_local=not sso.enabled())
    except RuntimeError as exc:
        return JSONResponse(status_code=503, content={"error": f"Database error: {exc}"})
    if principal is None:
        return JSONResponse(
            status_code=401,
            content={"error": "Sign in, or send an API key in the X-API-Key header."},
        )
    scope = _required_scope(request.method, request.url.path)
    if not principal.can(scope):
        who = "Your role here" if principal.actor.startswith("user:") else "This key"
        if principal.actor.startswith("user:") and not principal.scopes:
            return JSONResponse(status_code=403, content={
                "error": "You are signed in but not a member of this workspace. Ask an admin to add you."})
        return JSONResponse(status_code=403, content={"error": f"{who} lacks the '{scope}' permission."})
    request.state.principal = principal
    # Everything this request reads or changes is in the principal's
    # workspace, and the audit log records the principal as the actor.
    with db.use_workspace(principal.workspace_id), db.use_actor(principal.actor), \
            db.use_collections(principal.collections):
        return await call_next(request)


# Added after the access-control middleware so it runs first (outermost).
app.add_middleware(
    CORSMiddleware,
    allow_origins=_extra_origins(),
    allow_origin_regex=_LOCAL_ORIGIN.pattern,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type", "X-API-Key", "Authorization"],
)

# Added last, so it runs first: logs and measures every request, including
# ones the access check refuses.
@app.middleware("http")
async def observe(request, call_next):
    rid = observability.new_request_id(request.headers.get("x-request-id"))
    token = observability.request_id.set(rid)
    start = observability.now()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        response.headers["X-Request-ID"] = rid
        return response
    finally:
        elapsed = observability.now() - start
        route = observability.route_of(request)
        if route not in ("/metrics", "/health", "/ready", "static"):
            observability.HTTP_REQUESTS.labels(request.method, route, str(status)).inc()
            observability.HTTP_DURATION.labels(request.method, route).observe(elapsed)
            principal = getattr(request.state, "principal", None)
            http_logger.info(
                "%s %s %s %.0fms", request.method, request.url.path, status, elapsed * 1000,
                extra={"method": request.method, "route": route, "status": status,
                       "duration_ms": round(elapsed * 1000, 1),
                       "workspace_id": getattr(principal, "workspace_id", None),
                       "actor": getattr(principal, "actor", None)},
            )
        observability.request_id.reset(token)


app.include_router(rlm_router, prefix="/rlm")

# ---------------------------------------------------------------------------
# Pydantic request model
# ---------------------------------------------------------------------------


class MemoryRequest(BaseModel):
    text: str
    collection: str | None = None  # name or id; facts are readable by that collection's groups only


class ReviewDecision(BaseModel):
    action: Literal["keep", "merge", "delete"]
    target_id: str | None = None
    reason: str | None = None  # recorded in the audit log


# ---------------------------------------------------------------------------
# Internal helpers for store_memory
# ---------------------------------------------------------------------------


def _node_names(node: dict) -> list[str]:
    """A stored node's name, canonical name and aliases."""
    return [
        node.get("content") or "",
        node.get("canonical_name") or "",
        *memory._parse_aliases(node.get("aliases")),
    ]


def _to_candidate(node: dict) -> EntityCandidate:
    return EntityCandidate(
        id=node["id"],
        canonical_name=node.get("canonical_name") or node["content"],
        type=node.get("entity_type") or "concept",
        aliases=memory._parse_aliases(node.get("aliases")),
        sample_context=node.get("source_mention") or "",
    )


def _create_node(name: str, entity_type: str, embedding: list[float], context: str, *,
                 pending_review: bool, reasoning: str, canonical_name: str | None = None,
                 aliases: list[str] | None = None, provenance=None) -> dict:
    return memory.insert_resolved_node(
        content=name,
        entity_type=entity_type,
        embedding=embedding,
        canonical_name=canonical_name or name,
        aliases=aliases or [],
        pending_review=pending_review,
        source_mention=provenance.source_mention if provenance else context[:500],
        model_used=provenance.model_used if provenance else None,
        decided_at=provenance.decided_at if provenance else None,
        reasoning=reasoning,
    )


def _resolve_entity(name: str, entity_type: str, context: str) -> dict:
    """
    Find or create the node for one extracted entity and return it.

    1. Embed the name and fetch similar nodes.
    2. If one of them already has this exact name or alias, reuse it without
       an LLM call (this also avoids duplicate names).
    3. Otherwise ask entity resolution to MERGE / CREATE_NEW /
       RELATED_SUBENTITY / NEEDS_REVIEW.
    Nothing is dropped: if resolution fails, or names a merge target that
    does not exist, the entity is stored and flagged for review.
    """
    try:
        embedding = ai.extract_embedding(name)
    except Exception as exc:
        logger.warning("Embedding failed for %r (%s); storing without resolution", name, exc)
        return memory.upsert_node(name, entity_type)

    similar = memory.get_similar_candidates(embedding, threshold=0.60)
    key = normalize.name_key(name)
    for node in similar:
        if key in {normalize.name_key(n) for n in _node_names(node)}:
            return node

    try:
        res = resolve_entity(
            mention_name=name,
            mention_type=entity_type,
            context=context,
            candidates=[_to_candidate(c) for c in similar],
            model=CHAT_MODEL,
        )
    except Exception as exc:
        logger.warning("Entity resolution failed for %r (%s); flagged for review", name, exc)
        return _create_node(name, entity_type, embedding, context, pending_review=True,
                           reasoning=f"Entity resolution failed: {exc}")

    if res.decision == "MERGE":
        target = next((c for c in similar if c["id"] == res.merge_target_id), None)
        if target is None:
            target = memory.get_node(res.merge_target_id)
        if target is not None:
            memory.update_node_aliases(target["id"], [name, *res.aliases_to_add],
                                       reason=f"entity resolution: MERGE. {res.reasoning}")
            return target
        logger.warning("Resolution merged %r into unknown node %s; flagged for review",
                       name, res.merge_target_id)
        return _create_node(name, entity_type, embedding, context, pending_review=True,
                           reasoning=f"Merge target {res.merge_target_id} not found. {res.reasoning}",
                           provenance=res.provenance)

    node = _create_node(name, entity_type, embedding, context,
                        pending_review=(res.decision == "NEEDS_REVIEW"),
                        reasoning=res.reasoning, canonical_name=res.canonical_name,
                        aliases=res.aliases_to_add, provenance=res.provenance)
    if res.decision == "RELATED_SUBENTITY" and res.related_subentity_of:
        try:
            memory.insert_edge(node["id"], res.related_subentity_of, "subentity_of")
        except Exception as exc:
            logger.warning("Could not link %r as sub-entity of %s: %s", name, res.related_subentity_of, exc)
    return node


def _upsert_entities(entities: list[str], context: str, entity_types: dict[str, str] | None = None) -> dict[str, dict]:
    """
    Resolve every extracted entity to a node.

    Returns ``{name_key: node}`` so relationships can find their endpoints
    however the LLM capitalised or punctuated them.
    """
    entity_types = entity_types or {}
    resolved: dict[str, dict] = {}
    for name in entities:
        key = normalize.name_key(name)
        if not key or key in resolved:
            continue
        entity_type = normalize.normalize_entity_type(entity_types.get(name))
        resolved[key] = _resolve_entity(normalize.clean_name(name), entity_type, context)
    return resolved


def _insert_relationships(
    relationships: list[dict],
    nodes_by_key: dict[str, dict],
    context: str,
) -> tuple[int, int]:
    """
    Insert an edge for each relationship and return ``(stored, skipped)``.

    Relation types are normalised so exclusive relations (lives_in,
    current_employer, …) reach conflict detection. If conflict detection
    itself fails, the edge is stored anyway and a warning is logged.
    Skipped relationships (unknown endpoint, self-loop) are logged.
    """
    stored = skipped = 0
    now_iso = datetime.now(timezone.utc).isoformat()

    for rel in relationships:
        source = nodes_by_key.get(normalize.name_key(rel.get("from")))
        target = nodes_by_key.get(normalize.name_key(rel.get("to")))
        if source is None or target is None:
            logger.warning("Skipped relationship %r -> %r: endpoint not resolved", rel.get("from"), rel.get("to"))
            skipped += 1
            continue
        from_id, to_id = source["id"], target["id"]
        if from_id == to_id:
            logger.info("Skipped relationship %r -> %r: both resolve to the same node", rel.get("from"), rel.get("to"))
            skipped += 1
            continue

        rel_type = normalize.normalize_relation(rel.get("type"))
        valid_at = normalize.normalize_valid_at(rel.get("valid_at"))
        edge_kwargs = {"fact_text": context, "valid_at": valid_at}

        conflicts = []
        active_edges: list[dict] = []
        if RELATION_CLASSIFICATION.get(rel_type, "cumulative") == "exclusive":
            active_edges = memory.get_active_edges(from_id, rel_type)
            if active_edges:
                try:
                    conflicts = detect_conflicts(
                        entity_id=from_id,
                        relation_type=rel_type,
                        new_fact_text=context,
                        ingestion_timestamp=now_iso,
                        existing_edges=active_edges,
                        extracted_valid_at=valid_at,
                    ).conflicts
                except Exception as exc:
                    logger.warning("Conflict detection failed for %s/%s (%s); storing the edge without it",
                                   from_id, rel_type, exc)

        insert_new = not conflicts  # no conflicts: plain insert
        invalid_new_at = None
        for conflict in conflicts:
            if conflict.action == "INVALIDATE_EXISTING":
                memory.update_edge_invalid_at(conflict.existing_edge_id, conflict.invalid_at,
                                              reason=conflict.reasoning)
                insert_new = True
            elif conflict.action == "INVALIDATE_NEW":
                insert_new, invalid_new_at = True, conflict.invalid_at
            elif conflict.action == "KEEP_BOTH":
                insert_new = True
            elif conflict.action == "MERGE_FACTS":
                existing = next((e for e in active_edges if e["id"] == conflict.existing_edge_id), None)
                if existing:
                    memory.update_edge_fact_text(
                        conflict.existing_edge_id, f"{existing.get('fact_text', '')} | {context}",
                        reason=conflict.reasoning,
                    )

        if insert_new:
            try:
                memory.insert_edge(from_id, to_id, rel_type, invalid_at=invalid_new_at, **edge_kwargs)
                stored += 1
            except ValueError:  # self-loop guard in memory
                skipped += 1
    return stored, skipped


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------


@app.get("/health")
def health_check():
    """Liveness probe. Returns {"status": "ok"}."""
    return {"status": "ok"}


@app.get("/ready")
def readiness():
    """Readiness probe: 200 when the database answers, 503 when it does not."""
    try:
        with db.transaction(admin=True) as tx:
            tx.query("SELECT 1 AS ok")
    except RuntimeError as exc:
        return JSONResponse(status_code=503, content={"status": "unavailable", "error": str(exc)})
    return {"status": "ready", "database": db.dialect()}


@app.get("/metrics")
def metrics(request: Request):
    """Prometheus metrics (see backend/observability.py for access)."""
    if not observability.metrics_allowed(request):
        return JSONResponse(status_code=401, content={"error": "Send ENGRAM_METRICS_TOKEN as a Bearer token."})
    try:
        with db.transaction(admin=True) as tx:
            counts = {r["status"]: r["n"] for r in tx.query("SELECT status, COUNT(*) AS n FROM jobs GROUP BY status")}
    except RuntimeError:
        counts = {}
    body, content_type = observability.render_metrics(counts)
    return Response(content=body, media_type=content_type)


# ---------------------------------------------------------------------------
# POST /memory  (store plain text as graph nodes + edges)
# ---------------------------------------------------------------------------


def _ingest_text(text: str) -> dict:
    """Run the full ingestion pipeline on *text* and return storage counts."""
    extraction = ai.extract_entities(text)
    names = list(extraction.get("entities", []))
    # Endpoints the LLM used in relationships but left out of "entities".
    known = {normalize.name_key(n) for n in names}
    for rel in extraction.get("relationships", []):
        for end_name in (rel.get("from"), rel.get("to")):
            key = normalize.name_key(end_name)
            if key and key not in known:
                known.add(key)
                names.append(normalize.clean_name(end_name))

    nodes_by_key = _upsert_entities(names, text, extraction.get("entity_types", {}))
    edges_stored, skipped = _insert_relationships(extraction.get("relationships", []), nodes_by_key, text)
    node_ids = list(dict.fromkeys(n["id"] for n in nodes_by_key.values()))
    return {
        "nodes_stored": len(node_ids),
        "edges_stored": edges_stored,
        "relationships_skipped": skipped,
        "node_ids": node_ids,
    }


@app.post("/memory")
def store_memory(request: MemoryRequest):
    """
    Accept plain text, extract entities and relationships via the LLM,
    upsert nodes and insert edges into Supabase, and return counts.
    """
    if not request.text or not request.text.strip():
        return JSONResponse(
            status_code=400,
            content={"error": "Request body 'text' must be a non-empty string."},
        )

    try:
        collection_id = collections_.resolve_writable(request.collection)
    except ValueError as exc:
        return JSONResponse(status_code=422, content={"error": str(exc)})
    except RuntimeError as exc:
        return JSONResponse(status_code=503, content={"error": f"Database error: {exc}"})
    try:
        with db.use_collection(collection_id):
            return _ingest_text(request.text)
    except ValueError as exc:
        return JSONResponse(status_code=422, content={"error": f"Entity extraction failed: {exc}"})
    except RuntimeError as exc:
        return JSONResponse(status_code=503, content={"error": f"Database error: {exc}"})
    except Exception as exc:
        return JSONResponse(status_code=500, content={"error": f"Unexpected error: {exc}"})


# ---------------------------------------------------------------------------
# POST /memory/upload  (store a PDF / Word document)
# ---------------------------------------------------------------------------

CHUNK_SIZE = 3000  # characters per LLM extraction call


def _chunk_text(text: str, size: int = CHUNK_SIZE) -> list[str]:
    """Split *text* into chunks of at most ~*size* characters on sentence boundaries."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        while len(sentence) > size:  # a single very long "sentence"
            if current:
                chunks.append(current)
                current = ""
            chunks.append(sentence[:size])
            sentence = sentence[size:]
        if current and len(current) + 1 + len(sentence) > size:
            chunks.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        chunks.append(current)
    return chunks


@app.post("/memory/upload", status_code=202)
async def upload_memory(file: UploadFile = File(...), collection: str | None = Form(None)):
    """
    Extract text from an uploaded PDF or Word document, split it into chunks
    and queue a background job that stores each chunk as memory. Answers 202
    with the job; poll ``GET /jobs/{id}`` for progress and the result.
    """
    try:
        collection_id = await run_in_threadpool(collections_.resolve_writable, collection)
    except ValueError as exc:
        return JSONResponse(status_code=422, content={"error": str(exc)})
    except RuntimeError as exc:
        return JSONResponse(status_code=503, content={"error": f"Database error: {exc}"})
    try:
        document = await upload.process_uploaded_document(file)
    except HTTPException as exc:
        return JSONResponse(status_code=exc.status_code, content={"error": exc.detail})

    chunks = _chunk_text(document.get("text", ""))
    if not chunks:
        return JSONResponse(status_code=422, content={"error": "No text could be extracted from the document."})
    try:
        job = await run_in_threadpool(
            jobs.enqueue, "ingest_document",
            {"filename": document.get("filename", file.filename), "chunks": chunks,
             "collection_id": collection_id, "readable": _readable_list()},
        )
    except RuntimeError as exc:
        return JSONResponse(status_code=503, content={"error": f"Database error: {exc}"})
    return {"job": job}


def _run_ingest_job(job: dict, report) -> dict:
    """
    Store a document's chunks (job kind ``ingest_document``). Chunks whose
    extraction fails are counted and skipped, so one bad chunk does not lose
    the document. Progress is saved after every chunk, and a retry resumes
    after the last finished one.
    """
    payload = job["payload"]
    # The job reads and writes as the person who queued it: the same
    # collections are readable, and facts go into the collection they chose.
    with db.use_collections(payload.get("readable")), db.use_collection(payload.get("collection_id")):
        return _ingest_chunks(job, report)


def _readable_list() -> list[str] | None:
    readable = db.current_collections()
    return None if readable is None else list(readable)


def _ingest_chunks(job: dict, report) -> dict:
    chunks: list[str] = job["payload"]["chunks"]
    progress = {"total": len(chunks), "done": 0, "failed": 0, "nodes_stored": 0, "edges_stored": 0,
                "relationships_skipped": 0, "node_ids": [], **(job.get("progress") or {})}
    for i in range(progress["done"], len(chunks)):
        try:
            result = _ingest_text(chunks[i])
        except ValueError:
            progress["failed"] += 1
        else:
            progress["nodes_stored"] += result["nodes_stored"]
            progress["edges_stored"] += result["edges_stored"]
            progress["relationships_skipped"] += result.get("relationships_skipped", 0)
            progress["node_ids"].extend(result["node_ids"])
        progress["done"] = i + 1
        report(progress)
    if progress["failed"] == len(chunks):
        raise jobs.PermanentError("Entity extraction failed for every chunk of the document.")
    return {
        "filename": job["payload"].get("filename"),
        "chunks": len(chunks),
        "chunks_failed": progress["failed"],
        "nodes_stored": progress["nodes_stored"],
        "edges_stored": progress["edges_stored"],
        "relationships_skipped": progress["relationships_skipped"],
        "node_ids": progress["node_ids"],
    }


jobs.register("ingest_document", _run_ingest_job)


@app.get("/jobs")
def list_jobs(limit: int = 50):
    """The workspace's recent background jobs, newest first."""
    try:
        return {"jobs": jobs.list_jobs(limit)}
    except RuntimeError as exc:
        return JSONResponse(status_code=503, content={"error": f"Database error: {exc}"})


@app.get("/jobs/{job_id}")
def get_job(job_id: str):
    """A job's status (queued, running, succeeded, failed), progress and, when done, its result."""
    try:
        job = jobs.get_job(job_id)
    except RuntimeError as exc:
        return JSONResponse(status_code=503, content={"error": f"Database error: {exc}"})
    if job is None:
        return JSONResponse(status_code=404, content={"error": f"Job '{job_id}' not found."})
    return job


# ---------------------------------------------------------------------------
# Retrieval helpers
# ---------------------------------------------------------------------------

#: Minimum cosine similarity for the embedding fallback in _find_sources.
SEMANTIC_MATCH_THRESHOLD = 0.80


def _find_sources(nodes: list[dict], query_entities: list[str]) -> list[str]:
    """
    Node ids to start retrieval from: name/alias matches first; when there
    are none, the closest nodes by embedding similarity to each entity.
    """
    ids = graph.match_source_nodes(nodes, query_entities)
    if ids:
        return ids
    for entity in query_entities:
        try:
            embedding = ai.extract_embedding(entity)
        except Exception:
            continue  # embeddings are a best-effort fallback
        for candidate in memory.get_similar_candidates(embedding, threshold=SEMANTIC_MATCH_THRESHOLD, k=3):
            if candidate["id"] not in ids:
                ids.append(candidate["id"])
    return ids


def _find_paths(query: str) -> list[dict]:
    """Extract the query's entities, find where they are in the graph and rank paths from there."""
    if not query.strip():
        return []
    query_entities: list[str] = ai.extract_entities(query).get("entities", [])
    nodes = memory.get_all_nodes(with_embeddings=False)
    edges = memory.get_all_edges()
    if not nodes or not edges:
        return []
    sources = _find_sources(nodes, query_entities)
    return graph.top_paths(nodes, edges, query_entities, source_ids=sources, question=query)


# ---------------------------------------------------------------------------
# GET /memory/retrieve  (Dijkstra path retrieval)
# ---------------------------------------------------------------------------


@app.get("/memory/retrieve")
def retrieve_memory(query: str = ""):
    """
    Extract query entities, load the full graph from Supabase, run
    Dijkstra, and return the top-5 causal paths sorted by total cost.
    """
    try:
        paths = _find_paths(query)

        # Step 4 — Return paths (an empty list is a valid HTTP 200 response)
        return {"query": query, "paths": paths}

    except ValueError as exc:
        return JSONResponse(
            status_code=422,
            content={"error": f"Query processing failed: {exc}"},
        )
    except RuntimeError as exc:
        return JSONResponse(
            status_code=503,
            content={"error": f"Database error: {exc}"},
        )
    except Exception as exc:
        return JSONResponse(
            status_code=500,
            content={"error": f"Unexpected error: {exc}"},
        )


# ---------------------------------------------------------------------------
# GET /memory/synthesize  (LLM insight over retrieved paths)
# ---------------------------------------------------------------------------


@app.get("/memory/synthesize")
def synthesize_memory(query: str = ""):
    """
    Run the full retrieval pipeline and pass the resulting paths to the
    LLM for synthesis into a concise, non-obvious insight.
    """
    try:
        # Step 1 — Full retrieval pipeline
        paths = _find_paths(query)

        # Step 2 — Synthesize insight; called even if paths is empty
        insight = ai.synthesize_insight(paths, query)

        # Step 3 — Return response
        return {
            "query": query,
            "insight": insight,
            "paths_used": len(paths),
            "paths": paths,
        }

    except ValueError as exc:
        return JSONResponse(
            status_code=422,
            content={"error": f"Query processing failed: {exc}"},
        )
    except RuntimeError as exc:
        return JSONResponse(
            status_code=503,
            content={"error": f"Database error: {exc}"},
        )
    except Exception as exc:
        return JSONResponse(
            status_code=500,
            content={"error": f"Unexpected error: {exc}"},
        )



# ---------------------------------------------------------------------------
# GET /graph  (whole graph for the UI, read-only)
# ---------------------------------------------------------------------------


def _public_node(node: dict) -> dict:
    """Node fields the UI needs; embeddings are left out to keep responses small."""
    return {
        "id": node["id"],
        "content": node.get("content"),
        "entity_type": node.get("entity_type"),
        "canonical_name": node.get("canonical_name"),
        "aliases": memory._parse_aliases(node.get("aliases")),
        "strength": node.get("strength", 1.0),
        "access_count": node.get("access_count", 0),
        "pending_review": bool(node.get("pending_review")),
        "created_at": node.get("created_at"),
    }


@app.get("/graph")
def get_graph():
    """
    Return every node and edge, with each edge's current decayed weight.
    Unlike /memory/retrieve this has no side effects: nothing is strengthened.
    """
    try:
        nodes = memory.get_all_nodes(with_embeddings=False)
        edges = memory.get_all_edges()
        decayed = graph.apply_decay(edges, nodes) if edges else []
    except RuntimeError as exc:
        return JSONResponse(status_code=503, content={"error": f"Database error: {exc}"})
    except Exception as exc:
        return JSONResponse(status_code=500, content={"error": f"Unexpected error: {exc}"})

    return {
        "nodes": [_public_node(n) for n in nodes],
        "edges": [
            {
                "id": e["id"],
                "from_id": e["from_id"],
                "to_id": e["to_id"],
                "relationship": e.get("relationship"),
                "fact_text": e.get("fact_text"),
                "weight": e.get("weight", 1.0),
                "decayed_weight": e.get("decayed_weight", e.get("weight", 1.0)),
                "created_at": e.get("created_at"),
                "valid_at": e.get("valid_at"),
                "invalid_at": e.get("invalid_at"),
            }
            for e in decayed
        ],
    }


# ---------------------------------------------------------------------------
# Review queue  (entities flagged NEEDS_REVIEW by entity resolution)
# ---------------------------------------------------------------------------


def _review_candidates(node: dict) -> list[dict]:
    """Most similar other nodes, by stored embedding, for a node under review."""
    embedding = node.get("embedding")
    if isinstance(embedding, str):
        try:
            embedding = json.loads(embedding)
        except json.JSONDecodeError:
            embedding = None
    if not embedding:
        return []
    similar = memory.get_similar_candidates(embedding, threshold=0.5, k=5, visible_only=True)
    return [
        {
            "id": c["id"],
            "content": c.get("content"),
            "entity_type": c.get("entity_type"),
            "similarity": round(float(c.get("_similarity", 0.0)), 3),
        }
        for c in similar
        if c["id"] != node["id"]
    ][:4]


@app.get("/review")
def list_review():
    """List entities waiting for a human decision, each with its closest matches."""
    try:
        pending = memory.get_pending_review_nodes()
        items = [
            {
                **_public_node(n),
                "source_mention": n.get("source_mention"),
                "reasoning": n.get("reasoning"),
                "candidates": _review_candidates(n),
            }
            for n in pending
        ]
    except RuntimeError as exc:
        return JSONResponse(status_code=503, content={"error": f"Database error: {exc}"})
    except Exception as exc:
        return JSONResponse(status_code=500, content={"error": f"Unexpected error: {exc}"})
    return {"items": items}


@app.post("/review/{node_id}")
def decide_review(node_id: str, decision: ReviewDecision):
    """
    Resolve a review item:
    ``keep`` clears the flag, ``merge`` folds it into ``target_id``,
    ``delete`` removes it and its edges.
    """
    try:
        if memory.get_node(node_id) is None:
            return JSONResponse(status_code=404, content={"error": f"Node '{node_id}' not found."})
        reason = decision.reason or f"review: {decision.action}"
        if decision.action == "keep":
            memory.clear_pending_review(node_id, reason=reason)
        elif decision.action == "merge":
            if not decision.target_id:
                return JSONResponse(status_code=422, content={"error": "'target_id' is required to merge."})
            memory.merge_nodes(node_id, decision.target_id, reason=reason)
        else:
            memory.delete_node(node_id, reason=reason)
    except ValueError as exc:
        return JSONResponse(status_code=422, content={"error": str(exc)})
    except RuntimeError as exc:
        return JSONResponse(status_code=503, content={"error": f"Database error: {exc}"})
    except Exception as exc:
        return JSONResponse(status_code=500, content={"error": f"Unexpected error: {exc}"})
    return {"status": "ok", "action": decision.action, "node_id": node_id}


# ---------------------------------------------------------------------------
# Audit log
# ---------------------------------------------------------------------------


@app.get("/audit")
def list_audit(entity_id: str | None = None, limit: int = 100, before: str | None = None):
    """
    The workspace's audit log, newest first: who changed what, when and why,
    with the row before and after. ``entity_id`` limits it to one node or
    edge; ``before`` (an ``at`` value) pages back through older entries.
    """
    try:
        entries = memory.get_audit_log(entity_id=entity_id, limit=limit, before=before)
    except RuntimeError as exc:
        return JSONResponse(status_code=503, content={"error": f"Database error: {exc}"})
    except Exception as exc:
        return JSONResponse(status_code=500, content={"error": f"Unexpected error: {exc}"})
    return {"entries": entries}


# ---------------------------------------------------------------------------
# Workspace: who am I, API keys, members
# ---------------------------------------------------------------------------


class NewApiKey(BaseModel):
    name: str
    scopes: list[str] = ["read"]


class MemberChange(BaseModel):
    email: str
    role: Literal["viewer", "editor", "admin", "owner"]


def _db_call(fn, *args, **kwargs):
    """Run a workspace-management call and map its errors to HTTP answers."""
    try:
        return fn(*args, **kwargs)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=f"Database error: {exc}") from exc


@app.get("/workspace")
def whoami(request: Request):
    """The workspace this key works in and what it may do."""
    p = request.state.principal
    return {"workspace_id": p.workspace_id, "actor": p.actor, "scopes": sorted(p.scopes), "role": p.role,
            "collections": None if p.collections is None else list(p.collections)}


@app.get("/workspace/keys")
def list_keys():
    """The workspace's API keys (never their secrets)."""
    return {"keys": _db_call(access.list_api_keys)}


@app.post("/workspace/keys", status_code=201)
def create_key(body: NewApiKey, request: Request):
    """
    Create an API key for this workspace. The response holds the key itself,
    once; store it then. A key cannot get scopes its creator lacks.
    """
    missing = set(body.scopes) - request.state.principal.scopes
    if missing:
        raise HTTPException(status_code=403, detail=f"You cannot grant scopes you lack: {', '.join(sorted(missing))}")
    return _db_call(access.create_api_key, body.name, body.scopes)


@app.delete("/workspace/keys/{key_id}")
def revoke_key(key_id: str):
    if not _db_call(access.revoke_api_key, key_id):
        raise HTTPException(status_code=404, detail=f"No active key '{key_id}' in this workspace.")
    return {"status": "revoked", "id": key_id}


@app.get("/workspace/members")
def list_members():
    return {"members": _db_call(access.list_members)}


@app.post("/workspace/members")
def set_member(body: MemberChange, request: Request):
    """Add someone by e-mail (they get access once sign-in links their account) or change their role."""
    return _db_call(access.set_member, body.email, body.role, by_role=request.state.principal.role or "admin")


@app.delete("/workspace/members/{user_id}")
def remove_member(user_id: str, request: Request):
    if not _db_call(access.remove_member, user_id, by_role=request.state.principal.role or "admin"):
        raise HTTPException(status_code=404, detail=f"'{user_id}' is not a member of this workspace.")
    return {"status": "removed", "user_id": user_id}


# ---------------------------------------------------------------------------
# Collections and groups — see backend/collections_.py
# ---------------------------------------------------------------------------


class NewName(BaseModel):
    name: str


class CollectionGroups(BaseModel):
    group_ids: list[str]


class GroupMember(BaseModel):
    email: str


@app.get("/collections")
def readable_collections():
    """The collections you may read and store facts in (for the store and upload forms)."""
    return {"collections": _db_call(collections_.readable_collections)}


@app.get("/workspace/collections")
def list_collections():
    return {"collections": _db_call(collections_.list_collections)}


@app.post("/workspace/collections", status_code=201)
def create_collection(body: NewName):
    return _db_call(collections_.create_collection, body.name)


@app.post("/workspace/collections/{collection_id}/groups")
def set_collection_groups(collection_id: str, body: CollectionGroups):
    """Limit a collection to these groups; an empty list opens it to every member."""
    return _db_call(collections_.set_collection_groups, collection_id, body.group_ids)


@app.delete("/workspace/collections/{collection_id}")
def delete_collection(collection_id: str):
    if not _db_call(collections_.delete_collection, collection_id):
        raise HTTPException(status_code=404, detail=f"No collection '{collection_id}' in this workspace.")
    return {"status": "deleted", "id": collection_id}


@app.get("/workspace/groups")
def list_groups():
    return {"groups": _db_call(collections_.list_groups)}


@app.post("/workspace/groups", status_code=201)
def create_group(body: NewName):
    return _db_call(collections_.create_group, body.name)


@app.delete("/workspace/groups/{group_id}")
def delete_group(group_id: str):
    if not _db_call(collections_.delete_group, group_id):
        raise HTTPException(status_code=404, detail=f"No group '{group_id}' in this workspace.")
    return {"status": "deleted", "id": group_id}


@app.post("/workspace/groups/{group_id}/members")
def add_group_member(group_id: str, body: GroupMember):
    return _db_call(collections_.add_group_member, group_id, body.email)


@app.delete("/workspace/groups/{group_id}/members/{user_id}")
def remove_group_member(group_id: str, user_id: str):
    if not _db_call(collections_.remove_group_member, group_id, user_id):
        raise HTTPException(status_code=404, detail=f"'{user_id}' is not in group '{group_id}'.")
    return {"status": "removed", "group_id": group_id, "user_id": user_id}


# ---------------------------------------------------------------------------
# Sign-in (OIDC) and sessions — see backend/sso.py
# ---------------------------------------------------------------------------


def _public_url(request: Request) -> str:
    return (os.getenv("ENGRAM_PUBLIC_URL") or str(request.base_url)).rstrip("/")


def _cookie_args(request: Request) -> dict:
    return {"httponly": True, "samesite": "lax", "secure": _public_url(request).startswith("https://")}


@app.get("/auth/providers")
def auth_providers():
    """Sign-in providers the web UI can offer (empty when sign-in is off)."""
    return {"providers": sorted(sso.providers())}


@app.get("/auth/login")
def auth_login(request: Request, provider: str, next: str = "/"):
    try:
        url, state_cookie = sso.start_login(provider, f"{_public_url(request)}/auth/callback", next)
    except sso.SignInError as exc:
        return JSONResponse(status_code=404, content={"error": str(exc)})
    except (httpx.HTTPError, KeyError) as exc:
        return JSONResponse(status_code=502, content={"error": f"The sign-in provider did not answer: {exc}"})
    response = RedirectResponse(url, status_code=302)
    response.set_cookie(sso.STATE_COOKIE, state_cookie, max_age=sso.STATE_LIFETIME_SECONDS, path="/auth",
                        **_cookie_args(request))
    return response


@app.get("/auth/callback")
def auth_callback(request: Request, code: str = "", state: str = "", error: str = ""):
    try:
        if error:
            raise sso.SignInError(f"The sign-in provider said: {error}")
        user, next_path = sso.finish_login(code, state, request.cookies.get(sso.STATE_COOKIE),
                                           f"{_public_url(request)}/auth/callback")
        token = sso.create_session(user)
    except sso.SignInError as exc:
        response = RedirectResponse(f"/?{urlencode({'signin_error': str(exc)})}", status_code=302)
    except (httpx.HTTPError, RuntimeError) as exc:
        response = RedirectResponse(f"/?{urlencode({'signin_error': f'Sign-in failed: {exc}'})}", status_code=302)
    else:
        response = RedirectResponse(next_path, status_code=302)
        response.set_cookie(sso.SESSION_COOKIE, token, max_age=int(sso.SESSION_LIFETIME.total_seconds()),
                            path="/", **_cookie_args(request))
    response.delete_cookie(sso.STATE_COOKIE, path="/auth")
    return response


@app.get("/auth/me")
def auth_me(request: Request):
    """The signed-in person, their current workspace and role, and every workspace they belong to."""
    session = sso.session_for(request.cookies.get(sso.SESSION_COOKIE))
    if session is None:
        return JSONResponse(status_code=401, content={"error": "Not signed in.",
                                                      "providers": sorted(sso.providers())})
    spaces = sso.memberships(session["user_id"])
    current = next((w for w in spaces if w["workspace_id"] == session["workspace_id"]), None)
    return {"email": session["email"], "name": session["name"],
            "workspace_id": current and current["workspace_id"], "role": current and current["role"],
            "workspaces": spaces}


class WorkspaceChoice(BaseModel):
    workspace_id: str


@app.post("/auth/workspace")
def auth_switch_workspace(body: WorkspaceChoice, request: Request):
    if not sso.switch_workspace(request.cookies.get(sso.SESSION_COOKIE, ""), body.workspace_id):
        return JSONResponse(status_code=403, content={"error": "You are not a member of that workspace."})
    return {"status": "ok", "workspace_id": body.workspace_id}


@app.post("/auth/logout")
def auth_logout(request: Request):
    sso.end_session(request.cookies.get(sso.SESSION_COOKIE))
    response = JSONResponse({"status": "signed out"})
    response.delete_cookie(sso.SESSION_COOKIE, path="/")
    return response


# ---------------------------------------------------------------------------
# Web UI — served at "/" so the browser and API share one origin.
# Mounted last so every API route above takes precedence.
# ---------------------------------------------------------------------------

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
if FRONTEND_DIR.is_dir():
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
