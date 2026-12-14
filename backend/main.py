"""
Engram — FastAPI application entry point.

Mounts CORS middleware, loads environment variables, and registers
all HTTP route handlers for memory storage, retrieval, and synthesis.

Run from the repository root:
    uvicorn backend.main:app --reload
"""

import os
import re
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Bootstrap: env loading and validation
# ---------------------------------------------------------------------------

load_dotenv()

from . import ai
from . import admin_routes
from . import audit
from . import auth
from . import context as ctx
from . import db
from . import jobs
from . import memory
from . import migrate
from . import ops
from . import graph
from .rlm.routes import router as rlm_router
from .entity_resolution_v2 import resolve_entity, EntityCandidate
from .conflict_detection import detect_conflicts
from . import normalize
from .models import CHAT_MODEL
import logging
import json
from datetime import datetime, timezone

logger = logging.getLogger("engram.ingest")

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

_DATABASE_URL = os.getenv("DATABASE_URL")
_NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY")

if not _DATABASE_URL:
    raise RuntimeError(
        "DATABASE_URL is not set. Add it to your .env file "
        "(for Supabase: Project Settings → Database → Session pooler connection string)."
    )
if not _NVIDIA_API_KEY:
    raise RuntimeError(
        "NVIDIA_API_KEY is not set. "
        "Add it to your .env file or set it as an environment variable."
    )

# ---------------------------------------------------------------------------
# App creation and CORS
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(_app: FastAPI):
    """
    Startup: configure logging, apply pending database migrations
    (ENGRAM_AUTO_MIGRATE=0 turns this off) and start the background job
    workers (ENGRAM_WORKERS threads, default 2; 0 = run `python -m backend.jobs`
    separately). Shutdown: stop the workers and close the pool.
    """
    ops.configure_logging()
    if os.getenv("ENGRAM_AUTO_MIGRATE", "1").strip().lower() not in {"0", "false", "no", "off"}:
        applied = await run_in_threadpool(migrate.migrate)
        if applied:
            logging.getLogger("engram.migrate").info("Applied migrations: %s", ", ".join(applied))
    workers = jobs.WorkerPool()
    workers.start()
    yield
    await run_in_threadpool(workers.stop)
    db.close_pool()


app = FastAPI(title="Engram", version="1.0.0", lifespan=lifespan)

# ---------------------------------------------------------------------------
# Access control
#
#   Who may call the API, and in which workspace with which role, is decided
#   by backend/auth.py (Supabase sign-in, workspace API keys, ENGRAM_API_KEY,
#   or open local mode). Public: /health, /ready, /metrics, /auth/config and
#   the web UI.
#   ENGRAM_CORS_ORIGINS  Comma-separated extra origins allowed to call the API
#                        from a browser. localhost / 127.0.0.1 on any port are
#                        always allowed; add "null" to allow file:// pages.
#
# Requests that carry an Origin header from any other site are refused, so a
# web page you happen to visit cannot use your local Engram (including the
# RLM endpoint) through your browser.
# ---------------------------------------------------------------------------

_LOCAL_ORIGIN = re.compile(r"^https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$")
_PROTECTED_PREFIXES = ("/memory", "/graph", "/review", "/rlm", "/me", "/workspaces", "/workspace",
                       "/jobs", "/sources", "/audit", "/retention")


def _extra_origins() -> list[str]:
    return [o.strip().rstrip("/") for o in os.getenv("ENGRAM_CORS_ORIGINS", "").split(",") if o.strip()]


def _origin_allowed(origin: str, request) -> bool:
    if origin in _extra_origins() or _LOCAL_ORIGIN.match(origin):
        return True
    # Same-origin requests (the UI served by this API at its public address).
    return origin == f"{request.url.scheme}://{request.headers.get('host', '')}"


def _protected(path: str) -> bool:
    return any(path == p or path.startswith(p + "/") for p in _PROTECTED_PREFIXES)


def _route_label(request) -> str:
    """The route template (/review/{node_id}), so metrics don't explode per id."""
    route = request.scope.get("route")
    return getattr(route, "path", None) or ("static" if request.method == "GET" else "unmatched")


@app.middleware("http")
async def access_control(request, call_next):
    started = time.perf_counter()
    rid = ops.new_request_id(request.headers.get("x-request-id"))
    rid_token = ops.request_id.set(rid)
    principal_token = None
    try:
        if request.method == "OPTIONS":  # CORS preflight: handled by CORSMiddleware
            response = await call_next(request)
        else:
            origin = request.headers.get("origin")
            if origin and not _origin_allowed(origin, request):
                response = JSONResponse(status_code=403, content={"error": f"Origin '{origin}' is not allowed."})
            elif _protected(request.url.path):
                try:
                    principal = await run_in_threadpool(auth.resolve, request.headers)
                except auth.AuthError as exc:
                    response = JSONResponse(status_code=exc.status, content={"error": exc.message})
                except RuntimeError as exc:
                    response = JSONResponse(status_code=503, content={"error": str(exc)})
                else:
                    principal_token = ctx.set_principal(principal)
                    response = await call_next(request)
            else:
                response = await call_next(request)
    finally:
        if principal_token is not None:
            ctx.set_principal(None)
        ops.request_id.reset(rid_token)
    response.headers["X-Request-ID"] = rid
    ops.observe(request.method, _route_label(request), response.status_code, started)
    return response


@app.exception_handler(auth.AuthError)
async def _auth_error(_request, exc: auth.AuthError):
    return JSONResponse(status_code=exc.status, content={"error": exc.message})


# Added after the access-control middleware so it runs first (outermost).
app.add_middleware(
    CORSMiddleware,
    allow_origins=_extra_origins(),
    allow_origin_regex=_LOCAL_ORIGIN.pattern,
    allow_methods=["GET", "POST", "PATCH", "DELETE"],
    allow_headers=["Content-Type", "X-API-Key", "Authorization", "X-Workspace", "X-Request-ID"],
    expose_headers=["X-Request-ID"],
)

app.include_router(rlm_router, prefix="/rlm")
app.include_router(admin_routes.router)

# ---------------------------------------------------------------------------
# Pydantic request model
# ---------------------------------------------------------------------------


class MemoryRequest(BaseModel):
    text: str


class ReviewDecision(BaseModel):
    action: Literal["keep", "merge", "delete"]
    target_id: str | None = None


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

    # Serialise resolution of the same name across concurrent uploads, so two
    # files that both mention "Sarah Chen" can't each create her.
    with memory.entity_lock(normalize.name_key(name)):
        return _resolve_locked(name, entity_type, context, embedding)


def _resolve_locked(name: str, entity_type: str, context: str, embedding: list[float]) -> dict:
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
            memory.update_node_aliases(target["id"], [name, *res.aliases_to_add])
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
                memory.update_edge_invalid_at(conflict.existing_edge_id, conflict.invalid_at)
                insert_new = True
            elif conflict.action == "INVALIDATE_NEW":
                insert_new, invalid_new_at = True, conflict.invalid_at
            elif conflict.action == "KEEP_BOTH":
                insert_new = True
            elif conflict.action == "MERGE_FACTS":
                existing = next((e for e in active_edges if e["id"] == conflict.existing_edge_id), None)
                if existing:
                    memory.update_edge_fact_text(
                        conflict.existing_edge_id, f"{existing.get('fact_text', '')} | {context}"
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
    upsert nodes and insert edges, and return counts. The text is recorded
    as a source, so it can be forgotten later like an uploaded file.
    """
    auth.need("editor")
    if not request.text or not request.text.strip():
        return JSONResponse(
            status_code=400,
            content={"error": "Request body 'text' must be a non-empty string."},
        )

    source_id = None
    try:
        source_id = jobs.create_text_source(request.text)
        with ctx.from_source(source_id):
            result = _ingest_text(request.text)
        jobs.finish_text_source(source_id, ok=True)
        audit.record("source.ingest", "source", source_id,
                     {"kind": "text", "nodes_stored": result["nodes_stored"], "edges_stored": result["edges_stored"]})
        return {**result, "source_id": source_id}
    except Exception as exc:
        if source_id:  # keep the source, marked failed, so it shows up and can be forgotten
            try:
                jobs.finish_text_source(source_id, ok=False, error=str(exc)[:2000])
            except RuntimeError:
                pass
        if isinstance(exc, ValueError):
            return JSONResponse(status_code=422, content={"error": f"Entity extraction failed: {exc}"})
        if isinstance(exc, RuntimeError):
            return JSONResponse(status_code=503, content={"error": f"Database error: {exc}"})
        return JSONResponse(status_code=500, content={"error": f"Unexpected error: {exc}"})


# ---------------------------------------------------------------------------
# POST /memory/upload  (queue documents for background ingestion)
# ---------------------------------------------------------------------------

CHUNK_SIZE = 3000  # characters per LLM extraction call
_chunk_text = jobs.chunk_text  # kept under its old name for callers and tests


async def _read_limited(file: UploadFile, limit: int) -> bytes:
    """Read an upload in 1 MB pieces, refusing it as soon as it passes *limit* bytes."""
    parts, size = [], 0
    while piece := await file.read(1024 * 1024):
        size += len(piece)
        if size > limit:
            raise HTTPException(status_code=413, detail=f"{file.filename} is larger than {limit // (1024 * 1024)} MB.")
        parts.append(piece)
    return b"".join(parts)


@app.post("/memory/upload", status_code=202)
async def upload_memory(files: list[UploadFile] = File(default=[]), file: UploadFile | None = File(default=None)):
    """
    Queue one or more documents (PDF, Word .docx, .txt, .md) for background
    ingestion. Answers 202 at once with a job per file; follow progress with
    GET /jobs/{id}. Files of any length are split into chunks by the worker,
    which saves progress after each chunk and resumes if it is interrupted.
    """
    auth.need("editor")
    uploads = [*files, *([file] if file is not None else [])]
    if not uploads:
        return JSONResponse(status_code=422, content={"error": "Send one or more files in the 'files' field."})
    limit = jobs.max_upload_bytes()
    queued, rejected = [], []
    for f in uploads:
        name = f.filename or "upload"
        if not name.lower().endswith(jobs.SUPPORTED):
            msg = ("Old binary .doc files are not supported; save it as .docx or PDF."
                   if name.lower().endswith(".doc") else "Unsupported file type. Use PDF, Word (.docx), .txt or .md.")
            rejected.append({"filename": name, "error": msg})
            continue
        try:
            content = await _read_limited(f, limit)
        except HTTPException as exc:
            rejected.append({"filename": name, "error": exc.detail})
            continue
        if not content:
            rejected.append({"filename": name, "error": "The file is empty."})
            continue
        try:
            queued.append(await run_in_threadpool(jobs.create_upload, name, f.content_type, content))
        except RuntimeError as exc:
            return JSONResponse(status_code=503, content={"error": str(exc)})
    status = 202 if queued else 422
    return JSONResponse(status_code=status, content={"jobs": queued, "rejected": rejected})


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
    nodes = memory.get_all_nodes()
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
        nodes = memory.get_all_nodes()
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
    similar = memory.get_similar_candidates(embedding, threshold=0.5, k=5)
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
    auth.need("editor")
    try:
        if memory.get_node(node_id) is None:
            return JSONResponse(status_code=404, content={"error": f"Node '{node_id}' not found."})
        if decision.action == "keep":
            memory.clear_pending_review(node_id)
        elif decision.action == "merge":
            if not decision.target_id:
                return JSONResponse(status_code=422, content={"error": "'target_id' is required to merge."})
            memory.merge_nodes(node_id, decision.target_id)
        else:
            memory.delete_node(node_id)
    except ValueError as exc:
        return JSONResponse(status_code=422, content={"error": str(exc)})
    except RuntimeError as exc:
        return JSONResponse(status_code=503, content={"error": f"Database error: {exc}"})
    except Exception as exc:
        return JSONResponse(status_code=500, content={"error": f"Unexpected error: {exc}"})
    return {"status": "ok", "action": decision.action, "node_id": node_id}


# ---------------------------------------------------------------------------
# Web UI — served at "/" so the browser and API share one origin.
# Mounted last so every API route above takes precedence.
# ---------------------------------------------------------------------------

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
if FRONTEND_DIR.is_dir():
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
