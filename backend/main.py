"""
Engram — FastAPI application entry point.

Mounts CORS middleware, loads environment variables, and registers
all HTTP route handlers for memory storage, retrieval, and synthesis.

Run from the repository root:
    uvicorn backend.main:app --reload
"""

import hmac
import os
import re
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
# Task 6.1 — Bootstrap: env loading and validation
# ---------------------------------------------------------------------------

load_dotenv()

from . import ai
from . import memory
from . import graph
from . import upload
from .rlm.routes import router as rlm_router
from .entity_resolution_v2 import resolve_entity, EntityCandidate
from .conflict_detection import detect_conflicts
import json
from datetime import datetime, timezone

RELATION_CLASSIFICATION = {
    "causes": "cumulative",
    "developed": "cumulative",
    "relates": "cumulative",
    "related": "cumulative",
    "subentity_of": "cumulative",
    "lives_in": "exclusive",
    "current_employer": "exclusive",
    "marital_status": "exclusive",
    "job_title": "exclusive",
    "worked_at": "cumulative",
    "friend_of": "cumulative",
    "visited": "cumulative",
    "knows": "cumulative",
}

_SUPABASE_URL = os.getenv("SUPABASE_URL")
_SUPABASE_KEY = os.getenv("SUPABASE_KEY")
_NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY")

if not _SUPABASE_URL:
    raise RuntimeError(
        "SUPABASE_URL is not set. "
        "Add it to your .env file or set it as an environment variable."
    )
if not _SUPABASE_KEY:
    raise RuntimeError(
        "SUPABASE_KEY is not set. "
        "Add it to your .env file or set it as an environment variable."
    )
if not _NVIDIA_API_KEY:
    raise RuntimeError(
        "NVIDIA_API_KEY is not set. "
        "Add it to your .env file or set it as an environment variable."
    )

# ---------------------------------------------------------------------------
# App creation and CORS
# ---------------------------------------------------------------------------

app = FastAPI(title="Engram", version="1.0.0")

# ---------------------------------------------------------------------------
# Access control
#
#   ENGRAM_API_KEY       If set, every API route except /health requires the
#                        header "X-API-Key: <key>" (or "Authorization: Bearer").
#   ENGRAM_CORS_ORIGINS  Comma-separated extra origins allowed to call the API
#                        from a browser. localhost / 127.0.0.1 on any port are
#                        always allowed; add "null" to allow file:// pages.
#
# Requests that carry an Origin header from any other site are refused, so a
# web page you happen to visit cannot use your local Engram (including the
# RLM endpoint) through your browser.
# ---------------------------------------------------------------------------

_LOCAL_ORIGIN = re.compile(r"^https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$")
_PROTECTED_PREFIXES = ("/memory", "/graph", "/review", "/rlm")


def _extra_origins() -> list[str]:
    return [o.strip().rstrip("/") for o in os.getenv("ENGRAM_CORS_ORIGINS", "").split(",") if o.strip()]


def _origin_allowed(origin: str, request) -> bool:
    if origin in _extra_origins() or _LOCAL_ORIGIN.match(origin):
        return True
    # Same-origin requests (the UI served by this API at its public address).
    return origin == f"{request.url.scheme}://{request.headers.get('host', '')}"


def _api_key_ok(request) -> bool:
    expected = os.getenv("ENGRAM_API_KEY", "")
    if not expected:
        return True
    provided = request.headers.get("x-api-key", "")
    auth = request.headers.get("authorization", "")
    if not provided and auth.lower().startswith("bearer "):
        provided = auth[7:]
    return hmac.compare_digest(provided.encode(), expected.encode())


@app.middleware("http")
async def access_control(request, call_next):
    if request.method == "OPTIONS":  # CORS preflight: handled by CORSMiddleware
        return await call_next(request)
    origin = request.headers.get("origin")
    if origin and not _origin_allowed(origin, request):
        return JSONResponse(status_code=403, content={"error": f"Origin '{origin}' is not allowed."})
    if request.url.path.startswith(_PROTECTED_PREFIXES) and not _api_key_ok(request):
        return JSONResponse(
            status_code=401,
            content={"error": "Missing or invalid API key. Send it in the X-API-Key header."},
        )
    return await call_next(request)


# Added after the access-control middleware so it runs first (outermost).
app.add_middleware(
    CORSMiddleware,
    allow_origins=_extra_origins(),
    allow_origin_regex=_LOCAL_ORIGIN.pattern,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-API-Key", "Authorization"],
)

app.include_router(rlm_router, prefix="/rlm")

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


def _upsert_entities(entities: list[str], context: str) -> list[dict]:
    """
    Resolve and upsert each entity string as a node and return the list of node dicts.

    Args:
        entities: List of entity name strings from the LLM extraction.
        context: The original text context for resolution.

    Returns:
        List of node dicts as returned by ``memory.upsert_node`` or ``memory.insert_resolved_node``.
    """
    stored: list[dict] = []
    for entity in entities:
        # 1. Generate embedding
        try:
            emb = ai.extract_embedding(entity)
        except Exception:
            # Fallback to standard upsert if embedding fails
            node = memory.upsert_node(entity, "entity")
            stored.append(node)
            continue

        # 2. Find candidates
        raw_cands = memory.get_similar_candidates(emb, threshold=0.60)
        candidates = []
        for c in raw_cands:
            aliases_raw = c.get("aliases")
            if isinstance(aliases_raw, str):
                try:
                    aliases_list = json.loads(aliases_raw)
                except (json.JSONDecodeError, TypeError):
                    aliases_list = []
            else:
                aliases_list = aliases_raw or []
                
            candidates.append(
                EntityCandidate(
                    id=c["id"],
                    canonical_name=c.get("canonical_name") or c["content"],
                    type=c.get("entity_type", "entity"),
                    aliases=aliases_list,
                    sample_context=c.get("source_mention") or "",
                )
            )
            
        # 3. Resolve
        res = resolve_entity(
            mention_name=entity,
            mention_type="entity",
            context=context,
            candidates=candidates,
            model="meta/llama-3.1-70b-instruct"
        )
        
        # 4. Branch on decision
        if res.decision == "MERGE":
            memory.update_node_aliases(res.merge_target_id, res.aliases_to_add)
            existing_node = next((c for c in raw_cands if c["id"] == res.merge_target_id), None)
            if existing_node:
                existing_node["content"] = entity
                stored.append(existing_node)
        else:
            new_node = memory.insert_resolved_node(
                content=entity,
                entity_type="entity",
                embedding=emb,
                canonical_name=res.canonical_name,
                aliases=res.aliases_to_add,
                pending_review=(res.decision == "NEEDS_REVIEW"),
                source_mention=res.provenance.source_mention,
                model_used=res.provenance.model_used,
                decided_at=res.provenance.decided_at,
                reasoning=res.reasoning
            )
            stored.append(new_node)
            
            if res.decision == "RELATED_SUBENTITY" and res.related_subentity_of:
                try:
                    memory.insert_edge(new_node["id"], res.related_subentity_of, "subentity_of")
                except Exception:
                    pass

    return stored


def _insert_relationships(
    relationships: list[dict],
    content_to_id: dict[str, str],
    context: str,
) -> int:
    """
    Insert edges for each relationship dict and return the count of stored edges.

    Self-loops are silently skipped. Missing node UUIDs are also skipped.

    Args:
        relationships:  List of relationship dicts with keys ``from``, ``to``, ``type``.
        content_to_id:  Mapping from entity content string → node UUID.
        context:        The original context string (fact text).

    Returns:
        Number of edges successfully inserted.
    """
    edges_stored = 0
    now_iso = datetime.now(timezone.utc).isoformat()
    for rel in relationships:
        from_id = content_to_id.get(rel.get("from", ""))
        to_id = content_to_id.get(rel.get("to", ""))
        rel_type = rel.get("type", "related")

        if from_id is None or to_id is None:
            continue
            
        classification = RELATION_CLASSIFICATION.get(rel_type, "cumulative")

        try:
            if classification == "exclusive":
                active_edges = memory.get_active_edges(from_id, rel_type)
                if active_edges:
                    result = detect_conflicts(
                        entity_id=from_id,
                        relation_type=rel_type,
                        new_fact_text=context,
                        ingestion_timestamp=now_iso,
                        existing_edges=active_edges
                    )

                    inserted_new = False
                    for conflict in result.conflicts:
                        if conflict.action == "INVALIDATE_EXISTING":
                            memory.update_edge_invalid_at(conflict.existing_edge_id, conflict.invalid_at)
                            if not inserted_new:
                                memory.insert_edge(from_id, to_id, rel_type, fact_text=context)
                                inserted_new = True
                                edges_stored += 1
                        elif conflict.action == "INVALIDATE_NEW":
                            if not inserted_new:
                                memory.insert_edge(from_id, to_id, rel_type, fact_text=context, invalid_at=conflict.invalid_at)
                                inserted_new = True
                                edges_stored += 1
                        elif conflict.action == "KEEP_BOTH":
                            if not inserted_new:
                                memory.insert_edge(from_id, to_id, rel_type, fact_text=context)
                                inserted_new = True
                                edges_stored += 1
                        elif conflict.action == "MERGE_FACTS":
                            existing_edge = next((e for e in active_edges if e["id"] == conflict.existing_edge_id), None)
                            if existing_edge:
                                merged_text = f"{existing_edge.get('fact_text', '')} | {context}"
                                memory.update_edge_fact_text(conflict.existing_edge_id, merged_text)
                    
                    if not result.conflicts and not inserted_new:
                        memory.insert_edge(from_id, to_id, rel_type, fact_text=context)
                        edges_stored += 1
                else:
                    memory.insert_edge(from_id, to_id, rel_type, fact_text=context)
                    edges_stored += 1
            else:
                memory.insert_edge(from_id, to_id, rel_type, fact_text=context)
                edges_stored += 1
        except ValueError:
            # Self-loop — skip silently (Req 6.4)
            continue
    return edges_stored


# ---------------------------------------------------------------------------
# Task 6.1 — Health check
# ---------------------------------------------------------------------------


@app.get("/health")
def health_check():
    """Liveness probe. Returns {"status": "ok"}."""
    return {"status": "ok"}


# ---------------------------------------------------------------------------
# Task 6.2 — POST /memory  (store plain text as graph nodes + edges)
# ---------------------------------------------------------------------------


def _ingest_text(text: str) -> dict:
    """Run the full ingestion pipeline on *text* and return storage counts."""
    extraction = ai.extract_entities(text)
    stored_nodes = _upsert_entities(extraction.get("entities", []), text)
    content_to_id: dict[str, str] = {n["content"]: n["id"] for n in stored_nodes}
    edges_stored = _insert_relationships(extraction.get("relationships", []), content_to_id, text)
    return {
        "nodes_stored": len(stored_nodes),
        "edges_stored": edges_stored,
        "node_ids": [n["id"] for n in stored_nodes],
    }


@app.post("/memory")
def store_memory(request: MemoryRequest):
    """
    Accept plain text, extract entities and relationships via the LLM,
    upsert nodes and insert edges into Supabase, and return counts.

    Requirements: 1.1, 1.2, 1.3, 1.4, 1.5, 7.3
    """
    if not request.text or not request.text.strip():
        return JSONResponse(
            status_code=400,
            content={"error": "Request body 'text' must be a non-empty string."},
        )

    try:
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


@app.post("/memory/upload")
async def upload_memory(file: UploadFile = File(...)):
    """
    Extract text from an uploaded PDF or Word document, split it into chunks
    and store each chunk as memory. Chunks that fail extraction are counted
    and skipped so one bad chunk does not lose the whole document.
    """
    try:
        document = await upload.process_uploaded_document(file)
    except HTTPException as exc:
        return JSONResponse(status_code=exc.status_code, content={"error": exc.detail})

    chunks = _chunk_text(document.get("text", ""))
    if not chunks:
        return JSONResponse(status_code=422, content={"error": "No text could be extracted from the document."})

    totals = {"nodes_stored": 0, "edges_stored": 0, "node_ids": []}
    failed = 0
    try:
        for chunk in chunks:
            try:
                result = await run_in_threadpool(_ingest_text, chunk)
            except ValueError:
                failed += 1
                continue
            totals["nodes_stored"] += result["nodes_stored"]
            totals["edges_stored"] += result["edges_stored"]
            totals["node_ids"].extend(result["node_ids"])
    except RuntimeError as exc:
        return JSONResponse(status_code=503, content={"error": f"Database error: {exc}"})
    except Exception as exc:
        return JSONResponse(status_code=500, content={"error": f"Unexpected error: {exc}"})

    if failed == len(chunks):
        return JSONResponse(status_code=422, content={"error": "Entity extraction failed for every chunk of the document."})

    return {
        "filename": document.get("filename", file.filename),
        "chunks": len(chunks),
        "chunks_failed": failed,
        **totals,
    }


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
    return graph.top_paths(nodes, edges, query_entities, source_ids=sources)


# ---------------------------------------------------------------------------
# Task 6.3 — GET /memory/retrieve  (Dijkstra path retrieval)
# ---------------------------------------------------------------------------


@app.get("/memory/retrieve")
def retrieve_memory(query: str = ""):
    """
    Extract query entities, load the full graph from Supabase, run
    Dijkstra, and return the top-5 causal paths sorted by total cost.

    Requirements: 2.1–2.6, 7.3
    """
    try:
        paths = _find_paths(query)

        # Step 4 — Return paths (empty list is a valid HTTP 200 response, Req 2.6)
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
# Task 6.4 — GET /memory/synthesize  (LLM insight over retrieved paths)
# ---------------------------------------------------------------------------


@app.get("/memory/synthesize")
def synthesize_memory(query: str = ""):
    """
    Run the full retrieval pipeline and pass the resulting paths to the
    LLM for synthesis into a concise, non-obvious insight.

    Requirements: 3.1, 3.2, 3.3, 3.4, 7.3
    """
    try:
        # Step 1 — Full retrieval pipeline (Req 3.1)
        paths = _find_paths(query)

        # Step 2 — Synthesize insight (Req 3.2); called even if paths is empty (Req 3.4)
        insight = ai.synthesize_insight(paths, query)

        # Step 3 — Return response (Req 3.3)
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
