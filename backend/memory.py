"""
Engram — data layer.

Every read and write of the nodes and edges tables. SQL goes through
``backend.db``: PostgreSQL when ``DATABASE_URL`` is set, otherwise a local
SQLite file. Multi-step changes (deleting or merging a node) run in one
transaction, so a failure leaves nothing half done.

Every query is limited to the current workspace (``db.current_workspace()``,
set per request with ``db.use_workspace``). On Postgres, row-level security
enforces the same limit a second time inside the database.

Every create, merge, edit, invalidate and delete also writes an audit_log
row (who: ``db.current_actor()``, when, why, before and after) in the same
transaction. Reinforcing a node on recall is not audited: it is not an edit.

Failures are raised as ``RuntimeError`` (``db.DatabaseError``), which the API
maps to 503; invalid input is ``ValueError`` (422).
"""

from __future__ import annotations

import json
import math
import os
import uuid
from datetime import datetime, timezone

from dotenv import load_dotenv

from . import db
from .models import EMBEDDING_MODEL

load_dotenv()

if not db.database_url() and os.getenv("SUPABASE_URL") and os.getenv("SUPABASE_KEY"):
    # Engram used to reach Supabase through its REST API with SUPABASE_URL and
    # SUPABASE_KEY. Without DATABASE_URL it would now quietly use an empty
    # local SQLite file, so refuse to start instead.
    raise RuntimeError(
        "SUPABASE_URL is set but DATABASE_URL is not. Engram now connects to "
        "Postgres directly: set DATABASE_URL to your Supabase connection string "
        "(Connect -> Session pooler). To use the local "
        "SQLite database instead, remove SUPABASE_URL and SUPABASE_KEY."
    )


def _new_id() -> str:
    return str(uuid.uuid4())


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _first(rows: list[dict], what: str) -> dict:
    if not rows:
        raise db.DatabaseError(f"{what} returned no data.")
    return rows[0]


# ---------------------------------------------------------------------------
# Audit log
# ---------------------------------------------------------------------------

#: Actions recorded in audit_log.action.
AUDIT_ACTIONS = ("create", "update", "merge", "invalidate", "delete")


def _snapshot(row: dict | None) -> dict | None:
    """A row as stored in the audit log (embeddings left out: large, and not a fact)."""
    if row is None:
        return None
    return {k: v for k, v in row.items() if k not in ("embedding", "_similarity")}


def _audit(tx: db.Tx, action: str, entity_type: str, entity_id: str | None,
           before: dict | None = None, after: dict | None = None, reason: str | None = None,
           collection_id: str | None = None) -> None:
    # The entry is readable by whoever may read the row it describes.
    if collection_id is None:
        collection_id = (after or {}).get("collection_id") or (before or {}).get("collection_id")
    tx.execute(
        "INSERT INTO audit_log (id, workspace_id, at, actor, action, entity_type, entity_id, before, after, reason, "
        "collection_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (_new_id(), tx.workspace_id, _now(), db.current_actor(), action, entity_type, entity_id,
         db.json_param(_snapshot(before)), db.json_param(_snapshot(after)), reason, collection_id),
    )


# ---------------------------------------------------------------------------
# Collections: which facts the current request may read
# ---------------------------------------------------------------------------


def _readable(column: str) -> tuple[str, list]:
    """SQL (starting with AND) limiting *column* to collections the current request may read."""
    readable = db.current_collections()
    if readable is None:
        return "", []
    if not readable:
        return f" AND {column} IS NULL", []
    marks = ", ".join("?" for _ in readable)
    return f" AND ({column} IS NULL OR {column} IN ({marks}))", list(readable)


def _visible_nodes(alias: str = "nodes") -> tuple[str, list]:
    """
    SQL (starting with AND) limiting nodes to those the current request may
    see: stored in a readable collection (or none), or touched by a readable fact.
    """
    readable = db.current_collections()
    if readable is None:
        return "", []
    own, own_params = _readable(f"{alias}.collection_id")
    edge, edge_params = _readable("e.collection_id")
    return (
        f" AND ((1 = 1{own}) OR EXISTS (SELECT 1 FROM edges e WHERE e.workspace_id = {alias}.workspace_id "
        f"AND (e.from_id = {alias}.id OR e.to_id = {alias}.id){edge}))",
        own_params + edge_params,
    )


def _hidden_facts(node_ids: list[str]) -> int:
    """How many facts touching *node_ids* the current request may not read."""
    readable = db.current_collections()
    if readable is None:
        return 0
    marks = ", ".join("?" for _ in node_ids)
    hidden = "collection_id IS NOT NULL"
    params: list = []
    if readable:
        hidden += f" AND collection_id NOT IN ({', '.join('?' for _ in readable)})"
        params = list(readable)
    # Counted outside the request's collection limit, which would hide them.
    with db.use_collections(None), db.transaction() as tx:
        row = tx.one(
            f"SELECT COUNT(*) AS n FROM edges WHERE workspace_id = ? AND (from_id IN ({marks}) OR to_id IN ({marks})) "
            f"AND {hidden}",
            [tx.workspace_id, *node_ids, *node_ids, *params],
        )
    return int(row["n"]) if row else 0


def get_audit_log(entity_id: str | None = None, limit: int = 100, before: str | None = None) -> list[dict]:
    """The workspace's audit entries, newest first; optionally for one node or edge, or older than *before*."""
    limit = max(1, min(int(limit), 1000))
    sql, params = "SELECT * FROM audit_log WHERE workspace_id = ?", []
    with db.transaction() as tx:
        params.append(tx.workspace_id)
        if entity_id is not None:
            if not _is_uuid(entity_id):
                return []
            sql += " AND entity_id = ?"
            params.append(entity_id)
        if before:
            sql += " AND at < ?"
            params.append(before)
        extra, extra_params = _readable("collection_id")
        sql += extra
        params.extend(extra_params)
        sql += " ORDER BY at DESC, id LIMIT ?"
        params.append(limit)
        return tx.query(sql, params)


# ---------------------------------------------------------------------------
# Node operations
# ---------------------------------------------------------------------------


def _lock_name(tx: db.Tx, content: str) -> None:
    """
    Serialise writers of the same node name until the transaction ends, so two
    requests storing "Sarah" at once can't both find nothing and insert twice.
    (SQLite already serialises every write transaction.)
    """
    if db.dialect() == "postgres":
        tx.execute("SELECT pg_advisory_xact_lock(hashtext(? || ':' || ?))", (tx.workspace_id, content))


def upsert_node(content: str, entity_type: str) -> dict:
    """Return the node named *content*, inserting it if it does not exist."""
    with db.transaction() as tx:
        _lock_name(tx, content)
        existing = tx.one(
            "SELECT * FROM nodes WHERE workspace_id = ? AND content = ? LIMIT 1", (tx.workspace_id, content)
        )
        if existing:
            return existing
        node = _first(
            tx.query(
                "INSERT INTO nodes (id, workspace_id, content, entity_type, strength, access_count, aliases, "
                "created_at, collection_id) VALUES (?, ?, ?, ?, 1.0, 0, ?, ?, ?) RETURNING *",
                (_new_id(), tx.workspace_id, content, entity_type, db.json_param([]), _now(),
                 db.current_collection()),
            ),
            f"Insert of node '{content}'",
        )
        _audit(tx, "create", "node", node["id"], after=node)
        return node


_NODE_COLUMNS_WITHOUT_EMBEDDING = (
    "id, workspace_id, content, entity_type, canonical_name, aliases, embedding_model, pending_review, "
    "source_mention, model_used, decided_at, reasoning, strength, access_count, created_at, collection_id"
)


def get_all_nodes(with_embeddings: bool = True, visible_only: bool = True) -> list[dict]:
    """
    Every node of the current workspace that the request may see (see
    :func:`_visible_nodes`; ``visible_only=False`` for entity resolution,
    which matches against every entity). ``with_embeddings=False`` leaves the
    embedding out, which makes the rows far smaller (retrieval and the graph
    view don't need it).
    """
    columns = "*" if with_embeddings else _NODE_COLUMNS_WITHOUT_EMBEDDING
    extra, params = _visible_nodes() if visible_only else ("", [])
    with db.transaction() as tx:
        return tx.query(f"SELECT {columns} FROM nodes WHERE workspace_id = ?{extra}", [tx.workspace_id, *params])


def get_node(node_id: str) -> dict | None:
    """Return a single node by id, or ``None`` if it does not exist or is not visible."""
    if not _is_uuid(node_id):
        return None
    extra, params = _visible_nodes()
    with db.transaction() as tx:
        return tx.one(f"SELECT * FROM nodes WHERE workspace_id = ? AND id = ?{extra}",
                      [tx.workspace_id, node_id, *params])


def reinforce_node(node_id: str, amount: float = 0.1) -> None:
    """
    Recall strengthens memory: add *amount* to the node's strength and 1 to
    its access_count. One UPDATE computes both from the stored values, so
    parallel retrievals of the same node all count.
    """
    with db.transaction() as tx:
        tx.execute(
            "UPDATE nodes SET strength = COALESCE(strength, 1.0) + ?, "
            "access_count = COALESCE(access_count, 0) + 1 WHERE workspace_id = ? AND id = ?",
            (amount, tx.workspace_id, node_id),
        )


def insert_resolved_node(content: str, entity_type: str, **kwargs) -> dict:
    """
    Insert a new node with entity-resolution fields. *kwargs* may include
    embedding, embedding_model (default: the configured model), canonical_name,
    aliases, pending_review, source_mention, model_used, decided_at and reasoning.

    If a node with this exact name already exists where names are unique
    (the SQLite schema), that node is returned instead of failing ingestion.
    """
    try:
        with db.transaction() as tx:
            node = _first(
                tx.query(
                    "INSERT INTO nodes (id, workspace_id, content, entity_type, canonical_name, aliases, "
                    "embedding, embedding_model, pending_review, source_mention, model_used, decided_at, "
                    "reasoning, strength, access_count, created_at, collection_id) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1.0, 0, ?, ?) RETURNING *",
                    (
                        _new_id(), tx.workspace_id, content, entity_type,
                        kwargs.get("canonical_name"),
                        db.json_param(kwargs.get("aliases") or []),
                        db.vector_param(kwargs.get("embedding")),
                        (kwargs.get("embedding_model") or EMBEDDING_MODEL) if kwargs.get("embedding") else None,
                        bool(kwargs.get("pending_review", False)),
                        kwargs.get("source_mention"),
                        kwargs.get("model_used"),
                        kwargs.get("decided_at"),
                        kwargs.get("reasoning"),
                        _now(),
                        db.current_collection(),
                    ),
                ),
                f"Insert of node '{content}'",
            )
            _audit(tx, "create", "node", node["id"], after=node, reason=kwargs.get("reasoning"))
            return node
    except db.IntegrityError:
        with db.transaction() as tx:
            existing = tx.one(
                "SELECT * FROM nodes WHERE workspace_id = ? AND content = ? LIMIT 1", (tx.workspace_id, content)
            )
        if existing is None:
            raise
        return existing


def _merge_aliases(tx: db.Tx, node_id: str, new_aliases: list[str], reason: str | None = None,
                   audit: bool = True) -> None:
    # FOR UPDATE holds the row until commit, so concurrent alias updates queue
    # instead of overwriting each other (SQLite serialises write transactions).
    lock = " FOR UPDATE" if db.dialect() == "postgres" else ""
    row = tx.one("SELECT aliases FROM nodes WHERE workspace_id = ? AND id = ?" + lock, (tx.workspace_id, node_id))
    if row is None:
        return
    current = _parse_aliases(row.get("aliases"))
    combined = list(dict.fromkeys([*current, *(str(a) for a in new_aliases)]))
    if combined == current:
        return
    tx.execute(
        "UPDATE nodes SET aliases = ? WHERE workspace_id = ? AND id = ?",
        (db.json_param(combined), tx.workspace_id, node_id),
    )
    if audit:
        _audit(tx, "update", "node", node_id, before={"aliases": current}, after={"aliases": combined},
               reason=reason)


def update_node_aliases(node_id: str, new_aliases: list[str], reason: str | None = None) -> None:
    """Add *new_aliases* to a node's aliases (duplicates are dropped)."""
    if not _is_uuid(node_id):
        return
    with db.transaction() as tx:
        _merge_aliases(tx, node_id, new_aliases, reason)


# ---------------------------------------------------------------------------
# Edge operations
# ---------------------------------------------------------------------------


def insert_edge(
    from_id: str,
    to_id: str,
    relationship: str,
    weight: float = 1.0,
    fact_text: str | None = None,
    valid_at: str | None = None,
    invalid_at: str | None = None,
) -> dict:
    """Insert a directed edge between two node ids."""
    if from_id == to_id:
        raise ValueError(
            f"Self-loop detected: from_id and to_id are both '{from_id}'. "
            "Edges must connect two distinct nodes."
        )
    with db.transaction() as tx:
        found = tx.query(
            "SELECT id FROM nodes WHERE workspace_id = ? AND id IN (?, ?)",
            (tx.workspace_id, from_id, to_id),
        ) if _is_uuid(from_id) and _is_uuid(to_id) else []
        if len(found) != 2:
            raise ValueError(f"Edge endpoints '{from_id}' and '{to_id}' must both be nodes of this workspace.")
        edge = _first(
            tx.query(
                "INSERT INTO edges (id, workspace_id, from_id, to_id, relationship, weight, fact_text, "
                "valid_at, invalid_at, created_at, collection_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "RETURNING *",
                (_new_id(), tx.workspace_id, from_id, to_id, relationship, weight, fact_text, valid_at,
                 invalid_at, _now(), db.current_collection()),
            ),
            f"Insert of edge from '{from_id}' to '{to_id}'",
        )
        _audit(tx, "create", "edge", edge["id"], after=edge)
        return edge


def get_all_edges() -> list[dict]:
    """Every edge (fact) the current request may read."""
    extra, params = _readable("collection_id")
    with db.transaction() as tx:
        return tx.query(f"SELECT * FROM edges WHERE workspace_id = ?{extra}", [tx.workspace_id, *params])


def get_active_edges(from_id: str, relationship: str) -> list[dict]:
    """Readable edges from *from_id* with *relationship* that have not been invalidated."""
    extra, params = _readable("collection_id")
    with db.transaction() as tx:
        return tx.query(
            "SELECT * FROM edges WHERE workspace_id = ? AND from_id = ? AND relationship = ? "
            f"AND invalid_at IS NULL{extra}",
            [tx.workspace_id, from_id, relationship, *params],
        )


def _update_edge(edge_id: str, column: str, value, action: str, reason: str | None) -> None:
    if not _is_uuid(edge_id):
        return
    extra, params = _readable("collection_id")
    with db.transaction() as tx:
        before = tx.one(f"SELECT * FROM edges WHERE workspace_id = ? AND id = ?{extra}",
                        [tx.workspace_id, edge_id, *params])
        if before is None:
            return
        after = _first(
            tx.query(
                f"UPDATE edges SET {column} = ? WHERE workspace_id = ? AND id = ? RETURNING *",
                (value, tx.workspace_id, edge_id),
            ),
            f"Update of edge '{edge_id}'",
        )
        _audit(tx, action, "edge", edge_id, before=before, after=after, reason=reason)


def update_edge_weight(edge_id: str, new_weight: float, reason: str | None = None) -> None:
    _update_edge(edge_id, "weight", new_weight, "update", reason)


def update_edge_invalid_at(edge_id: str, invalid_at: str, reason: str | None = None) -> None:
    """Mark an edge as contradicted / expired."""
    _update_edge(edge_id, "invalid_at", invalid_at, "invalidate", reason)


def update_edge_fact_text(edge_id: str, fact_text: str, reason: str | None = None) -> None:
    _update_edge(edge_id, "fact_text", fact_text, "update", reason)


# ---------------------------------------------------------------------------
# Entity resolution support
# ---------------------------------------------------------------------------


def _cosine_similarity(vec1: list[float], vec2: list[float]) -> float:
    dot_product = sum(a * b for a, b in zip(vec1, vec2))
    norm_a = math.sqrt(sum(a * a for a in vec1))
    norm_b = math.sqrt(sum(b * b for b in vec2))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot_product / (norm_a * norm_b)


def get_similar_candidates(
    mention_embedding: list[float], threshold: float = 0.75, k: int = 5, model: str | None = None,
    visible_only: bool = False,
) -> list[dict]:
    """
    The *k* nodes of the current workspace most similar (cosine) to
    *mention_embedding*, at or above *threshold*, best first. Only embeddings
    of the same size and model (or of unknown model) are compared.

    Entities are shared across collections, so entity resolution searches
    every node; ``visible_only=True`` (the review queue) limits the search to
    nodes the request may see.

    Postgres searches with a pgvector HNSW index; SQLite scans in Python.
    """
    if not mention_embedding:
        return []
    model = model or EMBEDDING_MODEL
    if db.dialect() == "postgres":
        return _pg_similar(mention_embedding, threshold, k, model, visible_only)
    candidates = []
    for node in get_all_nodes(visible_only=visible_only):
        emb = node.get("embedding")
        if isinstance(emb, str):
            try:
                emb = json.loads(emb)
            except (json.JSONDecodeError, TypeError):
                continue
        if not isinstance(emb, list) or len(emb) != len(mention_embedding):
            continue
        if node.get("embedding_model") not in (None, model):
            continue
        sim = _cosine_similarity(mention_embedding, emb)
        if sim >= threshold:
            node["_similarity"] = sim
            candidates.append(node)
    candidates.sort(key=lambda x: x["_similarity"], reverse=True)
    return candidates[:k]


#: Largest embedding sizes pgvector can index: vector up to 2000, halfvec up to 4000.
_VECTOR_INDEX_MAX, _HALFVEC_INDEX_MAX = 2000, 4000
_indexed_dims: set[int] = set()
_pgvector_version: tuple[int, ...] | None = None


def _vector_type(dims: int) -> tuple[str, str] | None:
    """(SQL type, operator class) used to index embeddings of *dims*, or None if too large."""
    if dims <= _VECTOR_INDEX_MAX:
        return f"vector({dims})", "vector_cosine_ops"
    if dims <= _HALFVEC_INDEX_MAX and (_pgvector_version or (0,)) >= (0, 7):
        return f"halfvec({dims})", "halfvec_cosine_ops"
    return None


def _ensure_vector_index(dims: int) -> None:
    """Create the partial HNSW index for embeddings of *dims* once (as the tables' owner)."""
    global _pgvector_version
    if dims in _indexed_dims:
        return
    with db.transaction(admin=True) as tx:
        if _pgvector_version is None:
            row = tx.one("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
            _pgvector_version = tuple(int(p) for p in (row or {}).get("extversion", "0").split(".") if p.isdigit())
        kind = _vector_type(dims)
        if kind is not None:
            sql_type, opclass = kind
            tx.execute(
                f"CREATE INDEX IF NOT EXISTS nodes_embedding_hnsw_{dims} ON nodes "
                f"USING hnsw ((embedding::{sql_type}) {opclass}) WHERE vector_dims(embedding) = {dims}"
            )
    _indexed_dims.add(dims)


def _pg_similar(mention_embedding: list[float], threshold: float, k: int, model: str,
                visible_only: bool = False) -> list[dict]:
    dims = int(len(mention_embedding))
    try:
        _ensure_vector_index(dims)
    except db.DatabaseError:
        pass  # another instance is creating it, or no rights: search still works, unindexed
    kind = _vector_type(dims)
    # The expression and the dims predicate match the partial index exactly, so it is used.
    expr = f"embedding::{kind[0]}" if kind else "embedding"
    query_type = kind[0] if kind else "vector"
    extra, extra_params = _visible_nodes() if visible_only else ("", [])
    with db.transaction() as tx:
        if (_pgvector_version or (0,)) >= (0, 8):
            # Keep scanning the index until enough rows of this workspace are found.
            tx.execute("SELECT set_config('hnsw.iterative_scan', 'relaxed_order', true)")
        rows = tx.query(
            f"SELECT *, 1 - ({expr} <=> ?::{query_type}) AS _similarity FROM nodes "
            f"WHERE workspace_id = ? AND vector_dims(embedding) = {dims} "
            f"AND (embedding_model = ? OR embedding_model IS NULL){extra} "
            f"ORDER BY {expr} <=> ?::{query_type} LIMIT ?",
            (db.vector_param(mention_embedding), tx.workspace_id, model, *extra_params,
             db.vector_param(mention_embedding), k * 2),
        )
    found = [r for r in rows if r["_similarity"] is not None and r["_similarity"] >= threshold]
    found.sort(key=lambda r: r["_similarity"], reverse=True)
    return found[:k]


# ---------------------------------------------------------------------------
# Review queue (NEEDS_REVIEW entities)
# ---------------------------------------------------------------------------


def _parse_aliases(raw: object) -> list[str]:
    """Return aliases as a list whether given as a list or a JSON string."""
    if isinstance(raw, list):
        return [str(a) for a in raw]
    if isinstance(raw, str) and raw:
        try:
            parsed = json.loads(raw)
            return [str(a) for a in parsed] if isinstance(parsed, list) else []
        except json.JSONDecodeError:
            return []
    return []


def _is_uuid(value: str) -> bool:
    """Node ids are UUIDs; anything else cannot exist (and would fail on Postgres)."""
    try:
        uuid.UUID(str(value))
    except ValueError:
        return False
    return True


def get_pending_review_nodes() -> list[dict]:
    """Every node flagged ``pending_review`` by entity resolution that the request may see."""
    extra, params = _visible_nodes()
    with db.transaction() as tx:
        return tx.query(
            f"SELECT * FROM nodes WHERE workspace_id = ? AND pending_review = ?{extra}",
            [tx.workspace_id, True, *params],
        )


def clear_pending_review(node_id: str, reason: str | None = None) -> None:
    """Mark a node as reviewed (kept as a separate entity)."""
    if not _is_uuid(node_id) or get_node(node_id) is None:
        return
    with db.transaction() as tx:
        rows = tx.query(
            "UPDATE nodes SET pending_review = ? WHERE workspace_id = ? AND id = ? AND pending_review = ? "
            "RETURNING id",
            (False, tx.workspace_id, node_id, True),
        )
        if rows:
            _audit(tx, "update", "node", node_id, before={"pending_review": True},
                   after={"pending_review": False}, reason=reason)


def delete_node(node_id: str, reason: str | None = None) -> None:
    """
    Delete a node and every edge that touches it, in one transaction. Refused
    (ValueError) when the node has facts in collections the request may not read.
    """
    if not _is_uuid(node_id) or get_node(node_id) is None:
        return
    if _hidden_facts([node_id]):
        raise ValueError("This entity has facts in collections you can't read; ask an admin to delete it.")
    with db.transaction() as tx:
        ws = tx.workspace_id
        node = tx.one("SELECT * FROM nodes WHERE workspace_id = ? AND id = ?", (ws, node_id))
        if node is None:
            return
        edges = tx.query(
            "DELETE FROM edges WHERE workspace_id = ? AND (from_id = ? OR to_id = ?) RETURNING *",
            (ws, node_id, node_id),
        )
        for edge in edges:
            _audit(tx, "delete", "edge", edge["id"], before=edge, reason=reason or f"node {node_id} deleted")
        tx.execute("DELETE FROM nodes WHERE workspace_id = ? AND id = ?", (ws, node_id))
        _audit(tx, "delete", "node", node_id, before=node, reason=reason)


def merge_nodes(source_id: str, target_id: str, reason: str | None = None) -> None:
    """
    Merge *source* into *target* in one transaction: re-point the source's
    edges to the target, record the source's name and aliases as aliases of
    the target, then delete the source. Edges between the two are dropped.
    The audit log gets one ``merge`` entry with the edges moved and dropped.
    """
    if source_id == target_id:
        raise ValueError("Cannot merge a node into itself.")
    if not _is_uuid(source_id):
        raise ValueError(f"Node '{source_id}' does not exist.")
    if not _is_uuid(target_id):
        raise ValueError(f"Node '{target_id}' does not exist.")
    for node_id in (source_id, target_id):
        if get_node(node_id) is None:
            raise ValueError(f"Node '{node_id}' does not exist.")
    if _hidden_facts([source_id, target_id]):
        raise ValueError("These entities have facts in collections you can't read; ask an admin to merge them.")
    with db.transaction() as tx:
        ws = tx.workspace_id
        source = tx.one("SELECT * FROM nodes WHERE workspace_id = ? AND id = ?", (ws, source_id))
        if source is None:
            raise ValueError(f"Node '{source_id}' does not exist.")
        target = tx.one("SELECT * FROM nodes WHERE workspace_id = ? AND id = ?", (ws, target_id))
        if target is None:
            raise ValueError(f"Node '{target_id}' does not exist.")
        dropped = tx.query(
            "DELETE FROM edges WHERE workspace_id = ? AND "
            "((from_id = ? AND to_id = ?) OR (from_id = ? AND to_id = ?)) RETURNING id",
            (ws, source_id, target_id, target_id, source_id),
        )
        moved = tx.query(
            "UPDATE edges SET from_id = ? WHERE workspace_id = ? AND from_id = ? RETURNING id",
            (target_id, ws, source_id),
        ) + tx.query(
            "UPDATE edges SET to_id = ? WHERE workspace_id = ? AND to_id = ? RETURNING id",
            (target_id, ws, source_id),
        )
        tx.execute("DELETE FROM nodes WHERE workspace_id = ? AND id = ?", (ws, source_id))
        aliases = [source["content"], *_parse_aliases(source.get("aliases"))]
        _merge_aliases(tx, target_id, aliases, audit=False)
        merged = tx.one("SELECT * FROM nodes WHERE workspace_id = ? AND id = ?", (ws, target_id))
        _audit(
            tx, "merge", "node", source_id,
            before={"source": source, "target": target},
            after={
                "merged_into": target_id,
                "target": merged,
                "edges_moved": sorted(e["id"] for e in moved),
                "edges_dropped": sorted(e["id"] for e in dropped),
            },
            reason=reason,
        )


# ---------------------------------------------------------------------------
# Workspaces
# ---------------------------------------------------------------------------


def create_workspace(name: str) -> dict:
    """Create a workspace (an administrative action: not limited to the current one)."""
    name = (name or "").strip()
    if not name:
        raise ValueError("A workspace needs a name.")
    with db.transaction(admin=True) as tx:
        return _first(
            tx.query(
                "INSERT INTO workspaces (id, name, created_at) VALUES (?, ?, ?) RETURNING *",
                (_new_id(), name, _now()),
            ),
            f"Insert of workspace '{name}'",
        )


def list_workspaces() -> list[dict]:
    """Every workspace (administrative)."""
    with db.transaction(admin=True) as tx:
        return tx.query("SELECT * FROM workspaces ORDER BY created_at, name")
