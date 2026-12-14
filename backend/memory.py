"""
Engram — data layer.

Every read and write of the nodes and edges tables. SQL goes through
``backend.db``: PostgreSQL when ``DATABASE_URL`` is set, otherwise a local
SQLite file. Multi-step changes (deleting or merging a node) run in one
transaction, so a failure leaves nothing half done.

Every query is limited to the current workspace (``db.current_workspace()``,
set per request with ``db.use_workspace``). On Postgres, row-level security
enforces the same limit a second time inside the database.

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

load_dotenv()

if not db.database_url() and os.getenv("SUPABASE_URL") and os.getenv("SUPABASE_KEY"):
    # Engram used to reach Supabase through its REST API with SUPABASE_URL and
    # SUPABASE_KEY. Without DATABASE_URL it would now quietly use an empty
    # local SQLite file, so refuse to start instead.
    raise RuntimeError(
        "SUPABASE_URL is set but DATABASE_URL is not. Engram now connects to "
        "Postgres directly: set DATABASE_URL to your Supabase connection string "
        "(Project Settings -> Database -> Connection string). To use the local "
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
        return _first(
            tx.query(
                "INSERT INTO nodes (id, workspace_id, content, entity_type, strength, access_count, aliases, "
                "created_at) VALUES (?, ?, ?, ?, 1.0, 0, ?, ?) RETURNING *",
                (_new_id(), tx.workspace_id, content, entity_type, db.json_param([]), _now()),
            ),
            f"Insert of node '{content}'",
        )


def get_all_nodes() -> list[dict]:
    """Return every node."""
    with db.transaction() as tx:
        return tx.query("SELECT * FROM nodes WHERE workspace_id = ?", (tx.workspace_id,))


def get_node(node_id: str) -> dict | None:
    """Return a single node by id, or ``None`` if it does not exist."""
    if not _is_uuid(node_id):
        return None
    with db.transaction() as tx:
        return tx.one("SELECT * FROM nodes WHERE workspace_id = ? AND id = ?", (tx.workspace_id, node_id))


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
    embedding, canonical_name, aliases, pending_review, source_mention,
    model_used, decided_at and reasoning.

    If a node with this exact name already exists where names are unique
    (the SQLite schema), that node is returned instead of failing ingestion.
    """
    try:
        with db.transaction() as tx:
            return _first(
                tx.query(
                    "INSERT INTO nodes (id, workspace_id, content, entity_type, canonical_name, aliases, "
                    "embedding, pending_review, source_mention, model_used, decided_at, reasoning, "
                    "strength, access_count, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1.0, 0, ?) RETURNING *",
                    (
                        _new_id(), tx.workspace_id, content, entity_type,
                        kwargs.get("canonical_name"),
                        db.json_param(kwargs.get("aliases") or []),
                        db.json_param(kwargs.get("embedding") or None),
                        bool(kwargs.get("pending_review", False)),
                        kwargs.get("source_mention"),
                        kwargs.get("model_used"),
                        kwargs.get("decided_at"),
                        kwargs.get("reasoning"),
                        _now(),
                    ),
                ),
                f"Insert of node '{content}'",
            )
    except db.IntegrityError:
        with db.transaction() as tx:
            existing = tx.one(
                "SELECT * FROM nodes WHERE workspace_id = ? AND content = ? LIMIT 1", (tx.workspace_id, content)
            )
        if existing is None:
            raise
        return existing


def _merge_aliases(tx: db.Tx, node_id: str, new_aliases: list[str]) -> None:
    # FOR UPDATE holds the row until commit, so concurrent alias updates queue
    # instead of overwriting each other (SQLite serialises write transactions).
    lock = " FOR UPDATE" if db.dialect() == "postgres" else ""
    row = tx.one("SELECT aliases FROM nodes WHERE workspace_id = ? AND id = ?" + lock, (tx.workspace_id, node_id))
    if row is None:
        return
    current = _parse_aliases(row.get("aliases"))
    combined = list(dict.fromkeys([*current, *(str(a) for a in new_aliases)]))
    tx.execute(
        "UPDATE nodes SET aliases = ? WHERE workspace_id = ? AND id = ?",
        (db.json_param(combined), tx.workspace_id, node_id),
    )


def update_node_aliases(node_id: str, new_aliases: list[str]) -> None:
    """Add *new_aliases* to a node's aliases (duplicates are dropped)."""
    if not _is_uuid(node_id):
        return
    with db.transaction() as tx:
        _merge_aliases(tx, node_id, new_aliases)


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
        return _first(
            tx.query(
                "INSERT INTO edges (id, workspace_id, from_id, to_id, relationship, weight, fact_text, "
                "valid_at, invalid_at, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) RETURNING *",
                (_new_id(), tx.workspace_id, from_id, to_id, relationship, weight, fact_text, valid_at,
                 invalid_at, _now()),
            ),
            f"Insert of edge from '{from_id}' to '{to_id}'",
        )


def get_all_edges() -> list[dict]:
    """Return every edge."""
    with db.transaction() as tx:
        return tx.query("SELECT * FROM edges WHERE workspace_id = ?", (tx.workspace_id,))


def get_active_edges(from_id: str, relationship: str) -> list[dict]:
    """Edges from *from_id* with *relationship* that have not been invalidated."""
    with db.transaction() as tx:
        return tx.query(
            "SELECT * FROM edges WHERE workspace_id = ? AND from_id = ? AND relationship = ? "
            "AND invalid_at IS NULL",
            (tx.workspace_id, from_id, relationship),
        )


def update_edge_weight(edge_id: str, new_weight: float) -> None:
    with db.transaction() as tx:
        tx.execute(
            "UPDATE edges SET weight = ? WHERE workspace_id = ? AND id = ?", (new_weight, tx.workspace_id, edge_id)
        )


def update_edge_invalid_at(edge_id: str, invalid_at: str) -> None:
    """Mark an edge as contradicted / expired."""
    with db.transaction() as tx:
        tx.execute(
            "UPDATE edges SET invalid_at = ? WHERE workspace_id = ? AND id = ?",
            (invalid_at, tx.workspace_id, edge_id),
        )


def update_edge_fact_text(edge_id: str, fact_text: str) -> None:
    with db.transaction() as tx:
        tx.execute(
            "UPDATE edges SET fact_text = ? WHERE workspace_id = ? AND id = ?",
            (fact_text, tx.workspace_id, edge_id),
        )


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
    mention_embedding: list[float], threshold: float = 0.75, k: int = 5
) -> list[dict]:
    """The *k* nodes most similar to *mention_embedding* above *threshold*."""
    candidates = []
    for node in get_all_nodes():
        emb = node.get("embedding")
        if isinstance(emb, str):
            try:
                emb = json.loads(emb)
            except (json.JSONDecodeError, TypeError):
                continue
        if not isinstance(emb, list) or len(emb) != len(mention_embedding):
            continue
        sim = _cosine_similarity(mention_embedding, emb)
        if sim >= threshold:
            node["_similarity"] = sim
            candidates.append(node)
    candidates.sort(key=lambda x: x["_similarity"], reverse=True)
    return candidates[:k]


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
    """Every node flagged ``pending_review`` by entity resolution."""
    with db.transaction() as tx:
        return tx.query(
            "SELECT * FROM nodes WHERE workspace_id = ? AND pending_review = ?", (tx.workspace_id, True)
        )


def clear_pending_review(node_id: str) -> None:
    """Mark a node as reviewed (kept as a separate entity)."""
    with db.transaction() as tx:
        tx.execute(
            "UPDATE nodes SET pending_review = ? WHERE workspace_id = ? AND id = ?",
            (False, tx.workspace_id, node_id),
        )


def delete_node(node_id: str) -> None:
    """Delete a node and every edge that touches it, in one transaction."""
    if not _is_uuid(node_id):
        return
    with db.transaction() as tx:
        ws = tx.workspace_id
        tx.execute("DELETE FROM edges WHERE workspace_id = ? AND (from_id = ? OR to_id = ?)", (ws, node_id, node_id))
        tx.execute("DELETE FROM nodes WHERE workspace_id = ? AND id = ?", (ws, node_id))


def merge_nodes(source_id: str, target_id: str) -> None:
    """
    Merge *source* into *target* in one transaction: re-point the source's
    edges to the target, record the source's name and aliases as aliases of
    the target, then delete the source. Edges between the two are dropped.
    """
    if source_id == target_id:
        raise ValueError("Cannot merge a node into itself.")
    if not _is_uuid(source_id):
        raise ValueError(f"Node '{source_id}' does not exist.")
    if not _is_uuid(target_id):
        raise ValueError(f"Node '{target_id}' does not exist.")
    with db.transaction() as tx:
        ws = tx.workspace_id
        source = tx.one("SELECT * FROM nodes WHERE workspace_id = ? AND id = ?", (ws, source_id))
        if source is None:
            raise ValueError(f"Node '{source_id}' does not exist.")
        if tx.one("SELECT id FROM nodes WHERE workspace_id = ? AND id = ?", (ws, target_id)) is None:
            raise ValueError(f"Node '{target_id}' does not exist.")
        tx.execute(
            "DELETE FROM edges WHERE workspace_id = ? AND "
            "((from_id = ? AND to_id = ?) OR (from_id = ? AND to_id = ?))",
            (ws, source_id, target_id, target_id, source_id),
        )
        tx.execute("UPDATE edges SET from_id = ? WHERE workspace_id = ? AND from_id = ?", (target_id, ws, source_id))
        tx.execute("UPDATE edges SET to_id = ? WHERE workspace_id = ? AND to_id = ?", (target_id, ws, source_id))
        tx.execute("DELETE FROM nodes WHERE workspace_id = ? AND id = ?", (ws, source_id))
        _merge_aliases(tx, target_id, [source["content"], *_parse_aliases(source.get("aliases"))])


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
