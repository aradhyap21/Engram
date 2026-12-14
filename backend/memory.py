"""
Engram — data layer.

Every read and write of entities (nodes) and facts (edges), in Postgres via
backend/db.py. Embeddings live in a pgvector column, so similarity search
runs in the database. Changes that touch several rows (merge, delete) run in
one transaction, and recall reinforcement is a single atomic UPDATE.

Functions return plain dicts: ids as strings, timestamps as ISO-8601 strings,
aliases as lists. Node dicts leave out embeddings unless a function says so.
"""

from __future__ import annotations

import json

from . import db

# Node columns returned by default (no embedding: it is large and rarely needed).
_NODE_COLS = (
    "id, content, entity_type, canonical_name, coalesce(aliases, '[]'::jsonb) as aliases, "
    "coalesce(pending_review, false) as pending_review, source_mention, model_used, decided_at, "
    "reasoning, coalesce(strength, 1.0) as strength, coalesce(access_count, 0) as access_count, created_at"
)
_EDGE_COLS = (
    "id, from_id, to_id, relationship, fact_text, valid_at, invalid_at, "
    "coalesce(weight, 1.0) as weight, created_at"
)


def _parse_aliases(raw: object) -> list[str]:
    """Return aliases as a list whether stored as JSONB (list) or TEXT (JSON string)."""
    if isinstance(raw, list):
        return [str(a) for a in raw]
    if isinstance(raw, str) and raw:
        try:
            parsed = json.loads(raw)
            return [str(a) for a in parsed] if isinstance(parsed, list) else []
        except json.JSONDecodeError:
            return []
    return []


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------


def upsert_node(content: str, entity_type: str) -> dict:
    """Return the node named *content* (case-insensitive), creating it if missing."""
    existing = db.fetch_one(
        f"select {_NODE_COLS} from nodes where lower(content) = lower(%s) order by created_at limit 1",
        (content,),
    )
    if existing:
        return existing
    return db.fetch_one(
        f"insert into nodes (content, entity_type) values (%s, %s) returning {_NODE_COLS}",
        (content, entity_type),
    )


def insert_resolved_node(content: str, entity_type: str, **kwargs) -> dict:
    """
    Insert a new node with entity-resolution fields.
    kwargs: embedding, canonical_name, aliases, pending_review, source_mention,
    model_used, decided_at, reasoning.
    """
    embedding = kwargs.get("embedding")
    return db.fetch_one(
        f"""insert into nodes (content, entity_type, canonical_name, aliases, embedding_vec,
                               pending_review, source_mention, model_used, decided_at, reasoning)
            values (%(content)s, %(entity_type)s, %(canonical_name)s, %(aliases)s::jsonb,
                    %(embedding)s::vector, %(pending_review)s, %(source_mention)s, %(model_used)s,
                    nullif(%(decided_at)s, '')::timestamptz, %(reasoning)s)
            returning {_NODE_COLS}""",
        {
            "content": content,
            "entity_type": entity_type,
            "canonical_name": kwargs.get("canonical_name"),
            "aliases": json.dumps(list(kwargs.get("aliases") or [])),
            "embedding": db.vector_literal(embedding) if embedding else None,
            "pending_review": bool(kwargs.get("pending_review", False)),
            "source_mention": kwargs.get("source_mention"),
            "model_used": kwargs.get("model_used"),
            "decided_at": kwargs.get("decided_at") or "",
            "reasoning": kwargs.get("reasoning"),
        },
    )


def get_all_nodes() -> list[dict]:
    """Every node, without embeddings."""
    return db.fetch_all(f"select {_NODE_COLS} from nodes order by created_at")


def get_node(node_id: str) -> dict | None:
    """A single node by id, or None if it does not exist (or the id is not a UUID)."""
    if not db.is_uuid(node_id):
        return None
    return db.fetch_one(f"select {_NODE_COLS} from nodes where id = %s", (node_id,))


def update_node_strength(node_id: str, new_strength: float, new_access_count: int) -> None:
    """Set a node's strength and access count to exact values."""
    db.execute(
        "update nodes set strength = %s, access_count = %s where id = %s",
        (new_strength, new_access_count, node_id),
    )


def reinforce_node(node_id: str, delta: float = 0.1) -> None:
    """
    Recall strengthens memory: add *delta* to strength and 1 to access_count
    in one UPDATE, so concurrent requests never overwrite each other's increments.
    """
    db.execute(
        "update nodes set strength = coalesce(strength, 1.0) + %s, "
        "access_count = coalesce(access_count, 0) + 1 where id = %s",
        (delta, node_id),
    )


def update_node_aliases(node_id: str, new_aliases: list[str]) -> None:
    """Add *new_aliases* to a node's aliases, keeping them distinct."""
    db.execute(
        """update nodes set aliases = (
               select coalesce(jsonb_agg(distinct a order by a), '[]'::jsonb) from (
                   select jsonb_array_elements_text(
                       case when jsonb_typeof(aliases) = 'array' then aliases else '[]'::jsonb end) as a
                   union
                   select unnest(%s::text[])
               ) s)
           where id = %s""",
        (list(new_aliases), node_id),
    )


def get_similar_candidates(mention_embedding: list[float], threshold: float = 0.75, k: int = 5) -> list[dict]:
    """
    The *k* nodes most similar to *mention_embedding* by cosine similarity,
    at or above *threshold*, each with a "_similarity" key. Only vectors of
    the same dimension are compared, so a change of embedding model is safe.
    """
    if not mention_embedding:
        return []
    return db.fetch_all(
        f"""select {_NODE_COLS}, 1 - (embedding_vec <=> %(v)s::vector) as "_similarity"
              from nodes
             where embedding_vec is not null
               and vector_dims(embedding_vec) = %(dims)s
               and 1 - (embedding_vec <=> %(v)s::vector) >= %(threshold)s
             order by embedding_vec <=> %(v)s::vector
             limit %(k)s""",
        {"v": db.vector_literal(mention_embedding), "dims": len(mention_embedding),
         "threshold": threshold, "k": k},
    )


# ---------------------------------------------------------------------------
# Edges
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
    """Insert a directed edge between two node UUIDs."""
    if from_id == to_id:
        raise ValueError(
            f"Self-loop detected: from_id and to_id are both '{from_id}'. "
            "Edges must connect two distinct nodes."
        )
    return db.fetch_one(
        f"""insert into edges (from_id, to_id, relationship, weight, fact_text, valid_at, invalid_at)
            values (%s, %s, %s, %s, %s, %s, %s) returning {_EDGE_COLS}""",
        (from_id, to_id, relationship, weight, fact_text, valid_at, invalid_at),
    )


def get_all_edges() -> list[dict]:
    return db.fetch_all(f"select {_EDGE_COLS} from edges order by created_at")


def get_active_edges(from_id: str, relationship: str) -> list[dict]:
    """Edges from *from_id* with *relationship* that have not been invalidated."""
    return db.fetch_all(
        f"select {_EDGE_COLS} from edges where from_id = %s and relationship = %s and invalid_at is null",
        (from_id, relationship),
    )


def update_edge_weight(edge_id: str, new_weight: float) -> None:
    db.execute("update edges set weight = %s where id = %s", (new_weight, edge_id))


def update_edge_invalid_at(edge_id: str, invalid_at: str) -> None:
    """Mark an edge as contradicted/expired from *invalid_at*."""
    db.execute("update edges set invalid_at = %s where id = %s", (invalid_at, edge_id))


def update_edge_fact_text(edge_id: str, fact_text: str) -> None:
    db.execute("update edges set fact_text = %s where id = %s", (fact_text, edge_id))


# ---------------------------------------------------------------------------
# Review queue
# ---------------------------------------------------------------------------


def get_pending_review_nodes() -> list[dict]:
    """
    Nodes flagged ``pending_review`` by entity resolution. Each carries its
    embedding (a JSON list string, or None) so similar nodes can be suggested.
    """
    return db.fetch_all(
        f"select {_NODE_COLS}, embedding_vec::text as embedding from nodes "
        "where pending_review order by created_at"
    )


def clear_pending_review(node_id: str) -> None:
    """Mark a node as reviewed (kept as a separate entity)."""
    db.execute("update nodes set pending_review = false where id = %s", (node_id,))


def delete_node(node_id: str) -> None:
    """Delete a node and every edge that touches it, atomically."""
    with db.transaction() as conn:
        db.execute("delete from edges where from_id = %s or to_id = %s", (node_id, node_id), conn=conn)
        db.execute("delete from nodes where id = %s", (node_id,), conn=conn)


def merge_nodes(source_id: str, target_id: str) -> None:
    """
    Merge *source* into *target* in one transaction: re-point the source's
    edges to the target, record the source's name and aliases as aliases of
    the target, then delete the source. Edges between the two are dropped.
    """
    if source_id == target_id:
        raise ValueError("Cannot merge a node into itself.")
    source = get_node(source_id)
    if source is None:
        raise ValueError(f"Node '{source_id}' does not exist.")
    if get_node(target_id) is None:
        raise ValueError(f"Node '{target_id}' does not exist.")

    aliases = [source["content"], *_parse_aliases(source.get("aliases"))]
    with db.transaction() as conn:
        db.execute(
            "delete from edges where (from_id = %(s)s and to_id = %(t)s) or (from_id = %(t)s and to_id = %(s)s)",
            {"s": source_id, "t": target_id}, conn=conn,
        )
        db.execute("update edges set from_id = %s where from_id = %s", (target_id, source_id), conn=conn)
        db.execute("update edges set to_id = %s where to_id = %s", (target_id, source_id), conn=conn)
        db.execute("delete from nodes where id = %s", (source_id,), conn=conn)
        db.execute(
            """update nodes set aliases = (
                   select coalesce(jsonb_agg(distinct a order by a), '[]'::jsonb) from (
                       select jsonb_array_elements_text(
                           case when jsonb_typeof(aliases) = 'array' then aliases else '[]'::jsonb end) as a
                       union
                       select unnest(%s::text[])
                   ) s)
               where id = %s""",
            (aliases, target_id), conn=conn,
        )
