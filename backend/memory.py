"""
Engram — Supabase data layer.

All CRUD interactions with the nodes and edges tables via the
supabase-py client. No raw SQL strings or other DB drivers are used.
"""

import os
import sqlite3
import uuid
import json
import math
from datetime import datetime, timezone
from dotenv import load_dotenv
from supabase import create_client, Client

# ---------------------------------------------------------------------------
# Client initialisation
# ---------------------------------------------------------------------------

load_dotenv()

_SUPABASE_URL: str | None = os.getenv("SUPABASE_URL")
_SUPABASE_KEY: str | None = os.getenv("SUPABASE_KEY")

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

supabase: Client = create_client(_SUPABASE_URL, _SUPABASE_KEY)

# ---------------------------------------------------------------------------
# SQLite Local Fallback
# ---------------------------------------------------------------------------

DB_FILE = os.path.abspath(os.path.join(os.path.dirname(__file__), "memorymesh.db"))


def _is_network_error(exc: Exception) -> bool:
    err_str = str(exc).lower()
    return any(
        kw in err_str
        for kw in [
            "getaddrinfo failed",
            "connecterror",
            "name resolution",
            "failed to resolve",
            "max retries exceeded",
            "connection refused",
            "connection error",
        ]
    )


def _connect() -> sqlite3.Connection:
    """
    Open the local database. WAL mode lets readers and a writer work at the
    same time, and the busy timeout makes concurrent writers wait instead of
    failing with "database is locked" when the UI sends overlapping requests.
    """
    conn = sqlite3.connect(DB_FILE, timeout=15)
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def _init_local_db() -> None:
    conn = _connect()
    cursor = conn.cursor()
    cursor.execute(
        """
    CREATE TABLE IF NOT EXISTS nodes (
        id TEXT PRIMARY KEY,
        content TEXT NOT NULL UNIQUE,
        entity_type TEXT,
        canonical_name TEXT,
        aliases TEXT DEFAULT '[]',
        embedding TEXT,
        pending_review INTEGER DEFAULT 0,
        source_mention TEXT,
        model_used TEXT,
        decided_at TEXT,
        reasoning TEXT,
        strength REAL DEFAULT 1.0,
        access_count INTEGER DEFAULT 0,
        created_at TEXT
    );
    """
    )
    cursor.execute(
        """
    CREATE TABLE IF NOT EXISTS edges (
        id TEXT PRIMARY KEY,
        from_id TEXT,
        to_id TEXT,
        relationship TEXT,
        fact_text TEXT,
        valid_at TEXT,
        invalid_at TEXT,
        weight REAL DEFAULT 1.0,
        created_at TEXT,
        FOREIGN KEY(from_id) REFERENCES nodes(id),
        FOREIGN KEY(to_id) REFERENCES nodes(id)
    );
    """
    )
    conn.commit()
    conn.close()


def _local_upsert_node(content: str, entity_type: str) -> dict:
    _init_local_db()
    conn = _connect()
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM nodes WHERE content = ?", (content,))
    row = cursor.fetchone()
    if row:
        res = dict(row)
        conn.close()
        return res

    node_id = str(uuid.uuid4())
    now_iso = datetime.now(timezone.utc).isoformat()
    cursor.execute(
        "INSERT INTO nodes (id, content, entity_type, strength, access_count, created_at, aliases) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (node_id, content, entity_type, 1.0, 0, now_iso, "[]"),
    )
    conn.commit()
    cursor.execute("SELECT * FROM nodes WHERE id = ?", (node_id,))
    res = dict(cursor.fetchone())
    conn.close()
    return res


def _local_get_all_nodes() -> list[dict]:
    _init_local_db()
    conn = _connect()
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM nodes")
    rows = cursor.fetchall()
    res = [dict(r) for r in rows]
    conn.close()
    return res


def _local_update_node_strength(
    node_id: str, new_strength: float, new_access_count: int
) -> None:
    _init_local_db()
    conn = _connect()
    cursor = conn.cursor()
    cursor.execute(
        "UPDATE nodes SET strength = ?, access_count = ? WHERE id = ?",
        (new_strength, new_access_count, node_id),
    )
    conn.commit()
    conn.close()


def _local_insert_edge(
    from_id: str, to_id: str, relationship: str, weight: float = 1.0, fact_text: str | None = None, valid_at: str | None = None, invalid_at: str | None = None
) -> dict:
    if from_id == to_id:
        raise ValueError(
            f"Self-loop detected: from_id and to_id are both '{from_id}'. "
            "Edges must connect two distinct nodes."
        )
    _init_local_db()
    conn = _connect()
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    edge_id = str(uuid.uuid4())
    now_iso = datetime.now(timezone.utc).isoformat()
    cursor.execute(
        "INSERT INTO edges (id, from_id, to_id, relationship, weight, created_at, fact_text, valid_at, invalid_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (edge_id, from_id, to_id, relationship, weight, now_iso, fact_text, valid_at, invalid_at),
    )
    conn.commit()
    cursor.execute("SELECT * FROM edges WHERE id = ?", (edge_id,))
    res = dict(cursor.fetchone())
    conn.close()
    return res


def _local_get_all_edges() -> list[dict]:
    _init_local_db()
    conn = _connect()
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM edges")
    rows = cursor.fetchall()
    res = [dict(r) for r in rows]
    conn.close()
    return res


def _local_get_active_edges(from_id: str, relationship: str) -> list[dict]:
    _init_local_db()
    conn = _connect()
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM edges WHERE from_id = ? AND relationship = ? AND invalid_at IS NULL", (from_id, relationship))
    rows = cursor.fetchall()
    res = [dict(r) for r in rows]
    conn.close()
    return res


def _local_update_edge_weight(edge_id: str, new_weight: float) -> None:
    _init_local_db()
    conn = _connect()
    cursor = conn.cursor()
    cursor.execute(
        "UPDATE edges SET weight = ? WHERE id = ?", (new_weight, edge_id)
    )
    conn.commit()
    conn.close()


def _local_update_edge_invalid_at(edge_id: str, invalid_at: str) -> None:
    _init_local_db()
    conn = _connect()
    cursor = conn.cursor()
    cursor.execute("UPDATE edges SET invalid_at = ? WHERE id = ?", (invalid_at, edge_id))
    conn.commit()
    conn.close()


def _local_update_edge_fact_text(edge_id: str, fact_text: str) -> None:
    _init_local_db()
    conn = _connect()
    cursor = conn.cursor()
    cursor.execute("UPDATE edges SET fact_text = ? WHERE id = ?", (fact_text, edge_id))
    conn.commit()
    conn.close()


# ---------------------------------------------------------------------------
# Node operations
# ---------------------------------------------------------------------------


def upsert_node(content: str, entity_type: str) -> dict:
    """
    Insert or return an existing node identified by *content*.
    """
    try:
        response = (
            supabase.table("nodes")
            .select("*")
            .eq("content", content)
            .execute()
        )
    except Exception as exc:
        if _is_network_error(exc):
            return _local_upsert_node(content, entity_type)
        raise RuntimeError(
            f"Failed to query nodes for content '{content}': {exc}"
        ) from exc

    if response.data:
        return response.data[0]

    try:
        insert_response = (
            supabase.table("nodes")
            .insert(
                {
                    "content": content,
                    "entity_type": entity_type,
                    "strength": 1.0,
                    "access_count": 0,
                    "aliases": [],
                }
            )
            .execute()
        )
    except Exception as exc:
        if _is_network_error(exc):
            return _local_upsert_node(content, entity_type)
        raise RuntimeError(
            f"Failed to insert node with content '{content}': {exc}"
        ) from exc

    if not insert_response.data:
        raise RuntimeError(
            f"Insert of node with content '{content}' returned no data."
        )

    return insert_response.data[0]


def get_all_nodes() -> list[dict]:
    """
    Return every row from the nodes table.
    """
    try:
        response = supabase.table("nodes").select("*").execute()
    except Exception as exc:
        if _is_network_error(exc):
            return _local_get_all_nodes()
        raise RuntimeError(f"Failed to fetch all nodes: {exc}") from exc

    return response.data or []


def update_node_strength(
    node_id: str, new_strength: float, new_access_count: int
) -> None:
    """
    Persist updated strength and access_count for a node after retrieval.
    """
    try:
        supabase.table("nodes").update(
            {"strength": new_strength, "access_count": new_access_count}
        ).eq("id", node_id).execute()
    except Exception as exc:
        if _is_network_error(exc):
            _local_update_node_strength(node_id, new_strength, new_access_count)
            return
        raise RuntimeError(
            f"Failed to update strength for node '{node_id}': {exc}"
        ) from exc


# ---------------------------------------------------------------------------
# Edge operations
# ---------------------------------------------------------------------------


def insert_edge(
    from_id: str, to_id: str, relationship: str, weight: float = 1.0, fact_text: str | None = None, valid_at: str | None = None, invalid_at: str | None = None
) -> dict:
    """
    Insert a directed edge between two node UUIDs.
    """
    if from_id == to_id:
        raise ValueError(
            f"Self-loop detected: from_id and to_id are both '{from_id}'. "
            "Edges must connect two distinct nodes."
        )

    try:
        response = (
            supabase.table("edges")
            .insert(
                {
                    "from_id": from_id,
                    "to_id": to_id,
                    "relationship": relationship,
                    "weight": weight,
                    "fact_text": fact_text,
                    "valid_at": valid_at,
                    "invalid_at": invalid_at,
                }
            )
            .execute()
        )
    except Exception as exc:
        if _is_network_error(exc):
            return _local_insert_edge(from_id, to_id, relationship, weight, fact_text, valid_at, invalid_at)
        raise RuntimeError(
            f"Failed to insert edge from '{from_id}' to '{to_id}': {exc}"
        ) from exc

    if not response.data:
        raise RuntimeError(
            f"Insert of edge from '{from_id}' to '{to_id}' returned no data."
        )

    return response.data[0]


def get_all_edges() -> list[dict]:
    """
    Return every row from the edges table.
    """
    try:
        response = supabase.table("edges").select("*").execute()
    except Exception as exc:
        if _is_network_error(exc):
            return _local_get_all_edges()
        raise RuntimeError(f"Failed to fetch all edges: {exc}") from exc

    return response.data or []


def get_active_edges(from_id: str, relationship: str) -> list[dict]:
    """
    Return edges matching from_id and relationship where invalid_at IS NULL.
    """
    try:
        response = (
            supabase.table("edges")
            .select("*")
            .eq("from_id", from_id)
            .eq("relationship", relationship)
            .is_("invalid_at", "null")
            .execute()
        )
    except Exception as exc:
        if _is_network_error(exc):
            return _local_get_active_edges(from_id, relationship)
        raise RuntimeError(f"Failed to fetch active edges: {exc}") from exc

    return response.data or []


def update_edge_weight(edge_id: str, new_weight: float) -> None:
    """
    Persist a decayed edge weight back to Supabase.
    """
    try:
        supabase.table("edges").update({"weight": new_weight}).eq(
            "id", edge_id
        ).execute()
    except Exception as exc:
        if _is_network_error(exc):
            _local_update_edge_weight(edge_id, new_weight)
            return
        raise RuntimeError(
            f"Failed to update weight for edge '{edge_id}': {exc}"
        ) from exc


def update_edge_invalid_at(edge_id: str, invalid_at: str) -> None:
    """
    Set invalid_at on an edge to mark it as contradicted/expired.
    """
    try:
        supabase.table("edges").update({"invalid_at": invalid_at}).eq("id", edge_id).execute()
    except Exception as exc:
        if _is_network_error(exc):
            _local_update_edge_invalid_at(edge_id, invalid_at)
            return
        raise RuntimeError(f"Failed to update invalid_at for edge '{edge_id}': {exc}") from exc


def update_edge_fact_text(edge_id: str, fact_text: str) -> None:
    """
    Update the fact_text of an existing edge.
    """
    try:
        supabase.table("edges").update({"fact_text": fact_text}).eq("id", edge_id).execute()
    except Exception as exc:
        if _is_network_error(exc):
            _local_update_edge_fact_text(edge_id, fact_text)
            return
        raise RuntimeError(f"Failed to update fact_text for edge '{edge_id}': {exc}") from exc


# ---------------------------------------------------------------------------
# Entity Resolution Support
# ---------------------------------------------------------------------------

def _cosine_similarity(vec1: list[float], vec2: list[float]) -> float:
    dot_product = sum(a * b for a, b in zip(vec1, vec2))
    norm_a = math.sqrt(sum(a * a for a in vec1))
    norm_b = math.sqrt(sum(b * b for b in vec2))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot_product / (norm_a * norm_b)

def get_similar_candidates(mention_embedding: list[float], threshold: float = 0.75, k: int = 5) -> list[dict]:
    """
    Fetch all nodes and compute cosine similarity against mention_embedding.
    Returns the top k candidates that exceed the threshold.
    """
    nodes = get_all_nodes()
    candidates = []
    
    for node in nodes:
        emb_str = node.get("embedding")
        if not emb_str:
            continue
            
        if isinstance(emb_str, str):
            try:
                emb = json.loads(emb_str)
            except (json.JSONDecodeError, TypeError):
                continue
        else:
            emb = emb_str
            
        if not isinstance(emb, list) or len(emb) != len(mention_embedding):
            continue
            
        sim = _cosine_similarity(mention_embedding, emb)
        if sim >= threshold:
            node["_similarity"] = sim
            candidates.append(node)
            
    candidates.sort(key=lambda x: x["_similarity"], reverse=True)
    return candidates[:k]

def _local_update_node_aliases(node_id: str, new_aliases: list[str]) -> None:
    _init_local_db()
    conn = _connect()
    cursor = conn.cursor()
    cursor.execute("SELECT aliases FROM nodes WHERE id = ?", (node_id,))
    row = cursor.fetchone()
    if not row:
        conn.close()
        return
        
    current_aliases = []
    if row[0]:
        try:
            current_aliases = json.loads(row[0])
        except (json.JSONDecodeError, TypeError):
            pass
            
    # merge and deduplicate
    combined = list(set(current_aliases + new_aliases))
    cursor.execute("UPDATE nodes SET aliases = ? WHERE id = ?", (json.dumps(combined), node_id))
    conn.commit()
    conn.close()

def update_node_aliases(node_id: str, new_aliases: list[str]) -> None:
    try:
        response = supabase.table("nodes").select("aliases").eq("id", node_id).execute()
        if not response.data:
            return
            
        current_aliases = response.data[0].get("aliases") or []
        combined = list(set(current_aliases + new_aliases))
        supabase.table("nodes").update({"aliases": combined}).eq("id", node_id).execute()
    except Exception as exc:
        if _is_network_error(exc):
            _local_update_node_aliases(node_id, new_aliases)
            return
        raise RuntimeError(f"Failed to update aliases for node '{node_id}': {exc}") from exc

def _local_insert_resolved_node(content: str, entity_type: str, kwargs: dict) -> dict:
    _init_local_db()
    conn = _connect()
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    
    node_id = str(uuid.uuid4())
    now_iso = datetime.now(timezone.utc).isoformat()
    
    aliases = json.dumps(kwargs.get("aliases", []))
    embedding = json.dumps(kwargs.get("embedding", [])) if kwargs.get("embedding") else None
    
    try:
        cursor.execute(
            '''INSERT INTO nodes (
                id, content, entity_type, canonical_name, aliases, embedding, 
                pending_review, source_mention, model_used, decided_at, reasoning,
                strength, access_count, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)''',
            (
                node_id, content, entity_type, 
                kwargs.get("canonical_name"), aliases, embedding,
                1 if kwargs.get("pending_review") else 0,
                kwargs.get("source_mention"), kwargs.get("model_used"), kwargs.get("decided_at"),
                kwargs.get("reasoning"),
                1.0, 0, now_iso
            )
        )
    except sqlite3.IntegrityError:
        # A node with this exact name already exists (content is UNIQUE
        # locally): return it rather than failing the whole ingestion.
        cursor.execute("SELECT * FROM nodes WHERE content = ?", (content,))
        existing = cursor.fetchone()
        conn.close()
        if existing is None:
            raise
        return dict(existing)
    conn.commit()
    cursor.execute("SELECT * FROM nodes WHERE id = ?", (node_id,))
    res = dict(cursor.fetchone())
    conn.close()
    return res

def insert_resolved_node(content: str, entity_type: str, **kwargs) -> dict:
    """
    Insert a new node with full resolution fields.
    kwargs can include: embedding, canonical_name, aliases, pending_review, source_mention, model_used, decided_at, reasoning.
    """
    try:
        # For Supabase, pass lists/dicts directly for JSONB
        insert_data = {
            "content": content,
            "entity_type": entity_type,
            "strength": 1.0,
            "access_count": 0,
            "canonical_name": kwargs.get("canonical_name"),
            "aliases": kwargs.get("aliases", []),
            "embedding": kwargs.get("embedding"),
            "pending_review": kwargs.get("pending_review", False),
            "source_mention": kwargs.get("source_mention"),
            "model_used": kwargs.get("model_used"),
            "decided_at": kwargs.get("decided_at"),
            "reasoning": kwargs.get("reasoning"),
        }
        response = supabase.table("nodes").insert(insert_data).execute()
        if not response.data:
            raise RuntimeError("Insert returned no data.")
        return response.data[0]
    except Exception as exc:
        if _is_network_error(exc):
            return _local_insert_resolved_node(content, entity_type, kwargs)
        raise RuntimeError(f"Failed to insert resolved node '{content}': {exc}") from exc



# ---------------------------------------------------------------------------
# Review queue support (NEEDS_REVIEW entities)
# ---------------------------------------------------------------------------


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


def _local_get_pending_review_nodes() -> list[dict]:
    _init_local_db()
    conn = _connect()
    conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT * FROM nodes WHERE pending_review = 1").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_pending_review_nodes() -> list[dict]:
    """Return every node flagged ``pending_review`` by entity resolution."""
    try:
        response = supabase.table("nodes").select("*").eq("pending_review", True).execute()
    except Exception as exc:
        if _is_network_error(exc):
            return _local_get_pending_review_nodes()
        raise RuntimeError(f"Failed to fetch nodes pending review: {exc}") from exc
    return response.data or []


def _local_get_node(node_id: str) -> dict | None:
    _init_local_db()
    conn = _connect()
    conn.row_factory = sqlite3.Row
    row = conn.execute("SELECT * FROM nodes WHERE id = ?", (node_id,)).fetchone()
    conn.close()
    return dict(row) if row else None


def get_node(node_id: str) -> dict | None:
    """Return a single node by id, or ``None`` if it does not exist."""
    try:
        response = supabase.table("nodes").select("*").eq("id", node_id).execute()
    except Exception as exc:
        if _is_network_error(exc):
            return _local_get_node(node_id)
        raise RuntimeError(f"Failed to fetch node '{node_id}': {exc}") from exc
    return response.data[0] if response.data else None


def _local_clear_pending_review(node_id: str) -> None:
    _init_local_db()
    conn = _connect()
    conn.execute("UPDATE nodes SET pending_review = 0 WHERE id = ?", (node_id,))
    conn.commit()
    conn.close()


def clear_pending_review(node_id: str) -> None:
    """Mark a node as reviewed (kept as a separate entity)."""
    try:
        supabase.table("nodes").update({"pending_review": False}).eq("id", node_id).execute()
    except Exception as exc:
        if _is_network_error(exc):
            _local_clear_pending_review(node_id)
            return
        raise RuntimeError(f"Failed to clear review flag on node '{node_id}': {exc}") from exc


def _local_delete_node(node_id: str) -> None:
    _init_local_db()
    conn = _connect()
    conn.execute("DELETE FROM edges WHERE from_id = ? OR to_id = ?", (node_id, node_id))
    conn.execute("DELETE FROM nodes WHERE id = ?", (node_id,))
    conn.commit()
    conn.close()


def delete_node(node_id: str) -> None:
    """Delete a node and every edge that touches it."""
    try:
        supabase.table("edges").delete().eq("from_id", node_id).execute()
        supabase.table("edges").delete().eq("to_id", node_id).execute()
        supabase.table("nodes").delete().eq("id", node_id).execute()
    except Exception as exc:
        if _is_network_error(exc):
            _local_delete_node(node_id)
            return
        raise RuntimeError(f"Failed to delete node '{node_id}': {exc}") from exc


def _local_merge_nodes(source_id: str, target_id: str, aliases: list[str]) -> None:
    _init_local_db()
    conn = _connect()
    # Edges that would become self-loops after re-pointing are dropped.
    conn.execute(
        "DELETE FROM edges WHERE (from_id = ? AND to_id = ?) OR (from_id = ? AND to_id = ?)",
        (source_id, target_id, target_id, source_id),
    )
    conn.execute("UPDATE edges SET from_id = ? WHERE from_id = ?", (target_id, source_id))
    conn.execute("UPDATE edges SET to_id = ? WHERE to_id = ?", (target_id, source_id))
    conn.execute("DELETE FROM nodes WHERE id = ?", (source_id,))
    conn.commit()
    conn.close()
    _local_update_node_aliases(target_id, aliases)


def merge_nodes(source_id: str, target_id: str) -> None:
    """
    Merge *source* into *target*: re-point the source's edges to the target,
    record the source's name and aliases as aliases of the target, then
    delete the source node. Edges between the two nodes are dropped.
    """
    if source_id == target_id:
        raise ValueError("Cannot merge a node into itself.")
    source = get_node(source_id)
    if source is None:
        raise ValueError(f"Node '{source_id}' does not exist.")
    if get_node(target_id) is None:
        raise ValueError(f"Node '{target_id}' does not exist.")

    aliases = [source["content"], *_parse_aliases(source.get("aliases"))]
    try:
        for a, b in ((source_id, target_id), (target_id, source_id)):
            supabase.table("edges").delete().eq("from_id", a).eq("to_id", b).execute()
        supabase.table("edges").update({"from_id": target_id}).eq("from_id", source_id).execute()
        supabase.table("edges").update({"to_id": target_id}).eq("to_id", source_id).execute()
        supabase.table("nodes").delete().eq("id", source_id).execute()
    except Exception as exc:
        if _is_network_error(exc):
            _local_merge_nodes(source_id, target_id, aliases)
            return
        raise RuntimeError(f"Failed to merge node '{source_id}' into '{target_id}': {exc}") from exc
    update_node_aliases(target_id, aliases)
