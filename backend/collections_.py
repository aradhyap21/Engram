"""
Engram — collections (for example HR, Sales) and the groups that may read them.

Every fact (edge) is stored in at most one collection of its workspace;
facts stored without one are readable by every member. A collection with no
groups is open to every member; one with groups only to members of those
groups. Admins, owners and workspace API keys read every collection.

Entities (nodes) are shared: a person sees an entity when the collection it
was first stored in is readable to them, or through a fact they may read.
The data layer applies this (``memory._readable``), and on PostgreSQL a
row-level security policy enforces it again for facts and the audit log.

(The module is ``collections_`` so it does not shadow the standard library.)
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from . import access, db

#: Roles that read every collection of their workspace.
ALL_COLLECTION_ROLES = frozenset({"admin", "owner"})


def _id() -> str:
    return str(uuid.uuid4())


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _uuid(value: str, what: str) -> str:
    try:
        return str(uuid.UUID(str(value)))
    except ValueError as exc:
        raise ValueError(f"{what} '{value}' does not exist.") from exc


def _name(value: str, what: str) -> str:
    name = (value or "").strip()
    if not name or len(name) > 100:
        raise ValueError(f"A {what} needs a name of 1 to 100 characters.")
    return name


# ---------------------------------------------------------------------------
# Who may read what
# ---------------------------------------------------------------------------


def readable_for(user_id: str, role: str | None) -> tuple[str, ...] | None:
    """
    Ids of the current workspace's collections *user_id* may read, or None
    for all of them (admins and owners).
    """
    if role in ALL_COLLECTION_ROLES:
        return None
    with db.use_collections(None), db.transaction() as tx:
        rows = tx.query(
            "SELECT c.id FROM collections c WHERE c.workspace_id = ? AND ("
            " NOT EXISTS (SELECT 1 FROM collection_groups cg WHERE cg.collection_id = c.id)"
            " OR EXISTS (SELECT 1 FROM collection_groups cg JOIN group_members gm ON gm.group_id = cg.group_id"
            "  WHERE cg.collection_id = c.id AND gm.user_id = ?))",
            (tx.workspace_id, user_id),
        )
    return tuple(sorted(str(r["id"]) for r in rows))


def readable_collections() -> list[dict]:
    """The current workspace's collections the current request may read, by name."""
    readable = db.current_collections()
    with db.transaction() as tx:
        rows = tx.query("SELECT id, name FROM collections WHERE workspace_id = ? ORDER BY name", (tx.workspace_id,))
    return [r for r in rows if readable is None or str(r["id"]) in readable]


def resolve_writable(ref: str | None) -> str | None:
    """
    The id of the collection named (or with id) *ref* that the current request
    may store facts in; None for no collection. ValueError if there is none.
    """
    if ref is None or not str(ref).strip():
        return None
    ref = str(ref).strip()
    for c in readable_collections():
        if str(c["id"]) == ref or c["name"] == ref:
            return str(c["id"])
    raise ValueError(f"No collection '{ref}' that you can store facts in.")


# ---------------------------------------------------------------------------
# Collections (admin)
# ---------------------------------------------------------------------------


def create_collection(name: str) -> dict:
    name = _name(name, "collection")
    with db.transaction() as tx:
        if tx.one("SELECT id FROM collections WHERE workspace_id = ? AND name = ?", (tx.workspace_id, name)):
            raise ValueError(f"A collection named '{name}' already exists.")
        return tx.query(
            "INSERT INTO collections (id, workspace_id, name, created_at) VALUES (?, ?, ?, ?) RETURNING *",
            (_id(), tx.workspace_id, name, _now()),
        )[0]


def list_collections() -> list[dict]:
    """Every collection of the workspace with the groups that may read it and its fact count."""
    with db.use_collections(None), db.transaction() as tx:
        ws = tx.workspace_id
        collections = tx.query(
            "SELECT c.id, c.name, c.created_at, "
            "(SELECT COUNT(*) FROM edges e WHERE e.workspace_id = c.workspace_id AND e.collection_id = c.id) AS facts "
            "FROM collections c WHERE c.workspace_id = ? ORDER BY c.name",
            (ws,),
        )
        links = tx.query(
            "SELECT cg.collection_id, g.id, g.name FROM collection_groups cg JOIN groups g ON g.id = cg.group_id "
            "WHERE cg.workspace_id = ? ORDER BY g.name",
            (ws,),
        )
    for c in collections:
        c["facts"] = int(c["facts"] or 0)
        c["groups"] = [{"id": str(g["id"]), "name": g["name"]} for g in links
                       if str(g["collection_id"]) == str(c["id"])]
    return collections


def set_collection_groups(collection_id: str, group_ids: list[str]) -> dict:
    """Limit a collection to *group_ids* (an empty list opens it to every member)."""
    collection_id = _uuid(collection_id, "Collection")
    group_ids = list(dict.fromkeys(_uuid(g, "Group") for g in group_ids))
    with db.transaction() as tx:
        ws = tx.workspace_id
        if not tx.one("SELECT id FROM collections WHERE workspace_id = ? AND id = ?", (ws, collection_id)):
            raise ValueError(f"Collection '{collection_id}' does not exist.")
        for g in group_ids:
            if not tx.one("SELECT id FROM groups WHERE workspace_id = ? AND id = ?", (ws, g)):
                raise ValueError(f"Group '{g}' does not exist.")
        tx.execute("DELETE FROM collection_groups WHERE workspace_id = ? AND collection_id = ?", (ws, collection_id))
        for g in group_ids:
            tx.execute(
                "INSERT INTO collection_groups (workspace_id, collection_id, group_id) VALUES (?, ?, ?)",
                (ws, collection_id, g),
            )
    return next(c for c in list_collections() if str(c["id"]) == collection_id)


def delete_collection(collection_id: str) -> bool:
    """Delete an empty collection. ValueError while facts or entities are stored in it."""
    collection_id = _uuid(collection_id, "Collection")
    with db.use_collections(None), db.transaction() as tx:
        ws = tx.workspace_id
        used = tx.one(
            "SELECT (SELECT COUNT(*) FROM edges WHERE workspace_id = ? AND collection_id = ?) + "
            "(SELECT COUNT(*) FROM nodes WHERE workspace_id = ? AND collection_id = ?) AS n",
            (ws, collection_id, ws, collection_id),
        )
        if used and int(used["n"] or 0):
            raise ValueError("This collection still holds facts; it can only be deleted when empty.")
        tx.execute("DELETE FROM collection_groups WHERE workspace_id = ? AND collection_id = ?", (ws, collection_id))
        return bool(tx.query("DELETE FROM collections WHERE workspace_id = ? AND id = ? RETURNING id",
                             (ws, collection_id)))


# ---------------------------------------------------------------------------
# Groups (admin)
# ---------------------------------------------------------------------------


def create_group(name: str) -> dict:
    name = _name(name, "group")
    with db.transaction() as tx:
        if tx.one("SELECT id FROM groups WHERE workspace_id = ? AND name = ?", (tx.workspace_id, name)):
            raise ValueError(f"A group named '{name}' already exists.")
        return tx.query(
            "INSERT INTO groups (id, workspace_id, name, created_at) VALUES (?, ?, ?, ?) RETURNING *",
            (_id(), tx.workspace_id, name, _now()),
        )[0]


def list_groups() -> list[dict]:
    """Every group of the workspace with its members' ids and e-mail addresses."""
    with db.transaction() as tx:
        groups = tx.query("SELECT id, name, created_at FROM groups WHERE workspace_id = ? ORDER BY name",
                          (tx.workspace_id,))
        members = tx.query("SELECT group_id, user_id FROM group_members WHERE workspace_id = ?", (tx.workspace_id,))
    emails = access.user_emails([str(m["user_id"]) for m in members])
    for g in groups:
        g["members"] = sorted(
            ({"user_id": str(m["user_id"]), "email": emails.get(str(m["user_id"]))}
             for m in members if str(m["group_id"]) == str(g["id"])),
            key=lambda m: m["email"] or "",
        )
    return groups


def delete_group(group_id: str) -> bool:
    group_id = _uuid(group_id, "Group")
    with db.transaction() as tx:
        ws = tx.workspace_id
        tx.execute("DELETE FROM collection_groups WHERE workspace_id = ? AND group_id = ?", (ws, group_id))
        tx.execute("DELETE FROM group_members WHERE workspace_id = ? AND group_id = ?", (ws, group_id))
        return bool(tx.query("DELETE FROM groups WHERE workspace_id = ? AND id = ? RETURNING id", (ws, group_id)))


def add_group_member(group_id: str, email: str) -> dict:
    """Add the workspace member with *email* to a group."""
    group_id = _uuid(group_id, "Group")
    user_id = access.member_id_by_email(email)
    if user_id is None:
        raise ValueError(f"'{email}' is not a member of this workspace; add them as a member first.")
    with db.transaction() as tx:
        ws = tx.workspace_id
        if not tx.one("SELECT id FROM groups WHERE workspace_id = ? AND id = ?", (ws, group_id)):
            raise ValueError(f"Group '{group_id}' does not exist.")
        if not tx.one("SELECT 1 AS x FROM group_members WHERE group_id = ? AND user_id = ?", (group_id, user_id)):
            tx.execute("INSERT INTO group_members (workspace_id, group_id, user_id) VALUES (?, ?, ?)",
                       (ws, group_id, user_id))
    return {"group_id": group_id, "user_id": user_id, "email": email.strip().lower()}


def remove_group_member(group_id: str, user_id: str) -> bool:
    group_id, user_id = _uuid(group_id, "Group"), _uuid(user_id, "User")
    with db.transaction() as tx:
        return bool(tx.query(
            "DELETE FROM group_members WHERE workspace_id = ? AND group_id = ? AND user_id = ? RETURNING user_id",
            (tx.workspace_id, group_id, user_id),
        ))
