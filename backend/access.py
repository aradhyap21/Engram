"""
Engram — who may do what: roles, scopes and per-workspace API keys.

Permissions come in three scopes:

* ``read``  — ask, retrieve, browse the graph, review list, audit log
* ``write`` — store memories and files, decide review items, deep query
* ``admin`` — manage the workspace's API keys and members

A person's role in a workspace grants scopes (``ROLE_SCOPES``); an API key
carries a subset of them chosen when it was made. Owners can additionally
grant and remove the owner role.

API keys look like ``egk_<prefix>_<secret>``. Only a SHA-256 hash is stored
(the secret is 32 random bytes, so a fast hash is enough); the key itself is
shown once, when it is created.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

from . import db, memory

SCOPES = ("read", "write", "admin")
ROLES = ("viewer", "editor", "admin", "owner")
ROLE_SCOPES: dict[str, frozenset[str]] = {
    "viewer": frozenset({"read"}),
    "editor": frozenset({"read", "write"}),
    "admin": frozenset({"read", "write", "admin"}),
    "owner": frozenset({"read", "write", "admin"}),
}
KEY_PREFIX = "egk_"


@dataclass(frozen=True)
class Principal:
    """Who is making a request, in which workspace, allowed to do what."""

    actor: str
    workspace_id: str
    scopes: frozenset[str] = field(default_factory=frozenset)
    role: str | None = None
    #: Collections this principal may read; None = every collection.
    collections: tuple[str, ...] | None = None

    def can(self, scope: str) -> bool:
        return scope in self.scopes


# ---------------------------------------------------------------------------
# Keys
# ---------------------------------------------------------------------------


def _hash(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def _clean_scopes(scopes) -> list[str]:
    if isinstance(scopes, str):
        scopes = scopes.split(",")
    chosen = {str(s).strip() for s in scopes or [] if str(s).strip()}
    if not chosen or chosen - set(SCOPES):
        raise ValueError(f"Scopes must be a non-empty subset of {', '.join(SCOPES)}; got {scopes!r}.")
    return [s for s in SCOPES if s in chosen]


def create_api_key(name: str, scopes, *, created_by: str | None = None) -> dict:
    """
    Create an API key for the current workspace. Returns the stored record
    plus ``key``: the only time the full key is available.
    """
    name = (name or "").strip()
    if not name:
        raise ValueError("An API key needs a name.")
    chosen = _clean_scopes(scopes)
    prefix = secrets.token_hex(4)
    key = f"{KEY_PREFIX}{prefix}_{secrets.token_urlsafe(32)}"
    with db.transaction() as tx:
        record = memory._first(
            tx.query(
                "INSERT INTO api_keys (id, workspace_id, name, prefix, key_hash, scopes, created_by, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?) RETURNING *",
                (memory._new_id(), tx.workspace_id, name, prefix, _hash(key), db.json_param(chosen),
                 created_by or db.current_actor(), memory._now()),
            ),
            "Insert of API key",
        )
        record = _public_key(record)
        memory._audit(tx, "create", "api_key", record["id"], after=record)
    return {**record, "key": key}


def _public_key(row: dict) -> dict:
    return {k: v for k, v in row.items() if k != "key_hash"}


def list_api_keys() -> list[dict]:
    """The current workspace's keys (without secrets), newest first."""
    with db.transaction() as tx:
        rows = tx.query(
            "SELECT * FROM api_keys WHERE workspace_id = ? ORDER BY created_at DESC", (tx.workspace_id,)
        )
    return [_public_key(r) for r in rows]


def revoke_api_key(key_id: str) -> bool:
    """Revoke one of the current workspace's keys. False if there is no such active key."""
    if not memory._is_uuid(key_id):
        return False
    with db.transaction() as tx:
        rows = tx.query(
            "UPDATE api_keys SET revoked_at = ? WHERE workspace_id = ? AND id = ? AND revoked_at IS NULL "
            "RETURNING *",
            (memory._now(), tx.workspace_id, key_id),
        )
        if not rows:
            return False
        memory._audit(tx, "delete", "api_key", key_id, after=_public_key(rows[0]))
    return True


def authenticate_key(key: str) -> Principal | None:
    """The principal for an API key, or None if it is unknown or revoked."""
    if not key.startswith(KEY_PREFIX):
        return None
    digest = _hash(key)
    with db.transaction(admin=True) as tx:
        row = tx.one("SELECT * FROM api_keys WHERE key_hash = ? AND revoked_at IS NULL", (digest,))
        if row is None or not hmac.compare_digest(row["key_hash"], digest):
            return None
        # Record use at most every five minutes, not on every request.
        now = memory._now()
        stale = _minutes_ago(5)
        tx.execute(
            "UPDATE api_keys SET last_used_at = ? WHERE id = ? AND (last_used_at IS NULL OR last_used_at < ?)",
            (now, row["id"], stale),
        )
    return Principal(
        actor=f"api-key:{row['prefix']}",
        workspace_id=row["workspace_id"],
        scopes=frozenset(row["scopes"] or []),
    )


def _minutes_ago(minutes: int) -> str:
    return (datetime.now(timezone.utc) - timedelta(minutes=minutes)).isoformat()


def legacy_key() -> str:
    """ENGRAM_API_KEY: one key for the default workspace with every scope."""
    return os.getenv("ENGRAM_API_KEY", "")


def authenticate(key: str | None, *, allow_local: bool = True) -> Principal | None:
    """
    Resolve the key a request sent:

    * a workspace API key → that workspace, with the key's scopes;
    * ``ENGRAM_API_KEY`` → the default workspace, every scope;
    * no key while ``ENGRAM_API_KEY`` is unset and *allow_local* (no sign-in
      configured: local use) → the default workspace, every scope.

    Returns None when the request must be refused.
    """
    legacy = legacy_key()
    if key:
        if legacy and hmac.compare_digest(key.encode(), legacy.encode()):
            return Principal("api-key:ENGRAM_API_KEY", db.DEFAULT_WORKSPACE_ID, frozenset(SCOPES), "owner")
        return authenticate_key(key)
    if not legacy and allow_local:
        return Principal("local", db.DEFAULT_WORKSPACE_ID, frozenset(SCOPES), "owner")
    return None


# ---------------------------------------------------------------------------
# Members
# ---------------------------------------------------------------------------


def _check_role(role: str) -> str:
    if role not in ROLES:
        raise ValueError(f"Role must be one of {', '.join(ROLES)}; got {role!r}.")
    return role


def get_or_create_user(email: str, name: str | None = None) -> dict:
    """The user with this e-mail address, created if new (administrative)."""
    email = (email or "").strip().lower()
    if "@" not in email:
        raise ValueError(f"Not an e-mail address: {email!r}")
    with db.transaction(admin=True) as tx:
        existing = tx.one("SELECT * FROM users WHERE email = ?", (email,))
        if existing:
            return existing
        return memory._first(
            tx.query(
                "INSERT INTO users (id, email, name, created_at) VALUES (?, ?, ?, ?) RETURNING *",
                (memory._new_id(), email, name, memory._now()),
            ),
            "Insert of user",
        )


def list_members() -> list[dict]:
    """The current workspace's members with their e-mail, name and role."""
    with db.transaction() as tx:
        members = tx.query(
            "SELECT user_id, role, created_at FROM memberships WHERE workspace_id = ?", (tx.workspace_id,)
        )
    if not members:
        return []
    ids = [m["user_id"] for m in members]
    with db.transaction(admin=True) as tx:
        users = tx.query(
            f"SELECT id, email, name FROM users WHERE id IN ({', '.join('?' for _ in ids)})", ids
        )
    by_id = {u["id"]: u for u in users}
    return sorted(
        ({**m, "email": by_id.get(m["user_id"], {}).get("email"), "name": by_id.get(m["user_id"], {}).get("name")}
         for m in members),
        key=lambda m: (ROLES.index(m["role"]) * -1, m["email"] or ""),
    )


def get_role(user_id: str, workspace_id: str | None = None) -> str | None:
    """A user's role in a workspace (default: the current one), or None."""
    with db.transaction(admin=True) as tx:
        row = tx.one(
            "SELECT role FROM memberships WHERE workspace_id = ? AND user_id = ?",
            (workspace_id or db.current_workspace(), user_id),
        )
    return row["role"] if row else None


def set_member(email: str, role: str, *, by_role: str = "owner") -> dict:
    """
    Add a person to the current workspace or change their role. *by_role* is
    the role of whoever asks: only owners may grant the owner role or change
    an owner's role.
    """
    _check_role(role)
    user = get_or_create_user(email)
    with db.transaction() as tx:
        current = tx.one(
            "SELECT * FROM memberships WHERE workspace_id = ? AND user_id = ?", (tx.workspace_id, user["id"])
        )
        if by_role != "owner" and ("owner" in (role, (current or {}).get("role"))):
            raise PermissionError("Only an owner can grant or change the owner role.")
        if current and current["role"] == role:
            return {**current, "email": user["email"]}
        if current:
            _ensure_an_owner_remains(tx, user["id"], role)
            row = memory._first(tx.query(
                "UPDATE memberships SET role = ? WHERE workspace_id = ? AND user_id = ? RETURNING *",
                (role, tx.workspace_id, user["id"]),
            ), "Update of membership")
            memory._audit(tx, "update", "membership", user["id"], before=current, after=row)
        else:
            row = memory._first(tx.query(
                "INSERT INTO memberships (workspace_id, user_id, role, created_at) VALUES (?, ?, ?, ?) RETURNING *",
                (tx.workspace_id, user["id"], role, memory._now()),
            ), "Insert of membership")
            memory._audit(tx, "create", "membership", user["id"], after={**row, "email": user["email"]})
    return {**row, "email": user["email"]}


def remove_member(user_id: str, *, by_role: str = "owner") -> bool:
    """Remove a person from the current workspace. The last owner cannot be removed."""
    if not memory._is_uuid(user_id):
        return False
    with db.transaction() as tx:
        current = tx.one(
            "SELECT * FROM memberships WHERE workspace_id = ? AND user_id = ?", (tx.workspace_id, user_id)
        )
        if current is None:
            return False
        if current["role"] == "owner" and by_role != "owner":
            raise PermissionError("Only an owner can remove an owner.")
        _ensure_an_owner_remains(tx, user_id, None)
        tx.execute("DELETE FROM memberships WHERE workspace_id = ? AND user_id = ?", (tx.workspace_id, user_id))
        tx.execute("DELETE FROM group_members WHERE workspace_id = ? AND user_id = ?", (tx.workspace_id, user_id))
        memory._audit(tx, "delete", "membership", user_id, before=current)
    return True


def user_emails(user_ids: list[str]) -> dict[str, str]:
    """E-mail address by user id."""
    ids = list(dict.fromkeys(str(u) for u in user_ids))
    if not ids:
        return {}
    with db.transaction(admin=True) as tx:
        rows = tx.query(f"SELECT id, email FROM users WHERE id IN ({', '.join('?' for _ in ids)})", ids)
    return {str(r["id"]): r["email"] for r in rows}


def member_id_by_email(email: str) -> str | None:
    """The user id of the current workspace's member with *email*, or None."""
    email = (email or "").strip().lower()
    with db.transaction(admin=True) as tx:
        user = tx.one("SELECT id FROM users WHERE email = ?", (email,))
    if user is None:
        return None
    with db.transaction() as tx:
        member = tx.one("SELECT user_id FROM memberships WHERE workspace_id = ? AND user_id = ?",
                        (tx.workspace_id, user["id"]))
    return str(user["id"]) if member else None


def _ensure_an_owner_remains(tx: db.Tx, user_id: str, new_role: str | None) -> None:
    owners = {r["user_id"] for r in tx.query(
        "SELECT user_id FROM memberships WHERE workspace_id = ? AND role = 'owner'", (tx.workspace_id,)
    )}
    if owners == {user_id} and new_role != "owner":
        raise ValueError("A workspace must keep at least one owner.")
