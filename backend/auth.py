"""
Engram — authentication and roles.

Each API request is resolved to a Principal (backend/context.py): a
workspace, a role in it, and an actor name for the audit log. Ways in:

1. **Supabase Auth sign-in** — `Authorization: Bearer <access token>` from the
   web UI. Verified with SUPABASE_JWT_SECRET (HS256) or, if that is not set,
   the project's public keys at SUPABASE_URL/auth/v1/.well-known/jwks.json.
2. **Workspace API keys** — `X-API-Key: egk_…` (or Bearer). Created by an
   admin, bound to one workspace and one role, stored only as a SHA-256 hash.
3. **ENGRAM_API_KEY** — the single server key from earlier versions; it acts
   as an owner of any workspace (selected with X-Workspace, default "default").
4. **Open mode** — no credentials needed. Only when neither ENGRAM_API_KEY nor
   Supabase Auth is configured (local development), or ENGRAM_AUTH=open.

Signed-in users pick a workspace with the X-Workspace header (id or slug);
it defaults to their first one. New users need an invitation (an admin adds
their email) unless ENGRAM_SIGNUP=open, which gives each new user their own
workspace. The very first user to sign in becomes owner of "default".
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import os
import secrets
import threading
import time

from . import context, db
from .context import Principal

logger = logging.getLogger("engram.auth")

API_KEY_PREFIX = "egk_"


class AuthError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


# ---------------------------------------------------------------- settings


def _env(name: str) -> str:
    return os.getenv(name, "").strip()


def supabase_configured() -> bool:
    return bool(_env("SUPABASE_URL") and (_env("SUPABASE_JWT_SECRET") or _env("SUPABASE_ANON_KEY")))


def mode() -> str:
    """'open' (no credentials needed) or 'required'."""
    explicit = _env("ENGRAM_AUTH").lower()
    if explicit in {"open", "required"}:
        return explicit
    return "required" if (_env("ENGRAM_API_KEY") or supabase_configured()) else "open"


def public_config() -> dict:
    """What the web UI needs to know to sign people in (no secrets)."""
    return {
        "mode": mode(),
        "supabase": {"url": _env("SUPABASE_URL"), "anon_key": _env("SUPABASE_ANON_KEY")}
        if supabase_configured() and _env("SUPABASE_ANON_KEY") else None,
        "api_keys": True,
    }


# --------------------------------------------------------------- workspaces

_default_ws: tuple[str, float] | None = None


def default_workspace_id() -> str:
    global _default_ws
    if _default_ws and time.monotonic() - _default_ws[1] < 60:
        return _default_ws[0]
    with context.system_scope():
        row = db.fetch_one("select id from workspaces where slug = 'default'")
        if row is None:
            row = db.fetch_one("insert into workspaces (name, slug) values ('Default', 'default') "
                               "on conflict (slug) do update set slug = excluded.slug returning id")
    _default_ws = (row["id"], time.monotonic())
    return row["id"]


def find_workspace(ref: str) -> dict | None:
    """A workspace by id or slug."""
    with context.system_scope():
        if db.is_uuid(ref):
            return db.fetch_one("select * from workspaces where id = %s", (ref,))
        return db.fetch_one("select * from workspaces where slug = %s", (ref,))


# ----------------------------------------------------------------- API keys


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def new_api_key() -> str:
    return API_KEY_PREFIX + secrets.token_urlsafe(32)


def _from_api_key(key: str, requested_ws: str | None) -> Principal:
    legacy = _env("ENGRAM_API_KEY")
    if legacy and hmac.compare_digest(key.encode(), legacy.encode()):
        ws = find_workspace(requested_ws) if requested_ws else None
        if requested_ws and ws is None:
            raise AuthError(404, f"Workspace '{requested_ws}' not found.")
        return Principal(workspace_id=ws["id"] if ws else default_workspace_id(), role="owner",
                         actor="api-key:server")
    if not key.startswith(API_KEY_PREFIX):  # not one of ours: no need to ask the database
        raise AuthError(401, "Invalid or revoked API key.")
    with context.system_scope():
        row = db.fetch_one(
            "update api_keys set last_used_at = now() where key_hash = %s and revoked_at is null "
            "returning id, workspace_id, name, role",
            (hash_key(key),),
        )
    if row is None:
        raise AuthError(401, "Invalid or revoked API key.")
    if requested_ws and requested_ws not in (row["workspace_id"], (find_workspace(requested_ws) or {}).get("id")):
        raise AuthError(403, "This API key belongs to another workspace.")
    return Principal(workspace_id=row["workspace_id"], role=row["role"], actor=f"api-key:{row['name']}",
                     api_key_id=row["id"])


# ------------------------------------------------------ Supabase Auth tokens

_jwks_client = None
_jwks_lock = threading.Lock()


def _verify_jwt(token: str) -> dict:
    import jwt  # PyJWT

    secret = _env("SUPABASE_JWT_SECRET")
    try:
        if secret:
            return jwt.decode(token, secret, algorithms=["HS256"], audience="authenticated")
        global _jwks_client
        with _jwks_lock:
            if _jwks_client is None:
                _jwks_client = jwt.PyJWKClient(
                    f"{_env('SUPABASE_URL').rstrip('/')}/auth/v1/.well-known/jwks.json", cache_keys=True
                )
        key = _jwks_client.get_signing_key_from_jwt(token)
        return jwt.decode(token, key.key, algorithms=["RS256", "ES256"], audience="authenticated")
    except jwt.ExpiredSignatureError as exc:
        raise AuthError(401, "Your session has expired. Sign in again.") from exc
    except jwt.PyJWTError as exc:
        raise AuthError(401, f"Invalid sign-in token: {exc}") from exc


def _user_for_claims(claims: dict) -> dict:
    """Find or create the user row for a verified token; invited users are matched by email."""
    subject = claims.get("sub")
    email = (claims.get("email") or "").lower() or None
    if not subject:
        raise AuthError(401, "Sign-in token has no subject.")
    with context.system_scope(), db.transaction() as conn:
        user = db.fetch_one("select * from users where auth_subject = %s", (subject,), conn=conn)
        if user is None and email:
            user = db.fetch_one(
                "update users set auth_subject = %s where lower(email) = %s and auth_subject is null returning *",
                (subject, email), conn=conn,
            )
        if user is None:
            user = db.fetch_one(
                "insert into users (auth_subject, email, display_name) values (%s, %s, %s) returning *",
                (subject, email, (claims.get("user_metadata") or {}).get("full_name")), conn=conn,
            )
        db.execute("update users set last_seen_at = now() where id = %s", (user["id"],), conn=conn)
        has_any = db.fetch_one("select 1 as x from memberships where user_id = %s", (user["id"],), conn=conn)
        if not has_any:
            # Bootstrap: the first person ever to sign in owns the default workspace.
            anyone = db.fetch_one("select 1 as x from memberships limit 1", conn=conn)
            if anyone is None:
                db.execute("insert into memberships (workspace_id, user_id, role) values (%s, %s, 'owner')",
                           (default_workspace_id(), user["id"]), conn=conn)
            elif _env("ENGRAM_SIGNUP").lower() == "open":
                slug = f"ws-{secrets.token_hex(4)}"
                ws = db.fetch_one("insert into workspaces (name, slug) values (%s, %s) returning id",
                                  (f"{email or 'My'} workspace", slug), conn=conn)
                db.execute("insert into memberships (workspace_id, user_id, role) values (%s, %s, 'owner')",
                           (ws["id"], user["id"]), conn=conn)
    return user


def _from_jwt(token: str, requested_ws: str | None) -> Principal:
    user = _user_for_claims(_verify_jwt(token))
    with context.system_scope():
        rows = db.fetch_all(
            "select m.workspace_id, m.role, w.slug from memberships m join workspaces w on w.id = m.workspace_id "
            "where m.user_id = %s order by m.created_at",
            (user["id"],),
        )
    if not rows:
        raise AuthError(403, "You don't have access to a workspace yet. Ask an admin to invite your email.")
    chosen = rows[0]
    if requested_ws:
        chosen = next((r for r in rows if requested_ws in (r["workspace_id"], r["slug"])), None)
        if chosen is None:
            raise AuthError(403, "You are not a member of that workspace.")
    return Principal(workspace_id=chosen["workspace_id"], role=chosen["role"],
                     actor=f"user:{user.get('email') or user['id']}", user_id=user["id"])


# ------------------------------------------------------------------- resolve


def resolve(headers) -> Principal:
    """Turn request headers into a Principal, or raise AuthError."""
    requested_ws = (headers.get("x-workspace") or "").strip() or None
    api_key = (headers.get("x-api-key") or "").strip()
    auth = (headers.get("authorization") or "").strip()
    bearer = auth[7:].strip() if auth.lower().startswith("bearer ") else ""

    if bearer and bearer.count(".") == 2 and supabase_configured():
        return _from_jwt(bearer, requested_ws)
    if api_key or bearer:
        return _from_api_key(api_key or bearer, requested_ws)
    if mode() == "open":
        ws = find_workspace(requested_ws) if requested_ws else None
        if requested_ws and ws is None:
            raise AuthError(404, f"Workspace '{requested_ws}' not found.")
        return Principal(workspace_id=ws["id"] if ws else default_workspace_id(), role="owner", actor="local")
    raise AuthError(401, "Sign in, or send an API key in the X-API-Key header.")


def need(role: str) -> Principal:
    """The current principal, if it has at least *role*; otherwise a 403 AuthError."""
    p = context.require()
    if not p.can(role):
        raise AuthError(403, f"This needs the {role} role; you are {p.role}.")
    return p
