"""
Engram — workspace administration, jobs, sources, audit and ops routes.

Roles: viewer < editor < admin < owner (backend/context.py).
- anyone signed in:  GET /me, GET /workspaces, GET /jobs, GET /sources
- editor:            POST /jobs/{id}/retry
- admin:             members, API keys, workspace settings, DELETE /sources/{id},
                     GET /audit, POST /retention/run
- owner:             make someone an owner
Public: /auth/config, /ready, /metrics.
"""

from __future__ import annotations

import re
import secrets

from fastapi import APIRouter, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from . import audit, auth, db, jobs, ops
from . import context as ctx

router = APIRouter()


def _not_found(what: str) -> JSONResponse:
    return JSONResponse(status_code=404, content={"error": f"{what} not found."})


# ------------------------------------------------------------------ public


@router.get("/auth/config")
def auth_config():
    """What the web UI needs to show a sign-in screen (no secrets)."""
    return auth.public_config()


@router.get("/ready")
def ready():
    """Readiness: the database answers. /health stays a cheap liveness check."""
    try:
        with ctx.system_scope():
            db.fetch_one("select 1 as ok")
    except RuntimeError as exc:
        return JSONResponse(status_code=503, content={"status": "unavailable", "error": str(exc)})
    return {"status": "ready"}


@router.get("/metrics")
def metrics():
    body, content_type = ops.metrics_payload()
    return Response(content=body, media_type=content_type)


# --------------------------------------------------------------- who am I


@router.get("/me")
def me():
    p = ctx.require()
    ws = auth.find_workspace(p.workspace_id) or {}
    return {
        "actor": p.actor, "role": p.role, "user_id": p.user_id,
        "workspace": {"id": p.workspace_id, "name": ws.get("name"), "slug": ws.get("slug"),
                      "retention_days": ws.get("retention_days")},
        "auth_mode": auth.mode(),
    }


@router.get("/workspaces")
def list_workspaces():
    """The workspaces this caller can switch to."""
    p = ctx.require()
    with ctx.system_scope():
        if p.user_id:
            return db.fetch_all(
                "select w.id, w.name, w.slug, m.role from memberships m join workspaces w on w.id = m.workspace_id "
                "where m.user_id = %s order by w.created_at", (p.user_id,))
        if p.api_key_id:
            return db.fetch_all("select id, name, slug, %s as role from workspaces where id = %s",
                                (p.role, p.workspace_id))
        # Server key or local mode: every workspace.
        return db.fetch_all("select id, name, slug, 'owner' as role from workspaces order by created_at")


class WorkspaceCreate(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    slug: str | None = Field(default=None, max_length=60)


@router.post("/workspaces", status_code=201)
def create_workspace(body: WorkspaceCreate):
    """Create a workspace; the caller becomes its owner. Needs owner (or a signed-in user)."""
    p = ctx.require()
    if not p.user_id:
        auth.need("owner")
    slug = (body.slug or re.sub(r"[^a-z0-9]+", "-", body.name.lower()).strip("-") or "workspace")[:50]
    with ctx.system_scope(), db.transaction() as conn:
        if db.fetch_one("select 1 as x from workspaces where slug = %s", (slug,), conn=conn):
            slug = f"{slug}-{secrets.token_hex(3)}"
        ws = db.fetch_one("insert into workspaces (name, slug) values (%s, %s) returning id, name, slug",
                          (body.name.strip(), slug), conn=conn)
        if p.user_id:
            db.execute("insert into memberships (workspace_id, user_id, role) values (%s, %s, 'owner')",
                       (ws["id"], p.user_id), conn=conn)
        audit.record("workspace.create", "workspace", ws["id"], {"name": ws["name"]}, conn=conn,
                     workspace_id=ws["id"])
    return ws


class WorkspacePatch(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=100)
    retention_days: int | None = Field(default=None, ge=0, le=36500)  # 0 = keep forever


@router.patch("/workspace")
def update_workspace(body: WorkspacePatch):
    p = auth.need("admin")
    fields = body.model_dump(exclude_unset=True)
    if not fields:
        return JSONResponse(status_code=422, content={"error": "Nothing to change."})
    with ctx.system_scope():
        if "name" in fields:
            db.execute("update workspaces set name = %s where id = %s", (fields["name"].strip(), p.workspace_id))
        if "retention_days" in fields:
            days = fields["retention_days"] or None
            db.execute("update workspaces set retention_days = %s where id = %s", (days, p.workspace_id))
    audit.record("workspace.update", "workspace", p.workspace_id, fields)
    return auth.find_workspace(p.workspace_id)


# ----------------------------------------------------------------- members


@router.get("/workspace/members")
def list_members():
    p = auth.need("admin")
    with ctx.system_scope():
        return db.fetch_all(
            "select u.id as user_id, u.email, u.display_name, m.role, m.created_at, u.last_seen_at, "
            "(u.auth_subject is null) as invited from memberships m join users u on u.id = m.user_id "
            "where m.workspace_id = %s order by m.created_at", (p.workspace_id,))


class MemberInvite(BaseModel):
    email: str = Field(min_length=3, max_length=320, pattern=r"^[^@\s]+@[^@\s]+$")
    role: str = Field(pattern="^(owner|admin|editor|viewer)$")


@router.post("/workspace/members", status_code=201)
def add_member(body: MemberInvite):
    """Invite by email. They get access the first time they sign in with that email."""
    p = auth.need("owner" if body.role == "owner" else "admin")
    email = body.email.strip().lower()
    with ctx.system_scope(), db.transaction() as conn:
        user = db.fetch_one("select id from users where lower(email) = %s", (email,), conn=conn) or db.fetch_one(
            "insert into users (email) values (%s) returning id", (email,), conn=conn)
        db.execute(
            "insert into memberships (workspace_id, user_id, role) values (%s, %s, %s) "
            "on conflict (workspace_id, user_id) do update set role = excluded.role",
            (p.workspace_id, user["id"], body.role), conn=conn)
        audit.record("member.add", "user", user["id"], {"email": email, "role": body.role}, conn=conn)
    return {"user_id": user["id"], "email": email, "role": body.role}


class MemberPatch(BaseModel):
    role: str = Field(pattern="^(owner|admin|editor|viewer)$")


def _owner_count(ws: str, conn) -> int:
    return db.fetch_one("select count(*) as n from memberships where workspace_id = %s and role = 'owner'",
                        (ws,), conn=conn)["n"]


@router.patch("/workspace/members/{user_id}")
def change_member(user_id: str, body: MemberPatch):
    if not db.is_uuid(user_id):
        return _not_found("Member")
    with ctx.system_scope(), db.transaction() as conn:
        row = db.fetch_one("select role from memberships where workspace_id = %s and user_id = %s",
                           (ctx.workspace_id(), user_id), conn=conn)
        if row is None:
            return _not_found("Member")
        p = auth.need("owner" if "owner" in (body.role, row["role"]) else "admin")
        if row["role"] == "owner" and body.role != "owner" and _owner_count(p.workspace_id, conn) <= 1:
            return JSONResponse(status_code=409, content={"error": "A workspace needs at least one owner."})
        db.execute("update memberships set role = %s where workspace_id = %s and user_id = %s",
                   (body.role, p.workspace_id, user_id), conn=conn)
        audit.record("member.role", "user", user_id, {"from": row["role"], "to": body.role}, conn=conn)
    return {"user_id": user_id, "role": body.role}


@router.delete("/workspace/members/{user_id}")
def remove_member(user_id: str):
    if not db.is_uuid(user_id):
        return _not_found("Member")
    with ctx.system_scope(), db.transaction() as conn:
        row = db.fetch_one("select role from memberships where workspace_id = %s and user_id = %s",
                           (ctx.workspace_id(), user_id), conn=conn)
        if row is None:
            return _not_found("Member")
        p = auth.need("owner" if row["role"] == "owner" else "admin")
        if row["role"] == "owner" and _owner_count(p.workspace_id, conn) <= 1:
            return JSONResponse(status_code=409, content={"error": "A workspace needs at least one owner."})
        db.execute("delete from memberships where workspace_id = %s and user_id = %s",
                   (p.workspace_id, user_id), conn=conn)
        audit.record("member.remove", "user", user_id, {"role": row["role"]}, conn=conn)
    return {"removed": user_id}


# ---------------------------------------------------------------- API keys


@router.get("/workspace/api-keys")
def list_api_keys():
    p = auth.need("admin")
    with ctx.system_scope():
        return db.fetch_all(
            "select id, name, prefix, role, created_by, created_at, last_used_at, revoked_at from api_keys "
            "where workspace_id = %s order by created_at desc", (p.workspace_id,))


class ApiKeyCreate(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    role: str = Field(default="editor", pattern="^(admin|editor|viewer)$")


@router.post("/workspace/api-keys", status_code=201)
def create_api_key(body: ApiKeyCreate):
    """Create a key scoped to this workspace. The key is shown once, in this response."""
    p = auth.need("admin")
    key = auth.new_api_key()
    with ctx.system_scope():
        row = db.fetch_one(
            "insert into api_keys (workspace_id, name, prefix, key_hash, role, created_by) "
            "values (%s, %s, %s, %s, %s, %s) returning id, name, prefix, role, created_at",
            (p.workspace_id, body.name.strip(), key[:10], auth.hash_key(key), body.role, p.actor))
    audit.record("api_key.create", "api_key", row["id"], {"name": row["name"], "role": row["role"]})
    return {**row, "key": key}


@router.delete("/workspace/api-keys/{key_id}")
def revoke_api_key(key_id: str):
    p = auth.need("admin")
    if not db.is_uuid(key_id):
        return _not_found("API key")
    with ctx.system_scope():
        n = db.execute("update api_keys set revoked_at = now() where id = %s and workspace_id = %s "
                       "and revoked_at is null", (key_id, p.workspace_id))
    if not n:
        return _not_found("API key")
    audit.record("api_key.revoke", "api_key", key_id)
    return {"revoked": key_id}


# ---------------------------------------------------------- jobs & sources


@router.get("/jobs")
def list_jobs(limit: int = 50, status: str | None = None):
    return jobs.list_jobs(limit=limit, status=status)


@router.get("/jobs/{job_id}")
def get_job(job_id: str):
    job = jobs.get_job(job_id)
    return job if job else _not_found("Job")


@router.post("/jobs/{job_id}/retry")
def retry_job(job_id: str):
    auth.need("editor")
    if not db.is_uuid(job_id) or not jobs.retry_job(job_id):
        return JSONResponse(status_code=409, content={"error": "Only a failed job can be retried."})
    return jobs.get_job(job_id)


@router.get("/sources")
def list_sources(limit: int = 200):
    return jobs.list_sources(limit=limit)


@router.delete("/sources/{source_id}")
def forget_source(source_id: str):
    """Forget a document or text: its facts, and entities nothing else mentions."""
    auth.need("admin")
    result = jobs.forget_source(source_id)
    return result if result else _not_found("Source")


@router.post("/retention/run")
async def run_retention():
    p = auth.need("admin")
    summary = await run_in_threadpool(jobs.run_retention, p.workspace_id)
    return summary.get(p.workspace_id) or {"sources_forgotten": 0, "edges_deleted": 0, "nodes_deleted": 0}


@router.get("/audit")
def audit_log(limit: int = 50, before_id: int | None = None):
    auth.need("admin")
    return audit.recent(limit=limit, before_id=before_id)
