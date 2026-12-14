"""
Sign-in, API keys, roles, workspace isolation and row-level security, on a
real Postgres (the `pg` fixture).
"""

from __future__ import annotations

import time

import jwt
import psycopg
from psycopg.conninfo import make_conninfo
import pytest
from fastapi.testclient import TestClient

import backend.main as main
from backend import auth, context, db, memory
from tests import corpus
from tests.conftest import TEST_DATABASE_URL

SECRET = "test-supabase-jwt-secret-that-is-long-enough"


@pytest.fixture
def client(pg, monkeypatch):
    for name in ("ENGRAM_API_KEY", "SUPABASE_URL", "SUPABASE_JWT_SECRET", "SUPABASE_ANON_KEY", "ENGRAM_AUTH",
                 "ENGRAM_SIGNUP"):
        monkeypatch.delenv(name, raising=False)
    corpus.stub_llm(monkeypatch, main)
    return TestClient(main.app)


@pytest.fixture
def supabase(monkeypatch):
    monkeypatch.setenv("SUPABASE_URL", "https://example.supabase.co")
    monkeypatch.setenv("SUPABASE_JWT_SECRET", SECRET)
    monkeypatch.setenv("SUPABASE_ANON_KEY", "anon-public-key")


def token(sub: str, email: str, **extra) -> dict:
    claims = {"sub": sub, "email": email, "aud": "authenticated", "exp": int(time.time()) + 600, **extra}
    return {"Authorization": f"Bearer {jwt.encode(claims, SECRET, algorithm='HS256')}"}


# --------------------------------------------------------------------- modes


def test_open_mode_without_any_credentials(client):
    assert client.get("/auth/config").json()["mode"] == "open"
    me = client.get("/me").json()
    assert me["role"] == "owner" and me["workspace"]["slug"] == "default"


def test_legacy_server_key(client, monkeypatch):
    monkeypatch.setenv("ENGRAM_API_KEY", "server-secret")
    assert client.get("/graph").status_code == 401
    assert client.get("/graph", headers={"X-API-Key": "wrong"}).status_code == 401
    res = client.get("/me", headers={"X-API-Key": "server-secret"})
    assert res.status_code == 200 and res.json()["role"] == "owner"
    # public routes stay public
    for path in ("/health", "/ready", "/metrics", "/auth/config"):
        assert client.get(path).status_code == 200, path


def test_metrics_and_request_ids(client):
    res = client.get("/me", headers={"X-Request-ID": "abc123"})
    assert res.headers["X-Request-ID"] == "abc123"
    assert client.get("/me").headers["X-Request-ID"]
    body = client.get("/metrics").text
    assert 'engram_http_requests_total{method="GET",route="/me",status="200"}' in body


# ------------------------------------------------------------------ API keys


def test_workspace_api_keys_and_roles(client, monkeypatch):
    monkeypatch.setenv("ENGRAM_API_KEY", "server-secret")
    admin = {"X-API-Key": "server-secret"}
    viewer = client.post("/workspace/api-keys", json={"name": "dashboard", "role": "viewer"}, headers=admin).json()
    editor = client.post("/workspace/api-keys", json={"name": "ingest-bot", "role": "editor"}, headers=admin).json()
    assert viewer["key"].startswith("egk_")
    listed = client.get("/workspace/api-keys", headers=admin).json()
    assert {k["name"] for k in listed} == {"dashboard", "ingest-bot"}
    assert all("key" not in k and "key_hash" not in k for k in listed)  # the key is shown once only

    v, e = {"X-API-Key": viewer["key"]}, {"X-API-Key": editor["key"]}
    assert client.get("/graph", headers=v).status_code == 200
    assert client.post("/memory", json={"text": "Alpha part_of Beta."}, headers=v).status_code == 403
    assert client.post("/memory", json={"text": "Alpha part_of Beta."}, headers=e).status_code == 200
    assert client.post("/memory", json={"text": "x"}, headers={"Authorization": f"Bearer {editor['key']}"}) \
        .status_code in (200, 422)
    assert client.get("/workspace/api-keys", headers=e).status_code == 403  # editors can't manage keys
    assert client.get("/audit", headers=e).status_code == 403

    assert client.delete(f"/workspace/api-keys/{editor['id']}", headers=admin).status_code == 200
    assert client.get("/graph", headers=e).status_code == 401
    actions = [a["action"] for a in client.get("/audit", headers=admin).json()]
    assert {"api_key.create", "api_key.revoke", "source.ingest"} <= set(actions)


def test_api_key_cannot_switch_workspace(client):
    other = client.post("/workspaces", json={"name": "Other"}).json()
    key = client.post("/workspace/api-keys", json={"name": "k", "role": "editor"}).json()["key"]
    res = client.get("/graph", headers={"X-API-Key": key, "X-Workspace": other["slug"]})
    assert res.status_code == 403


# --------------------------------------------------------- Supabase sign-in


def test_first_user_owns_default_then_invites(client, supabase):
    owner = token("u-1", "owner@example.com")
    me = client.get("/me", headers=owner).json()
    assert me["role"] == "owner" and me["workspace"]["slug"] == "default"

    stranger = token("u-2", "stranger@example.com")
    assert client.get("/me", headers=stranger).status_code == 403  # no invitation

    assert client.post("/workspace/members", json={"email": "Bob@Example.com", "role": "viewer"},
                       headers=owner).status_code == 201
    bob = token("u-3", "bob@example.com")
    assert client.get("/me", headers=bob).json()["role"] == "viewer"
    assert client.post("/memory", json={"text": "Alpha part_of Beta."}, headers=bob).status_code == 403
    assert client.get("/workspace/members", headers=bob).status_code == 403

    members = client.get("/workspace/members", headers=owner).json()
    bob_id = next(m["user_id"] for m in members if m["email"] == "bob@example.com")
    assert client.patch(f"/workspace/members/{bob_id}", json={"role": "editor"}, headers=owner).status_code == 200
    assert client.post("/memory", json={"text": "Alpha part_of Beta."}, headers=bob).status_code == 200
    # an admin can't create owners, and the last owner can't be demoted
    owner_id = next(m["user_id"] for m in members if m["email"] == "owner@example.com")
    assert client.patch(f"/workspace/members/{owner_id}", json={"role": "admin"},
                        headers=owner).status_code == 409


def test_bad_and_expired_tokens(client, supabase):
    bad = jwt.encode({"sub": "x", "aud": "authenticated", "exp": int(time.time()) + 60}, "wrong-secret-" * 3,
                     algorithm="HS256")
    assert client.get("/me", headers={"Authorization": f"Bearer {bad}"}).status_code == 401
    expired = token("u-1", "a@example.com", exp=int(time.time()) - 10)
    res = client.get("/me", headers=expired)
    assert res.status_code == 401 and "expired" in res.json()["error"]
    assert client.get("/me").status_code == 401  # Supabase configured: sign-in required


def test_rs256_via_jwks(client, monkeypatch):
    """Without a shared secret, tokens are checked against the project's public keys."""
    from cryptography.hazmat.primitives.asymmetric import rsa

    monkeypatch.setenv("SUPABASE_URL", "https://example.supabase.co")
    monkeypatch.setenv("SUPABASE_ANON_KEY", "anon")
    monkeypatch.delenv("SUPABASE_JWT_SECRET", raising=False)
    private = rsa.generate_private_key(public_exponent=65537, key_size=2048)

    class FakeJWKS:
        def get_signing_key_from_jwt(self, _token):
            return type("K", (), {"key": private.public_key()})()

    monkeypatch.setattr(auth, "_jwks_client", FakeJWKS())
    claims = {"sub": "rs-1", "email": "rs@example.com", "aud": "authenticated", "exp": int(time.time()) + 60}
    good = jwt.encode(claims, private, algorithm="RS256")
    assert client.get("/me", headers={"Authorization": f"Bearer {good}"}).json()["role"] == "owner"
    other = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    forged = jwt.encode(claims, other, algorithm="RS256")
    assert client.get("/me", headers={"Authorization": f"Bearer {forged}"}).status_code == 401


def test_open_signup_gives_each_user_a_workspace(client, supabase, monkeypatch):
    client.get("/me", headers=token("u-1", "first@example.com"))
    monkeypatch.setenv("ENGRAM_SIGNUP", "open")
    me = client.get("/me", headers=token("u-9", "new@example.com")).json()
    assert me["role"] == "owner" and me["workspace"]["slug"] != "default"


# ---------------------------------------------------------------- isolation


def test_workspaces_are_isolated(client):
    client.post("/memory", json={"text": "Alpha part_of Beta."})
    other = client.post("/workspaces", json={"name": "Acme Corp"}).json()
    assert other["slug"] == "acme-corp"
    ws = {"X-Workspace": "acme-corp"}
    assert client.get("/graph", headers=ws).json()["nodes"] == []
    client.post("/memory", json={"text": "Gamma part_of Delta."}, headers=ws)
    names = lambda h: {n["content"] for n in client.get("/graph", headers=h).json()["nodes"]}  # noqa: E731
    assert names(ws) == {"Gamma", "Delta"}
    assert names({}) == {"Alpha", "Beta"}
    # the same name in two workspaces is two separate entities
    client.post("/memory", json={"text": "Alpha part_of Delta."}, headers=ws)
    assert names(ws) == {"Gamma", "Delta", "Alpha"}
    assert len(db.fetch_all("select 1 as x from nodes where content = 'Alpha'")) == 2
    # ids from another workspace are invisible
    alpha_other = next(n for n in client.get("/graph", headers=ws).json()["nodes"] if n["content"] == "Alpha")
    assert client.post(f"/review/{alpha_other['id']}", json={"action": "delete"}).status_code == 404
    assert client.get("/sources").json()[0]["filename"] != "Gamma part_of Delta."
    assert client.get("/me", headers={"X-Workspace": "nope"}).status_code == 404


def test_edges_cannot_cross_workspaces(pg):
    a = memory.insert_resolved_node("A", "concept")
    other = db.fetch_one("insert into workspaces (name, slug) values ('O', 'o') returning id")
    with context.acting_as(context.Principal(other["id"], "owner", "t")):
        b = memory.insert_resolved_node("B", "concept")
        with pytest.raises(ValueError):
            memory.insert_edge(b["id"], a["id"], "related_to")


@pytest.fixture
def app_role(pg):
    """A non-superuser login, like production should use, so row-level security applies."""
    with context.system_scope():
        db.execute("do $$ begin if not exists (select 1 from pg_roles where rolname = 'engram_app') then "
                   "create role engram_app login nosuperuser nobypassrls password 'engram_app'; end if; end $$")
        db.execute("grant select, insert, update, delete on all tables in schema public to engram_app")
    return make_conninfo(TEST_DATABASE_URL, user="engram_app", password="engram_app")


def test_row_level_security_blocks_other_workspaces(pg, app_role):
    memory.insert_resolved_node("Mine", "concept")
    other = db.fetch_one("insert into workspaces (name, slug) values ('O', 'o') returning id")
    with context.acting_as(context.Principal(other["id"], "owner", "t")):
        memory.insert_resolved_node("Theirs", "concept")
    default = auth.default_workspace_id()
    with psycopg.connect(app_role) as conn:
        def visible(ws: str | None) -> set[str]:
            with conn.transaction():
                conn.execute("select set_config('app.workspace_id', %s, true)", (ws or "",))
                return {r[0] for r in conn.execute("select content from nodes").fetchall()}

        assert visible(default) == {"Mine"}
        assert visible(other["id"]) == {"Theirs"}
        assert visible(None) == set()  # no workspace set: nothing at all
        with pytest.raises(psycopg.errors.InsufficientPrivilege):  # can't write into another workspace
            with conn.transaction():
                conn.execute("select set_config('app.workspace_id', %s, true)", (default,))
                conn.execute("insert into nodes (content, workspace_id) values ('x', %s)", (other["id"],))
