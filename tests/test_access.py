"""
Per-workspace API keys, scopes and member roles (backend/access.py and the
access-control middleware), on SQLite and, with ENGRAM_TEST_DATABASE_URL,
on PostgreSQL.
"""

from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from backend import access, db
from backend.main import app
from tests.test_memory import m  # noqa: F401  (fixture)


@pytest.fixture
def client(m, monkeypatch):  # noqa: F811
    monkeypatch.delenv("ENGRAM_API_KEY", raising=False)
    return TestClient(app)


@pytest.fixture
def team(m):  # noqa: F811
    """A second workspace with a read key, a read+write key and an admin key."""
    ws = m.create_workspace("Team")["id"]
    with db.use_workspace(ws):
        keys = {s: access.create_api_key(s, s.split("+"))["key"] for s in ("read", "read+write", "read+write+admin")}
    return ws, keys


def _h(key):
    return {"X-API-Key": key}


# ---------------------------------------------------------------------------
# Keys
# ---------------------------------------------------------------------------


def test_key_is_shown_once_and_stored_hashed(m):  # noqa: F811
    created = access.create_api_key("ci", ["read", "write"])
    assert created["key"].startswith(f"egk_{created['prefix']}_")
    assert created["scopes"] == ["read", "write"]
    listed = access.list_api_keys()
    assert [k["id"] for k in listed] == [created["id"]]
    assert "key" not in listed[0] and "key_hash" not in listed[0]
    with db.transaction(admin=True) as tx:
        stored = tx.one("SELECT key_hash FROM api_keys")["key_hash"]
    assert created["key"] not in stored and len(stored) == 64


def test_key_authenticates_to_its_workspace(team):
    ws, keys = team
    p = access.authenticate(keys["read+write"])
    assert (p.workspace_id, sorted(p.scopes)) == (ws, ["read", "write"])
    assert p.actor.startswith("api-key:")


def test_unknown_revoked_and_malformed_keys_fail(m, team):  # noqa: F811
    ws, keys = team
    assert access.authenticate("egk_nope_nope") is None
    assert access.authenticate("something else") is None
    with db.use_workspace(ws):
        key_id = next(k["id"] for k in access.list_api_keys() if k["name"] == "read")
        assert access.revoke_api_key(key_id) is True
        assert access.revoke_api_key(key_id) is False
    assert access.authenticate(keys["read"]) is None


def test_keys_are_listed_and_revoked_per_workspace(m, team):  # noqa: F811
    ws, _keys = team
    assert access.list_api_keys() == []  # default workspace has none
    with db.use_workspace(ws):
        some_id = access.list_api_keys()[0]["id"]
    assert access.revoke_api_key(some_id) is False


def test_scopes_are_validated(m):  # noqa: F811
    for bad in ([], ["root"], ["read", "everything"]):
        with pytest.raises(ValueError):
            access.create_api_key("x", bad)
    with pytest.raises(ValueError):
        access.create_api_key(" ", ["read"])
    assert access.create_api_key("x", "write,read")["scopes"] == ["read", "write"]


def test_key_creation_and_revocation_are_audited(m):  # noqa: F811
    created = access.create_api_key("ci", ["read"])
    access.revoke_api_key(created["id"])
    entries = m.get_audit_log(entity_id=created["id"])
    assert [e["action"] for e in entries] == ["delete", "create"]
    assert all("key_hash" not in (e["after"] or {}) for e in entries)


# ---------------------------------------------------------------------------
# The middleware
# ---------------------------------------------------------------------------


def test_local_use_without_keys(client):
    assert client.get("/graph").status_code == 200
    assert client.get("/workspace").json()["actor"] == "local"


def test_legacy_key_required_once_set(client, monkeypatch):
    monkeypatch.setenv("ENGRAM_API_KEY", "legacy-secret")
    assert client.get("/graph").status_code == 401
    assert client.get("/graph", headers=_h("wrong")).status_code == 401
    me = client.get("/workspace", headers=_h("legacy-secret")).json()
    assert (me["workspace_id"], me["scopes"]) == (db.DEFAULT_WORKSPACE_ID, ["admin", "read", "write"])
    assert client.get("/health").status_code == 200


def test_invalid_key_is_refused_even_in_local_use(client):
    assert client.get("/graph", headers=_h("egk_bad_key")).status_code == 401


def test_scopes_gate_routes(client, team):
    _ws, keys = team
    read, write, admin = keys["read"], keys["read+write"], keys["read+write+admin"]
    assert client.get("/graph", headers=_h(read)).status_code == 200
    assert client.get("/audit", headers=_h(read)).status_code == 200
    assert client.post("/memory", json={"text": "x"}, headers=_h(read)).status_code == 403
    assert client.post("/review/00000000-0000-0000-0000-000000000000", json={"action": "keep"},
                       headers=_h(read)).status_code == 403
    assert client.post("/review/00000000-0000-0000-0000-000000000000", json={"action": "keep"},
                       headers=_h(write)).status_code == 404  # allowed; the node just doesn't exist
    assert client.get("/workspace/keys", headers=_h(write)).status_code == 403
    assert client.get("/workspace/keys", headers=_h(admin)).status_code == 200


def test_requests_see_only_their_keys_workspace(m, client, team):  # noqa: F811
    ws, keys = team
    m.upsert_node("Default-only", "concept")
    with db.use_workspace(ws):
        m.upsert_node("Team-only", "concept")
    names = [n["content"] for n in client.get("/graph", headers=_h(keys["read"])).json()["nodes"]]
    assert names == ["Team-only"]
    names = [n["content"] for n in client.get("/graph").json()["nodes"]]
    assert names == ["Default-only"]


def test_writes_land_in_the_keys_workspace_and_are_attributed(m, client, team):  # noqa: F811
    ws, keys = team
    with patch("backend.main.ai") as ai, patch("backend.main.resolve_entity"):
        ai.extract_entities.return_value = {"entities": ["Ada"], "entity_types": {"Ada": "person"},
                                            "relationships": []}
        ai.extract_embedding.side_effect = RuntimeError("no embeddings in tests")
        assert client.post("/memory", json={"text": "Ada"}, headers=_h(keys["read+write"])).status_code == 200
    assert m.get_all_nodes() == []
    with db.use_workspace(ws):
        assert [n["content"] for n in m.get_all_nodes()] == ["Ada"]
        assert m.get_audit_log()[0]["actor"].startswith("api-key:")


def test_admin_key_manages_keys_without_escalating(client, team):
    _ws, keys = team
    admin = keys["read+write+admin"]
    created = client.post("/workspace/keys", json={"name": "bot", "scopes": ["read"]}, headers=_h(admin))
    assert created.status_code == 201 and created.json()["key"].startswith("egk_")
    assert client.get("/graph", headers=_h(created.json()["key"])).status_code == 200
    listed = client.get("/workspace/keys", headers=_h(admin)).json()["keys"]
    assert "bot" in [k["name"] for k in listed] and all("key" not in k for k in listed)
    assert client.delete(f"/workspace/keys/{created.json()['id']}", headers=_h(admin)).status_code == 200
    assert client.get("/graph", headers=_h(created.json()["key"])).status_code == 401
    assert client.delete(f"/workspace/keys/{created.json()['id']}", headers=_h(admin)).status_code == 404


def test_key_cannot_grant_scopes_it_lacks(client, m):  # noqa: F811
    limited = access.create_api_key("limited admin", ["read", "admin"])["key"]
    res = client.post("/workspace/keys", json={"name": "x", "scopes": ["write"]}, headers=_h(limited))
    assert res.status_code == 403


def test_database_down_is_503(client, monkeypatch):
    monkeypatch.setattr(access, "authenticate", lambda *_a, **_k: (_ for _ in ()).throw(db.DatabaseError("down")))
    assert client.get("/graph").status_code == 503


# ---------------------------------------------------------------------------
# Members and roles
# ---------------------------------------------------------------------------


def test_member_roles_and_owner_rules(m):  # noqa: F811
    owner = access.set_member("Owner@Example.com", "owner")
    assert owner["email"] == "owner@example.com" and owner["role"] == "owner"
    editor = access.set_member("ed@example.com", "editor")
    assert access.get_role(editor["user_id"]) == "editor"
    access.set_member("ed@example.com", "viewer")
    assert access.get_role(editor["user_id"]) == "viewer"
    assert [x["email"] for x in access.list_members()] == ["owner@example.com", "ed@example.com"]

    with pytest.raises(PermissionError):
        access.set_member("ed@example.com", "owner", by_role="admin")
    with pytest.raises(PermissionError):
        access.set_member("owner@example.com", "viewer", by_role="admin")
    with pytest.raises(PermissionError):
        access.remove_member(owner["user_id"], by_role="admin")
    with pytest.raises(ValueError, match="at least one owner"):
        access.set_member("owner@example.com", "admin")
    with pytest.raises(ValueError, match="at least one owner"):
        access.remove_member(owner["user_id"])
    with pytest.raises(ValueError):
        access.set_member("not-an-email", "viewer")
    with pytest.raises(ValueError):
        access.set_member("x@example.com", "superuser")

    assert access.remove_member(editor["user_id"]) is True
    assert access.remove_member(editor["user_id"]) is False
    actions = [e["action"] for e in m.get_audit_log() if e["entity_type"] == "membership"]
    assert actions == ["delete", "update", "create", "create"]


def test_roles_map_to_scopes():
    assert access.ROLE_SCOPES["viewer"] == {"read"}
    assert access.ROLE_SCOPES["editor"] == {"read", "write"}
    assert access.ROLE_SCOPES["admin"] == access.ROLE_SCOPES["owner"] == {"read", "write", "admin"}


def test_memberships_are_per_workspace(m):  # noqa: F811
    access.set_member("a@example.com", "owner")
    ws = m.create_workspace("Other")["id"]
    with db.use_workspace(ws):
        assert access.list_members() == []
        access.set_member("a@example.com", "viewer")
    assert access.list_members()[0]["role"] == "owner"


def test_members_routes(client):
    res = client.post("/workspace/members", json={"email": "z@example.com", "role": "owner"})
    assert res.status_code == 200
    uid = res.json()["user_id"]
    assert client.get("/workspace/members").json()["members"][0]["email"] == "z@example.com"
    assert client.delete(f"/workspace/members/{uid}").status_code == 422  # last owner
    assert client.post("/workspace/members", json={"email": "z@example.com", "role": "god"}).status_code == 422


def test_admin_cli(m, capsys):  # noqa: F811
    from backend import admin

    assert admin.main(["create-workspace", "Sales"]) == 0
    ws = capsys.readouterr().out.strip()
    assert admin.main(["create-key", ws, "bot", "--scopes", "read,write"]) == 0
    key = capsys.readouterr().out.strip().splitlines()[-1]
    p = access.authenticate(key)
    assert p.workspace_id == ws and p.scopes == {"read", "write"}
    assert admin.main(["keys", ws]) == 0
    assert "active" in capsys.readouterr().out
    assert admin.main(["set-member", "default", "a@example.com", "owner"]) == 0
    assert admin.main(["create-key", ws, "bad", "--scopes", "root"]) == 2
    assert admin.main(["workspaces"]) == 0
    assert "Sales" in capsys.readouterr().out
    with db.use_workspace(ws):
        assert m.get_audit_log()[0]["actor"] == "admin-cli"
