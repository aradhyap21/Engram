"""
Sign-in with OIDC against a fake provider (httpx.MockTransport), sessions,
and workspace roles for signed-in people. SQLite and, with
ENGRAM_TEST_DATABASE_URL, PostgreSQL.
"""

import base64
import hashlib
import json
import time
from urllib.parse import parse_qs, urlparse

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient

from backend import access, db, sso
from backend.main import app
from tests.test_memory import m  # noqa: F401  (fixture)

ISSUER = "https://idp.example.com"
CLIENT_ID = "engram-client"


class FakeIdP:
    def __init__(self):
        self.key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        self.kid = "k1"
        self.claims = {}
        self.last_token_request = None
        self.token_status = 200

    def id_token(self, nonce, **overrides):
        now = int(time.time())
        claims = {"iss": ISSUER, "aud": CLIENT_ID, "sub": "user-1", "iat": now, "exp": now + 300,
                  "nonce": nonce, "email": "Ada@Example.com", "email_verified": True, "name": "Ada",
                  **self.claims, **overrides}
        return jwt.encode(claims, self.key, algorithm="RS256", headers={"kid": self.kid})

    def handler(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/.well-known/openid-configuration":
            return httpx.Response(200, json={
                "issuer": ISSUER, "authorization_endpoint": f"{ISSUER}/authorize",
                "token_endpoint": f"{ISSUER}/token", "jwks_uri": f"{ISSUER}/jwks"})
        if request.url.path == "/jwks":
            jwk = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(self.key.public_key()))
            return httpx.Response(200, json={"keys": [{**jwk, "kid": self.kid, "alg": "RS256", "use": "sig"}]})
        if request.url.path == "/token":
            form = parse_qs(request.content.decode())
            self.last_token_request = {k: v[0] for k, v in form.items()}
            if self.token_status != 200:
                return httpx.Response(self.token_status, json={"error": "invalid_grant"})
            return httpx.Response(200, json={"id_token": self.id_token(self.pending_nonce), "access_token": "x"})
        return httpx.Response(404)


@pytest.fixture
def idp(m, monkeypatch):  # noqa: F811
    fake = FakeIdP()
    monkeypatch.setenv("ENGRAM_OIDC_PROVIDERS", json.dumps(
        [{"name": "test", "issuer": ISSUER, "client_id": CLIENT_ID, "client_secret": "s3cret"}]))
    monkeypatch.setenv("ENGRAM_SECRET_KEY", "test-secret-key")
    monkeypatch.delenv("ENGRAM_API_KEY", raising=False)
    monkeypatch.setattr(sso, "http_transport", httpx.MockTransport(fake.handler))
    sso._discovery_cache.clear()
    sso._jwks_cache.clear()
    return fake


@pytest.fixture
def client(idp):
    return TestClient(app, follow_redirects=False)


def sign_in(client, idp, next_path="/"):
    res = client.get("/auth/login", params={"provider": "test", "next": next_path})
    assert res.status_code == 302
    params = {k: v[0] for k, v in parse_qs(urlparse(res.headers["location"]).query).items()}
    idp.pending_nonce = params["nonce"]
    idp.pending_challenge = params["code_challenge"]
    return client.get("/auth/callback", params={"code": "the-code", "state": params["state"]})


def test_login_redirects_with_state_nonce_and_pkce(client, idp):
    res = client.get("/auth/login", params={"provider": "test"})
    url = urlparse(res.headers["location"])
    params = {k: v[0] for k, v in parse_qs(url.query).items()}
    assert f"{url.scheme}://{url.netloc}{url.path}" == f"{ISSUER}/authorize"
    assert params["client_id"] == CLIENT_ID and params["code_challenge_method"] == "S256"
    assert params["redirect_uri"] == "http://testserver/auth/callback"
    assert {"state", "nonce", "code_challenge"} <= set(params)
    assert "httponly" in res.headers["set-cookie"].lower()
    assert client.get("/auth/login", params={"provider": "nope"}).status_code == 404


def test_full_sign_in_creates_a_session_for_a_member(client, idp):
    access.set_member("ada@example.com", "editor")
    res = sign_in(client, idp, next_path="/#ask")
    assert res.status_code == 302 and res.headers["location"] == "/#ask"
    verifier = idp.last_token_request["code_verifier"]
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
    assert challenge == idp.pending_challenge
    me = client.get("/auth/me").json()
    assert (me["email"], me["role"], me["workspace_id"]) == ("ada@example.com", "editor", db.DEFAULT_WORKSPACE_ID)
    # The session works on data routes, with the role's permissions.
    assert client.get("/graph").status_code == 200
    assert client.get("/workspace").json()["actor"] == "user:ada@example.com"
    assert client.get("/workspace/keys").status_code == 403  # editors don't manage keys


def test_without_a_session_or_key_requests_are_refused_once_sign_in_is_on(client):
    assert client.get("/graph").status_code == 401
    assert client.get("/auth/me").status_code == 401
    assert client.get("/auth/providers").json() == {"providers": ["test"]}


def test_signed_in_non_member_sees_nothing(client, idp):
    sign_in(client, idp)
    assert client.get("/auth/me").json()["workspaces"] == []
    res = client.get("/graph")
    assert res.status_code == 403 and "not a member" in res.json()["error"]


def test_switching_workspaces(client, idp, m):  # noqa: F811
    access.set_member("ada@example.com", "viewer")
    team = m.create_workspace("Team")["id"]
    with db.use_workspace(team):
        access.set_member("ada@example.com", "admin")
        m.upsert_node("Team fact", "concept")
    sign_in(client, idp)
    assert client.get("/graph").json()["nodes"] == []
    assert client.post("/auth/workspace", json={"workspace_id": team}).status_code == 200
    assert [n["content"] for n in client.get("/graph").json()["nodes"]] == ["Team fact"]
    assert client.get("/workspace/keys").status_code == 200  # admin there
    other = m.create_workspace("Not mine")["id"]
    assert client.post("/auth/workspace", json={"workspace_id": other}).status_code == 403


def test_logout_ends_the_session(client, idp):
    access.set_member("ada@example.com", "viewer")
    sign_in(client, idp)
    token = client.cookies.get(sso.SESSION_COOKIE)
    assert client.post("/auth/logout").status_code == 200
    assert sso.session_for(token) is None
    client.cookies.set(sso.SESSION_COOKIE, token)  # replaying the old cookie
    assert client.get("/graph").status_code == 401


def test_session_token_is_stored_hashed(client, idp):
    access.set_member("ada@example.com", "viewer")
    sign_in(client, idp)
    token = client.cookies.get(sso.SESSION_COOKIE)
    with db.transaction(admin=True) as tx:
        stored = tx.one("SELECT token_hash FROM sessions")["token_hash"]
    assert token not in stored and stored == hashlib.sha256(token.encode()).hexdigest()


@pytest.mark.parametrize("problem", ["state", "nonce", "audience", "issuer", "expired", "signature", "unverified"])
def test_bad_callbacks_are_refused(client, idp, problem):
    res = client.get("/auth/login", params={"provider": "test"})
    params = {k: v[0] for k, v in parse_qs(urlparse(res.headers["location"]).query).items()}
    idp.pending_nonce = params["nonce"]
    state = params["state"]
    if problem == "state":
        state = "forged"
    elif problem == "nonce":
        idp.pending_nonce = "another"
    elif problem == "audience":
        idp.claims = {"aud": "someone-else"}
    elif problem == "issuer":
        idp.claims = {"iss": "https://evil.example.com"}
    elif problem == "expired":
        idp.claims = {"exp": int(time.time()) - 3600, "iat": int(time.time()) - 7200}
    elif problem == "signature":
        idp.key = rsa.generate_private_key(public_exponent=65537, key_size=2048)  # not the published key
        sso._jwks_cache.clear()
        published = FakeIdP()
        original = idp.handler

        def handler(request):
            if request.url.path == "/jwks":
                return published.handler(request)
            return original(request)

        sso.http_transport = httpx.MockTransport(handler)
    elif problem == "unverified":
        idp.claims = {"email_verified": False}
    res = client.get("/auth/callback", params={"code": "c", "state": state})
    assert res.status_code == 302 and res.headers["location"].startswith("/?signin_error=")
    assert sso.SESSION_COOKIE not in client.cookies


def test_admin_added_email_is_linked_once(client, idp):
    access.set_member("ada@example.com", "viewer")
    sign_in(client, idp)
    with db.transaction(admin=True) as tx:
        users = tx.query("SELECT email, sso_subject FROM users")
    assert users == [{"email": "ada@example.com", "sso_subject": "user-1"}]
    # Another account claiming the same address cannot take it over.
    idp.claims = {"sub": "user-2"}
    client.cookies.clear()
    res = sign_in(client, idp)
    assert "already+linked" in res.headers["location"]


def test_api_keys_still_work_with_sign_in_on(client, idp):
    key = access.create_api_key("bot", ["read"])["key"]
    assert client.get("/graph", headers={"X-API-Key": key}).status_code == 200


def test_misconfiguration_is_reported(monkeypatch):
    monkeypatch.setenv("ENGRAM_OIDC_PROVIDERS", "not json")
    with pytest.raises(RuntimeError):
        sso.providers()
    monkeypatch.setenv("ENGRAM_OIDC_PROVIDERS", json.dumps([{"name": "x", "issuer": ISSUER, "client_id": "c"}]))
    monkeypatch.delenv("ENGRAM_SECRET_KEY", raising=False)
    with pytest.raises(RuntimeError, match="ENGRAM_SECRET_KEY"):
        sso.providers()
