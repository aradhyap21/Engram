"""
Engram — sign-in with OpenID Connect (Google, Microsoft, Okta or any OIDC
provider) and browser sessions.

Configuration (``.env``)::

    ENGRAM_OIDC_PROVIDERS=[{"name": "google", "issuer": "https://accounts.google.com",
                            "client_id": "…", "client_secret": "…"}]
    ENGRAM_SECRET_KEY=<long random string>     # signs the sign-in state cookie
    ENGRAM_PUBLIC_URL=https://engram.example.com   # optional; else the request's own address

Register ``<public url>/auth/callback`` as the redirect URI with each
provider. Microsoft's issuer is ``https://login.microsoftonline.com/<tenant
id>/v2.0``; Okta's is ``https://<your domain>.okta.com`` (or an
authorization server under it).

Flow: ``GET /auth/login?provider=google`` redirects to the provider with a
random ``state``, ``nonce`` and PKCE challenge, kept in a short-lived signed
cookie. ``GET /auth/callback`` checks the state, exchanges the code, verifies
the ID token (signature from the provider's JWKS, issuer, audience, expiry,
nonce), finds or creates the user (by issuer + subject, or by a verified
e-mail address an admin added) and opens a session: a random token in an
HttpOnly, SameSite=Lax cookie, stored only as a hash.

A signed-in person works in one of their workspaces at a time, with the
scopes of their role there (``access.ROLE_SCOPES``).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from urllib.parse import urlencode

import httpx
import jwt

from . import access, collections_, db, memory

SESSION_COOKIE = "engram_session"
STATE_COOKIE = "engram_oidc"
SESSION_LIFETIME = timedelta(days=14)
STATE_LIFETIME_SECONDS = 600

#: Tests replace this with an httpx.MockTransport.
http_transport: httpx.BaseTransport | None = None
_discovery_cache: dict[str, tuple[float, dict]] = {}
_jwks_cache: dict[str, tuple[float, dict]] = {}
_CACHE_SECONDS = 3600


class SignInError(Exception):
    """Sign-in failed; the message is safe to show."""


@dataclass(frozen=True)
class Provider:
    name: str
    issuer: str
    client_id: str
    client_secret: str
    scopes: str = "openid email profile"


def providers() -> dict[str, Provider]:
    """Configured providers by name (ENGRAM_OIDC_PROVIDERS, a JSON list)."""
    raw = os.getenv("ENGRAM_OIDC_PROVIDERS", "").strip()
    if not raw:
        return {}
    try:
        items = json.loads(raw)
        found = {
            p["name"]: Provider(p["name"], p["issuer"].rstrip("/"), p["client_id"], p.get("client_secret", ""),
                                p.get("scopes", "openid email profile"))
            for p in items
        }
    except (json.JSONDecodeError, KeyError, TypeError, AttributeError) as exc:
        raise RuntimeError(f"ENGRAM_OIDC_PROVIDERS is not a valid JSON list of providers: {exc}") from exc
    if found and not os.getenv("ENGRAM_SECRET_KEY"):
        raise RuntimeError("ENGRAM_SECRET_KEY must be set when ENGRAM_OIDC_PROVIDERS is.")
    return found


def enabled() -> bool:
    return bool(providers())


# ---------------------------------------------------------------------------
# Provider metadata
# ---------------------------------------------------------------------------


def _client() -> httpx.Client:
    return httpx.Client(timeout=10, transport=http_transport)


def _cached(cache: dict, key: str, fetch) -> dict:
    hit = cache.get(key)
    if hit and time.time() - hit[0] < _CACHE_SECONDS:
        return hit[1]
    value = fetch()
    cache[key] = (time.time(), value)
    return value


def discovery(provider: Provider) -> dict:
    def fetch():
        with _client() as c:
            res = c.get(f"{provider.issuer}/.well-known/openid-configuration")
            res.raise_for_status()
            return res.json()

    return _cached(_discovery_cache, provider.issuer, fetch)


def _jwks(provider: Provider, refresh: bool = False) -> dict:
    uri = discovery(provider)["jwks_uri"]
    if refresh:
        _jwks_cache.pop(uri, None)

    def fetch():
        with _client() as c:
            res = c.get(uri)
            res.raise_for_status()
            return res.json()

    return _cached(_jwks_cache, uri, fetch)


# ---------------------------------------------------------------------------
# Signed state cookie
# ---------------------------------------------------------------------------


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def _sign(payload: dict) -> str:
    body = _b64(json.dumps(payload, separators=(",", ":")).encode())
    mac = hmac.new(os.environ["ENGRAM_SECRET_KEY"].encode(), body.encode(), hashlib.sha256).digest()
    return f"{body}.{_b64(mac)}"


def _unsign(value: str) -> dict | None:
    try:
        body, mac = value.split(".", 1)
        expected = hmac.new(os.environ["ENGRAM_SECRET_KEY"].encode(), body.encode(), hashlib.sha256).digest()
        if not hmac.compare_digest(_unb64(mac), expected):
            return None
        payload = json.loads(_unb64(body))
    except (ValueError, KeyError, json.JSONDecodeError):
        return None
    if payload.get("exp", 0) < time.time():
        return None
    return payload


# ---------------------------------------------------------------------------
# Sign-in
# ---------------------------------------------------------------------------


def start_login(provider_name: str, redirect_uri: str, next_path: str = "/") -> tuple[str, str]:
    """The provider URL to send the browser to, and the state cookie to set."""
    provider = providers().get(provider_name)
    if provider is None:
        raise SignInError(f"Unknown sign-in provider '{provider_name}'.")
    meta = discovery(provider)
    state, nonce, verifier = secrets.token_urlsafe(24), secrets.token_urlsafe(24), secrets.token_urlsafe(48)
    challenge = _b64(hashlib.sha256(verifier.encode()).digest())
    params = {
        "response_type": "code",
        "client_id": provider.client_id,
        "redirect_uri": redirect_uri,
        "scope": provider.scopes,
        "state": state,
        "nonce": nonce,
        "code_challenge": challenge,
        "code_challenge_method": "S256",
        "prompt": "select_account",
    }
    cookie = _sign({
        "provider": provider.name, "state": state, "nonce": nonce, "verifier": verifier,
        "next": next_path if next_path.startswith("/") and not next_path.startswith("//") else "/",
        "exp": int(time.time()) + STATE_LIFETIME_SECONDS,
    })
    return f"{meta['authorization_endpoint']}?{urlencode(params)}", cookie


def finish_login(code: str, state: str, state_cookie: str | None, redirect_uri: str) -> tuple[dict, str]:
    """
    Check the callback, verify the ID token and find the user. Returns the
    user and the path to return to. Raises SignInError.
    """
    saved = _unsign(state_cookie or "")
    if not saved or not hmac.compare_digest(saved.get("state", ""), state or ""):
        raise SignInError("The sign-in expired or did not start here. Please try again.")
    provider = providers().get(saved["provider"])
    if provider is None:
        raise SignInError("That sign-in provider is no longer configured.")
    meta = discovery(provider)
    with _client() as c:
        res = c.post(meta["token_endpoint"], data={
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": redirect_uri,
            "client_id": provider.client_id,
            "client_secret": provider.client_secret,
            "code_verifier": saved["verifier"],
        }, headers={"Accept": "application/json"})
    if res.status_code != 200:
        raise SignInError("The sign-in provider refused the sign-in code.")
    id_token = res.json().get("id_token")
    if not id_token:
        raise SignInError("The sign-in provider returned no ID token.")
    claims = verify_id_token(provider, id_token, saved["nonce"])
    return _user_for(provider, claims), saved["next"]


def verify_id_token(provider: Provider, token: str, nonce: str) -> dict:
    """Verify signature, issuer, audience, expiry and nonce; return the claims."""
    try:
        header = jwt.get_unverified_header(token)
    except jwt.PyJWTError as exc:
        raise SignInError("The ID token is malformed.") from exc
    if header.get("alg") in (None, "none") or str(header.get("alg")).startswith("HS"):
        raise SignInError("The ID token is not signed with a public key.")
    key = _signing_key(provider, header.get("kid"))
    try:
        claims = jwt.decode(
            token, key=key, algorithms=[header["alg"]], audience=provider.client_id,
            issuer=_expected_issuer(provider), leeway=60,
            options={"require": ["exp", "iat", "iss", "aud", "sub"]},
        )
    except jwt.PyJWTError as exc:
        raise SignInError(f"The ID token is not valid: {exc}") from exc
    if not hmac.compare_digest(str(claims.get("nonce", "")), nonce):
        raise SignInError("The ID token was not issued for this sign-in.")
    return claims


def _expected_issuer(provider: Provider) -> str:
    return discovery(provider).get("issuer", provider.issuer)


def _signing_key(provider: Provider, kid: str | None):
    for refresh in (False, True):  # keys rotate: refetch once if the kid is new
        for jwk in _jwks(provider, refresh=refresh).get("keys", []):
            if kid is None or jwk.get("kid") == kid:
                return jwt.PyJWK(jwk).key
    raise SignInError("The ID token was signed with an unknown key.")


def _user_for(provider: Provider, claims: dict) -> dict:
    """The user for these claims: by issuer + subject, else by a verified e-mail an admin added."""
    issuer, subject = claims["iss"], str(claims["sub"])
    email = str(claims.get("email") or "").strip().lower()
    verified = claims.get("email_verified") in (True, "true")
    name = claims.get("name")
    now = memory._now()
    with db.transaction(admin=True) as tx:
        user = tx.one("SELECT * FROM users WHERE sso_issuer = ? AND sso_subject = ?", (issuer, subject))
        if user is None and email and verified:
            user = tx.one("SELECT * FROM users WHERE email = ? AND sso_subject IS NULL", (email,))
            if user is not None:
                tx.execute("UPDATE users SET sso_issuer = ?, sso_subject = ? WHERE id = ?",
                           (issuer, subject, user["id"]))
        if user is None:
            if not (email and verified):
                raise SignInError("Your account has no verified e-mail address, so Engram cannot match it.")
            if tx.one("SELECT id FROM users WHERE email = ?", (email,)):
                raise SignInError("This e-mail address is already linked to another sign-in account.")
            user = memory._first(tx.query(
                "INSERT INTO users (id, email, name, sso_issuer, sso_subject, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?) RETURNING *",
                (memory._new_id(), email, name, issuer, subject, now),
            ), "Insert of user")
        tx.execute("UPDATE users SET last_login_at = ?, name = COALESCE(?, name) WHERE id = ?",
                   (now, name, user["id"]))
        return tx.one("SELECT * FROM users WHERE id = ?", (user["id"],))


# ---------------------------------------------------------------------------
# Sessions
# ---------------------------------------------------------------------------


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def memberships(user_id: str) -> list[dict]:
    """The workspaces a user belongs to, with their role, by name."""
    with db.transaction(admin=True) as tx:
        return tx.query(
            "SELECT w.id AS workspace_id, w.name, m.role FROM memberships m "
            "JOIN workspaces w ON w.id = m.workspace_id WHERE m.user_id = ? ORDER BY w.name",
            (user_id,),
        )


def create_session(user: dict) -> str:
    """Open a session for *user* in their first workspace; returns the cookie token."""
    token = secrets.token_urlsafe(32)
    spaces = memberships(user["id"])
    now = datetime.now(timezone.utc)
    with db.transaction(admin=True) as tx:
        tx.execute(
            "INSERT INTO sessions (id, token_hash, user_id, workspace_id, created_at, expires_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (memory._new_id(), _hash(token), user["id"], spaces[0]["workspace_id"] if spaces else None,
             now.isoformat(), (now + SESSION_LIFETIME).isoformat()),
        )
    return token


def session_for(token: str | None) -> dict | None:
    """The live session row (with the user's e-mail) for a cookie token."""
    if not token:
        return None
    with db.transaction(admin=True) as tx:
        return tx.one(
            "SELECT s.*, u.email, u.name FROM sessions s JOIN users u ON u.id = s.user_id "
            "WHERE s.token_hash = ? AND s.revoked_at IS NULL AND s.expires_at > ?",
            (_hash(token), datetime.now(timezone.utc).isoformat()),
        )


def principal_for(token: str | None) -> access.Principal | None:
    """The principal for a session cookie, in the session's workspace with the user's role there."""
    session = session_for(token)
    if session is None:
        return None
    actor = f"user:{session['email']}"
    role = access.get_role(session["user_id"], session["workspace_id"]) if session["workspace_id"] else None
    if role is None:
        # Signed in, but not (or no longer) a member here: may only see who they are.
        return access.Principal(actor, session["workspace_id"] or db.DEFAULT_WORKSPACE_ID, frozenset(), None)
    with db.use_workspace(session["workspace_id"]):
        readable = collections_.readable_for(session["user_id"], role)
    return access.Principal(actor, session["workspace_id"], access.ROLE_SCOPES[role], role, readable)


def switch_workspace(token: str, workspace_id: str) -> bool:
    session = session_for(token)
    if session is None or access.get_role(session["user_id"], workspace_id) is None:
        return False
    with db.transaction(admin=True) as tx:
        tx.execute("UPDATE sessions SET workspace_id = ? WHERE id = ?", (workspace_id, session["id"]))
    return True


def end_session(token: str | None) -> None:
    if not token:
        return
    with db.transaction(admin=True) as tx:
        tx.execute("UPDATE sessions SET revoked_at = ? WHERE token_hash = ? AND revoked_at IS NULL",
                   (memory._now(), _hash(token)))
