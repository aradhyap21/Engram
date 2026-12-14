"""
Engram — who is acting, in which workspace.

A Principal is set for each request (backend/auth.py) and for each background
job (backend/jobs.py). The data layer reads it to scope every query to one
workspace, and db.py passes the workspace to Postgres so row-level security
applies too. Context variables follow the request into worker threads.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Iterator

ROLES = ("viewer", "editor", "admin", "owner")  # each role can do everything the ones before it can


@dataclass(frozen=True)
class Principal:
    workspace_id: str
    role: str                 # one of ROLES
    actor: str                # what the audit log records: "user:<email>", "api-key:<name>", "local", "system"
    user_id: str | None = None
    api_key_id: str | None = None

    def can(self, role: str) -> bool:
        return ROLES.index(self.role) >= ROLES.index(role)


_principal: ContextVar[Principal | None] = ContextVar("engram_principal", default=None)
_bypass_rls: ContextVar[bool] = ContextVar("engram_bypass_rls", default=False)


def current() -> Principal | None:
    return _principal.get()


def require() -> Principal:
    p = _principal.get()
    if p is None:
        raise RuntimeError("No workspace selected for this operation.")
    return p


def workspace_id() -> str:
    return require().workspace_id


def actor() -> str:
    p = _principal.get()
    return p.actor if p else "system"


def set_principal(p: Principal | None):
    return _principal.set(p)


@contextmanager
def acting_as(p: Principal) -> Iterator[Principal]:
    token = _principal.set(p)
    try:
        yield p
    finally:
        _principal.reset(token)


def bypassing_rls() -> bool:
    return _bypass_rls.get()


@contextmanager
def system_scope() -> Iterator[None]:
    """For work that spans workspaces (claiming jobs, retention): row-level security is bypassed."""
    token = _bypass_rls.set(True)
    try:
        yield
    finally:
        _bypass_rls.reset(token)


# The source (document or text) that facts being written now came from, so
# they can be forgotten with it later.
_source: ContextVar[str | None] = ContextVar("engram_source", default=None)


def source_id() -> str | None:
    return _source.get()


@contextmanager
def from_source(source: str | None) -> Iterator[None]:
    token = _source.set(source)
    try:
        yield
    finally:
        _source.reset(token)
