"""
Engram — Postgres connection pool and query helpers.

All database access goes through here. Configure it with one setting:

    DATABASE_URL   postgresql://user:password@host:5432/dbname
                   (for Supabase, use the project's "Session pooler"
                   connection string; append ?sslmode=require)

Optional:

    ENGRAM_DB_POOL_SIZE   maximum connections in the pool (default 10)

The pool opens lazily on first use, so importing the app never needs a
database. Rows come back as plain dicts with UUIDs as strings and
timestamps as ISO-8601 strings, which is what the rest of the code expects.
Database failures are re-raised as RuntimeError, which the API reports as
503 "Database error".
"""

from __future__ import annotations

import os
import threading
import uuid
from contextlib import contextmanager
from datetime import date, datetime
from typing import Any, Iterator

import psycopg
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

_pool: ConnectionPool | None = None
_pool_url: str | None = None
_lock = threading.Lock()


def database_url() -> str:
    url = os.getenv("DATABASE_URL", "").strip()
    if not url:
        raise RuntimeError(
            "DATABASE_URL is not set. Add it to your .env file "
            "(for Supabase: Project Settings → Database → Session pooler connection string)."
        )
    return url


def pool() -> ConnectionPool:
    """The process-wide pool, created on first use (and re-created if DATABASE_URL changed)."""
    global _pool, _pool_url
    url = database_url()
    with _lock:
        if _pool is None or _pool_url != url:
            if _pool is not None:
                _pool.close()
            _pool = ConnectionPool(
                url,
                min_size=1,
                max_size=int(os.getenv("ENGRAM_DB_POOL_SIZE", "10")),
                # prepare_threshold=None keeps prepared statements off, so the
                # pool also works behind PgBouncer / Supabase's transaction pooler.
                kwargs={"row_factory": dict_row, "prepare_threshold": None},
                open=True,
                name="engram",
            )
            _pool_url = url
        return _pool


def close_pool() -> None:
    global _pool, _pool_url
    with _lock:
        if _pool is not None:
            _pool.close()
        _pool, _pool_url = None, None


def _plain(value: Any) -> Any:
    if isinstance(value, uuid.UUID):
        return str(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    return value


def _row(row: dict | None) -> dict | None:
    return None if row is None else {k: _plain(v) for k, v in row.items()}


def _scope(conn: psycopg.Connection) -> None:
    """
    Tell Postgres which workspace this transaction acts for, so the
    row-level security policies (migration 0003) apply. set_config(..., true)
    lasts only for the current transaction, which also keeps it safe behind
    transaction-mode poolers.
    """
    from . import context  # local import: context has no dependencies, db is imported early

    p = context.current()
    conn.execute(
        "select set_config('app.workspace_id', %s, true), set_config('app.rls_bypass', %s, true)",
        (p.workspace_id if p else "", "on" if context.bypassing_rls() else "off"),
    )


@contextmanager
def connection() -> Iterator[psycopg.Connection]:
    """
    A pooled connection in one transaction (scoped to the current workspace);
    commits on success, rolls back on error.
    """
    try:
        with pool().connection() as conn:
            _scope(conn)
            yield conn
    except psycopg.Error as exc:
        raise RuntimeError(f"Database error: {exc}") from exc


@contextmanager
def transaction() -> Iterator[psycopg.Connection]:
    """Run several statements atomically: all of them commit, or none do."""
    with connection() as conn:
        with conn.transaction():
            yield conn


def fetch_all(sql: str, params: dict | tuple | None = None, conn: psycopg.Connection | None = None) -> list[dict]:
    if conn is not None:
        return [_row(r) for r in conn.execute(sql, params).fetchall()]
    with connection() as c:
        return [_row(r) for r in c.execute(sql, params).fetchall()]


def fetch_one(sql: str, params: dict | tuple | None = None, conn: psycopg.Connection | None = None) -> dict | None:
    if conn is not None:
        return _row(conn.execute(sql, params).fetchone())
    with connection() as c:
        return _row(c.execute(sql, params).fetchone())


def execute(sql: str, params: dict | tuple | None = None, conn: psycopg.Connection | None = None) -> int:
    """Run a statement and return the number of rows it affected."""
    if conn is not None:
        return conn.execute(sql, params).rowcount
    with connection() as c:
        return c.execute(sql, params).rowcount


def is_uuid(value: object) -> bool:
    try:
        uuid.UUID(str(value))
        return True
    except (ValueError, TypeError):
        return False


def vector_literal(values: list[float]) -> str:
    """pgvector's text form, '[0.1,0.2,…]', passed as a parameter and cast with ::vector."""
    return "[" + ",".join(repr(float(v)) for v in values) + "]"
