"""
Engram — database connection.

One small layer over two databases:

* **PostgreSQL** (production, e.g. Supabase) when ``DATABASE_URL`` is set:
  ``postgresql://user:password@host:5432/dbname``. Connections come from a
  pool, and every unit of work runs in one transaction.
* **SQLite** (local development) otherwise: a file at ``ENGRAM_SQLITE_PATH``
  (default ``backend/memorymesh.db``), created and upgraded on first use.

Tables are created by the migrations in ``backend/migrations`` (see
``backend/migrate.py``).

Every transaction belongs to one workspace (tenant): the one set with
:func:`use_workspace` for the current request, or the default workspace. On
Postgres the transaction runs as the ``engram_app`` role with
``engram.workspace_id`` set, so row-level security hides other workspaces'
rows whatever the SQL says. SQLite has no RLS; ``backend/memory.py`` filters
by workspace in every query (it does on Postgres too).

SQL is written once with ``?`` placeholders; they become ``%s`` on Postgres.
Rows come back as plain dicts with JSON-friendly values: ids and timestamps
as strings, JSON columns as Python lists, booleans as ``bool``.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import date, datetime
from typing import Any

#: Columns stored as JSON (jsonb on Postgres, TEXT on SQLite).
JSON_COLUMNS = frozenset({"aliases", "embedding", "before", "after", "scopes", "payload", "progress", "result"})
#: Columns stored as booleans (boolean on Postgres, INTEGER on SQLite).
BOOL_COLUMNS = frozenset({"pending_review"})

_DEFAULT_SQLITE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "memorymesh.db")



#: Workspace every existing row was moved into by migration 0003.
DEFAULT_WORKSPACE_ID = "00000000-0000-0000-0000-000000000001"
#: Role that request transactions run as on Postgres (created by migration 0003).
APP_ROLE = "engram_app"

_workspace: ContextVar[str] = ContextVar("engram_workspace", default=DEFAULT_WORKSPACE_ID)
_actor: ContextVar[str] = ContextVar("engram_actor", default="system")
#: Collections the current request may read: None = every collection.
_collections: ContextVar[tuple[str, ...] | None] = ContextVar("engram_collections", default=None)
#: Collection that facts stored now go into: None = the whole workspace.
_target_collection: ContextVar[str | None] = ContextVar("engram_target_collection", default=None)


def current_collections() -> tuple[str, ...] | None:
    """Ids of the collections the current request may read, or None for all of them."""
    return _collections.get()


@contextmanager
def use_collections(collection_ids) -> Iterator[tuple[str, ...] | None]:
    """Limit reads inside this block to facts in *collection_ids* (None = every collection)."""
    value = None if collection_ids is None else tuple(str(uuid.UUID(str(c))) for c in collection_ids)
    token = _collections.set(value)
    try:
        yield value
    finally:
        _collections.reset(token)


def current_collection() -> str | None:
    """The collection new facts are stored in (None = workspace-wide)."""
    return _target_collection.get()


@contextmanager
def use_collection(collection_id: str | None) -> Iterator[str | None]:
    """Store every fact created inside this block in *collection_id*."""
    value = None if collection_id is None else str(uuid.UUID(str(collection_id)))
    token = _target_collection.set(value)
    try:
        yield value
    finally:
        _target_collection.reset(token)


def current_actor() -> str:
    """Who the audit log records for changes made now (set per request)."""
    return _actor.get()


@contextmanager
def use_actor(actor: str) -> Iterator[str]:
    """Record *actor* in the audit log for every change made inside this block."""
    token = _actor.set(str(actor)[:200] or "system")
    try:
        yield _actor.get()
    finally:
        _actor.reset(token)


def current_workspace() -> str:
    """The workspace the current request (or task) works in."""
    return _workspace.get()


@contextmanager
def use_workspace(workspace_id: str) -> Iterator[str]:
    """Scope every transaction opened inside this block to *workspace_id*."""
    try:
        workspace_id = str(uuid.UUID(str(workspace_id)))
    except ValueError as exc:
        raise ValueError(f"Not a workspace id: {workspace_id!r}") from exc
    token = _workspace.set(workspace_id)
    try:
        yield workspace_id
    finally:
        _workspace.reset(token)


class DatabaseError(RuntimeError):
    """A database call failed (connection, SQL or constraint error)."""


class IntegrityError(DatabaseError):
    """A unique or foreign-key constraint was violated."""


def database_url() -> str:
    return os.getenv("DATABASE_URL", "").strip()


def dialect() -> str:
    """``"postgres"`` when DATABASE_URL is set, else ``"sqlite"``."""
    return "postgres" if database_url() else "sqlite"


def sqlite_path() -> str:
    return os.getenv("ENGRAM_SQLITE_PATH") or _DEFAULT_SQLITE_PATH


# ---------------------------------------------------------------------------
# Value conversion
# ---------------------------------------------------------------------------


def json_param(value: Any) -> Any:
    """Wrap a Python value for a JSON column."""
    if value is None:
        return None
    if dialect() == "postgres":
        from psycopg.types.json import Jsonb  # noqa: PLC0415

        return Jsonb(value)
    return json.dumps(value)


def vector_param(value: Sequence[float] | None) -> Any:
    """Wrap an embedding for the embedding column (pgvector on Postgres, JSON on SQLite)."""
    if not value:
        return None
    return json.dumps([float(v) for v in value])


def _clean(column: str, value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, uuid.UUID):
        return str(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if column in JSON_COLUMNS and isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    if column in BOOL_COLUMNS:
        return bool(value)
    return value


def _row(columns: Sequence[str], values: Sequence[Any]) -> dict:
    return {c: _clean(c, v) for c, v in zip(columns, values)}


# ---------------------------------------------------------------------------
# Connections
# ---------------------------------------------------------------------------


class Tx:
    """One open transaction. ``query`` returns rows; ``execute`` returns the row count."""

    def __init__(self, conn: Any, is_pg: bool, workspace_id: str | None = None) -> None:
        self._conn = conn
        self._pg = is_pg
        #: The workspace this transaction is scoped to (None for admin work).
        self.workspace_id = workspace_id

    def _sql(self, sql: str) -> str:
        return sql.replace("?", "%s") if self._pg else sql

    def query(self, sql: str, params: Sequence[Any] = ()) -> list[dict]:
        cur = self._conn.execute(self._sql(sql), tuple(params))
        if cur.description is None:
            return []
        cols = [d[0] for d in cur.description]
        return [_row(cols, r) for r in cur.fetchall()]

    def one(self, sql: str, params: Sequence[Any] = ()) -> dict | None:
        rows = self.query(sql, params)
        return rows[0] if rows else None

    def execute(self, sql: str, params: Sequence[Any] = ()) -> int:
        cur = self._conn.execute(self._sql(sql), tuple(params))
        return cur.rowcount

    def script(self, sql: str) -> None:
        """Run several ``;``-separated statements (no parameters) in this transaction."""
        if self._pg:
            self._conn.execute(sql)
            return
        # sqlite3's executescript() commits first, so run statements one by one.
        for statement in _split_sql(sql):
            self._conn.execute(statement)


def _split_sql(sql: str) -> list[str]:
    """
    Split a migration into statements. Migrations keep ``;`` out of strings and
    comments; the only ``;`` allowed inside a statement is in a
    ``CREATE TRIGGER … BEGIN …; END`` body.
    """
    lines = [line for line in sql.splitlines() if not line.strip().startswith("--")]
    statements: list[str] = []
    current = ""
    for part in "\n".join(lines).split(";"):
        current = f"{current};{part}" if current else part
        in_trigger = current.strip().upper().startswith("CREATE TRIGGER")
        if in_trigger and not current.strip().upper().endswith("END"):
            continue
        if current.strip():
            statements.append(current.strip())
        current = ""
    if current.strip():
        statements.append(current.strip())
    return statements


_pool = None
_pool_lock = threading.Lock()
_sqlite_ready: set[str] = set()
_sqlite_setup_lock = threading.Lock()


def _get_pool():
    global _pool
    with _pool_lock:
        if _pool is None:
            from psycopg_pool import ConnectionPool  # noqa: PLC0415

            # prepare_threshold=None: no server-side prepared statements, so the
            # Supabase transaction pooler (port 6543) works as well as a direct
            # connection.
            _pool = ConnectionPool(
                database_url(),
                min_size=1,
                max_size=int(os.getenv("ENGRAM_DB_POOL_SIZE", "10")),
                kwargs={"prepare_threshold": None},
                open=True,
            )
        return _pool


def close_pool() -> None:
    """Close the Postgres pool (tests and shutdown)."""
    global _pool
    with _pool_lock:
        if _pool is not None:
            _pool.close()
            _pool = None


def _sqlite_connect() -> sqlite3.Connection:
    path = sqlite_path()
    # The busy timeout makes concurrent writers wait instead of failing with
    # "database is locked".
    conn = sqlite3.connect(path, timeout=15, isolation_level=None)
    conn.execute("PRAGMA foreign_keys=ON")
    if path not in _sqlite_ready:
        # Once per file and process: switching to WAL (which lets readers and
        # a writer work at the same time, and stays set in the file) needs an
        # exclusive lock that SQLite does not wait for, so threads opening
        # the file at once must not all try it.
        with _sqlite_setup_lock:
            if path not in _sqlite_ready:
                _sqlite_setup(conn)
                _sqlite_ready.add(path)
    return conn


def _sqlite_message(exc: sqlite3.Error) -> str:
    """SQLite's own text, plus which file and what to do when it is locked."""
    if "locked" not in str(exc):
        return str(exc)
    return (f"SQLite database {sqlite_path()} is locked: another connection held its write lock "
            "for more than 15 seconds. Stop other processes using this file, or set "
            "DATABASE_URL to use PostgreSQL for concurrent writers.")


def _sqlite_setup(conn: sqlite3.Connection) -> None:
    from . import migrate  # noqa: PLC0415  (migrate imports this module)

    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("BEGIN IMMEDIATE")
        migrate.upgrade_tx(Tx(conn, False), "sqlite")
        conn.execute("COMMIT")
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        conn.close()
        raise


@contextmanager
def transaction(*, admin: bool = False) -> Iterator[Tx]:
    """
    Run a unit of work in one transaction: committed on success, rolled back
    on any exception. Driver errors are raised as :class:`DatabaseError`
    (:class:`IntegrityError` for constraint violations).

    The transaction is scoped to :func:`current_workspace`. ``admin=True``
    (migrations, workspace management) skips the scoping and runs as the
    connecting user, which row-level security does not restrict.
    """
    workspace_id = None if admin else current_workspace()
    if dialect() == "postgres":
        import psycopg  # noqa: PLC0415

        try:
            with _get_pool().connection() as conn:
                with conn.transaction():
                    if workspace_id is not None:
                        conn.execute(f"SET LOCAL ROLE {APP_ROLE}")
                        conn.execute("SELECT set_config('engram.workspace_id', %s, true)", (workspace_id,))
                        readable = current_collections()
                        conn.execute("SELECT set_config('engram.collections', %s, true)",
                                     ("*" if readable is None else ",".join(readable),))
                    yield Tx(conn, True, workspace_id)
        except psycopg.IntegrityError as exc:
            raise IntegrityError(str(exc)) from exc
        except psycopg.Error as exc:
            raise DatabaseError(str(exc)) from exc
        except Exception as exc:  # pool timeout and similar
            if type(exc).__module__.startswith("psycopg"):
                raise DatabaseError(str(exc)) from exc
            raise
        return

    try:
        conn = _sqlite_connect()
    except sqlite3.Error as exc:
        raise DatabaseError(_sqlite_message(exc)) from exc
    try:
        conn.execute("BEGIN IMMEDIATE")
        yield Tx(conn, False, workspace_id)
        conn.execute("COMMIT")
    except sqlite3.IntegrityError as exc:
        conn.execute("ROLLBACK")
        raise IntegrityError(str(exc)) from exc
    except sqlite3.Error as exc:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise DatabaseError(_sqlite_message(exc)) from exc
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()


def reset_sqlite_cache() -> None:
    """Forget which SQLite files have been migrated (tests)."""
    _sqlite_ready.clear()
