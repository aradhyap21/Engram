"""
Engram — versioned database migrations.

Schema changes ship as numbered SQL files in ``backend/migrations/postgres``
and ``backend/migrations/sqlite`` (``0001_baseline.sql``, ``0002_….sql``).
Applied versions are recorded in the ``schema_migrations`` table, and pending
ones are applied in order, all in one transaction: either every pending
migration lands or none does.

On Postgres, a transaction-level advisory lock makes concurrent runs (two
app instances starting at once) wait for each other instead of racing.

    python -m backend.migrate            # apply pending migrations
    python -m backend.migrate --status   # list applied and pending versions

The API runs ``upgrade()`` at startup unless ``ENGRAM_AUTO_MIGRATE=0``; the
local SQLite file is upgraded whenever it is opened.

Rules for new migrations: never edit or renumber one that has shipped; add a
new file with the next number for both databases.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from . import db

MIGRATIONS_DIR = Path(__file__).resolve().parent / "migrations"
_NAME = re.compile(r"^(\d{4})_[a-z0-9_]+\.sql$")
#: Arbitrary constant: the advisory-lock key reserved for migrations.
_LOCK_KEY = 7_311_904_221


@dataclass(frozen=True)
class Migration:
    version: str
    name: str
    path: Path

    @property
    def sql(self) -> str:
        return self.path.read_text(encoding="utf-8")


def available(dialect: str | None = None) -> list[Migration]:
    """Every migration for *dialect* (default: the configured database), in order."""
    folder = MIGRATIONS_DIR / (dialect or db.dialect())
    found = []
    for path in sorted(folder.glob("*.sql")):
        match = _NAME.match(path.name)
        if not match:
            raise RuntimeError(f"Migration file name must look like 0001_name.sql: {path.name}")
        found.append(Migration(match.group(1), path.stem, path))
    versions = [m.version for m in found]
    if len(set(versions)) != len(versions):
        raise RuntimeError(f"Two migrations share a number in {folder}")
    return found


def _ensure_table(tx: db.Tx) -> None:
    tx.execute(
        "CREATE TABLE IF NOT EXISTS schema_migrations ("
        "version TEXT PRIMARY KEY, name TEXT NOT NULL, applied_at TEXT NOT NULL)"
    )


def _applied(tx: db.Tx) -> set[str]:
    return {r["version"] for r in tx.query("SELECT version FROM schema_migrations")}


def upgrade_tx(tx: db.Tx, dialect: str) -> list[str]:
    """Apply pending migrations inside an open transaction; return their names."""
    if dialect == "postgres":
        tx.execute("SELECT pg_advisory_xact_lock(?)", (_LOCK_KEY,))
    _ensure_table(tx)
    done = _applied(tx)
    names = []
    for migration in available(dialect):
        if migration.version in done:
            continue
        tx.script(migration.sql)
        tx.execute(
            "INSERT INTO schema_migrations (version, name, applied_at) VALUES (?, ?, ?)",
            (migration.version, migration.name, datetime.now(timezone.utc).isoformat()),
        )
        names.append(migration.name)
    return names


def upgrade() -> list[str]:
    """Apply every pending migration to the configured database; return their names."""
    with db.transaction(admin=True) as tx:
        return upgrade_tx(tx, db.dialect())


def status() -> list[tuple[str, bool]]:
    """``(name, applied)`` for every migration of the configured database."""
    with db.transaction(admin=True) as tx:
        _ensure_table(tx)
        done = _applied(tx)
    return [(m.name, m.version in done) for m in available()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m backend.migrate", description=__doc__.split("\n\n")[0])
    parser.add_argument("--status", action="store_true", help="list migrations instead of applying them")
    args = parser.parse_args(argv)
    target = "PostgreSQL (DATABASE_URL)" if db.dialect() == "postgres" else f"SQLite ({db.sqlite_path()})"
    if args.status:
        for name, applied in status():
            print(f"{'applied' if applied else 'pending'}  {name}")
        return 0
    applied = upgrade()
    print(f"{target}: " + (f"applied {', '.join(applied)}" if applied else "up to date"))
    return 0


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()
    sys.exit(main())
