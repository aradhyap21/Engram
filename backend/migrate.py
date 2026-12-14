"""
Engram — database migrations.

Migrations are plain SQL files in backend/migrations/, applied in name order
(0001_…, 0002_…) and recorded in the schema_migrations table, so each runs
exactly once per database. Every file runs in its own transaction, and a
Postgres advisory lock stops two app instances migrating at the same time.

The app applies pending migrations when it starts (set ENGRAM_AUTO_MIGRATE=0
to turn that off). To run them by hand:

    python -m backend.migrate            # apply pending migrations
    python -m backend.migrate --status   # list applied and pending
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from . import db

logger = logging.getLogger("engram.migrate")

MIGRATIONS_DIR = Path(__file__).resolve().parent / "migrations"
_LOCK_ID = 7_301_955_120  # arbitrary, constant: identifies Engram's migration lock


def migration_files() -> list[Path]:
    return sorted(MIGRATIONS_DIR.glob("[0-9][0-9][0-9][0-9]_*.sql"))


def _ensure_table(conn) -> None:
    conn.execute(
        "create table if not exists schema_migrations ("
        " version text primary key,"
        " applied_at timestamptz not null default now())"
    )


def applied_versions() -> set[str]:
    with db.connection() as conn:
        _ensure_table(conn)
        return {r["version"] for r in conn.execute("select version from schema_migrations").fetchall()}


def pending() -> list[Path]:
    done = applied_versions()
    return [f for f in migration_files() if f.stem not in done]


def migrate() -> list[str]:
    """Apply every pending migration; return the versions applied."""
    applied: list[str] = []
    with db.connection() as conn:
        # Migrations may touch every workspace's rows, so row-level security is
        # bypassed for this session (and reset in the finally block).
        conn.execute("select set_config('app.rls_bypass', 'on', false)")
        conn.execute("select pg_advisory_lock(%s)", (_LOCK_ID,))
        try:
            _ensure_table(conn)
            conn.commit()
            done = {r["version"] for r in conn.execute("select version from schema_migrations").fetchall()}
            for path in migration_files():
                if path.stem in done:
                    continue
                logger.info("Applying migration %s", path.name)
                with conn.transaction():
                    conn.execute(path.read_text(encoding="utf-8"))
                    conn.execute("insert into schema_migrations (version) values (%s)", (path.stem,))
                applied.append(path.stem)
        finally:
            conn.execute("select pg_advisory_unlock(%s)", (_LOCK_ID,))
            conn.execute("select set_config('app.rls_bypass', 'off', false)")
            conn.commit()
    return applied


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply Engram's database migrations.")
    parser.add_argument("--status", action="store_true", help="list applied and pending migrations")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        if args.status:
            done = applied_versions()
            for f in migration_files():
                print(f"{'applied' if f.stem in done else 'pending'}  {f.name}")
            return
        applied = migrate()
        print(f"Applied {len(applied)} migration(s): {', '.join(applied)}" if applied else "Database is up to date.")
    finally:
        db.close_pool()


if __name__ == "__main__":
    main()
