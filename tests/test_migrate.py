"""
backend/migrate.py on SQLite and, when ENGRAM_TEST_DATABASE_URL is set, on
PostgreSQL (see tests/test_memory.py).
"""

import threading

import pytest

from backend import db, migrate
from tests.test_memory import PG_URL, reset_postgres

OLD_SCHEMA_SQL = """
create table public.nodes (
    id uuid default gen_random_uuid() primary key,
    content text not null,
    entity_type text,
    canonical_name text,
    aliases jsonb default '[]'::jsonb,
    embedding jsonb,
    pending_review boolean default false,
    source_mention text,
    model_used text,
    decided_at timestamp with time zone,
    strength float default 1.0,
    access_count int default 0,
    created_at timestamp with time zone default timezone('utc'::text, now())
);
create table public.edges (
    id uuid default gen_random_uuid() primary key,
    from_id uuid references public.nodes(id),
    to_id uuid references public.nodes(id),
    relationship text,
    fact_text text,
    valid_at timestamp with time zone,
    invalid_at timestamp with time zone,
    weight float default 1.0,
    created_at timestamp with time zone default timezone('utc'::text, now())
);
create index on public.nodes (content);
create index on public.edges (from_id);
create index on public.edges (to_id);
insert into public.nodes (id, content, embedding) values
    ('00000000-0000-0000-0000-000000000001', 'A', '[0.6, 0.8]'), ('00000000-0000-0000-0000-000000000002', 'B', null);
insert into public.edges (from_id, to_id, relationship, weight) values
    ('00000000-0000-0000-0000-000000000001', '00000000-0000-0000-0000-000000000002', 'causes', 0.3);
"""


@pytest.fixture(params=["sqlite", "postgres"])
def database(request, tmp_path, monkeypatch):
    """An empty database of each kind, not yet migrated. Yields its dialect."""
    if request.param == "sqlite":
        monkeypatch.setenv("DATABASE_URL", "")
        monkeypatch.setenv("ENGRAM_SQLITE_PATH", str(tmp_path / "engram.db"))
        db.reset_sqlite_cache()
        yield "sqlite"
        return
    if not PG_URL:
        pytest.skip("set ENGRAM_TEST_DATABASE_URL to run against PostgreSQL")
    reset_postgres()
    db.close_pool()
    monkeypatch.setenv("DATABASE_URL", PG_URL)
    yield "postgres"
    db.close_pool()


def _tables(dialect):
    with db.transaction() as tx:
        if dialect == "sqlite":
            rows = tx.query("SELECT name FROM sqlite_master WHERE type = 'table'")
        else:
            rows = tx.query("SELECT tablename AS name FROM pg_tables WHERE schemaname = 'public'")
    return {r["name"] for r in rows}


def test_both_databases_have_the_same_versions():
    assert [m.name for m in migrate.available("sqlite")] == [m.name for m in migrate.available("postgres")]


def test_fresh_database_gets_every_migration_once(database):
    names = [m.name for m in migrate.available()]
    if database == "postgres":
        assert migrate.upgrade() == names
    # SQLite is migrated on first open, so upgrade() finds nothing to do.
    assert migrate.upgrade() == []
    assert {"nodes", "edges", "schema_migrations"} <= _tables(database)
    assert migrate.status() == [(n, True) for n in names]


def test_failed_migration_applies_nothing(database, tmp_path, monkeypatch):
    folder = tmp_path / "migrations" / database
    folder.mkdir(parents=True)
    (folder / "0001_ok.sql").write_text("CREATE TABLE engram_ok (id INTEGER);")
    (folder / "0002_broken.sql").write_text("CREATE TABLE engram_broken (id INTEGER); SELECT * FROM no_such_table;")
    monkeypatch.setattr(migrate, "MIGRATIONS_DIR", tmp_path / "migrations")
    with pytest.raises(RuntimeError):
        migrate.upgrade()
    monkeypatch.setattr(migrate, "MIGRATIONS_DIR", tmp_path / "empty")
    (tmp_path / "empty" / database).mkdir(parents=True)
    assert not {"engram_ok", "engram_broken"} & _tables(database)
    assert migrate.status() == []  # nothing recorded as applied


def test_badly_named_migration_is_refused(tmp_path, monkeypatch):
    (tmp_path / "sqlite").mkdir()
    (tmp_path / "sqlite" / "1_baseline.sql").write_text("")
    monkeypatch.setattr(migrate, "MIGRATIONS_DIR", tmp_path)
    with pytest.raises(RuntimeError, match="0001_name.sql"):
        migrate.available("sqlite")


def test_cli_status_and_upgrade(database, capsys):
    assert migrate.main([]) == 0
    assert "up to date" in capsys.readouterr().out or database == "postgres"
    assert migrate.main(["--status"]) == 0
    assert "applied  0001_baseline" in capsys.readouterr().out


def test_database_from_old_schema_sql_is_adopted(database):
    """A Supabase database created from the old schema.sql upgrades in place."""
    if database != "postgres":
        pytest.skip("the old schema.sql was Postgres only")
    import psycopg

    with psycopg.connect(PG_URL, autocommit=True) as conn:
        conn.execute(OLD_SCHEMA_SQL)
    migrate.upgrade()
    with db.transaction() as tx:
        assert tx.one("SELECT count(*) AS n FROM nodes")["n"] == 2
        assert tx.one("SELECT weight FROM edges")["weight"] == 1.0
        embeddings = {r["content"]: r["embedding"] for r in tx.query("SELECT content, embedding FROM nodes")}
        assert embeddings == {"A": [0.6, 0.8], "B": None}
        tx.execute("UPDATE nodes SET reasoning = 'ok'")
        indexes = tx.query("SELECT indexname FROM pg_indexes WHERE tablename IN ('nodes', 'edges')")
    # The old unnamed indexes were reused (or replaced), not duplicated.
    assert sorted(i["indexname"] for i in indexes) == [
        "edges_collection_idx", "edges_from_id_idx", "edges_pkey", "edges_to_id_idx", "edges_workspace_idx",
        "nodes_collection_idx", "nodes_pkey", "nodes_workspace_content_idx", "nodes_workspace_id_id_key",
    ]


def test_concurrent_upgrades_apply_once(database):
    if database != "postgres":
        pytest.skip("SQLite is migrated under its own write lock when opened")
    results, errors = [], []

    def run():
        try:
            results.append(migrate.upgrade())
        except Exception as exc:  # pragma: no cover - reported below
            errors.append(exc)

    threads = [threading.Thread(target=run) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, "\n".join(map(repr, errors))
    assert sorted(len(r) for r in results) == [0, 0, 0, len(migrate.available())]


def test_api_startup_migrates_unless_disabled(database, monkeypatch):
    from fastapi.testclient import TestClient

    from backend.main import app

    monkeypatch.setenv("ENGRAM_AUTO_MIGRATE", "0")
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
    if database == "postgres":
        assert "nodes" not in _tables(database)
    monkeypatch.setenv("ENGRAM_AUTO_MIGRATE", "1")
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
    assert {"nodes", "edges"} <= _tables(database)
