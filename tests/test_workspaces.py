"""
Workspace isolation: no request can read or change another workspace's data.

Runs on SQLite (isolation by the WHERE clauses in backend/memory.py) and, with
ENGRAM_TEST_DATABASE_URL, on PostgreSQL, where row-level security enforces it
again inside the database; the RLS tests below bypass memory.py on purpose.
"""

import sqlite3

import pytest

from backend import db, memory, migrate
from tests.test_memory import PG_URL, m  # noqa: F401  (fixture)

DEFAULT = db.DEFAULT_WORKSPACE_ID


@pytest.fixture
def two(m):  # noqa: F811
    """A node pair with an edge in the default workspace, and a second, empty workspace."""
    a, b = m.upsert_node("Sarah", "person"), m.upsert_node("Seattle", "place")
    edge = m.insert_edge(a["id"], b["id"], "lives_in")
    other = m.create_workspace("Other team")
    return a, b, edge, other["id"]


def test_new_rows_belong_to_the_current_workspace(two):
    a, _b, edge, _other = two
    assert a["workspace_id"] == DEFAULT and edge["workspace_id"] == DEFAULT


def test_other_workspace_sees_nothing(m, two):  # noqa: F811
    a, _b, _edge, other = two
    with db.use_workspace(other):
        assert m.get_all_nodes() == []
        assert m.get_all_edges() == []
        assert m.get_node(a["id"]) is None
        assert m.get_active_edges(a["id"], "lives_in") == []
        assert m.get_similar_candidates([1.0], threshold=0.0) == []


def test_other_workspace_cannot_change_anything(m, two):  # noqa: F811
    a, b, edge, other = two
    with db.use_workspace(other):
        m.reinforce_node(a["id"])
        m.update_node_aliases(a["id"], ["hijacked"])
        m.clear_pending_review(a["id"])
        m.update_edge_invalid_at(edge["id"], "2030-01-01T00:00:00+00:00")
        m.update_edge_fact_text(edge["id"], "hijacked")
        m.delete_node(a["id"])
        with pytest.raises(ValueError):
            m.merge_nodes(a["id"], b["id"])
        with pytest.raises(ValueError, match="this workspace"):
            m.insert_edge(a["id"], b["id"], "knows")
    node = m.get_node(a["id"])
    assert (node["access_count"], node["aliases"]) == (0, [])
    stored = m.get_all_edges()
    assert [(e["id"], e["invalid_at"], e["fact_text"]) for e in stored] == [(edge["id"], None, None)]


def test_same_name_in_two_workspaces_is_two_nodes(m, two):  # noqa: F811
    a, _b, _edge, other = two
    with db.use_workspace(other):
        theirs = m.upsert_node("Sarah", "person")
        assert m.insert_resolved_node("Seattle", "place")["workspace_id"] == other
    assert theirs["id"] != a["id"] and theirs["workspace_id"] == other
    assert len(m.get_all_nodes()) == 2


def test_edges_cannot_cross_workspaces(m, two):  # noqa: F811
    a, _b, _edge, other = two
    with db.use_workspace(other):
        theirs = m.upsert_node("Mallory", "person")
        with pytest.raises(ValueError):
            m.insert_edge(theirs["id"], a["id"], "knows")


def test_workspace_ids_are_validated():
    with pytest.raises(ValueError):
        with db.use_workspace("not-a-uuid"):
            pass
    assert db.current_workspace() == DEFAULT


def test_workspaces_are_listed(m, two):  # noqa: F811
    assert [w["name"] for w in m.list_workspaces()] == ["Default", "Other team"]
    with pytest.raises(ValueError):
        m.create_workspace("  ")


# ---------------------------------------------------------------------------
# PostgreSQL row-level security, without memory.py's WHERE clauses
# ---------------------------------------------------------------------------


@pytest.fixture
def pg(two):
    if db.dialect() != "postgres":
        pytest.skip("row-level security is PostgreSQL only")
    return two


def test_rls_hides_other_workspaces_from_unfiltered_sql(pg):
    a, _b, _edge, other = pg
    with db.use_workspace(other), db.transaction() as tx:
        assert tx.query("SELECT id FROM nodes") == []
        assert tx.query("SELECT id FROM edges") == []
        assert tx.query("SELECT id FROM workspaces") == [{"id": other}]
        assert tx.execute("UPDATE nodes SET content = 'x'") == 0
        assert tx.execute("DELETE FROM edges") == 0
    with db.transaction() as tx:
        assert len(tx.query("SELECT id FROM nodes")) == 2


def test_rls_refuses_writes_into_another_workspace(pg):
    _a, _b, _edge, other = pg
    with pytest.raises(RuntimeError, match="row-level security"):
        with db.use_workspace(other), db.transaction() as tx:
            tx.execute(
                "INSERT INTO nodes (id, workspace_id, content) VALUES (gen_random_uuid(), ?, 'x')", (DEFAULT,)
            )


def test_rls_fails_closed_without_a_workspace(pg):
    with db.transaction() as tx:
        tx.execute("SELECT set_config('engram.workspace_id', '', true)")
        assert tx.query("SELECT id FROM nodes") == []


def test_request_role_cannot_read_migrations(pg):
    with pytest.raises(RuntimeError, match="permission denied"):
        with db.transaction() as tx:
            tx.query("SELECT * FROM schema_migrations")


def test_cross_workspace_edge_refused_even_for_the_owner(pg):
    a, _b, _edge, other = pg
    with db.use_workspace(other):
        theirs = memory.upsert_node("Mallory", "person")
    with pytest.raises(RuntimeError):
        with db.transaction(admin=True) as tx:
            tx.execute(
                "INSERT INTO edges (id, workspace_id, from_id, to_id, relationship) "
                "VALUES (gen_random_uuid(), ?, ?, ?, 'knows')",
                (other, theirs["id"], a["id"]),
            )


# ---------------------------------------------------------------------------
# Upgrading a local SQLite file from before workspaces
# ---------------------------------------------------------------------------


def test_sqlite_data_from_before_workspaces_moves_to_default(tmp_path, monkeypatch):
    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    for mig in migrate.available("sqlite")[:2]:
        conn.executescript(mig.sql)
    conn.executescript(
        "CREATE TABLE schema_migrations (version TEXT PRIMARY KEY, name TEXT NOT NULL, applied_at TEXT NOT NULL);"
        "INSERT INTO schema_migrations VALUES ('0001', '0001_baseline', 'x'), ('0002', '0002_reset_decayed_weights', 'x');"
        "INSERT INTO nodes (id, content) VALUES ('11111111-1111-1111-1111-111111111111', 'A'),"
        " ('22222222-2222-2222-2222-222222222222', 'B');"
        "INSERT INTO edges (id, from_id, to_id, relationship) VALUES"
        " ('33333333-3333-3333-3333-333333333333', '11111111-1111-1111-1111-111111111111',"
        " '22222222-2222-2222-2222-222222222222', 'causes');"
    )
    conn.close()
    monkeypatch.setenv("DATABASE_URL", "")
    monkeypatch.setenv("ENGRAM_SQLITE_PATH", str(path))
    db.reset_sqlite_cache()
    assert {n["workspace_id"] for n in memory.get_all_nodes()} == {DEFAULT}
    assert [e["workspace_id"] for e in memory.get_all_edges()] == [DEFAULT]
    memory.insert_edge("22222222-2222-2222-2222-222222222222", "11111111-1111-1111-1111-111111111111", "x")
