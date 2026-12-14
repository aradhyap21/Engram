"""
backend/memory.py against real databases.

Every test runs on SQLite (a temporary file). When ENGRAM_TEST_DATABASE_URL
points at an empty, disposable PostgreSQL database, every test runs there as
well; CI does this. The tables in that database are dropped and recreated by
the migrations for each test.

    ENGRAM_TEST_DATABASE_URL=postgresql://postgres@localhost:5432/engram_test pytest
"""

import os
import threading
import pytest

from backend import db
from backend import memory
from backend import migrate

PG_URL = os.getenv("ENGRAM_TEST_DATABASE_URL", "")


@pytest.fixture(params=["sqlite", "postgres"])
def m(request, tmp_path, monkeypatch):
    """The memory module, connected to a fresh database of each kind."""
    if request.param == "sqlite":
        monkeypatch.setenv("DATABASE_URL", "")
        monkeypatch.setenv("ENGRAM_SQLITE_PATH", str(tmp_path / "engram.db"))
        db.reset_sqlite_cache()
        yield memory
        return

    if not PG_URL:
        pytest.skip("set ENGRAM_TEST_DATABASE_URL to run against PostgreSQL")
    reset_postgres()
    db.close_pool()
    monkeypatch.setenv("DATABASE_URL", PG_URL)
    migrate.upgrade()
    yield memory
    db.close_pool()


def reset_postgres() -> None:
    """Drop every table in the test database's public schema (it must be disposable)."""
    import psycopg

    with psycopg.connect(PG_URL, autocommit=True) as conn:
        tables = [r[0] for r in conn.execute("SELECT tablename FROM pg_tables WHERE schemaname = 'public'")]
        if tables:
            conn.execute("DROP TABLE " + ", ".join(f'public."{t}"' for t in tables) + " CASCADE")


def _node(m, content, pending=False):
    return m.insert_resolved_node(
        content, "entity", aliases=[f"{content}-alias"], pending_review=pending, embedding=[1.0, 0.0]
    )


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------


def test_upsert_inserts_then_returns_existing(m):
    first = m.upsert_node("Einstein", "person")
    again = m.upsert_node("Einstein", "concept")
    assert again["id"] == first["id"]
    assert first["content"] == "Einstein" and first["entity_type"] == "person"
    assert first["strength"] == 1.0 and first["access_count"] == 0
    assert first["aliases"] == []
    assert isinstance(first["id"], str) and isinstance(first["created_at"], str)
    assert len(m.get_all_nodes()) == 1


def test_insert_resolved_node_round_trips_fields(m):
    node = m.insert_resolved_node(
        "James Watt", "person", canonical_name="James Watt", aliases=["Watt"], embedding=[0.1, 0.2],
        pending_review=True, source_mention="ctx", model_used="model", reasoning="because",
        decided_at="2026-01-01T00:00:00+00:00",
    )
    stored = m.get_node(node["id"])
    assert stored["aliases"] == ["Watt"]
    assert stored["embedding"] == [0.1, 0.2]
    assert stored["pending_review"] is True
    assert (stored["canonical_name"], stored["reasoning"], stored["model_used"]) == ("James Watt", "because", "model")
    assert stored["decided_at"].startswith("2026-01-01")


def test_get_node_missing_or_malformed_id_is_none(m):
    assert m.get_node("00000000-0000-0000-0000-000000000000") is None
    assert m.get_node("not-a-uuid") is None


def test_reinforce_node(m):
    node = m.upsert_node("A", "concept")
    m.reinforce_node(node["id"], 0.5)
    m.reinforce_node(node["id"])
    stored = m.get_node(node["id"])
    assert stored["strength"] == pytest.approx(1.6)
    assert stored["access_count"] == 2


def test_update_node_aliases_deduplicates(m):
    node = _node(m, "A")
    m.update_node_aliases(node["id"], ["B", "A-alias", "B"])
    assert m.get_node(node["id"])["aliases"] == ["A-alias", "B"]


def test_similar_candidates_ranked_and_thresholded(m):
    near = m.insert_resolved_node("near", "concept", embedding=[1.0, 0.0])
    m.insert_resolved_node("far", "concept", embedding=[0.0, 1.0])
    m.insert_resolved_node("wrong size", "concept", embedding=[1.0, 0.0, 0.0])
    m.upsert_node("no embedding", "concept")
    found = m.get_similar_candidates([0.9, 0.1], threshold=0.75)
    assert [c["id"] for c in found] == [near["id"]]
    assert found[0]["_similarity"] > 0.9


# ---------------------------------------------------------------------------
# Edges
# ---------------------------------------------------------------------------


def test_insert_and_list_edges(m):
    a, b = _node(m, "A"), _node(m, "B")
    edge = m.insert_edge(a["id"], b["id"], "causes", fact_text="A causes B", valid_at="2024-01-01T00:00:00+00:00")
    assert (edge["from_id"], edge["to_id"], edge["relationship"]) == (a["id"], b["id"], "causes")
    assert edge["weight"] == 1.0 and edge["invalid_at"] is None
    assert edge["valid_at"].startswith("2024-01-01")
    assert [e["id"] for e in m.get_all_edges()] == [edge["id"]]


def test_self_loop_rejected(m):
    a = _node(m, "A")
    with pytest.raises(ValueError, match="Self-loop"):
        m.insert_edge(a["id"], a["id"], "causes")


def test_active_edges_and_invalidation(m):
    a, b, c = _node(m, "A"), _node(m, "B"), _node(m, "C")
    old = m.insert_edge(a["id"], b["id"], "lives_in")
    new = m.insert_edge(a["id"], c["id"], "lives_in")
    m.update_edge_invalid_at(old["id"], "2025-01-01T00:00:00+00:00")
    assert [e["id"] for e in m.get_active_edges(a["id"], "lives_in")] == [new["id"]]


def test_update_edge_weight_and_fact_text(m):
    a, b = _node(m, "A"), _node(m, "B")
    edge = m.insert_edge(a["id"], b["id"], "causes")
    m.update_edge_weight(edge["id"], 0.5)
    m.update_edge_fact_text(edge["id"], "new text")
    stored = m.get_all_edges()[0]
    assert (stored["weight"], stored["fact_text"]) == (0.5, "new text")


# ---------------------------------------------------------------------------
# Review queue
# ---------------------------------------------------------------------------


def test_pending_review_listing_and_keep(m):
    a = _node(m, "J. Watt", pending=True)
    _node(m, "James Watt")
    assert [n["id"] for n in m.get_pending_review_nodes()] == [a["id"]]
    m.clear_pending_review(a["id"])
    assert m.get_pending_review_nodes() == []


def test_delete_node_removes_its_edges(m):
    a, b, c = _node(m, "A"), _node(m, "B"), _node(m, "C")
    m.insert_edge(a["id"], b["id"], "causes")
    m.insert_edge(b["id"], c["id"], "causes")
    m.delete_node(b["id"])
    assert m.get_node(b["id"]) is None
    assert m.get_all_edges() == []


def test_merge_repoints_edges_and_records_aliases(m):
    dup, target, other = _node(m, "J. Watt", pending=True), _node(m, "James Watt"), _node(m, "Steam engine")
    m.insert_edge(other["id"], dup["id"], "invented_by")
    m.insert_edge(dup["id"], target["id"], "same_as")  # would become a self-loop: dropped

    m.merge_nodes(dup["id"], target["id"])

    assert m.get_node(dup["id"]) is None
    edges = m.get_all_edges()
    assert len(edges) == 1
    assert (edges[0]["from_id"], edges[0]["to_id"]) == (other["id"], target["id"])
    assert {"J. Watt", "J. Watt-alias", "James Watt-alias"} <= set(m.get_node(target["id"])["aliases"])


def test_merge_rejects_self_and_missing(m):
    a = _node(m, "A")
    with pytest.raises(ValueError):
        m.merge_nodes(a["id"], a["id"])
    with pytest.raises(ValueError):
        m.merge_nodes(a["id"], "missing")
    with pytest.raises(ValueError):
        m.merge_nodes(a["id"], "00000000-0000-0000-0000-000000000000")
    assert m.get_node(a["id"]) is not None


def test_failed_merge_changes_nothing(m, monkeypatch):
    """The merge is one transaction: an error half-way leaves both nodes and their edges."""
    dup, target, other = _node(m, "dup"), _node(m, "target"), _node(m, "other")
    m.insert_edge(other["id"], dup["id"], "knows")

    def boom(*_args, **_kwargs):
        raise db.DatabaseError("simulated failure")

    monkeypatch.setattr(memory, "_merge_aliases", boom)
    with pytest.raises(RuntimeError):
        m.merge_nodes(dup["id"], target["id"])
    assert m.get_node(dup["id"]) is not None
    assert m.get_all_edges()[0]["to_id"] == dup["id"]


# ---------------------------------------------------------------------------
# Errors and concurrency
# ---------------------------------------------------------------------------


def test_locked_sqlite_error_names_the_file_and_the_fix(monkeypatch):
    import sqlite3
    monkeypatch.setenv("ENGRAM_SQLITE_PATH", "/data/engram.db")
    msg = db._sqlite_message(sqlite3.OperationalError("database is locked"))
    assert "/data/engram.db" in msg and "DATABASE_URL" in msg
    assert db._sqlite_message(sqlite3.OperationalError("no such table: x")) == "no such table: x"


def test_database_errors_are_runtime_errors(m, monkeypatch):
    """Unreachable databases raise RuntimeError, which the API maps to 503."""
    if db.dialect() == "sqlite":
        monkeypatch.setenv("ENGRAM_SQLITE_PATH", "/nonexistent-dir/engram.db")
    else:
        db.close_pool()
        monkeypatch.setenv("DATABASE_URL", "postgresql://nobody@127.0.0.1:1/none?connect_timeout=1")
        monkeypatch.setattr(db, "_get_pool", lambda: (_ for _ in ()).throw(db.DatabaseError("down")))
    with pytest.raises(RuntimeError):
        m.get_all_nodes()


def test_parallel_inserts_all_land(m):
    errors = []

    def work(i):
        try:
            m.upsert_node(f"node-{i}", "concept")
        except Exception as exc:  # pragma: no cover - reported below
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, "\n".join(map(repr, errors))
    assert len(m.get_all_nodes()) == 20


def _in_parallel(fn, n=20):
    errors = []

    def work(i):
        try:
            fn(i)
        except Exception as exc:  # pragma: no cover - reported below
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, "\n".join(map(repr, errors))


def test_parallel_reinforcement_loses_no_updates(m):
    node = m.upsert_node("popular", "concept")
    _in_parallel(lambda _i: m.reinforce_node(node["id"], 0.1))
    stored = m.get_node(node["id"])
    assert stored["access_count"] == 20
    assert stored["strength"] == pytest.approx(3.0)


def test_parallel_upserts_of_one_name_create_one_node(m):
    ids = set()
    _in_parallel(lambda _i: ids.add(m.upsert_node("Sarah", "person")["id"]))
    assert len(ids) == 1
    assert len(m.get_all_nodes()) == 1


def test_parallel_alias_updates_all_land(m):
    node = _node(m, "A")
    _in_parallel(lambda i: m.update_node_aliases(node["id"], [f"alias-{i}"]))
    assert {f"alias-{i}" for i in range(20)} <= set(m.get_node(node["id"])["aliases"])


def test_supabase_settings_without_database_url_refuse_to_start(monkeypatch):
    import importlib

    monkeypatch.setenv("DATABASE_URL", "")
    monkeypatch.setenv("SUPABASE_URL", "https://x.supabase.co")
    monkeypatch.setenv("SUPABASE_KEY", "key")
    with pytest.raises(RuntimeError, match="DATABASE_URL"):
        importlib.reload(memory)
    monkeypatch.setenv("SUPABASE_URL", "")
    importlib.reload(memory)


def test_nodes_without_embeddings(m):
    _node(m, "A")
    full, light = m.get_all_nodes()[0], m.get_all_nodes(with_embeddings=False)[0]
    assert full["embedding"] == [1.0, 0.0] and "embedding" not in light
    assert set(full) - set(light) == {"embedding"}
