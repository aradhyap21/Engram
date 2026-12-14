"""
Tests for backend/memory.py, backend/db.py and backend/migrate.py against a
real Postgres with pgvector (the `pg` fixture in conftest.py). Skipped when
ENGRAM_TEST_DATABASE_URL is not set.
"""

import contextvars
import threading

import pytest

from backend import auth, context, db, memory, migrate


def _node(content, **kw):
    return memory.insert_resolved_node(content, kw.pop("entity_type", "concept"), **kw)


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------


class TestNodes:
    def test_insert_resolved_node_returns_plain_values(self, pg):
        n = _node("Sarah Chen", entity_type="person", aliases=["S. Chen"], embedding=[0.1, 0.2, 0.3],
                  canonical_name="Sarah Chen", source_mention="Sarah moved", model_used="m",
                  decided_at="2026-01-01T00:00:00+00:00", reasoning="new")
        assert isinstance(n["id"], str) and len(n["id"]) == 36
        assert n["aliases"] == ["S. Chen"]
        assert n["entity_type"] == "person"
        assert n["strength"] == 1.0 and n["access_count"] == 0
        assert n["pending_review"] is False
        assert isinstance(n["created_at"], str) and "T" in n["created_at"]
        assert "embedding" not in n and "embedding_vec" not in n

    def test_upsert_reuses_a_node_case_insensitively(self, pg):
        a = memory.upsert_node("London", "place")
        b = memory.upsert_node("london", "place")
        assert a["id"] == b["id"]
        assert len(memory.get_all_nodes()) == 1

    def test_get_node_handles_missing_and_invalid_ids(self, pg):
        n = _node("A")
        assert memory.get_node(n["id"])["content"] == "A"
        assert memory.get_node("00000000-0000-0000-0000-000000000000") is None
        assert memory.get_node("not-a-uuid") is None

    def test_reinforce_node_is_atomic_under_concurrency(self, pg):
        n = _node("Popular")
        threads = [threading.Thread(target=contextvars.copy_context().run, args=(memory.reinforce_node, n["id"], 0.1)) for _ in range(20)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        got = memory.get_node(n["id"])
        assert got["access_count"] == 20
        assert got["strength"] == pytest.approx(3.0)

    def test_update_node_strength_sets_exact_values(self, pg):
        n = _node("A")
        memory.update_node_strength(n["id"], 2.5, 7)
        got = memory.get_node(n["id"])
        assert (got["strength"], got["access_count"]) == (2.5, 7)

    def test_update_node_aliases_merges_distinct(self, pg):
        n = _node("James Watt", aliases=["Watt"])
        memory.update_node_aliases(n["id"], ["J. Watt", "Watt"])
        assert memory.get_node(n["id"])["aliases"] == ["J. Watt", "Watt"]


# ---------------------------------------------------------------------------
# Similarity search (pgvector)
# ---------------------------------------------------------------------------


class TestSimilarity:
    def test_orders_by_similarity_and_applies_threshold(self, pg):
        _node("near", embedding=[1.0, 0.0, 0.1])
        _node("nearer", embedding=[1.0, 0.0, 0.0])
        _node("far", embedding=[0.0, 1.0, 0.0])
        got = memory.get_similar_candidates([1.0, 0.0, 0.0], threshold=0.5, k=5)
        assert [c["content"] for c in got] == ["nearer", "near"]
        assert got[0]["_similarity"] == pytest.approx(1.0)
        assert 0.5 <= got[1]["_similarity"] < 1.0

    def test_respects_k(self, pg):
        for i in range(5):
            _node(f"n{i}", embedding=[1.0, 0.01 * i, 0.0])
        assert len(memory.get_similar_candidates([1.0, 0.0, 0.0], threshold=0.0, k=3)) == 3

    def test_ignores_vectors_of_another_dimension(self, pg):
        _node("old model", embedding=[1.0, 0.0])
        _node("new model", embedding=[1.0, 0.0, 0.0])
        got = memory.get_similar_candidates([1.0, 0.0, 0.0], threshold=0.0)
        assert [c["content"] for c in got] == ["new model"]

    def test_nodes_without_embeddings_and_empty_queries(self, pg):
        _node("no vector")
        assert memory.get_similar_candidates([1.0, 0.0], threshold=0.0) == []
        assert memory.get_similar_candidates([], threshold=0.0) == []


# ---------------------------------------------------------------------------
# Edges
# ---------------------------------------------------------------------------


class TestEdges:
    def test_insert_and_list(self, pg):
        a, b = _node("A"), _node("B")
        e = memory.insert_edge(a["id"], b["id"], "causes", fact_text="A causes B",
                               valid_at="2024-03-01T00:00:00+00:00")
        assert (e["from_id"], e["to_id"], e["relationship"]) == (a["id"], b["id"], "causes")
        assert e["valid_at"].startswith("2024-03-01")
        assert e["weight"] == 1.0
        assert [x["id"] for x in memory.get_all_edges()] == [e["id"]]

    def test_self_loop_is_rejected(self, pg):
        a = _node("A")
        with pytest.raises(ValueError):
            memory.insert_edge(a["id"], a["id"], "is")

    def test_active_edges_exclude_invalidated(self, pg):
        s, bos, sea = _node("Sarah"), _node("Boston"), _node("Seattle")
        old = memory.insert_edge(s["id"], bos["id"], "lives_in")
        new = memory.insert_edge(s["id"], sea["id"], "lives_in")
        memory.update_edge_invalid_at(old["id"], "2024-03-01T00:00:00+00:00")
        assert [e["id"] for e in memory.get_active_edges(s["id"], "lives_in")] == [new["id"]]

    def test_update_fact_text_and_weight(self, pg):
        a, b = _node("A"), _node("B")
        e = memory.insert_edge(a["id"], b["id"], "causes")
        memory.update_edge_fact_text(e["id"], "new text")
        memory.update_edge_weight(e["id"], 0.5)
        got = memory.get_all_edges()[0]
        assert (got["fact_text"], got["weight"]) == ("new text", 0.5)


# ---------------------------------------------------------------------------
# db helpers and migrations
# ---------------------------------------------------------------------------


class TestInfrastructure:
    def test_database_errors_become_runtime_errors(self, pg):
        with pytest.raises(RuntimeError, match="Database error"):
            db.execute("select * from no_such_table")

    def test_transaction_rolls_back_on_error(self, pg):
        with pytest.raises(RuntimeError):
            with db.transaction() as conn:
                db.execute("insert into nodes (content) values ('kept?')", conn=conn)
                db.execute("select * from no_such_table", conn=conn)
        assert memory.get_all_nodes() == []

    def test_missing_database_url_is_explained(self, monkeypatch):
        monkeypatch.delenv("DATABASE_URL", raising=False)
        with pytest.raises(RuntimeError, match="DATABASE_URL is not set"):
            db.database_url()

    def test_migrations_are_idempotent(self, pg):
        assert migrate.migrate() == []
        assert migrate.pending() == []

    def test_existing_supabase_schema_is_adopted(self, pg):
        """A database created by the old schema.sql keeps its rows, and JSON embeddings move to pgvector."""
        db.execute("drop table if exists edges, nodes, audit_log, jobs, sources, api_keys, memberships, users, "
                   "workspaces, schema_migrations cascade")
        db.execute(
            """create table nodes (id uuid default gen_random_uuid() primary key, content text not null,
                   entity_type text, canonical_name text, aliases jsonb default '[]'::jsonb, embedding jsonb,
                   pending_review boolean default false, source_mention text, model_used text,
                   decided_at timestamptz, strength float default 1.0, access_count int default 0,
                   created_at timestamptz default now());
               create table edges (id uuid default gen_random_uuid() primary key,
                   from_id uuid references nodes(id), to_id uuid references nodes(id), relationship text,
                   fact_text text, valid_at timestamptz, invalid_at timestamptz, weight float default 1.0,
                   created_at timestamptz default now());
               insert into nodes (content, entity_type, embedding, aliases)
                   values ('Sarah Chen', 'person', '[0.1, 0.2, 0.3]', '["S. Chen"]'), ('Seattle', 'place', null, '[]');
               insert into edges (from_id, to_id, relationship)
                   select a.id, b.id, 'lives_in' from nodes a, nodes b
                    where a.content = 'Sarah Chen' and b.content = 'Seattle';"""
        )
        assert migrate.migrate() == ["0001_initial_schema", "0002_pgvector_embeddings",
                                     "0003_workspaces_sources_jobs"]
        # every old row now belongs to the new "default" workspace
        auth._default_ws = None
        context.set_principal(context.Principal(auth.default_workspace_id(), "owner", "test"))
        sarah = next(n for n in memory.get_all_nodes() if n["content"] == "Sarah Chen")
        assert sarah["aliases"] == ["S. Chen"]
        assert memory.get_similar_candidates([0.1, 0.2, 0.3], threshold=0.99)[0]["id"] == sarah["id"]
        assert len(memory.get_all_edges()) == 1
        # the reasoning column the old schema lacked is there now
        memory.insert_resolved_node("New", "concept", reasoning="added by 0001")
