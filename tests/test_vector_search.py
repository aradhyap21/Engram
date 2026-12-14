"""
Similarity search for entity resolution (memory.get_similar_candidates):
pgvector with an HNSW index on PostgreSQL, a Python scan on SQLite.
"""

import random

import pytest

from backend import db, memory
from tests.test_memory import m  # noqa: F401  (fixture)


def _unit(seed, dims=8):
    rnd = random.Random(seed)
    return [rnd.uniform(-1, 1) for _ in range(dims)]


def test_finds_the_closest_above_threshold(m):  # noqa: F811
    near = m.insert_resolved_node("near", "concept", embedding=[1.0, 0.0, 0.0])
    mid = m.insert_resolved_node("mid", "concept", embedding=[0.8, 0.6, 0.0])
    m.insert_resolved_node("far", "concept", embedding=[0.0, 0.0, 1.0])
    found = m.get_similar_candidates([1.0, 0.05, 0.0], threshold=0.5, k=5)
    assert [n["id"] for n in found] == [near["id"], mid["id"]]
    assert found[0]["_similarity"] == pytest.approx(0.9988, abs=1e-3)
    assert found[0]["embedding"] == pytest.approx([1.0, 0.0, 0.0])
    assert m.get_similar_candidates([1.0, 0.05, 0.0], threshold=0.5, k=1)[0]["id"] == near["id"]


def test_other_sizes_models_and_workspaces_are_ignored(m):  # noqa: F811
    m.insert_resolved_node("other size", "concept", embedding=[1.0, 0.0])
    m.insert_resolved_node("other model", "concept", embedding=[1.0, 0.0, 0.0], embedding_model="old-model")
    mine = m.insert_resolved_node("mine", "concept", embedding=[1.0, 0.0, 0.0])
    m.upsert_node("no embedding", "concept")
    other = m.create_workspace("Other")["id"]
    with db.use_workspace(other):
        m.insert_resolved_node("theirs", "concept", embedding=[1.0, 0.0, 0.0])
    assert [n["id"] for n in m.get_similar_candidates([1.0, 0.0, 0.0], threshold=0.1)] == [mine["id"]]
    assert [n["content"] for n in m.get_similar_candidates([1.0, 0.0, 0.0], threshold=0.1, model="old-model")] == [
        "other model"]
    assert mine["embedding_model"] == memory.EMBEDDING_MODEL


def test_empty_embedding_finds_nothing(m):  # noqa: F811
    assert m.get_similar_candidates([], threshold=0.0) == []


@pytest.fixture
def pg(m):  # noqa: F811
    if db.dialect() != "postgres":
        pytest.skip("pgvector is PostgreSQL only")
    memory._indexed_dims.clear()
    return m


def test_postgres_uses_an_hnsw_index(pg):
    for i in range(200):
        pg.insert_resolved_node(f"n{i}", "concept", embedding=_unit(i))
    query = _unit(7)
    assert pg.get_similar_candidates(query, threshold=0.99, k=1)[0]["content"] == "n7"
    with db.transaction(admin=True) as tx:
        assert tx.one("SELECT indexname FROM pg_indexes WHERE indexname = 'nodes_embedding_hnsw_8'")
        tx.execute("SET LOCAL enable_seqscan = off")
        plan = "\n".join(
            r["QUERY PLAN"] for r in tx.query(
                "EXPLAIN SELECT id FROM nodes WHERE workspace_id = ? AND vector_dims(embedding) = 8 "
                "ORDER BY embedding::vector(8) <=> ?::vector(8) LIMIT 5",
                (db.DEFAULT_WORKSPACE_ID, db.vector_param(query)),
            )
        )
    assert "nodes_embedding_hnsw_8" in plan


def test_postgres_finds_a_small_workspace_among_many_rows(pg):
    for i in range(300):
        pg.insert_resolved_node(f"crowd{i}", "concept", embedding=_unit(i))
    other = pg.create_workspace("Small")["id"]
    with db.use_workspace(other):
        target = pg.insert_resolved_node("needle", "concept", embedding=_unit(1000))
        found = pg.get_similar_candidates(_unit(1000), threshold=0.99, k=3)
    assert [n["id"] for n in found] == [target["id"]]


def test_large_embeddings_use_halfvec(pg):
    big = [0.0] * 3000
    big[0] = 1.0
    node = pg.insert_resolved_node("big", "concept", embedding=big)
    assert pg.get_similar_candidates(big, threshold=0.9)[0]["id"] == node["id"]
    with db.transaction(admin=True) as tx:
        indexdef = tx.one("SELECT indexdef FROM pg_indexes WHERE indexname = 'nodes_embedding_hnsw_3000'")
    assert "halfvec" in indexdef["indexdef"]
