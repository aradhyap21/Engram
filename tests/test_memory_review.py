"""
Tests for the review-queue functions in backend/memory.py against a real
Postgres (the `pg` fixture in conftest.py). Skipped without
ENGRAM_TEST_DATABASE_URL.
"""

import pytest

from backend import memory


def _node(content, pending=False, embedding=None):
    return memory.insert_resolved_node(
        content, "person", aliases=[f"{content}-alias"], pending_review=pending, embedding=embedding
    )


def test_pending_review_listing_and_keep(pg):
    a = _node("J. Watt", pending=True, embedding=[0.1, 0.2])
    _node("James Watt")
    pending = memory.get_pending_review_nodes()
    assert [n["id"] for n in pending] == [a["id"]]
    assert pending[0]["embedding"] == "[0.1,0.2]"  # JSON text, for similar-node suggestions
    memory.clear_pending_review(a["id"])
    assert memory.get_pending_review_nodes() == []


def test_delete_node_removes_its_edges(pg):
    a, b, c = _node("A"), _node("B"), _node("C")
    memory.insert_edge(a["id"], b["id"], "causes")
    memory.insert_edge(b["id"], c["id"], "causes")
    memory.delete_node(b["id"])
    assert memory.get_node(b["id"]) is None
    assert memory.get_all_edges() == []


def test_merge_repoints_edges_and_records_aliases(pg):
    dup, target, other = _node("J. Watt", pending=True), _node("James Watt"), _node("Steam engine")
    memory.insert_edge(other["id"], dup["id"], "invented_by")
    memory.insert_edge(dup["id"], target["id"], "same_as")  # would become a self-loop: dropped

    memory.merge_nodes(dup["id"], target["id"])

    assert memory.get_node(dup["id"]) is None
    edges = memory.get_all_edges()
    assert len(edges) == 1
    assert (edges[0]["from_id"], edges[0]["to_id"]) == (other["id"], target["id"])
    assert {"J. Watt", "J. Watt-alias", "James Watt-alias"} <= set(memory.get_node(target["id"])["aliases"])


def test_merge_rejects_self_and_missing(pg):
    a = _node("A")
    with pytest.raises(ValueError):
        memory.merge_nodes(a["id"], a["id"])
    with pytest.raises(ValueError):
        memory.merge_nodes(a["id"], "missing")
