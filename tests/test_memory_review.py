"""
Tests for the review-queue functions in backend/memory.py, run against the
local SQLite fallback (Supabase calls are made to fail with a network error).
"""

import json
import os
from unittest.mock import MagicMock

import pytest

os.environ.setdefault("SUPABASE_URL", "http://test.supabase.co")
os.environ.setdefault("SUPABASE_KEY", "test-key")

import backend.memory as memory  # noqa: E402


@pytest.fixture
def local_db(tmp_path, monkeypatch):
    """Point memory at a temp SQLite file and force every Supabase call offline."""
    monkeypatch.setattr(memory, "DB_FILE", str(tmp_path / "test.db"))
    offline = MagicMock()
    offline.table.side_effect = Exception("connection refused")
    monkeypatch.setattr(memory, "supabase", offline)
    return memory


def _node(m, content, pending=False):
    return m.insert_resolved_node(content, "entity", aliases=[f"{content}-alias"], pending_review=pending)


def test_pending_review_listing_and_keep(local_db):
    m = local_db
    a = _node(m, "J. Watt", pending=True)
    _node(m, "James Watt")
    assert [n["id"] for n in m.get_pending_review_nodes()] == [a["id"]]
    m.clear_pending_review(a["id"])
    assert m.get_pending_review_nodes() == []


def test_delete_node_removes_its_edges(local_db):
    m = local_db
    a, b, c = _node(m, "A"), _node(m, "B"), _node(m, "C")
    m.insert_edge(a["id"], b["id"], "causes")
    m.insert_edge(b["id"], c["id"], "causes")
    m.delete_node(b["id"])
    assert m.get_node(b["id"]) is None
    assert m.get_all_edges() == []


def test_merge_repoints_edges_and_records_aliases(local_db):
    m = local_db
    dup, target, other = _node(m, "J. Watt", pending=True), _node(m, "James Watt"), _node(m, "Steam engine")
    m.insert_edge(other["id"], dup["id"], "invented_by")
    m.insert_edge(dup["id"], target["id"], "same_as")  # would become a self-loop: dropped

    m.merge_nodes(dup["id"], target["id"])

    assert m.get_node(dup["id"]) is None
    edges = m.get_all_edges()
    assert len(edges) == 1
    assert (edges[0]["from_id"], edges[0]["to_id"]) == (other["id"], target["id"])
    aliases = json.loads(m.get_node(target["id"])["aliases"])
    assert {"J. Watt", "J. Watt-alias", "James Watt-alias"} <= set(aliases)


def test_merge_rejects_self_and_missing(local_db):
    m = local_db
    a = _node(m, "A")
    with pytest.raises(ValueError):
        m.merge_nodes(a["id"], a["id"])
    with pytest.raises(ValueError):
        m.merge_nodes(a["id"], "missing")
