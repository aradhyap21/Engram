"""
Audit log: every create, merge, edit, invalidate and delete is recorded with
who, when and why, in the same transaction as the change. Runs on SQLite and,
with ENGRAM_TEST_DATABASE_URL, on PostgreSQL.
"""

import pytest

from backend import db
from tests.test_memory import m  # noqa: F401  (fixture)


def _log(m, **kw):  # noqa: F811
    return list(reversed(m.get_audit_log(**kw)))  # oldest first


def test_creates_are_logged_with_actor_and_without_embeddings(m):  # noqa: F811
    with db.use_actor("user:ada"):
        a = m.insert_resolved_node("Ada", "person", embedding=[0.1, 0.2], reasoning="new person")
        b = m.upsert_node("London", "place")
        m.upsert_node("London", "place")  # existing: no entry
        e = m.insert_edge(a["id"], b["id"], "lives_in")
    entries = _log(m)
    assert [(x["action"], x["entity_type"], x["entity_id"]) for x in entries] == [
        ("create", "node", a["id"]), ("create", "node", b["id"]), ("create", "edge", e["id"]),
    ]
    assert {x["actor"] for x in entries} == {"user:ada"}
    assert entries[0]["reason"] == "new person"
    assert entries[0]["before"] is None and entries[0]["after"]["content"] == "Ada"
    assert "embedding" not in entries[0]["after"]
    assert all(x["at"] and x["workspace_id"] == db.DEFAULT_WORKSPACE_ID for x in entries)


def test_invalidate_and_edit_record_before_after_and_reason(m):  # noqa: F811
    a, b = m.upsert_node("Sarah", "person"), m.upsert_node("Boston", "place")
    e = m.insert_edge(a["id"], b["id"], "lives_in", fact_text="Sarah lives in Boston")
    m.update_edge_invalid_at(e["id"], "2024-03-01T00:00:00+00:00", reason="moved to Seattle")
    m.update_edge_fact_text(e["id"], "Sarah lived in Boston", reason="tense")
    m.update_node_aliases(a["id"], ["S."], reason="resolution")
    m.update_node_aliases(a["id"], ["S."])  # nothing new: no entry
    inv, edit, alias = _log(m)[-3:]
    assert (inv["action"], inv["reason"], inv["before"]["invalid_at"]) == ("invalidate", "moved to Seattle", None)
    assert inv["after"]["invalid_at"].startswith("2024-03-01")
    assert (edit["action"], edit["after"]["fact_text"]) == ("update", "Sarah lived in Boston")
    assert (alias["before"], alias["after"]) == ({"aliases": []}, {"aliases": ["S."]})
    assert len(m.get_audit_log(entity_id=e["id"])) == 3


def test_merge_is_one_entry_with_moved_and_dropped_edges(m):  # noqa: F811
    dup, target, other = m.upsert_node("J. Watt", "person"), m.upsert_node("James Watt", "person"), m.upsert_node(
        "Steam engine", "technology")
    moved = m.insert_edge(other["id"], dup["id"], "invented_by")
    dropped = m.insert_edge(dup["id"], target["id"], "same_as")
    m.merge_nodes(dup["id"], target["id"], reason="same person")
    entry = _log(m)[-1]
    assert (entry["action"], entry["entity_id"], entry["reason"]) == ("merge", dup["id"], "same person")
    assert entry["before"]["source"]["content"] == "J. Watt"
    assert entry["after"]["merged_into"] == target["id"]
    assert entry["after"]["edges_moved"] == [moved["id"]]
    assert entry["after"]["edges_dropped"] == [dropped["id"]]
    assert "J. Watt" in entry["after"]["target"]["aliases"]


def test_delete_logs_the_node_and_its_edges(m):  # noqa: F811
    a, b = m.upsert_node("A", "concept"), m.upsert_node("B", "concept")
    e = m.insert_edge(a["id"], b["id"], "causes")
    m.delete_node(a["id"], reason="review: delete")
    m.delete_node(a["id"])  # already gone: no entry
    edge_entry, node_entry = _log(m)[-2:]
    assert (edge_entry["action"], edge_entry["entity_id"]) == ("delete", e["id"])
    assert (node_entry["action"], node_entry["entity_id"], node_entry["reason"]) == ("delete", a["id"], "review: delete")
    assert node_entry["before"]["content"] == "A" and node_entry["after"] is None


def test_review_keep_is_logged_once(m):  # noqa: F811
    n = m.insert_resolved_node("Maybe", "concept", pending_review=True)
    m.clear_pending_review(n["id"], reason="review: keep")
    m.clear_pending_review(n["id"])  # already kept: no entry
    entry = _log(m)[-1]
    assert (entry["action"], entry["before"], entry["after"]) == (
        "update", {"pending_review": True}, {"pending_review": False})
    assert len(m.get_audit_log()) == 2


def test_reinforcing_on_recall_is_not_an_edit(m):  # noqa: F811
    n = m.upsert_node("A", "concept")
    m.reinforce_node(n["id"])
    assert len(m.get_audit_log()) == 1


def test_failed_change_leaves_no_audit_entry(m, monkeypatch):  # noqa: F811
    from backend import memory

    dup, target = m.upsert_node("dup", "concept"), m.upsert_node("target", "concept")
    before = len(m.get_audit_log())

    def boom(*_a, **_k):
        raise db.DatabaseError("simulated failure")

    monkeypatch.setattr(memory, "_merge_aliases", boom)
    with pytest.raises(RuntimeError):
        m.merge_nodes(dup["id"], target["id"])
    assert len(m.get_audit_log()) == before


def test_audit_log_is_per_workspace(m):  # noqa: F811
    n = m.upsert_node("A", "concept")
    other = m.create_workspace("Other")["id"]
    with db.use_workspace(other):
        assert m.get_audit_log() == []
        m.update_edge_invalid_at("00000000-0000-0000-0000-000000000000", "2024-01-01")
        m.delete_node(n["id"])  # not visible here: no change, no entry
        assert m.get_audit_log() == []
    assert len(m.get_audit_log()) == 1


def test_paging_and_limits(m):  # noqa: F811
    for i in range(5):
        m.upsert_node(f"n{i}", "concept")
    newest = m.get_audit_log(limit=2)
    assert [x["after"]["content"] for x in newest] == ["n4", "n3"]
    older = m.get_audit_log(limit=10, before=newest[-1]["at"])
    assert [x["after"]["content"] for x in older] == ["n2", "n1", "n0"]
    assert m.get_audit_log(entity_id="not-a-uuid") == []


def test_audit_log_is_append_only(m):  # noqa: F811
    m.upsert_node("A", "concept")
    for sql in ("UPDATE audit_log SET actor = 'someone else'", "DELETE FROM audit_log"):
        with pytest.raises(RuntimeError):
            with db.transaction() as tx:
                tx.execute(sql)
    assert m.get_audit_log()[0]["actor"] == "system"


def test_audit_route(m):  # noqa: F811
    from fastapi.testclient import TestClient

    from backend.main import app

    n = m.upsert_node("A", "concept")
    client = TestClient(app)
    res = client.post(f"/review/{n['id']}", json={"action": "delete", "reason": "duplicate"})
    assert res.status_code == 200
    entries = client.get("/audit", params={"entity_id": n["id"]}).json()["entries"]
    assert [(e["action"], e["actor"], e["reason"]) for e in entries] == [
        ("delete", "local", "duplicate"), ("create", "system", None)]
