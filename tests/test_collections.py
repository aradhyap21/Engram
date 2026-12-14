"""
Collections: facts stored in a collection are read only by its groups.

Runs on SQLite (the WHERE clauses in backend/memory.py) and, with
ENGRAM_TEST_DATABASE_URL, on PostgreSQL, where a row-level security policy
enforces it again; the raw-SQL test below bypasses memory.py on purpose.
"""

import pytest
from fastapi.testclient import TestClient

from backend import access, collections_ as cols, db
from tests.test_memory import m  # noqa: F401  (fixture)


@pytest.fixture
def hr(m):  # noqa: F811
    """An HR collection limited to an HR group with Hana in it; Sam is an editor outside it."""
    hana = access.set_member("hana@example.com", "editor")
    sam = access.set_member("sam@example.com", "editor")
    boss = access.set_member("boss@example.com", "admin")
    collection = cols.create_collection("HR")
    group = cols.create_group("HR team")
    cols.add_group_member(group["id"], "hana@example.com")
    cols.set_collection_groups(collection["id"], [group["id"]])
    open_ = cols.create_collection("Sales")

    alice, acme = m.upsert_node("Alice", "person"), m.upsert_node("Acme", "org")
    public = m.insert_edge(alice["id"], acme["id"], "works_at", fact_text="Alice works at Acme")
    with db.use_collection(collection["id"]):
        salary = m.upsert_node("Salary band 4", "thing")
        secret = m.insert_edge(alice["id"], salary["id"], "paid_in", fact_text="Alice is paid in band 4")
    return {
        "m": m, "collection": collection, "group": group, "sales": open_,
        "hana": cols.readable_for(hana["user_id"], "editor"),
        "sam": cols.readable_for(sam["user_id"], "editor"),
        "boss": cols.readable_for(boss["user_id"], "admin"),
        "alice": alice, "salary": salary, "public": public, "secret": secret,
    }


def test_who_may_read_what(hr):
    assert set(hr["hana"]) == {str(hr["collection"]["id"]), str(hr["sales"]["id"])}
    assert hr["sam"] == (str(hr["sales"]["id"]),)  # Sales has no groups: open to every member
    assert hr["boss"] is None  # admins read every collection


def test_facts_outside_your_collections_are_invisible(hr):
    mem = hr["m"]
    with db.use_collections(hr["sam"]):
        assert [e["id"] for e in mem.get_all_edges()] == [hr["public"]["id"]]
        assert mem.get_active_edges(hr["alice"]["id"], "paid_in") == []
        names = {n["content"] for n in mem.get_all_nodes()}
        assert names == {"Alice", "Acme"}  # "Salary band 4" was first stored in HR and has no readable fact
        assert mem.get_node(hr["salary"]["id"]) is None
        assert all(e["collection_id"] is None for e in mem.get_audit_log())
    with db.use_collections(hr["hana"]):
        assert {e["id"] for e in mem.get_all_edges()} == {hr["public"]["id"], hr["secret"]["id"]}
        assert mem.get_node(hr["salary"]["id"]) is not None


def test_shared_entities_appear_through_readable_facts(hr):
    mem = hr["m"]
    with db.use_collection(hr["sales"]["id"]):
        mem.insert_edge(hr["salary"]["id"], hr["alice"]["id"], "mentioned_by")
    with db.use_collections(hr["sam"]):
        assert mem.get_node(hr["salary"]["id"]) is not None


def test_hidden_facts_cannot_be_changed(hr):
    mem = hr["m"]
    with db.use_collections(hr["sam"]):
        mem.update_edge_invalid_at(hr["secret"]["id"], "2030-01-01T00:00:00+00:00")
        mem.update_edge_fact_text(hr["secret"]["id"], "hijacked")
        with pytest.raises(ValueError, match="collections you can't read"):
            mem.delete_node(hr["alice"]["id"])
        with pytest.raises(ValueError, match="collections you can't read"):
            mem.merge_nodes(hr["alice"]["id"], mem.upsert_node("Acme", "org")["id"])
    secret = next(e for e in mem.get_all_edges() if e["id"] == hr["secret"]["id"])
    assert (secret["invalid_at"], secret["fact_text"]) == (None, "Alice is paid in band 4")


def test_writing_needs_a_readable_collection(hr):
    with db.use_collections(hr["sam"]):
        with pytest.raises(ValueError, match="No collection 'HR'"):
            cols.resolve_writable("HR")
        assert cols.resolve_writable("Sales") == str(hr["sales"]["id"])
        assert cols.resolve_writable("") is None
    with db.use_collections(hr["hana"]):
        assert cols.resolve_writable("HR") == str(hr["collection"]["id"])


def test_collection_management(hr):
    listed = {c["name"]: c for c in cols.list_collections()}
    assert listed["HR"]["facts"] == 1 and [g["name"] for g in listed["HR"]["groups"]] == ["HR team"]
    assert listed["Sales"]["groups"] == []
    with pytest.raises(ValueError, match="already exists"):
        cols.create_collection("HR")
    with pytest.raises(ValueError, match="only be deleted when empty"):
        cols.delete_collection(hr["collection"]["id"])
    assert cols.delete_collection(hr["sales"]["id"]) is True
    groups = cols.list_groups()
    assert [mbr["email"] for mbr in groups[0]["members"]] == ["hana@example.com"]
    with pytest.raises(ValueError, match="not a member"):
        cols.add_group_member(hr["group"]["id"], "stranger@example.com")
    # Removing someone from the workspace takes them out of its groups.
    hana = access.member_id_by_email("hana@example.com")
    access.remove_member(hana)
    assert cols.list_groups()[0]["members"] == []


def test_postgres_policy_hides_facts_without_the_data_layer(hr):
    if db.dialect() != "postgres":
        pytest.skip("row-level security is PostgreSQL only")
    with db.use_collections(hr["sam"]), db.transaction() as tx:
        ids = {r["id"] for r in tx.query("SELECT id FROM edges")}
        assert ids == {hr["public"]["id"]}
        assert tx.execute("UPDATE edges SET fact_text = 'x' WHERE id = ?", (hr["secret"]["id"],)) == 0
        assert all(r["collection_id"] is None for r in tx.query("SELECT collection_id FROM audit_log"))
    with db.use_collections(()), db.transaction() as tx:
        assert {r["id"] for r in tx.query("SELECT id FROM edges")} == {hr["public"]["id"]}


def test_api_stores_into_a_collection_and_hides_it(hr, monkeypatch):
    from backend import main

    monkeypatch.delenv("ENGRAM_API_KEY", raising=False)
    captured = {}

    def fake_ingest(text):
        captured["collection"] = db.current_collection()
        return {"nodes_stored": 0, "edges_stored": 0, "node_ids": []}

    monkeypatch.setattr(main, "_ingest_text", fake_ingest)
    sam = access.Principal("user:sam@example.com", db.DEFAULT_WORKSPACE_ID,
                           access.ROLE_SCOPES["editor"], "editor", hr["sam"])
    monkeypatch.setattr(main.access, "authenticate", lambda *a, **k: sam)
    client = TestClient(main.app)

    assert [c["name"] for c in client.get("/collections").json()["collections"]] == ["Sales"]
    assert client.post("/memory", json={"text": "x", "collection": "HR"}).status_code == 422
    assert client.post("/memory", json={"text": "x", "collection": "Sales"}).status_code == 200
    assert captured["collection"] == str(hr["sales"]["id"])
    edges = client.get("/graph").json()["edges"]
    assert [e["id"] for e in edges] == [hr["public"]["id"]]
    assert client.get("/workspace/collections").status_code == 403  # editors cannot manage collections


def test_upload_job_reads_and_writes_as_its_creator(hr, monkeypatch):
    from backend import main

    seen = []

    def fake_ingest(text):
        seen.append((db.current_collection(), db.current_collections()))
        return {"nodes_stored": 1, "edges_stored": 1, "relationships_skipped": 0, "node_ids": []}

    monkeypatch.setattr(main, "_ingest_text", fake_ingest)
    job = {"id": "j", "payload": {"chunks": ["a", "b"], "collection_id": str(hr["sales"]["id"]),
                                  "readable": list(hr["sam"])}, "progress": {}}
    main._run_ingest_job(job, lambda progress: None)
    assert seen == [(str(hr["sales"]["id"]), hr["sam"])] * 2
