"""
End to end on a real Postgres: upload a sample corpus (txt, md, docx with a
table, PDF, a large PDF) in ONE request, let several background workers
ingest the files at the same time, and check that the graph is exactly the
one the documents describe: every entity once, every fact as an edge, each
edge tagged with the document it came from, everything connected. Then
forget one document and let retention expire another.

The LLM is replaced by the deterministic stand-in in tests/corpus.py, so
this checks the pipeline, not the model's extraction quality.
"""

from __future__ import annotations

import time
from collections import Counter

import pytest
from fastapi.testclient import TestClient

import backend.main as main
from backend import jobs, normalize
from tests import corpus

BIG_PAGES = 120
_ORIGINAL_INGEST = main._ingest_text


@pytest.fixture
def app(pg, monkeypatch):
    corpus.stub_llm(monkeypatch, main)
    monkeypatch.delenv("ENGRAM_API_KEY", raising=False)
    monkeypatch.setenv("ENGRAM_AUTH", "open")
    pool = jobs.WorkerPool(threads=3)
    pool.retention_interval = 0
    pool.start()
    yield TestClient(main.app)
    pool.stop()


def _wait_for_jobs(client, n: int, timeout: float = 180) -> list[dict]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        rows = client.get("/jobs").json()
        if len(rows) >= n and all(j["status"] in ("succeeded", "failed") for j in rows):
            return rows
        time.sleep(0.25)
    raise AssertionError(f"jobs did not finish: {client.get('/jobs').json()}")


def _graph(pg):
    nodes = pg.fetch_all("select id, content, source_id from nodes")
    edges = pg.fetch_all("select from_id, to_id, relationship, source_id from edges")
    key = {n["id"]: normalize.name_key(n["content"]) for n in nodes}
    return nodes, edges, key


def _components(nodes, edges) -> int:
    parent = {n["id"]: n["id"] for n in nodes}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for e in edges:
        parent[find(e["from_id"])] = find(e["to_id"])
    return len({find(n["id"]) for n in nodes})


def test_sample_corpus_end_to_end(app, pg):
    client = app
    docs = corpus.files(BIG_PAGES)
    all_facts = [f for _, _, facts in docs.values() for f in facts]
    want_nodes, want_edges = corpus.expected_graph(all_facts)

    # ---- many files in one request, ingested concurrently
    res = client.post("/memory/upload",
                      files=[("files", (name, data, mime)) for name, (data, mime, _) in docs.items()])
    assert res.status_code == 202, res.text
    queued = res.json()["jobs"]
    assert res.json()["rejected"] == []
    assert len(queued) == len(docs)

    done = _wait_for_jobs(client, len(docs))
    assert [j for j in done if j["status"] != "succeeded"] == []
    for j in done:
        assert j["progress_done"] == j["progress_total"] >= 1
        assert j["result"]["chunks_failed"] == 0
    assert sum(j["result"]["nodes_created"] for j in done) == len(want_nodes)  # each entity created once
    big = next(j for j in done if j["filename"] == "staff-directory.pdf")
    assert big["progress_total"] > 10  # the large PDF really was split into many chunks

    # ---- exactly the graph the documents describe
    nodes, edges, key = _graph(pg)
    dupes = [k for k, c in Counter(key.values()).items() if c > 1]
    assert dupes == [], f"duplicate entities: {dupes}"
    assert set(key.values()) == want_nodes
    got_edges = Counter((key[e["from_id"]], e["relationship"], key[e["to_id"]]) for e in edges)
    assert set(got_edges) == want_edges
    assert max(got_edges.values()) == 1, "a fact was stored twice"
    assert _components(nodes, edges) == 1, "the graph is not connected"

    # ---- every edge knows its document; /sources counts match
    sources = {s["filename"]: s for s in client.get("/sources").json()}
    assert set(sources) == set(docs)
    for name, (_, _, facts) in docs.items():
        src = sources[name]
        assert src["status"] == "ready"
        assert src["edges"] == len(corpus.expected_graph(facts)[1]), name
    assert pg.fetch_one("select count(*) as n from sources where content is not null")["n"] == 0  # bytes dropped

    # ---- shared entities were linked from several documents
    northwind = next(n for n in nodes if key[n["id"]] == "northwind")
    linked_from = {e["source_id"] for e in edges if northwind["id"] in (e["from_id"], e["to_id"])}
    assert len(linked_from) == 5

    # ---- retrieval finds facts across documents
    hit = client.get("/memory/retrieve", params={"query": "Who works with Sarah Chen?"})
    assert hit.status_code == 200, hit.text

    # ---- forget one document: its facts go; entities only it mentioned go; shared ones stay
    docx_id = sources["customers.docx"]["id"]
    res = client.delete(f"/sources/{docx_id}")
    assert res.status_code == 200, res.text
    assert res.json()["edges_deleted"] == 4
    nodes, edges, key = _graph(pg)
    assert "marcus lee" not in key.values()   # only in the docx
    assert "globex" not in key.values()       # only in the docx
    assert {"northwind", "sarah chen", "project beacon"} <= set(key.values())
    assert not any(e["source_id"] == docx_id for e in edges)
    assert client.delete(f"/sources/{docx_id}").status_code == 404

    # ---- retention: the PDF is "old", the workspace keeps 30 days
    pdf_id = sources["partners.pdf"]["id"]
    pg.execute("update sources set created_at = now() - interval '40 days' where id = %s", (pdf_id,))
    assert client.patch("/workspace", json={"retention_days": 30}).json()["retention_days"] == 30
    res = client.post("/retention/run")
    assert res.json()["sources_forgotten"] == 1
    nodes, edges, key = _graph(pg)
    assert {"initech", "dana ortiz"}.isdisjoint(key.values())
    assert "project atlas" in key.values()
    assert {s["filename"] for s in client.get("/sources").json()} == {"team.txt", "projects.md",
                                                                     "staff-directory.pdf"}
    # nothing else was touched
    remaining = Counter((key[e["from_id"]], e["relationship"], key[e["to_id"]]) for e in edges)
    keep_facts = [f for n in ("team.txt", "projects.md", "staff-directory.pdf") for f in docs[n][2]]
    assert set(remaining) == corpus.expected_graph(keep_facts)[1]

    # ---- the audit log saw all of it
    actions = Counter(a["action"] for a in client.get("/audit", params={"limit": 500}).json())
    assert actions["source.upload"] == 5
    assert actions["source.ingest"] == 5
    assert actions["source.forget"] == 1
    assert actions["source.retention"] == 1
    assert actions["workspace.update"] == 1


def test_same_entities_in_parallel_files_are_not_duplicated(app, pg):
    """Ten small files all naming the same people, uploaded together."""
    files = [("files", (f"note{i}.txt", f"Sarah Chen works_with Person {i}. Person {i} works_at Northwind.".encode(),
                        "text/plain")) for i in range(10)]
    assert app.post("/memory/upload", files=files).status_code == 202
    done = _wait_for_jobs(app, 10)
    assert {j["status"] for j in done} == {"succeeded"}
    names = Counter(normalize.name_key(n["content"]) for n in pg.fetch_all("select content from nodes"))
    assert names["sarah chen"] == 1
    assert names["northwind"] == 1
    assert len(names) == 12
    assert pg.fetch_one("select count(*) as n from edges")["n"] == 20


def test_interrupted_job_resumes_after_last_chunk(pg, monkeypatch):
    """A worker that dies mid-document: the job is reclaimed and continues, nothing is ingested twice."""
    corpus.stub_llm(monkeypatch, main)
    text = " ".join(f"Thing {i} part_of Whole {i % 3}." + " filler words here." * 30 for i in range(40)).encode()
    job = jobs.create_upload("long.txt", "text/plain", text)
    total = len(jobs.chunk_text(jobs.extract_text(text, "long.txt")))
    assert total >= 3

    real, calls = main._ingest_text, []

    def dies_after_two(chunk):
        if len(calls) == 2:
            raise KeyboardInterrupt  # the worker process is killed (not a handled failure)
        calls.append(chunk)
        return real(chunk)

    monkeypatch.setattr(main, "_ingest_text", dies_after_two)
    claimed = jobs.claim_job()
    with pytest.raises(KeyboardInterrupt):
        jobs.run_job(claimed)
    state = jobs.get_job(job["job_id"])
    assert state["status"] == "running" and state["progress_done"] == 2

    # The heartbeat goes stale; another worker reclaims the job and finishes it.
    pg.execute("update jobs set heartbeat_at = now() - interval '10 minutes' where id = %s", (job["job_id"],))
    monkeypatch.setattr(main, "_ingest_text", lambda c: (calls.append(c), real(c))[1])
    assert jobs.drain(timeout=60) == 1
    state = jobs.get_job(job["job_id"])
    assert state["status"] == "succeeded"
    assert state["progress_done"] == total
    assert len(calls) == total  # every chunk exactly once
    assert pg.fetch_one("select count(*) as n from edges")["n"] == 40


def test_failed_job_retries_then_fails_and_can_be_retried(pg, monkeypatch):
    corpus.stub_llm(monkeypatch, main)
    job = jobs.create_upload("x.txt", "text/plain", b"Alpha part_of Beta.")
    monkeypatch.setattr(main, "_ingest_text", lambda c: (_ for _ in ()).throw(RuntimeError("NIM is down")))
    for attempt in range(1, 4):
        pg.execute("update jobs set run_after = now()")
        claimed = jobs.claim_job()
        assert claimed["attempts"] == attempt
        jobs.run_job(claimed)
    state = jobs.get_job(job["job_id"])
    assert state["status"] == "failed" and "NIM is down" in state["error"]
    assert jobs.claim_job() is None

    monkeypatch.setattr(main, "_ingest_text", _ORIGINAL_INGEST)
    assert jobs.retry_job(job["job_id"])
    assert jobs.drain() == 1
    assert jobs.get_job(job["job_id"])["status"] == "succeeded"



def test_unreadable_document_fails_without_retry(pg):
    job = jobs.create_upload("broken.pdf", "application/pdf", b"%PDF-1.4 not really a pdf")
    jobs.run_job(jobs.claim_job())
    state = jobs.get_job(job["job_id"])
    assert state["status"] == "failed"
    assert pg.fetch_one("select status from sources where id = %s", (job["source_id"],))["status"] == "failed"
