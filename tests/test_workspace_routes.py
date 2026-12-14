"""
Tests for the workspace endpoints: /graph, /memory/upload, /review.

The modules that main.py holds (memory, graph, upload, ai) are patched
directly on the imported main module, so these tests do not depend on the
order in which other test files import the app.
"""

import os
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

os.environ.setdefault("NVIDIA_API_KEY", "test-nvidia-key")

import backend.main as main  # noqa: E402

client = TestClient(main.app)


@pytest.fixture
def mem():
    m = MagicMock()
    m._parse_aliases.side_effect = lambda raw: raw if isinstance(raw, list) else []
    with patch.object(main, "memory", m):
        yield m


# ---------------------------------------------------------------------------
# GET /graph
# ---------------------------------------------------------------------------


class TestGraph:
    def test_returns_nodes_and_decayed_edges_without_embeddings(self, mem):
        mem.get_all_nodes.return_value = [
            {"id": "a", "content": "A", "entity_type": "entity", "embedding": [0.1] * 4,
             "aliases": ["a1"], "strength": 1.5, "access_count": 3, "pending_review": 0},
            {"id": "b", "content": "B", "entity_type": "entity"},
        ]
        edges = [{"id": "e", "from_id": "a", "to_id": "b", "relationship": "causes", "weight": 1.0}]
        mem.get_all_edges.return_value = edges
        fake_graph = MagicMock()
        fake_graph.apply_decay.return_value = [{**edges[0], "decayed_weight": 0.5}]

        with patch.object(main, "graph", fake_graph):
            res = client.get("/graph")

        assert res.status_code == 200
        body = res.json()
        assert [n["id"] for n in body["nodes"]] == ["a", "b"]
        assert "embedding" not in body["nodes"][0]
        assert body["nodes"][0]["aliases"] == ["a1"]
        assert body["nodes"][0]["pending_review"] is False
        assert body["edges"][0]["decayed_weight"] == 0.5
        # Read-only: no strength or weight updates.
        mem.reinforce_node.assert_not_called()
        mem.update_edge_weight.assert_not_called()

    def test_empty_graph(self, mem):
        mem.get_all_nodes.return_value = []
        mem.get_all_edges.return_value = []
        res = client.get("/graph")
        assert res.status_code == 200
        assert res.json() == {"nodes": [], "edges": []}

    def test_database_error_returns_503(self, mem):
        mem.get_all_nodes.side_effect = RuntimeError("down")
        res = client.get("/graph")
        assert res.status_code == 503


# ---------------------------------------------------------------------------
# POST /memory/upload
# ---------------------------------------------------------------------------


class TestChunking:
    def test_short_text_is_one_chunk(self):
        assert main._chunk_text("One. Two.") == ["One. Two."]

    def test_long_text_splits_on_sentences_within_limit(self):
        text = "This is a sentence. " * 400
        chunks = main._chunk_text(text, size=500)
        assert len(chunks) > 1
        assert all(len(c) <= 500 for c in chunks)
        assert all(c.endswith(".") for c in chunks)

    def test_oversized_sentence_is_hard_split(self):
        chunks = main._chunk_text("x" * 1200, size=500)
        assert [len(c) for c in chunks] == [500, 500, 200]


class TestUpload:
    """The upload answers 202 with a job; the job (run here with run_pending) stores the chunks."""

    @pytest.fixture(autouse=True)
    def _fresh_db(self, tmp_path, monkeypatch):
        from backend import db

        monkeypatch.setenv("ENGRAM_SQLITE_PATH", str(tmp_path / "jobs.db"))
        db.reset_sqlite_cache()

    def _upload(self, text="Alpha caused Beta. " * 300):
        fake_upload = MagicMock()
        fake_upload.process_uploaded_document = AsyncMock(
            return_value={"text": text, "filename": "doc.pdf"}
        )
        return patch.object(main, "upload", fake_upload)

    def _post_and_run(self):
        from backend import jobs

        res = client.post("/memory/upload", files={"file": ("doc.pdf", b"%PDF", "application/pdf")})
        assert res.status_code == 202
        job = res.json()["job"]
        assert job["status"] == "queued" and job["kind"] == "ingest_document" and "payload" not in job
        jobs.run_pending()
        return client.get(f"/jobs/{job['id']}").json()

    def test_stores_every_chunk_and_sums_counts(self):
        with self._upload(), patch.object(
            main, "_ingest_text",
            return_value={"nodes_stored": 2, "edges_stored": 1, "node_ids": ["n1", "n2"]},
        ) as ingest:
            job = self._post_and_run()

        assert job["status"] == "succeeded"
        body = job["result"]
        assert body["chunks"] == ingest.call_count >= 2
        assert body["nodes_stored"] == 2 * body["chunks"]
        assert body["edges_stored"] == body["chunks"]
        assert body["chunks_failed"] == 0
        assert body["filename"] == "doc.pdf"
        assert job["progress"]["done"] == job["progress"]["total"] == body["chunks"]

    def test_failed_chunks_are_skipped(self):
        results = [ValueError("bad"), {"nodes_stored": 1, "edges_stored": 0, "node_ids": ["n"]}]
        with self._upload("One. Two."), patch.object(main, "_chunk_text", return_value=["c1", "c2"]), \
                patch.object(main, "_ingest_text", side_effect=results):
            job = self._post_and_run()
        assert job["status"] == "succeeded"
        assert job["result"]["chunks_failed"] == 1
        assert job["result"]["nodes_stored"] == 1

    def test_all_chunks_failing_fails_the_job_without_retrying(self):
        with self._upload("One."), patch.object(main, "_ingest_text", side_effect=ValueError("bad")) as ingest:
            job = self._post_and_run()
        assert job["status"] == "failed" and job["attempts"] == 1
        assert "every chunk" in job["last_error"]
        assert ingest.call_count == 1

    def test_database_error_retries_and_resumes(self, monkeypatch):
        from backend import jobs

        monkeypatch.setattr(jobs, "RETRY_BASE_SECONDS", 0)
        ok = {"nodes_stored": 1, "edges_stored": 0, "node_ids": ["n"]}
        results = [ok, RuntimeError("database down"), ok]
        with self._upload("One. Two."), patch.object(main, "_chunk_text", return_value=["c1", "c2"]), \
                patch.object(main, "_ingest_text", side_effect=results) as ingest:
            job = self._post_and_run()
        assert job["status"] == "succeeded" and job["attempts"] == 2
        assert [c.args[0] for c in ingest.call_args_list] == ["c1", "c2", "c2"]  # c1 not repeated
        assert job["result"]["nodes_stored"] == 2
        assert job["last_error"] is None  # cleared on success

    def test_unsupported_file_returns_parser_error(self):
        from fastapi import HTTPException

        fake_upload = MagicMock()
        fake_upload.process_uploaded_document = AsyncMock(
            side_effect=HTTPException(status_code=400, detail="Unsupported file format.")
        )
        with patch.object(main, "upload", fake_upload):
            res = client.post("/memory/upload", files={"file": ("x.exe", b"MZ", "application/octet-stream")})
        assert res.status_code == 400
        assert res.json() == {"error": "Unsupported file format."}


# ---------------------------------------------------------------------------
# /review
# ---------------------------------------------------------------------------


class TestReview:
    def test_lists_pending_nodes_with_candidates_excluding_self(self, mem):
        mem.get_pending_review_nodes.return_value = [
            {"id": "p", "content": "J. Watt", "embedding": [0.1, 0.2], "source_mention": "J. Watt improved…"}
        ]
        mem.get_similar_candidates.return_value = [
            {"id": "p", "content": "J. Watt", "_similarity": 1.0},
            {"id": "w", "content": "James Watt", "entity_type": "person", "_similarity": 0.7123},
        ]
        res = client.get("/review")
        assert res.status_code == 200
        item = res.json()["items"][0]
        assert item["source_mention"] == "J. Watt improved…"
        assert item["candidates"] == [
            {"id": "w", "content": "James Watt", "entity_type": "person", "similarity": 0.712}
        ]

    def test_node_without_embedding_has_no_candidates(self, mem):
        mem.get_pending_review_nodes.return_value = [{"id": "p", "content": "X"}]
        res = client.get("/review")
        assert res.json()["items"][0]["candidates"] == []
        mem.get_similar_candidates.assert_not_called()

    def test_keep_clears_flag(self, mem):
        mem.get_node.return_value = {"id": "p"}
        res = client.post("/review/p", json={"action": "keep"})
        assert res.status_code == 200
        mem.clear_pending_review.assert_called_once_with("p", reason="review: keep")

    def test_merge_requires_target(self, mem):
        mem.get_node.return_value = {"id": "p"}
        res = client.post("/review/p", json={"action": "merge"})
        assert res.status_code == 422
        mem.merge_nodes.assert_not_called()

    def test_merge_calls_memory(self, mem):
        mem.get_node.return_value = {"id": "p"}
        res = client.post("/review/p", json={"action": "merge", "target_id": "w"})
        assert res.status_code == 200
        mem.merge_nodes.assert_called_once_with("p", "w", reason="review: merge")

    def test_delete_calls_memory(self, mem):
        mem.get_node.return_value = {"id": "p"}
        res = client.post("/review/p", json={"action": "delete"})
        assert res.status_code == 200
        mem.delete_node.assert_called_once_with("p", reason="review: delete")

    def test_unknown_node_returns_404(self, mem):
        mem.get_node.return_value = None
        res = client.post("/review/missing", json={"action": "keep"})
        assert res.status_code == 404

    def test_invalid_action_is_rejected(self, mem):
        res = client.post("/review/p", json={"action": "explode"})
        assert res.status_code == 422
