"""
Tests for the workspace endpoints: /graph, /memory/upload, /review.

The modules that main.py holds (memory, graph, upload, ai) are patched
directly on the imported main module, so these tests do not depend on the
order in which other test files import the app.
"""

import os
from unittest.mock import MagicMock, patch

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
        mem.update_node_strength.assert_not_called()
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
    """Uploads are queued as background jobs; the worker is tested in test_jobs.py."""

    @pytest.fixture
    def queued(self):
        calls = []

        def fake_create(filename, mime, content):
            calls.append((filename, mime, content))
            return {"job_id": f"j{len(calls)}", "source_id": f"s{len(calls)}", "filename": filename}

        with patch.object(main.jobs, "create_upload", side_effect=fake_create):
            yield calls

    def test_single_file_is_queued(self, queued):
        res = client.post("/memory/upload", files={"file": ("doc.pdf", b"%PDF", "application/pdf")})
        assert res.status_code == 202
        assert res.json() == {"jobs": [{"job_id": "j1", "source_id": "s1", "filename": "doc.pdf"}], "rejected": []}
        assert queued == [("doc.pdf", "application/pdf", b"%PDF")]

    def test_many_files_at_once(self, queued):
        files = [("files", (f"f{i}.txt", f"text {i}".encode(), "text/plain")) for i in range(5)]
        res = client.post("/memory/upload", files=files)
        assert res.status_code == 202
        assert [j["filename"] for j in res.json()["jobs"]] == [f"f{i}.txt" for i in range(5)]

    def test_unsupported_and_empty_files_are_rejected_others_queued(self, queued):
        files = [("files", ("ok.md", b"# hi", "text/markdown")),
                 ("files", ("x.exe", b"MZ", "application/octet-stream")),
                 ("files", ("old.doc", b"\xd0\xcf", "application/msword")),
                 ("files", ("empty.txt", b"", "text/plain"))]
        res = client.post("/memory/upload", files=files)
        body = res.json()
        assert res.status_code == 202
        assert [j["filename"] for j in body["jobs"]] == ["ok.md"]
        assert {r["filename"] for r in body["rejected"]} == {"x.exe", "old.doc", "empty.txt"}
        assert ".docx" in next(r["error"] for r in body["rejected"] if r["filename"] == "old.doc")

    def test_only_rejected_files_is_422(self, queued):
        res = client.post("/memory/upload", files={"file": ("x.exe", b"MZ", "application/octet-stream")})
        assert res.status_code == 422
        assert queued == []

    def test_file_over_the_limit_is_rejected(self, queued, monkeypatch):
        monkeypatch.setenv("ENGRAM_MAX_UPLOAD_MB", "1")
        big = b"a" * (1024 * 1024 + 1)
        res = client.post("/memory/upload", files=[("files", ("big.txt", big, "text/plain")),
                                                   ("files", ("small.txt", b"ok", "text/plain"))])
        body = res.json()
        assert [j["filename"] for j in body["jobs"]] == ["small.txt"]
        assert "larger than 1 MB" in body["rejected"][0]["error"]

    def test_no_files_is_422(self, queued):
        assert client.post("/memory/upload").status_code == 422

    def test_viewer_cannot_upload(self, queued):
        from backend.context import Principal

        with patch.object(main.auth, "resolve", return_value=Principal("w", "viewer", "t")):
            res = client.post("/memory/upload", files={"file": ("a.txt", b"x", "text/plain")})
        assert res.status_code == 403
        assert queued == []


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
        mem.clear_pending_review.assert_called_once_with("p")

    def test_merge_requires_target(self, mem):
        mem.get_node.return_value = {"id": "p"}
        res = client.post("/review/p", json={"action": "merge"})
        assert res.status_code == 422
        mem.merge_nodes.assert_not_called()

    def test_merge_calls_memory(self, mem):
        mem.get_node.return_value = {"id": "p"}
        res = client.post("/review/p", json={"action": "merge", "target_id": "w"})
        assert res.status_code == 200
        mem.merge_nodes.assert_called_once_with("p", "w")

    def test_delete_calls_memory(self, mem):
        mem.get_node.return_value = {"id": "p"}
        res = client.post("/review/p", json={"action": "delete"})
        assert res.status_code == 200
        mem.delete_node.assert_called_once_with("p")

    def test_unknown_node_returns_404(self, mem):
        mem.get_node.return_value = None
        res = client.post("/review/missing", json={"action": "keep"})
        assert res.status_code == 404

    def test_invalid_action_is_rejected(self, mem):
        res = client.post("/review/p", json={"action": "explode"})
        assert res.status_code == 422
