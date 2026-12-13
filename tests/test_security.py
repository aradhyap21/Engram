"""
Access control (Origin check, CORS, API key) and RLM request limits.
"""

import os
import threading
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

os.environ.setdefault("SUPABASE_URL", "http://test.supabase.co")
os.environ.setdefault("SUPABASE_KEY", "test-key")
os.environ.setdefault("NVIDIA_API_KEY", "test-nvidia-key")

import backend.main as main  # noqa: E402
import backend.rlm.routes as rlm_routes  # noqa: E402

client = TestClient(main.app)


@pytest.fixture(autouse=True)
def empty_graph(monkeypatch):
    mem = MagicMock()
    mem.get_all_nodes.return_value = []
    mem.get_all_edges.return_value = []
    monkeypatch.setattr(main, "memory", mem)
    monkeypatch.delenv("ENGRAM_API_KEY", raising=False)
    monkeypatch.delenv("ENGRAM_CORS_ORIGINS", raising=False)
    return mem


# ---------------------------------------------------------------------------
# Origin check & CORS
# ---------------------------------------------------------------------------


class TestOrigin:
    def test_requests_without_origin_are_allowed(self):
        assert client.get("/graph").status_code == 200

    @pytest.mark.parametrize("origin", ["http://localhost:8000", "http://127.0.0.1:5500", "http://[::1]:3000"])
    def test_local_origins_are_allowed(self, origin):
        assert client.get("/graph", headers={"Origin": origin}).status_code == 200

    @pytest.mark.parametrize("origin", ["https://evil.example", "null", "http://localhost.evil.example"])
    def test_foreign_origins_are_refused(self, origin):
        res = client.post("/memory", json={"text": "x"}, headers={"Origin": origin})
        assert res.status_code == 403

    def test_foreign_multipart_upload_is_refused(self):
        res = client.post(
            "/memory/upload",
            files={"file": ("a.pdf", b"%PDF", "application/pdf")},
            headers={"Origin": "https://evil.example"},
        )
        assert res.status_code == 403

    def test_foreign_origin_cannot_reach_rlm(self):
        res = client.post("/rlm/query", json={"context": "c", "query": "q"}, headers={"Origin": "https://evil.example"})
        assert res.status_code == 403

    def test_same_origin_is_allowed(self):
        # TestClient's host is "testserver".
        assert client.get("/graph", headers={"Origin": "http://testserver"}).status_code == 200

    def test_extra_origins_from_env(self, monkeypatch):
        monkeypatch.setenv("ENGRAM_CORS_ORIGINS", "https://engram.example.com, null")
        assert client.get("/graph", headers={"Origin": "https://engram.example.com"}).status_code == 200
        assert client.get("/graph", headers={"Origin": "null"}).status_code == 200

    def test_cors_preflight_only_for_allowed_origins(self):
        pre = {"Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "content-type"}
        ok = client.options("/memory", headers={"Origin": "http://localhost:5500", **pre})
        assert ok.headers.get("access-control-allow-origin") == "http://localhost:5500"
        bad = client.options("/memory", headers={"Origin": "https://evil.example", **pre})
        assert "access-control-allow-origin" not in bad.headers


# ---------------------------------------------------------------------------
# API key
# ---------------------------------------------------------------------------


class TestApiKey:
    @pytest.fixture(autouse=True)
    def key(self, monkeypatch):
        monkeypatch.setenv("ENGRAM_API_KEY", "s3cret")

    @pytest.mark.parametrize("path", ["/graph", "/review", "/memory/retrieve?query=x"])
    def test_api_routes_need_the_key(self, path):
        assert client.get(path).status_code == 401
        assert client.get(path, headers={"X-API-Key": "wrong"}).status_code == 401

    def test_header_and_bearer_are_accepted(self):
        assert client.get("/graph", headers={"X-API-Key": "s3cret"}).status_code == 200
        assert client.get("/graph", headers={"Authorization": "Bearer s3cret"}).status_code == 200

    def test_rlm_needs_the_key(self):
        assert client.post("/rlm/query", json={"context": "c", "query": "q"}).status_code == 401

    def test_health_and_ui_stay_public(self):
        assert client.get("/health").status_code == 200
        res = client.get("/")
        assert res.status_code == 200
        assert "ENGRAM" in res.text

    def test_no_key_configured_means_open(self, monkeypatch):
        monkeypatch.delenv("ENGRAM_API_KEY")
        assert client.get("/graph").status_code == 200


# ---------------------------------------------------------------------------
# RLM request limits
# ---------------------------------------------------------------------------


class TestRlmLimits:
    @pytest.mark.parametrize("field, value", [
        ("max_wall_clock_seconds", 10_000),
        ("max_total_llm_subcalls", 1_000),
        ("max_recursion_depth", 99),
        ("max_total_tokens", 10_000_000),
        ("max_wall_clock_seconds", 0),
    ])
    def test_caps_above_server_maximum_are_rejected(self, field, value):
        res = client.post("/rlm/query", json={"context": "c", "query": "q", field: value})
        assert res.status_code == 422

    def test_oversized_context_is_rejected(self):
        res = client.post("/rlm/query", json={"context": "x" * (rlm_routes.MAX_CONTEXT_CHARS + 1), "query": "q"})
        assert res.status_code == 422

    def test_empty_query_is_rejected(self):
        assert client.post("/rlm/query", json={"context": "c", "query": ""}).status_code == 422

    def test_can_be_disabled(self, monkeypatch):
        monkeypatch.setenv("ENGRAM_RLM_ENABLED", "0")
        res = client.post("/rlm/query", json={"context": "c", "query": "q"})
        assert res.status_code == 403

    def test_busy_server_returns_429(self, monkeypatch):
        full = threading.BoundedSemaphore(1)
        full.acquire()
        monkeypatch.setattr(rlm_routes, "_slots", full)
        res = client.post("/rlm/query", json={"context": "c", "query": "q"})
        assert res.status_code == 429

    def test_valid_request_runs_with_overrides(self, monkeypatch):
        seen = {}

        class FakeEngine:
            def __init__(self, config):
                seen["config"] = config

            def query(self, context, query):
                stats = MagicMock(subcalls_made=1, recursion_depth_reached=1, tokens_used=10,
                                  elapsed_seconds=0.1, capped=False)
                return "answer", stats

        monkeypatch.setattr(rlm_routes, "RLMEngine", FakeEngine)
        res = client.post("/rlm/query", json={"context": "c", "query": "q", "max_wall_clock_seconds": 30})
        assert res.status_code == 200
        assert res.json()["answer"] == "answer"
        assert seen["config"].max_wall_clock_seconds == 30
        # The slot is released afterwards.
        assert rlm_routes._slots.acquire(blocking=False)
        rlm_routes._slots.release()


# ---------------------------------------------------------------------------
# Retrieval source finding (name match, then embedding fallback)
# ---------------------------------------------------------------------------


class TestFindSources:
    NODES = [{"id": "w", "content": "James Watt", "aliases": []}, {"id": "s", "content": "Steam engine"}]

    def test_name_match_skips_embeddings(self, empty_graph):
        fake_ai = MagicMock()
        with patch.object(main, "ai", fake_ai):
            assert main._find_sources(self.NODES, ["Watt"]) == ["w"]
        fake_ai.extract_embedding.assert_not_called()

    def test_falls_back_to_embedding_similarity(self, empty_graph):
        fake_ai = MagicMock()
        fake_ai.extract_embedding.return_value = [0.1, 0.2]
        empty_graph.get_similar_candidates.return_value = [{"id": "s"}, {"id": "s"}]
        with patch.object(main, "ai", fake_ai):
            assert main._find_sources(self.NODES, ["steam power"]) == ["s"]
        kwargs = empty_graph.get_similar_candidates.call_args.kwargs
        assert kwargs["threshold"] == main.SEMANTIC_MATCH_THRESHOLD

    def test_embedding_errors_are_ignored(self, empty_graph):
        fake_ai = MagicMock()
        fake_ai.extract_embedding.side_effect = RuntimeError("API down")
        with patch.object(main, "ai", fake_ai):
            assert main._find_sources(self.NODES, ["nothing"]) == []
