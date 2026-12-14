"""Structured logs, request ids, /metrics and /ready."""

import json
import logging

from fastapi.testclient import TestClient

from backend import observability
from backend.main import app

client = TestClient(app)


def test_request_id_is_returned_and_reused():
    assert len(client.get("/graph").headers["X-Request-ID"]) == 32
    assert client.get("/graph", headers={"X-Request-ID": "abc-123"}).headers["X-Request-ID"] == "abc-123"
    assert client.get("/graph", headers={"X-Request-ID": "bad id!"}).headers["X-Request-ID"] != "bad id!"


def test_requests_are_logged_with_route_status_and_principal(caplog):
    with caplog.at_level(logging.INFO, logger="engram.http"):
        client.get("/jobs/00000000-0000-0000-0000-000000000000")
    record = [r for r in caplog.records if r.name == "engram.http"][-1]
    assert (record.route, record.status, record.actor) == ("/jobs/{job_id}", 404, "local")
    assert record.workspace_id and record.duration_ms >= 0


def test_json_formatter_includes_extra_fields_and_request_id():
    token = observability.request_id.set("rid-1")
    try:
        record = logging.LogRecord("engram.http", logging.INFO, __file__, 1, "GET %s", ("/graph",), None)
        record.status = 200
        line = json.loads(observability.JsonFormatter().format(record))
    finally:
        observability.request_id.reset(token)
    assert line["message"] == "GET /graph" and line["status"] == 200
    assert line["request_id"] == "rid-1" and line["level"] == "INFO" and line["time"]


def test_metrics_count_requests_by_route(monkeypatch):
    monkeypatch.delenv("ENGRAM_API_KEY", raising=False)
    monkeypatch.delenv("ENGRAM_METRICS_TOKEN", raising=False)
    client.get("/graph")
    body = client.get("/metrics").text
    assert 'engram_http_requests_total{method="GET",route="/graph",status="200"}' in body
    assert "engram_http_request_duration_seconds_bucket" in body
    assert 'engram_jobs{status="queued"}' in body


def test_metrics_need_the_token_on_shared_servers(monkeypatch):
    monkeypatch.setenv("ENGRAM_API_KEY", "k")
    assert client.get("/metrics").status_code == 401
    monkeypatch.setenv("ENGRAM_METRICS_TOKEN", "scrape")
    assert client.get("/metrics").status_code == 401
    assert client.get("/metrics", headers={"Authorization": "Bearer scrape"}).status_code == 200
    assert client.get("/metrics", headers={"X-API-Key": "k"}).status_code == 401


def test_ready_reports_the_database(monkeypatch):
    assert client.get("/ready").json() == {"status": "ready", "database": "sqlite"}
    from backend import db

    monkeypatch.setenv("ENGRAM_SQLITE_PATH", "/nonexistent-dir/x.db")
    db.reset_sqlite_cache()
    assert client.get("/ready").status_code == 503
