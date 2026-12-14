"""
The job queue (backend/jobs.py) on SQLite and, with ENGRAM_TEST_DATABASE_URL,
on PostgreSQL.
"""

import threading
from datetime import datetime, timedelta, timezone

import pytest

from backend import db, jobs
from tests.test_memory import m  # noqa: F401  (fixture)


@pytest.fixture
def q(m, monkeypatch):  # noqa: F811
    monkeypatch.setattr(jobs, "RETRY_BASE_SECONDS", 0)
    calls = []

    def echo(job, report):
        calls.append((job["id"], db.current_workspace(), db.current_actor()))
        report({"step": 1})
        if job["payload"].get("fail"):
            raise RuntimeError(job["payload"]["fail"])
        if job["payload"].get("permanent"):
            raise jobs.PermanentError("no point retrying")
        return {"echo": job["payload"].get("value")}

    jobs.register("echo", echo)
    yield calls
    jobs._handlers.pop("echo", None)


def test_job_runs_in_its_workspace_as_its_actor(q):
    other = __import__("backend.memory", fromlist=["x"]).create_workspace("Other")["id"]
    with db.use_workspace(other), db.use_actor("api-key:abc"):
        job = jobs.enqueue("echo", {"value": 42})
    assert jobs.get_job(job["id"]) is None  # not visible from the default workspace
    assert jobs.run_pending() == 1
    assert q == [(job["id"], other, "api-key:abc")]
    with db.use_workspace(other):
        done = jobs.get_job(job["id"])
        assert [j["id"] for j in jobs.list_jobs()] == [job["id"]]
    assert (done["status"], done["result"], done["progress"], done["attempts"]) == (
        "succeeded", {"echo": 42}, {"step": 1}, 1)
    assert done["finished_at"] and "payload" not in done


def test_failures_retry_then_fail(q):
    job = jobs.enqueue("echo", {"fail": "boom"}, max_attempts=3)
    assert jobs.run_pending() == 3
    done = jobs.get_job(job["id"])
    assert (done["status"], done["attempts"]) == ("failed", 3)
    assert done["last_error"] == "RuntimeError: boom"


def test_retry_waits_for_backoff(q, monkeypatch):
    monkeypatch.setattr(jobs, "RETRY_BASE_SECONDS", 3600)
    job = jobs.enqueue("echo", {"fail": "boom"})
    assert jobs.run_pending() == 1  # second attempt not due for an hour
    queued = jobs.get_job(job["id"])
    assert queued["status"] == "queued" and queued["attempts"] == 1
    assert datetime.fromisoformat(queued["run_after"]) > datetime.now(timezone.utc) + timedelta(minutes=59)


def test_permanent_error_fails_at_once(q):
    job = jobs.enqueue("echo", {"permanent": True})
    jobs.run_pending()
    assert (jobs.get_job(job["id"])["status"], jobs.get_job(job["id"])["attempts"]) == ("failed", 1)


def test_unknown_kind_is_refused(q):
    with pytest.raises(ValueError):
        jobs.enqueue("nope", {})


def test_stale_running_job_is_claimed_again(q):
    job = jobs.enqueue("echo", {"value": 1})
    long_ago = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
    with db.transaction(admin=True) as tx:
        tx.execute("UPDATE jobs SET status = 'running', attempts = 1, locked_at = ? WHERE id = ?", (long_ago, job["id"]))
    assert jobs.run_pending() == 1
    assert jobs.get_job(job["id"])["status"] == "succeeded"


def test_each_job_runs_once_with_parallel_workers(q):
    ids = [jobs.enqueue("echo", {"value": i})["id"] for i in range(20)]
    errors = []

    def work():
        try:
            while jobs.run_one(threading.current_thread().name) is not None:
                pass
        except Exception as exc:  # pragma: no cover - reported below
            errors.append(exc)

    threads = [threading.Thread(target=work) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, "\n".join(map(repr, errors))
    assert sorted(c[0] for c in q) == sorted(ids)
    assert {j["status"] for j in jobs.list_jobs()} == {"succeeded"}


def test_worker_threads_start_and_stop(q):
    import time

    job = jobs.enqueue("echo", {"value": "threaded"})
    assert jobs.start_workers(2) == 2
    try:
        for _ in range(100):
            if jobs.get_job(job["id"])["status"] == "succeeded":
                break
            time.sleep(0.05)
    finally:
        jobs.stop_workers()
    assert jobs.get_job(job["id"])["status"] == "succeeded"
    assert jobs._workers == []


def test_jobs_routes(q):
    from fastapi.testclient import TestClient

    from backend.main import app

    client = TestClient(app)
    job = jobs.enqueue("echo", {"value": 1})
    assert client.get(f"/jobs/{job['id']}").json()["status"] == "queued"
    assert client.get("/jobs/not-a-uuid").status_code == 404
    assert [j["id"] for j in client.get("/jobs").json()["jobs"]] == [job["id"]]
