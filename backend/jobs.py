"""
Engram — background jobs.

Long work runs in a queue instead of inside the HTTP request: the request
stores a job and answers 202 at once, a worker thread picks the job up,
reports progress as it goes, and the UI polls ``GET /jobs/{id}``.

* **Queue**: the ``jobs`` table (migration 0007). Workers claim the oldest
  due job with ``FOR UPDATE SKIP LOCKED`` on Postgres, so several API
  instances can share one queue; SQLite serialises claims with its write lock.
* **Retries**: a job that raises is retried with exponential backoff
  (``RETRY_BASE_SECONDS`` × 2^(attempt-1)) up to ``max_attempts``; raise
  :class:`PermanentError` to fail at once. Handlers should make retries
  resume, not repeat, finished work (progress is saved for that).
* **Crashed workers**: a job left ``running`` for ``STALE_AFTER`` is claimed
  again.
* **Scope**: a job runs in the workspace, and as the actor, that queued it,
  so its changes are isolated and audited like the request's would be.

Workers start with the API (``ENGRAM_WORKERS``, default 1; 0 = none, for a
separate worker process: ``python -m backend.jobs``).
"""

from __future__ import annotations

import logging
import os
import socket
import threading
import time
import uuid
from collections.abc import Callable
from datetime import datetime, timedelta, timezone

from . import db

logger = logging.getLogger("engram.jobs")

RETRY_BASE_SECONDS = 5.0
STALE_AFTER = timedelta(minutes=15)
POLL_SECONDS = 1.0

Handler = Callable[[dict, Callable[[dict], None]], dict]
_handlers: dict[str, Handler] = {}


class PermanentError(Exception):
    """Fail the job now: retrying cannot help."""


def register(kind: str, handler: Handler) -> None:
    """``handler(job, report_progress) -> result``; ``report_progress(dict)`` saves progress."""
    _handlers[kind] = handler


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(when: datetime) -> str:
    return when.isoformat()


def _public(job: dict | None) -> dict | None:
    """A job as the API shows it (the payload can be large: left out)."""
    if job is None:
        return None
    return {k: v for k, v in job.items() if k not in ("payload", "locked_by")}


# ---------------------------------------------------------------------------
# Queueing and reading (scoped to the current workspace)
# ---------------------------------------------------------------------------


def enqueue(kind: str, payload: dict, *, max_attempts: int = 3) -> dict:
    """Queue a job in the current workspace, as the current actor."""
    if kind not in _handlers:
        raise ValueError(f"No handler for job kind '{kind}'.")
    now = _iso(_now())
    with db.transaction() as tx:
        rows = tx.query(
            "INSERT INTO jobs (id, workspace_id, kind, status, payload, progress, attempts, max_attempts, "
            "run_after, created_by, created_at, updated_at) "
            "VALUES (?, ?, ?, 'queued', ?, ?, 0, ?, ?, ?, ?, ?) RETURNING *",
            (str(uuid.uuid4()), tx.workspace_id, kind, db.json_param(payload), db.json_param({}),
             max_attempts, now, db.current_actor(), now, now),
        )
    return _public(rows[0])


def get_job(job_id: str) -> dict | None:
    try:
        uuid.UUID(str(job_id))
    except ValueError:
        return None
    with db.transaction() as tx:
        return _public(tx.one("SELECT * FROM jobs WHERE workspace_id = ? AND id = ?", (tx.workspace_id, job_id)))


def list_jobs(limit: int = 50) -> list[dict]:
    with db.transaction() as tx:
        rows = tx.query(
            "SELECT * FROM jobs WHERE workspace_id = ? ORDER BY created_at DESC LIMIT ?",
            (tx.workspace_id, max(1, min(int(limit), 200))),
        )
    return [_public(r) for r in rows]


# ---------------------------------------------------------------------------
# Running (workers: across workspaces, as the tables' owner)
# ---------------------------------------------------------------------------


def _claim(worker_id: str) -> dict | None:
    now = _now()
    lock = " FOR UPDATE SKIP LOCKED" if db.dialect() == "postgres" else ""
    with db.transaction(admin=True) as tx:
        job = tx.one(
            "SELECT * FROM jobs WHERE (status = 'queued' AND run_after <= ?) "
            "OR (status = 'running' AND locked_at < ?) ORDER BY run_after, created_at LIMIT 1" + lock,
            (_iso(now), _iso(now - STALE_AFTER)),
        )
        if job is None:
            return None
        return tx.one(
            "UPDATE jobs SET status = 'running', attempts = attempts + 1, locked_by = ?, locked_at = ?, "
            "updated_at = ? WHERE id = ? RETURNING *",
            (worker_id, _iso(now), _iso(now), job["id"]),
        )


def _report(job: dict) -> Callable[[dict], None]:
    def report(progress: dict) -> None:
        now = _iso(_now())
        with db.transaction(admin=True) as tx:
            # locked_at doubles as a heartbeat, so a long job is not taken as stale.
            tx.execute(
                "UPDATE jobs SET progress = ?, updated_at = ?, locked_at = ? WHERE id = ?",
                (db.json_param(progress), now, now, job["id"]),
            )
        job["progress"] = progress

    return report


def _finish(job_id: str, **fields) -> None:
    fields["updated_at"] = _iso(_now())
    sets = ", ".join(f"{k} = ?" for k in fields)
    values = [db.json_param(v) if k in ("result", "progress") else v for k, v in fields.items()]
    with db.transaction(admin=True) as tx:
        tx.execute(f"UPDATE jobs SET {sets}, locked_by = NULL WHERE id = ?", (*values, job_id))


def run_one(worker_id: str = "inline") -> dict | None:
    """Claim and run one due job. Returns the job as claimed, or None if none was due."""
    job = _claim(worker_id)
    if job is None:
        return None
    handler = _handlers.get(job["kind"])
    try:
        if handler is None:
            raise PermanentError(f"No handler for job kind '{job['kind']}'.")
        with db.use_workspace(job["workspace_id"]), db.use_actor(job["created_by"]):
            result = handler(job, _report(job))
    except Exception as exc:  # noqa: BLE001 - every failure is recorded on the job
        permanent = isinstance(exc, PermanentError) or job["attempts"] >= job["max_attempts"]
        message = f"{type(exc).__name__}: {exc}"
        if permanent:
            logger.warning("Job %s (%s) failed: %s", job["id"], job["kind"], message)
            _finish(job["id"], status="failed", last_error=message, finished_at=_iso(_now()))
        else:
            delay = RETRY_BASE_SECONDS * 2 ** (job["attempts"] - 1)
            logger.info("Job %s (%s) attempt %s failed, retrying in %ss: %s",
                        job["id"], job["kind"], job["attempts"], delay, message)
            _finish(job["id"], status="queued", last_error=message,
                    run_after=_iso(_now() + timedelta(seconds=delay)))
        return job
    _finish(job["id"], status="succeeded", result=result, last_error=None, finished_at=_iso(_now()))
    return job


def run_pending(limit: int = 100) -> int:
    """Run due jobs until none is left (tests, scripts). Returns how many ran."""
    ran = 0
    while ran < limit and run_one() is not None:
        ran += 1
    return ran


class _Worker(threading.Thread):
    def __init__(self, index: int, stop: threading.Event) -> None:
        super().__init__(name=f"engram-worker-{index}", daemon=True)
        self.worker_id = f"{socket.gethostname()}:{os.getpid()}:{index}"
        self._stop_event = stop

    def run(self) -> None:
        while not self._stop_event.is_set():
            try:
                ran = run_one(self.worker_id)
            except Exception:  # noqa: BLE001 - database down: wait and try again
                logger.exception("Worker %s could not claim a job", self.worker_id)
                ran = None
            if ran is None:
                self._stop_event.wait(POLL_SECONDS)


_stop = threading.Event()
_workers: list[_Worker] = []


def start_workers(count: int | None = None) -> int:
    """Start worker threads (``ENGRAM_WORKERS``, default 1). Returns how many run."""
    if count is None:
        count = int(os.getenv("ENGRAM_WORKERS", "1"))
    if _workers or count <= 0:
        return len(_workers)
    _stop.clear()
    for i in range(count):
        worker = _Worker(i, _stop)
        worker.start()
        _workers.append(worker)
    return count


def stop_workers(timeout: float = 10.0) -> None:
    _stop.set()
    for worker in _workers:
        worker.join(timeout)
    _workers.clear()


if __name__ == "__main__":
    # A dedicated worker process: python -m backend.jobs. Import the package
    # modules by name, so handlers registered by backend.main are the ones run.
    from dotenv import load_dotenv

    load_dotenv()
    logging.basicConfig(level=logging.INFO)
    import backend.main  # noqa: F401  (registers the job handlers)
    from backend import jobs as _jobs, migrate

    migrate.upgrade()
    n = _jobs.start_workers(max(1, int(os.getenv("ENGRAM_WORKERS", "1"))))
    logger.info("Running %s worker(s); Ctrl+C to stop.", n)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        _jobs.stop_workers()
