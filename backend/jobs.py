"""
Engram — background jobs: document ingestion and retention.

Uploads are not processed in the request. Each file becomes a `sources` row
(holding the raw bytes until processed) plus an `ingest_source` job, and the
API answers at once with the job ids. Workers then:

1. claim a job with SELECT … FOR UPDATE SKIP LOCKED, so any number of worker
   threads or processes share the queue and no job runs twice at once;
2. extract the text (PDF, Word, text, Markdown) and split it into chunks;
3. ingest the chunks one by one, saving progress after each, with a
   heartbeat. A job whose worker died (heartbeat older than
   STALE_AFTER_SECONDS) is picked up again and resumes after the last
   finished chunk;
4. retry a failed job up to max_attempts times, then mark it failed.

Workers run inside the API process (ENGRAM_WORKERS threads, default 2; 0 turns
them off) or as a separate process: `python -m backend.jobs`.

Retention: a workspace with retention_days set forgets every source older
than that, with the facts that came only from it. Workers run it every
ENGRAM_RETENTION_INTERVAL seconds (default 3600); admins can run it now.
"""

from __future__ import annotations

import io
import json
import logging
import os
import re
import threading
import time

from . import audit, context, db, ops
from .context import Principal

logger = logging.getLogger("engram.jobs")

STALE_AFTER_SECONDS = 120
HEARTBEAT_SECONDS = 30
POLL_SECONDS = 1.0
TEXT_TYPES = (".txt", ".md", ".markdown", ".csv", ".json", ".log")
SUPPORTED = (".pdf", ".docx", *TEXT_TYPES)


def max_upload_bytes() -> int:
    return int(float(os.getenv("ENGRAM_MAX_UPLOAD_MB", "100")) * 1024 * 1024)


# ----------------------------------------------------------- text extraction


def extract_text(content: bytes, filename: str) -> str:
    """Plain text from a PDF, Word (.docx) or text-like file. Unreadable files raise ValueError."""
    try:
        return _extract(content, filename)
    except ValueError:
        raise
    except Exception as exc:  # a corrupt PDF or .docx: retrying will not help
        raise ValueError(f"Could not read {filename}: {exc}") from exc


def _extract(content: bytes, filename: str) -> str:
    name = (filename or "").lower()
    if name.endswith(".pdf"):
        import pymupdf as fitz

        with fitz.open(stream=content, filetype="pdf") as doc:
            return "\n".join(page.get_text() for page in doc)
    if name.endswith(".docx"):
        import docx

        document = docx.Document(io.BytesIO(content))
        parts = [p.text for p in document.paragraphs]
        for table in document.tables:  # facts often live in tables
            for row in table.rows:
                parts.append(" | ".join(cell.text for cell in row.cells))
        return "\n".join(parts)
    if name.endswith(TEXT_TYPES):
        return content.decode("utf-8", errors="replace")
    if name.endswith(".doc"):
        raise ValueError("Old binary .doc files are not supported; save it as .docx or PDF.")
    raise ValueError(f"Unsupported file type: {filename}. Use PDF, Word (.docx), .txt or .md.")


def chunk_text(text: str, size: int = 3000) -> list[str]:
    """Split *text* into chunks of at most *size* characters on sentence boundaries."""
    text = re.sub(r"[ \t]+", " ", text)
    sentences = re.split(r"(?<=[.!?])\s+|\n{2,}", text.strip())
    chunks: list[str] = []
    current = ""
    for sentence in (s.strip() for s in sentences):
        if not sentence:
            continue
        while len(sentence) > size:
            if current:
                chunks.append(current)
                current = ""
            chunks.append(sentence[:size])
            sentence = sentence[size:]
        if current and len(current) + 1 + len(sentence) > size:
            chunks.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        chunks.append(current)
    return chunks


# ------------------------------------------------------------------ enqueue


def create_upload(filename: str, mime_type: str | None, content: bytes) -> dict:
    """Store an upload as a queued source with an ingest job; return both ids."""
    p = context.require()
    with db.transaction() as conn:
        source = db.fetch_one(
            "insert into sources (workspace_id, kind, filename, mime_type, size_bytes, content, status, created_by) "
            "values (%s, 'upload', %s, %s, %s, %s, 'queued', %s) returning id",
            (p.workspace_id, filename, mime_type, len(content), content, p.actor), conn=conn,
        )
        job = db.fetch_one(
            "insert into jobs (workspace_id, kind, source_id, created_by) values (%s, 'ingest_source', %s, %s) "
            "returning id",
            (p.workspace_id, source["id"], p.actor), conn=conn,
        )
        audit.record("source.upload", "source", source["id"],
                     {"filename": filename, "size_bytes": len(content)}, conn=conn)
    return {"job_id": job["id"], "source_id": source["id"], "filename": filename}


def create_text_source(text: str) -> str:
    """A source for text stored directly (POST /memory), so it can be forgotten too."""
    p = context.require()
    row = db.fetch_one(
        "insert into sources (workspace_id, kind, filename, size_bytes, text_chars, status, created_by) "
        "values (%s, 'text', %s, %s, %s, 'processing', %s) returning id",
        (p.workspace_id, text[:60].strip() or "text", len(text.encode()), len(text), p.actor),
    )
    return row["id"]


def finish_text_source(source_id: str, ok: bool, error: str | None = None) -> None:
    db.execute(
        "update sources set status = %s, error = %s, processed_at = now() where id = %s and workspace_id = %s",
        ("ready" if ok else "failed", error, source_id, context.workspace_id()),
    )


# -------------------------------------------------------------------- read


_JOB_COLS = ("j.id, j.kind, j.source_id, s.filename, j.status, j.progress_done, j.progress_total, j.attempts, "
             "j.max_attempts, j.error, j.result, j.created_by, j.created_at, j.started_at, j.finished_at")


def list_jobs(limit: int = 50, status: str | None = None) -> list[dict]:
    return db.fetch_all(
        f"select {_JOB_COLS} from jobs j left join sources s on s.id = j.source_id "
        "where j.workspace_id = %s and (%s::text is null or j.status = %s) order by j.created_at desc limit %s",
        (context.workspace_id(), status, status, max(1, min(limit, 500))),
    )


def get_job(job_id: str) -> dict | None:
    if not db.is_uuid(job_id):
        return None
    return db.fetch_one(
        f"select {_JOB_COLS} from jobs j left join sources s on s.id = j.source_id "
        "where j.id = %s and j.workspace_id = %s",
        (job_id, context.workspace_id()),
    )


def retry_job(job_id: str) -> bool:
    n = db.execute(
        "update jobs set status = 'queued', attempts = 0, error = null, run_after = now(), finished_at = null "
        "where id = %s and workspace_id = %s and status in ('failed', 'canceled')",
        (job_id, context.workspace_id()),
    )
    if n:
        audit.record("job.retry", "job", job_id)
    return bool(n)


def list_sources(limit: int = 200) -> list[dict]:
    return db.fetch_all(
        """select s.id, s.kind, s.filename, s.mime_type, s.size_bytes, s.text_chars, s.status, s.error,
                  s.created_by, s.created_at, s.processed_at,
                  (select count(*) from nodes n where n.source_id = s.id) as nodes,
                  (select count(*) from edges e where e.source_id = s.id) as edges
             from sources s where s.workspace_id = %s order by s.created_at desc limit %s""",
        (context.workspace_id(), max(1, min(limit, 1000))),
    )


# ------------------------------------------------------------------ forget


def forget_source(source_id: str, reason: str = "forget") -> dict | None:
    """
    Delete a source and what only it supported, in one transaction: its
    facts (edges), then nodes it created that no remaining fact uses.
    Nodes that other sources also mention are kept.
    """
    ws = context.workspace_id()
    if not db.is_uuid(source_id):
        return None
    with db.transaction() as conn:
        src = db.fetch_one("select id, filename from sources where id = %s and workspace_id = %s",
                           (source_id, ws), conn=conn)
        if src is None:
            return None
        edges = db.execute("delete from edges where source_id = %s and workspace_id = %s", (source_id, ws), conn=conn)
        nodes = db.execute(
            """delete from nodes n where n.source_id = %s and n.workspace_id = %s
                 and not exists (select 1 from edges e where e.from_id = n.id or e.to_id = n.id)""",
            (source_id, ws), conn=conn,
        )
        db.execute("update nodes set source_id = null where source_id = %s and workspace_id = %s",
                   (source_id, ws), conn=conn)
        db.execute("delete from sources where id = %s and workspace_id = %s", (source_id, ws), conn=conn)
        result = {"filename": src["filename"], "edges_deleted": edges, "nodes_deleted": nodes, "reason": reason}
        audit.record(f"source.{reason}", "source", source_id, result, conn=conn)
    return result


def run_retention(workspace_id: str | None = None) -> dict:
    """Forget sources older than each workspace's retention_days. Returns counts per workspace."""
    with context.system_scope():
        rows = db.fetch_all(
            "select id, retention_days from workspaces where retention_days is not null "
            "and (%s::uuid is null or id = %s::uuid)",
            (workspace_id, workspace_id),
        )
    summary: dict[str, dict] = {}
    for ws in rows:
        with context.acting_as(Principal(workspace_id=ws["id"], role="owner", actor="system:retention")):
            old = db.fetch_all(
                "select id from sources where workspace_id = %s and created_at < now() - make_interval(days => %s)",
                (ws["id"], ws["retention_days"]),
            )
            forgotten = [forget_source(r["id"], reason="retention") for r in old]
            summary[ws["id"]] = {"sources_forgotten": len(forgotten),
                                 "edges_deleted": sum(f["edges_deleted"] for f in forgotten if f),
                                 "nodes_deleted": sum(f["nodes_deleted"] for f in forgotten if f)}
            if forgotten:
                audit.record("retention.run", "workspace", ws["id"], summary[ws["id"]])
    return summary


# ------------------------------------------------------------------ worker


def claim_job() -> dict | None:
    """Take the next runnable job (or a stale one whose worker died)."""
    with context.system_scope():
        return db.fetch_one(
            """update jobs set status = 'running', attempts = attempts + 1, started_at = coalesce(started_at, now()),
                       heartbeat_at = now(), error = null
                 where id = (select id from jobs
                              where (status = 'queued' and run_after <= now())
                                 or (status = 'running' and heartbeat_at < now() - make_interval(secs => %s))
                              order by created_at
                              for update skip locked limit 1)
             returning id, workspace_id, kind, source_id, attempts, max_attempts, progress_done, created_by""",
            (STALE_AFTER_SECONDS,),
        )


def _heartbeat(job_id: str, done: int | None = None, total: int | None = None) -> None:
    db.execute(
        "update jobs set heartbeat_at = now(), progress_done = coalesce(%s, progress_done), "
        "progress_total = coalesce(%s, progress_total) where id = %s",
        (done, total, job_id),
    )


def _ingest_source(job: dict) -> dict:
    from . import main  # the ingestion pipeline lives in main.py; imported late to avoid a cycle

    src = db.fetch_one("select id, filename, content, status from sources where id = %s and workspace_id = %s",
                       (job["source_id"], job["workspace_id"]))
    if src is None:
        return {"skipped": "source was deleted"}
    if src["content"] is None:
        raise RuntimeError("The uploaded file is no longer stored; upload it again.")
    db.execute("update sources set status = 'processing' where id = %s", (src["id"],))
    text = extract_text(bytes(src["content"]), src["filename"] or "")
    chunks = chunk_text(text)
    if not chunks:
        raise ValueError("No text could be extracted from the document.")
    db.execute("update sources set text_chars = %s where id = %s", (len(text), src["id"]))
    _heartbeat(job["id"], total=len(chunks))

    totals = {"chunks": len(chunks), "chunks_failed": 0, "nodes_stored": 0, "edges_stored": 0,
              "relationships_skipped": 0}
    previous = db.fetch_one("select result from jobs where id = %s", (job["id"],))["result"] or {}
    for key in ("chunks_failed", "nodes_stored", "edges_stored", "relationships_skipped"):
        totals[key] = int(previous.get(key, 0))
    start = int(job["progress_done"] or 0)  # resume after the last finished chunk

    with context.from_source(src["id"]):
        for i in range(start, len(chunks)):
            try:
                r = main._ingest_text(chunks[i])
                totals["nodes_stored"] += r["nodes_stored"]
                totals["edges_stored"] += r["edges_stored"]
                totals["relationships_skipped"] += r.get("relationships_skipped", 0)
            except ValueError as exc:  # extraction failed for this chunk only
                totals["chunks_failed"] += 1
                logger.warning("Chunk %d of %s failed: %s", i + 1, src["filename"], exc)
            db.execute("update jobs set progress_done = %s, heartbeat_at = now(), result = %s::jsonb where id = %s",
                       (i + 1, json.dumps(totals), job["id"]))

    if totals["chunks_failed"] == len(chunks):
        raise ValueError("Entity extraction failed for every chunk of the document.")
    # nodes_stored counts entities touched per chunk (one entity in ten chunks
    # counts ten times); these are the ones this document added to the graph.
    totals["nodes_created"] = db.fetch_one("select count(*) as n from nodes where source_id = %s",
                                           (src["id"],))["n"]
    keep = os.getenv("ENGRAM_KEEP_UPLOADS", "0").lower() in {"1", "true", "yes", "on"}
    db.execute("update sources set status = 'ready', error = null, processed_at = now()"
               f"{'' if keep else ', content = null'} where id = %s", (src["id"],))
    audit.record("source.ingest", "source", src["id"], {"filename": src["filename"], **totals})
    return totals


HANDLERS = {"ingest_source": _ingest_source}


def run_job(job: dict) -> None:
    """Run one claimed job as the person who created it, in its workspace."""
    principal = Principal(workspace_id=job["workspace_id"], role="editor",
                          actor=job.get("created_by") or "system")
    # A slow chunk (many LLM calls) must not look like a dead worker: beat
    # every HEARTBEAT_SECONDS from a side thread while the job runs.
    beating = threading.Event()

    def beat():
        while not beating.wait(HEARTBEAT_SECONDS):
            try:
                with context.system_scope():
                    _heartbeat(job["id"])
            except RuntimeError:
                logger.warning("Heartbeat for job %s failed", job["id"])

    threading.Thread(target=beat, name=f"engram-beat-{job['id'][:8]}", daemon=True).start()
    with context.acting_as(principal):
        try:
            handler = HANDLERS[job["kind"]]
            result = handler(job)
            db.execute("update jobs set status = 'succeeded', finished_at = now(), result = %s::jsonb, error = null "
                       "where id = %s", (json.dumps(result), job["id"]))
            ops.JOBS.labels(job["kind"], "succeeded").inc()
            logger.info("Job %s (%s) succeeded", job["id"], job["kind"], extra={"job_id": job["id"]})
        except Exception as exc:  # noqa: BLE001 — any failure is recorded on the job
            final = job["attempts"] >= job["max_attempts"] or isinstance(exc, ValueError)
            logger.warning("Job %s failed (attempt %s): %s", job["id"], job["attempts"], exc,
                           extra={"job_id": job["id"]})
            try:
                db.execute(
                    "update jobs set status = %s, error = %s, run_after = now() + make_interval(secs => %s), "
                    "finished_at = case when %s then now() end where id = %s",
                    ("failed" if final else "queued", str(exc)[:2000], 5 * job["attempts"], final, job["id"]),
                )
                ops.JOBS.labels(job["kind"], "failed" if final else "retry").inc()
                if final and job.get("source_id"):
                    db.execute("update sources set status = 'failed', error = %s where id = %s",
                               (str(exc)[:2000], job["source_id"]))
            except RuntimeError:
                logger.exception("Could not record the failure of job %s", job["id"])
        finally:
            beating.set()


class WorkerPool:
    """Background threads that run queued jobs and periodic retention."""

    def __init__(self, threads: int | None = None):
        self.threads = int(os.getenv("ENGRAM_WORKERS", "2")) if threads is None else threads
        self.retention_interval = float(os.getenv("ENGRAM_RETENTION_INTERVAL", "3600"))
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []

    def start(self) -> None:
        for i in range(self.threads):
            t = threading.Thread(target=self._loop, name=f"engram-job-{i}", daemon=True)
            t.start()
            self._threads.append(t)
        if self.threads and self.retention_interval > 0:
            t = threading.Thread(target=self._retention_loop, name="engram-retention", daemon=True)
            t.start()
            self._threads.append(t)

    def stop(self, timeout: float = 10) -> None:
        self._stop.set()
        for t in self._threads:
            t.join(timeout)

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                job = claim_job()
            except RuntimeError:
                logger.exception("Could not claim a job; retrying")
                job = None
            if job is None:
                self._stop.wait(POLL_SECONDS)
                continue
            run_job(job)

    def _retention_loop(self) -> None:
        while not self._stop.wait(self.retention_interval):
            try:
                run_retention()
            except Exception:  # noqa: BLE001
                logger.exception("Retention run failed")


def drain(timeout: float = 60) -> int:
    """Run queued jobs in this thread until none are left (tests, scripts). Returns jobs run."""
    deadline, n = time.monotonic() + timeout, 0
    while time.monotonic() < deadline:
        job = claim_job()
        if job is None:
            return n
        run_job(job)
        n += 1
    return n


if __name__ == "__main__":  # a separate worker process: python -m backend.jobs
    ops.configure_logging()
    pool = WorkerPool()
    pool.threads = pool.threads or 2
    pool.start()
    logger.info("Engram worker running with %d threads", pool.threads)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        pool.stop()
