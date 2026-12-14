"""
Engram — audit log.

Every change that matters is recorded with who made it (context.actor()),
in which workspace, when, and what changed: merges, deletions, review
decisions, invalidated facts, ingested and forgotten sources, retention
runs, and changes to members, API keys and settings.
"""

from __future__ import annotations

import json
import logging

from . import context, db

logger = logging.getLogger("engram.audit")


def record(action: str, target_type: str | None = None, target_id: str | None = None,
           details: dict | None = None, conn=None, workspace_id: str | None = None) -> None:
    """Append one entry. Pass *conn* to make it part of the caller's transaction."""
    p = context.current()
    ws = workspace_id or (p.workspace_id if p else None)
    db.execute(
        "insert into audit_log (workspace_id, actor, action, target_type, target_id, details) "
        "values (%s, %s, %s, %s, %s, %s::jsonb)",
        (ws, context.actor(), action, target_type, target_id, json.dumps(details or {}, default=str)),
        conn=conn,
    )
    logger.info("audit %s %s %s", action, target_type or "", target_id or "",
                extra={"workspace_id": ws, "actor": context.actor()})


def recent(limit: int = 50, before_id: int | None = None) -> list[dict]:
    """Newest entries first for the current workspace."""
    return db.fetch_all(
        "select id, actor, action, target_type, target_id, details, at from audit_log "
        "where workspace_id = %s and (%s::bigint is null or id < %s) order by id desc limit %s",
        (context.workspace_id(), before_id, before_id, max(1, min(limit, 500))),
    )
