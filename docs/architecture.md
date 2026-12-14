# Engram Architecture

Engram is an AI-powered memory engine. Plain text is turned into a knowledge
graph by an LLM (NVIDIA NIM, `nvidia/nemotron-3.5-lightning-30b-a3b` by default, see `backend/models.py`), stored in Postgres
with pgvector (locally or on Supabase), and retrieved with a pure-Python
Dijkstra traversal over edges weakened by Ebbinghaus forgetting-curve decay.

```
frontend/ (index.html, styles.css, app.js, loader.js + vendored Cytoscape.js)
   │  HTTP (http://localhost:8000)
   ▼
backend/main.py ── FastAPI routes, CORS, error mapping
   ├── ai.py                    NVIDIA NIM: entity extraction, embeddings, synthesis
   ├── entity_resolution_v2.py  multi-candidate entity resolution
   ├── conflict_detection.py    temporal conflict detection for exclusive relations
   ├── graph.py                 Ebbinghaus decay + multi-source Dijkstra
   ├── memory.py                Postgres data layer (db.py, migrate.py, migrations/)
   ├── context.py               the current Principal (workspace, role, actor) and source
   ├── auth.py                  request → Principal: Supabase JWT, API keys, open mode
   ├── jobs.py                  upload queue, workers, text extraction, forget, retention
   ├── admin_routes.py          /me, /workspaces, /workspace/*, /jobs, /sources, /audit, /ready, /metrics
   ├── audit.py                 audit log
   ├── ops.py                   JSON logs, request IDs, Prometheus metrics
   └── rlm/                     Recursive Language Model engine (/rlm/query)
```

## Modules

### `main.py` — FastAPI application
- Loads `.env` and requires `DATABASE_URL` and `NVIDIA_API_KEY`; applies pending migrations at startup (`ENGRAM_AUTO_MIGRATE=0` turns that off).
- A middleware gives each request an id (`X-Request-ID`, echoed back and put in every log line), records metrics, refuses foreign browser origins, and for data routes resolves the caller to a Principal (`auth.resolve`) that is stored in a context variable for the rest of the request. Startup also starts the background workers.
- Mounts CORS, the RLM router at `/rlm` and `admin_routes`.
- Routes:
  - `GET /health` → `{"status": "ok"}`
  - `POST /memory` `{text}` → `{nodes_stored, edges_stored, node_ids}`
  - `GET /memory/retrieve?query=` → `{query, paths}`
  - `GET /memory/synthesize?query=` → `{query, insight, paths_used}`
  - `POST /memory/upload` (multipart `files` and/or `file`) → `202 {jobs: [{job_id, source_id, filename}], rejected: [{filename, error}]}`
  - `GET /graph` → `{nodes, edges}` with each edge's `decayed_weight`; read-only (no strengthening)
  - `GET /review` → `{items}`: nodes with `pending_review`, each with up to 4 similar `candidates`
  - `POST /review/{id}` `{action: keep|merge|delete, target_id?}`
  - `POST /rlm/query` → see [rlm/query-structure.md](rlm/query-structure.md)
- Error mapping: `ValueError` → 422, `RuntimeError` → 503, anything else → 500.

### Ingestion pipeline (`POST /memory`, `main._ingest_text`)
1. **Extraction** — `ai.extract_entities` asks the LLM for typed entities and
   relationships with an optional `valid_at`, then normalises the output
   (`backend/normalize.py`):
   - names are trimmed and de-duplicated case-insensitively;
   - entity types are mapped onto `person, organization, place, event, concept,
     technology, product, work, other` (`company` → organization, `city` → place…);
   - relation types are snake_cased and synonyms folded onto canonical names
     (`Lives In`, `resides in`, `moved to` → `lives_in`; `works at`, `employed by`
     → `current_employer`; `worked for` → `worked_at`; `spouse of` → `married_to`);
   - `valid_at` ("2024", "2024-03", "2024-03-15") becomes an ISO timestamp;
   - relationship endpoints missing from the entity list are added to it, and
     malformed relationships and self-loops are dropped.
   Returns `{entities: [name], entity_types: {name: type}, relationships: [{from, to, type, valid_at}]}`.
2. **Entity resolution** (`main._resolve_entity`) — each entity is embedded
   (`nvidia/nemotron-3.5-embed-1b` by default) and `memory.get_similar_candidates` returns nodes
   above cosine similarity 0.60.
   - If a candidate already has this exact name, canonical name or alias, it is
     reused with no LLM call.
   - Otherwise `entity_resolution_v2.resolve_entity` scores the candidates and decides
     `MERGE` (the mention becomes an alias of the target), `CREATE_NEW`,
     `RELATED_SUBENTITY` (new node plus a `subentity_of` edge) or `NEEDS_REVIEW`
     (new node flagged `pending_review`).
   - Nothing is dropped: if resolution fails, or merges into a node that does not
     exist, the entity is stored and flagged for review. If embedding fails it is
     stored with a plain upsert.
3. **Relationships** (`main._insert_relationships`) — endpoints are matched by
   normalised name. Relations classified as *exclusive* in `RELATION_CLASSIFICATION`
   (`lives_in`, `current_employer`, `job_title`, `marital_status`, `married_to`) go
   through conflict detection with the extracted `valid_at`; the LLM chooses
   `INVALIDATE_EXISTING`, `INVALIDATE_NEW`, `KEEP_BOTH` or `MERGE_FACTS`. If conflict
   detection fails the edge is stored anyway. Edges carry `valid_at`, `invalid_at`
   and `fact_text`, so history is preserved.
4. **Response** — `{nodes_stored, edges_stored, relationships_skipped, node_ids}`.
   Skipped relationships (both ends resolve to the same node) and every fallback
   above are logged on the `engram.ingest` logger.

### Retrieval (`graph.py`, `main._find_paths`)
1. **Find where to start.** The query's entities are matched against node names
   and aliases (case- and punctuation-insensitive, whole words: "watt" matches
   "James Watt", "ai" does not match "Britain"). If nothing matches, the closest
   nodes by embedding similarity (≥ 0.80) are used instead.
2. **Drop invalidated facts.** Edges whose `invalid_at` has passed are ignored.
3. **Decay.** `decayed_weight = weight · exp(-days_elapsed / S)`, `S` = the source
   node's strength (≥ 0.001). Decay is recomputed from `weight` and `created_at`
   every time and never written back, so it cannot compound.
   **Superseded facts** are then halved: for relations that hold one value at a
   time (home, employer, job title, spouse; `graph.SINGLE_VALUE_FAMILIES`), an edge
   is superseded when another edge from the same node in the same family has a
   later `valid_at` (or, without two dates, is present tense where this one is past
   tense). So `lived_in Boston (2021)` ranks below `lives_in Seattle (2024)` even if
   it was stored later. Cumulative facts (`discovered`, `led_to`) are never affected.
4. **Rank.** Each hop costs `-ln(decayed_weight) + 0.05`, so a path's cost is
   `-ln(product of its weights)` plus a small per-hop penalty: the best path is the
   one whose links are all strongly remembered, and shorter wins ties. Edges can be
   walked backwards (+0.25) so "what caused X?" works from X. `score = e^-cost` (0–1).
5. **Reinforce.** Source nodes get `strength += 0.1` and `access_count += 1`.
6. **Match the question.** The question's words (minus the entity names in it) are
   stemmed and grouped into concepts (`graph._CONCEPT_WORDS`: residence, employment,
   role, marriage, causation, discovery). A path with a relation that matches, e.g.
   "Where does Sarah Chen live?" → `lives_in` / `lived_in`, is marked `relevant` and
   ranked as if its cost were 1.0 lower. `score` stays pure memory strength. No model
   call; a question with no relational words keeps the plain cost order.

Each path is `{path: [nodes], edges: [{id, from_id, to_id, relationship,
decayed_weight, direction, valid_at, invalid_at, superseded}], total_cost, score,
relevant}`;
`direction` is `forward` or `backward`. `/memory/synthesize` sees the dates and the
`superseded` flag, so it answers "now" questions from current facts.

### Workspaces, roles and row-level security
- Every node, edge, source, job and audit entry has a `workspace_id`. `context.Principal` (workspace, role, actor) is set per request by `auth.resolve` and per job by `jobs.run_job`; `memory.py` and `jobs.py` filter every query by it, and inserts take it from there.
- Postgres enforces the same thing: each pooled connection checkout (`db._scope`) sets `app.workspace_id` for the transaction, and the `workspace_isolation` policies (migration 0003, `FORCE ROW LEVEL SECURITY`) hide and refuse rows of other workspaces. Work that spans workspaces (claiming jobs, retention, sign-in lookups) runs in `context.system_scope()`, which sets `app.rls_bypass`. Superusers skip RLS, so production should connect as an ordinary role.
- Roles: viewer < editor < admin < owner (`auth.need(role)` → 403).
- `auth.resolve(headers)`: a Bearer JWT (when Supabase is configured) is verified with `SUPABASE_JWT_SECRET` (HS256) or the project's JWKS (RS256/ES256), audience `authenticated`; the user row is found by `sub`, or matched to an invitation by email; the first user ever becomes owner of `default`. Otherwise `X-API-Key`: `ENGRAM_API_KEY` acts as owner of any workspace; `egk_…` keys are looked up by SHA-256 hash and bound to one workspace and role. With nothing configured the server is open (owner of `default`, or of `X-Workspace`).

### Uploads and background jobs (`jobs.py`)
1. `POST /memory/upload` streams each file with a size cap (`ENGRAM_MAX_UPLOAD_MB`), stores it as a `sources` row (bytes in `content`) plus an `ingest_source` job, and answers `202` at once.
2. Workers (`WorkerPool`, `ENGRAM_WORKERS` threads in the API process, or `python -m backend.jobs`) claim jobs with `UPDATE … WHERE id = (SELECT … FOR UPDATE SKIP LOCKED)`, so any number of workers share the queue and no job runs twice at once.
3. The worker extracts text (PyMuPDF for PDF, python-docx for Word including tables, UTF-8 for text files), splits it into ~3,000-character chunks on sentence boundaries, and runs the ingestion pipeline on each chunk inside `context.from_source(source_id)`, so every node and edge it creates records its source. Progress and running totals are saved after every chunk.
4. A side thread beats `heartbeat_at` every 30 s. A job whose heartbeat is older than 2 minutes (its worker died) is claimed again and resumes after the last finished chunk.
5. Failures: a `ValueError` (unreadable file, every chunk failed) fails the job at once; anything else (the LLM is down) re-queues it with a growing delay, up to `max_attempts` (3). `POST /jobs/{id}/retry` re-runs a failed job. The uploaded bytes are deleted once the job succeeds (`ENGRAM_KEEP_UPLOADS=1` keeps them).
6. Concurrency: `_resolve_entity` holds a Postgres advisory lock on (workspace, normalised name) while it looks for and creates the entity, so two files mentioning "Sarah Chen" processed at the same moment still produce one node.

### Sources, forget and retention
- `DELETE /sources/{id}` (`jobs.forget_source`), in one transaction: deletes the source's edges, then the nodes it created that no remaining edge uses; nodes other sources also mention stay. Recorded in the audit log.
- A workspace's `retention_days` makes workers (every `ENGRAM_RETENTION_INTERVAL`, default an hour) forget sources older than that; `POST /retention/run` does it now.

### Audit log and operations
- `audit.record` appends to `audit_log` (inside the caller's transaction where there is one): uploads, ingests, forgets, retention runs, review decisions, merges, deletions, invalidated facts, member, key and workspace changes, with the actor.
- `ops.py`: `ENGRAM_LOG_FORMAT=json` logs one JSON object per line with `request_id`, `workspace_id` and `job_id` where known; `/metrics` exposes `engram_http_requests_total`, `engram_http_request_seconds` and `engram_jobs_total` for Prometheus; `/ready` checks the database.

### Review queue
Entities resolved as `NEEDS_REVIEW` are stored with `pending_review = true`.
`/review` lists them with their closest existing nodes by embedding similarity.
`keep` clears the flag; `merge` re-points the node's edges to the target, adds its
name and aliases to the target's aliases and deletes it (edges between the two are
dropped); `delete` removes the node and its edges.

### `memory.py` — data layer
- Plain SQL over a psycopg 3 connection pool (`db.py`), configured by `DATABASE_URL`. The pool opens on first use; prepared statements are off so it also works behind PgBouncer or Supabase's poolers. Database errors surface as `RuntimeError` (HTTP 503).
- Embeddings live in a pgvector column (`nodes.embedding_vec`, no fixed dimension); `get_similar_candidates` is one cosine-distance query that compares only vectors of the query's dimension, so changing the embedding model never errors.
- Recall reinforcement is one atomic `UPDATE … strength = strength + 0.1` per node (`reinforce_node`), so concurrent requests never lose increments.
- `merge_nodes` and `delete_node` run in a single transaction.
- Rows come back as dicts with string ids, ISO-8601 timestamps and list aliases.

### Migrations (`migrate.py`, `migrations/`)
- Numbered SQL files applied in order, each in its own transaction, recorded in `schema_migrations`; a Postgres advisory lock stops two instances migrating at once.
- `0001_initial_schema` creates `nodes` and `edges`, or adopts tables from the older Supabase setup by adding only missing columns.
- `0002_pgvector_embeddings` enables pgvector, adds `embedding_vec` and copies JSON embeddings into it (the JSON column is kept for rollback).
- `0003_workspaces_sources_jobs` adds workspaces, users, memberships, API keys, sources, jobs and the audit log; moves existing nodes and edges into a `default` workspace; adds `workspace_id` and `source_id` to nodes and edges; and turns on row-level security.
- `python -m backend.migrate [--status]` runs them by hand.

### `rlm/` — Recursive Language Model engine
- Based on *Recursive Language Models* (Zhang, Kraska, Khattab).
- The orchestrating LLM writes Python that runs in a subprocess with the input
  bound to `CONTEXT_DATA`, and may call `llm_ask(data, question)` on slices.
- Bounded by recursion depth, sub-call count, wall-clock time and token caps.
- Sandboxed code gets no secrets, POSIX resource limits and (on Linux) no network;
  callers' caps are bounded and concurrency is limited. Not a hardened boundary —
  read [rlm/security.md](rlm/security.md) before exposing it.

## Data model

Defined by [`backend/migrations/`](../backend/migrations/).

| Table | Key columns |
|-------|-------------|
| `nodes` | `id`, `workspace_id`, `source_id`, `content`, `entity_type`, `canonical_name`, `aliases` (jsonb), `embedding_vec` (vector), `pending_review`, `strength`, `access_count`, `created_at` |
| `edges` | `id`, `workspace_id`, `source_id`, `from_id`, `to_id`, `relationship`, `fact_text`, `valid_at`, `invalid_at`, `weight`, `created_at` |
| `workspaces` | `id`, `name`, `slug`, `retention_days` |
| `users`, `memberships` | `auth_subject` (Supabase user id), `email`; `(workspace_id, user_id, role)` |
| `api_keys` | `workspace_id`, `name`, `prefix`, `key_hash` (sha256), `role`, `last_used_at`, `revoked_at` |
| `sources` | `workspace_id`, `kind` (text / upload), `filename`, `size_bytes`, `content` (until processed), `status`, `error` |
| `jobs` | `workspace_id`, `kind`, `source_id`, `status`, `progress_done` / `progress_total`, `attempts`, `result`, `heartbeat_at` |
| `audit_log` | `workspace_id`, `actor`, `action`, `target_type`, `target_id`, `details`, `at` |

## Testing

- `tests/` — unit tests with a mocked NVIDIA client, plus database tests (`pg` fixture) against a
  throwaway Postgres named by `ENGRAM_TEST_DATABASE_URL`; without it those are skipped. CI runs them
  on a Postgres + pgvector service.
- `tests/test_pipeline_corpus.py` + `tests/corpus.py` — the full upload → workers → graph pipeline on a sample corpus with a known graph, using a deterministic stand-in for the LLM; `tests/test_auth_workspaces.py` — sign-in, keys, roles, isolation and row-level security (as a non-superuser role).
- `tests/integration/` — manual end-to-end scripts that call the real NVIDIA API. They wipe Engram's
  tables, so they only run against `ENGRAM_TEST_DATABASE_URL`. They are not collected by pytest.
