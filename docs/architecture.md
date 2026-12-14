# Engram Architecture

Engram is an AI-powered memory engine. Plain text is turned into a knowledge
graph by an LLM (NVIDIA NIM, `nvidia/nemotron-3.5-lightning-30b-a3b` by default, see `backend/models.py`), stored in PostgreSQL
(for example Supabase) or a local SQLite file, and retrieved with a pure-Python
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
   ├── memory.py                nodes / edges / review queries
   ├── db.py                    PostgreSQL (DATABASE_URL) or SQLite connection, transactions
   ├── upload.py                PDF / Word text extraction (/memory/upload)
   └── rlm/                     Recursive Language Model engine (/rlm/query)
```

## Modules

### `main.py` — FastAPI application
- Loads `.env` and requires `NVIDIA_API_KEY`; the database is chosen by `DATABASE_URL` (see `db.py`).
- Checks access on every request (`access_control` middleware):
  - **Origins**: a request with an `Origin` header is refused with 403 unless the
    origin is localhost / 127.0.0.1 / `[::1]` (any port), the API's own address
    (same-origin, so the UI it serves works), or listed in `ENGRAM_CORS_ORIGINS`.
  - **Who is asking**: on `/memory`, `/graph`, `/review`, `/rlm`, `/audit`,
    `/workspace` and `/jobs` the request needs a key in `X-API-Key` (or
    `Authorization: Bearer`) or a sign-in session cookie. A workspace key
    (`egk_…`, `access.authenticate_key`) or `ENGRAM_API_KEY` gives a
    `Principal` with a workspace and scopes; a session (`sso.principal_for`)
    gives the person's current workspace and the scopes of their role. With
    neither, the request is local (default workspace, every scope) only while
    `ENGRAM_API_KEY` is unset and sign-in is off; otherwise 401.
  - **Scopes**: `GET` needs `read`, other methods `write`, `/workspace/keys`
    and `/workspace/members` `admin`; otherwise 403.
  - The request then runs inside `db.use_workspace` and `db.use_actor`.
- Mounts CORS for the same origins only (methods `GET`/`POST`/`DELETE`; headers
  `Content-Type`, `X-API-Key`, `Authorization`), and the RLM router at `/rlm`.
- Routes:
  - `GET /health` → `{"status": "ok"}`
  - `POST /memory` `{text}` → `{nodes_stored, edges_stored, node_ids}`
  - `GET /memory/retrieve?query=` → `{query, paths}`
  - `GET /memory/synthesize?query=` → `{query, insight, paths_used}`
  - `POST /memory/upload` (multipart `file`) → 202 `{job}`; the `ingest_document` job's result is `{filename, chunks, chunks_failed, nodes_stored, edges_stored, relationships_skipped, node_ids}`
  - `GET /jobs/{id}`, `GET /jobs` → background job status, progress and result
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
5. **Reinforce.** Source nodes get `strength += 0.1` and `access_count += 1`, computed by the database in one `UPDATE` (`memory.reinforce_node`), so parallel retrievals all count.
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

### Uploads
`/memory/upload` extracts text with `upload.py` (PyMuPDF for PDF, python-docx for Word),
splits it into ~3,000-character chunks on sentence boundaries, and runs the normal
ingestion pipeline on each chunk. Chunks whose extraction fails are counted and skipped.

### Review queue
Entities resolved as `NEEDS_REVIEW` are stored with `pending_review = true`.
`/review` lists them with their closest existing nodes by embedding similarity.
`keep` clears the flag; `merge` re-points the node's edges to the target, adds its
name and aliases to the target's aliases and deletes it (edges between the two are
dropped); `delete` removes the node and its edges.

### `memory.py` — data layer
- Plain SQL through `db.py`, written once with `?` placeholders for both databases.
- `db.transaction()` is one unit of work: committed on success, rolled back on
  any error. Deleting and merging a node each run in one transaction, so a
  failure leaves nothing half done. Driver errors become `db.DatabaseError`
  (a `RuntimeError`, so the API answers 503).
- **PostgreSQL** when `DATABASE_URL` is set: a `psycopg` connection pool
  (`ENGRAM_DB_POOL_SIZE`, default 10) with server-side prepared statements off,
  so the Supabase transaction pooler works.
- **SQLite** otherwise: `ENGRAM_SQLITE_PATH` (default `backend/memorymesh.db`,
  gitignored), tables created on first use, WAL mode and a busy timeout so the
  UI's overlapping requests don't fail with "database is locked". There is no
  automatic switch between the two: if Postgres is down, requests fail with 503.
- Tables come from the migrations (below).
- **Workspaces.** Every node and edge has a `workspace_id`, and every query in
  `memory.py` is limited to `db.current_workspace()` (a context variable set
  per request with `db.use_workspace`; the default workspace until API keys
  and sign-in choose one). Edges can only join nodes of their own workspace.
  On Postgres each request transaction also runs `SET LOCAL ROLE engram_app`
  and sets `engram.workspace_id`; row-level security policies on `workspaces`,
  `nodes` and `edges` then hide and refuse every other workspace's rows even
  for SQL without a workspace filter, and match nothing when no workspace is
  set. Composite foreign keys stop cross-workspace edges even for the owner.
  RLS guards against application bugs, not SQL injection: queries are always
  parameterised, and a session that runs arbitrary SQL could `RESET ROLE`.
  Migrations and workspace management use `db.transaction(admin=True)`, which
  runs as the tables' owner.
- **Access (`access.py`).** The access-control middleware resolves the key a
  request sent to a `Principal` (actor, workspace, scopes): a workspace API
  key (`egk_<prefix>_<secret>`, looked up by SHA-256 hash, revocable,
  `last_used_at` updated at most every five minutes), `ENGRAM_API_KEY`
  (default workspace, every scope), or, while `ENGRAM_API_KEY` is unset and no
  key was sent, `local` (default workspace, every scope). An unknown key is
  always 401. GET needs `read`, other methods `write`, `/workspace/*` `admin`;
  a key cannot create a key with scopes it lacks. The request then runs inside
  `db.use_workspace(principal.workspace_id)` and `db.use_actor(principal.actor)`.
  Roles (viewer, editor, admin, owner) map to the same scopes; `users`,
  `memberships` and `api_keys` come from migration 0005, and key and
  membership changes are audited. `python -m backend.admin` bootstraps
  workspaces, keys and members from the server.
- **Audit log.** Every create, update (aliases, fact text, review keep),
  merge, invalidate and delete in `memory.py` writes an `audit_log` row in the
  same transaction: `actor` (`db.current_actor()`: the request's
  principal, such as `local`, `api-key:<prefix>` or `api-key:ENGRAM_API_KEY`;
  `admin-cli` for `backend.admin`; `system` otherwise), `at`, `action`, `entity_type`,
  `entity_id`, `before` and `after` (embeddings left out) and `reason`
  (conflict-detection or resolution reasoning, or the review decision's
  reason). A merge is one entry listing the edges moved and dropped; deleting
  a node logs each of its edges too. Changes that touch nothing (another
  workspace's id, an alias already present) log nothing, and reinforcing a
  node on recall is not an edit. The log is append-only: `engram_app` has no
  UPDATE or DELETE on it, and SQLite triggers refuse both. `GET /audit` reads it.
- Rows come back as dicts with ids and timestamps as strings, `aliases` and
  `embedding` as lists and `pending_review` as a bool, whichever database is used.
- **Embeddings and similarity search.** On Postgres, `nodes.embedding` is a
  pgvector `vector` (migration 0006), and `get_similar_candidates` asks the
  database for the nearest rows by cosine distance. The column has no fixed
  size because the model is a setting, so the first search with a given size
  creates a partial HNSW index for it (`nodes_embedding_hnsw_<dims>`: `vector`
  up to 2000 dimensions, `halfvec` up to 4000; larger sizes are searched
  without an index), and pgvector 0.8's iterative scan keeps a small
  workspace's rows reachable in a shared index. Each embedding records its
  `embedding_model`, and only embeddings of the same size and model (or of
  unknown model, from before 0006) are compared. On SQLite embeddings are
  JSON and searched in Python. Retrieval and `/graph` load nodes without
  their embeddings.

### `rlm/` — Recursive Language Model engine
- Based on *Recursive Language Models* (Zhang, Kraska, Khattab).
- The orchestrating LLM writes Python that runs in a subprocess with the input
  bound to `CONTEXT_DATA`, and may call `llm_ask(data, question)` on slices.
- Bounded by recursion depth, sub-call count, wall-clock time and token caps.
- Sandboxed code gets no secrets, POSIX resource limits and (on Linux) no network;
  callers' caps are bounded and concurrency is limited. Not a hardened boundary —
  read [rlm/security.md](rlm/security.md) before exposing it.

## Data model

The tables are defined by the migrations in
[`backend/migrations/postgres`](../backend/migrations/postgres) and
[`backend/migrations/sqlite`](../backend/migrations/sqlite).

### Operations (`observability.py`, Docker)
- Logs: `ENGRAM_LOG_FORMAT=json` (the image's default) writes one JSON object
  per line; every request is logged once on `engram.http` with request id
  (`X-Request-ID`, echoed or generated), method, route template, status,
  duration, workspace and actor.
- `GET /health` is liveness; `GET /ready` checks the database (503 if down).
- `GET /metrics` (Prometheus): `engram_http_requests_total` and
  `engram_http_request_duration_seconds` by route template, `engram_jobs` by
  status. Needs `ENGRAM_METRICS_TOKEN` as a Bearer token, or answers only
  while `ENGRAM_API_KEY` is unset.
- `Dockerfile` (python:3.12-slim, non-root, healthcheck) and
  `docker-compose.yml` (image + `pgvector/pgvector:pg16`). CI builds the image
  and starts it against Postgres until `/ready` passes.

### Collections (`collections_.py`)

- Tables `collections`, `groups`, `group_members` and `collection_groups`
  (migration 0009); `edges.collection_id`, `nodes.collection_id` (where an
  entity was first stored) and `audit_log.collection_id`, all nullable
  (null = the whole workspace).
- A principal carries the collections it may read (`Principal.collections`;
  None = all). Admins, owners, API keys and local mode read all; a signed-in
  viewer or editor reads collections without groups plus those granted to
  their groups (`readable_for`). The middleware runs the request inside
  `db.use_collections`; `db.transaction` also sets `engram.collections`
  (`*` or a comma-separated id list) for the PostgreSQL policy.
- `memory._readable` filters facts and audit entries; `memory._visible_nodes`
  shows a node when its own collection is readable or a readable fact
  touches it. Entity resolution searches every node (entities are shared);
  the review queue only visible ones. Delete and merge are refused when the
  entities have facts the request cannot read.
- New facts go into `db.use_collection(...)`, set from the `collection` of
  `POST /memory` and `/memory/upload` after `resolve_writable` checks it is
  readable. Upload jobs carry the collection and the creator's readable
  list in their payload and run inside both.
- PostgreSQL: a restrictive `collection_access` policy on `edges` and
  `audit_log` (on top of `workspace_isolation`).

### Sign-in (`sso.py`)

OpenID Connect, configured by `ENGRAM_OIDC_PROVIDERS`, `ENGRAM_SECRET_KEY`
and `ENGRAM_PUBLIC_URL`.

- `GET /auth/login?provider=` fetches the provider's discovery document,
  stores `state`, `nonce` and a PKCE verifier in a signed cookie
  (`engram_oidc`, 10 minutes) and redirects.
- `GET /auth/callback` checks the state, exchanges the code, verifies the ID
  token against the provider's JWKS (signature, issuer, audience, expiry,
  nonce) and finds the user: by issuer and subject, or, on first sign-in, by a
  verified e-mail an admin added as a member. A person with no membership is
  refused.
- A session is a random token in the `engram_session` cookie (HttpOnly,
  SameSite=Lax, Secure over HTTPS); the `sessions` table keeps its SHA-256
  hash, the user, the current workspace and the expiry (14 days).
  `POST /auth/workspace` switches workspace, `POST /auth/logout` deletes it.
- Discovery documents and JWKS are cached for an hour; an unknown key id
  refetches the JWKS once.

### Background jobs (`jobs.py`)
- The `jobs` table (migration 0007) is the queue. `POST /memory/upload`
  extracts the text and chunks it in the request, then queues an
  `ingest_document` job and answers 202; the UI polls `GET /jobs/{id}` and
  shows "n/total chunks".
- Workers (`ENGRAM_WORKERS` threads started with the API, default 1, or
  `python -m backend.jobs` as a separate process) claim the oldest due job
  with `FOR UPDATE SKIP LOCKED`, so several instances share one queue. A job
  runs in the workspace and as the actor that queued it.
- Progress is saved after every chunk and doubles as a heartbeat; a job left
  `running` for 15 minutes is claimed again. A failure is retried with
  exponential backoff (5 s, 10 s, …) up to `max_attempts` (3), resuming after
  the last finished chunk; `jobs.PermanentError` (every chunk failed
  extraction) fails at once.

### Migrations (`migrate.py`)
- Numbered SQL files (`0001_baseline.sql`, `0002_….sql`), one folder per
  database with the same versions in each. Never edit one that has shipped;
  add the next number.
- `schema_migrations` records what has been applied. Pending migrations run in
  order in one transaction, so a failure applies none of them. On Postgres a
  transaction-level advisory lock serialises concurrent runs.
- The API runs them at startup (`ENGRAM_AUTO_MIGRATE=0` turns that off), the
  SQLite file is migrated when first opened, and `python -m backend.migrate`
  runs them by hand (`--status` lists them).
- `0001_baseline` uses `IF NOT EXISTS`, so databases created from the old
  `schema.sql` adopt it unchanged.

| Table | Key columns |
|-------|-------------|
| `nodes` | `id`, `content`, `entity_type`, `canonical_name`, `aliases`, `embedding`, `pending_review`, `strength`, `access_count`, `created_at` |
| `edges` | `id`, `from_id`, `to_id`, `relationship`, `fact_text`, `valid_at`, `invalid_at`, `weight`, `created_at` |

## Testing

- `tests/` — unit tests with a mocked OpenAI client (pytest + hypothesis). `test_memory.py` runs the data layer on SQLite and, when `ENGRAM_TEST_DATABASE_URL` is set, on PostgreSQL.
- `tests/integration/` — manual end-to-end scripts that call the real NVIDIA API
  and use a fresh SQLite file. They are not collected by pytest.
