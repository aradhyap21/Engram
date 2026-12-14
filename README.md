# Engram

AI-powered memory engine that stores knowledge as a causal graph and retrieves it using Ebbinghaus forgetting-curve decay.

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688)
![License](https://img.shields.io/badge/license-MIT-green)

## Engram in 90 seconds

[![Engram overview: what it is, how to use it, what makes it different and where it is going](docs/media/engram-overview.gif)](docs/media/engram-overview.mp4)

What Engram is, how to use it, what makes it different from RAG, and where it's going. The preview above is a silent GIF; [**watch the full video with narration (MP4, 1080p, 90 s)**](docs/media/engram-overview.mp4). The app screens in it use demo data.

## Overview

Engram turns plain text into a structured knowledge graph. An LLM (NVIDIA NIM) extracts entities and relationships, which are resolved against existing knowledge, checked for temporal conflicts, and persisted in PostgreSQL (with pgvector for similarity search), locally or on Supabase. Retrieval runs Dijkstra over edges whose weights fade over time following the Ebbinghaus forgetting curve, and an LLM can synthesize insights from the resulting paths.

## Features

- **Entity extraction** — LLM-powered extraction of entities and relationships from text
- **Entity resolution** — embedding search + LLM scoring with `MERGE` / `CREATE_NEW` / `RELATED_SUBENTITY` / `NEEDS_REVIEW` outcomes, so no silent duplicates
- **Temporal conflict detection** — exclusive facts (e.g. `lives_in`, `current_employer`) invalidate older edges instead of overwriting them
- **Decay-aware retrieval** — Ebbinghaus decay (`R = e^(-t/S)`) weakens edges over time; frequently retrieved memories grow stronger
- **Causal paths** — pure-Python multi-source Dijkstra finds the most relevant paths
- **Time- and question-aware ranking** — a newer fact outranks the one it replaced (`lives_in Seattle (2024)` over `lived_in Boston (2021)`, by `valid_at`), and paths whose relations match the question come first ("Where does … live?" → `lives_in`)
- **Insight synthesis** — LLM generates non-obvious insights from retrieved paths
- **Recursive Language Model (RLM)** — answer questions over long context by letting an LLM write code and recurse on slices of the data
- **Documents in bulk** — upload many PDF, Word, text and Markdown files at once; background workers process them in parallel with live progress, resume after a crash and retry failures
- **Workspaces, roles and sign-in** — separate memories per team or client, enforced by Postgres row-level security; owner / admin / editor / viewer roles; Supabase Auth sign-in and workspace API keys
- **Sources, forgetting and retention** — every fact remembers the document it came from; forget a document and its facts go with it; set a retention period and old sources expire
- **Audit log and operations** — who uploaded, forgot, invited or changed what; JSON logs with request IDs, Prometheus `/metrics`, `/ready`, and a Docker image

## Architecture

```
Browser (frontend/)
    └── HTTP → FastAPI (backend/main.py)
            ├── ai.py                    NVIDIA NIM — extraction, embeddings, synthesis
            ├── models.py                which NVIDIA models to use (overridable)
            ├── entity_resolution_v2.py  multi-candidate entity resolution
            ├── conflict_detection.py    temporal conflict detection
            ├── graph.py                 Dijkstra + Ebbinghaus decay
            ├── memory.py                Postgres data layer (db.py pool, migrations/)
            ├── auth.py / context.py     sign-in, API keys, roles, the current workspace
            ├── jobs.py                  upload queue, background workers, forget & retention
            ├── admin_routes.py          workspaces, members, keys, sources, jobs, audit
            ├── audit.py / ops.py        audit log; logs, request IDs, metrics
            └── rlm/                     Recursive Language Model engine
```

See [docs/architecture.md](docs/architecture.md) for details.

## Project Structure

```
Engram/
├── backend/                     # FastAPI application (Python package)
│   ├── main.py                  # App entry point & routes
│   ├── ai.py                    # NVIDIA NIM client
│   ├── models.py                # NVIDIA model names (overridable via .env)
│   ├── entity_resolution_v2.py  # Entity resolution
│   ├── conflict_detection.py    # Temporal conflict detection
│   ├── graph.py                 # Decay + Dijkstra engine
│   ├── memory.py                # Data layer (entities, facts, review queue)
│   ├── db.py                    # Postgres connection pool and query helpers
│   ├── migrate.py               # Migration runner (`python -m backend.migrate`)
│   ├── migrations/              # Versioned SQL migrations (schema, pgvector, workspaces)
│   ├── context.py               # Who is acting, in which workspace (contextvars)
│   ├── auth.py                  # Supabase Auth, API keys, roles
│   ├── jobs.py                  # Upload queue & workers, text extraction, forget, retention
│   ├── admin_routes.py          # Workspace, members, API keys, sources, jobs, audit routes
│   ├── audit.py                 # Audit log
│   ├── ops.py                   # JSON logging, request IDs, Prometheus metrics
│   └── rlm/                     # Recursive Language Model engine & routes
├── frontend/                    # Web UI (no build step; Cytoscape.js in vendor/)
├── tests/                       # Unit and database tests (pytest)
│   ├── corpus.py                # Sample corpus with a known graph + deterministic LLM stand-in
│   └── integration/             # Manual end-to-end scripts (need NVIDIA_API_KEY)
├── docs/
│   ├── architecture.md          # Design & module reference
│   ├── media/                   # Narrated overview video (MP4) and its GIF preview
│   └── rlm/                     # RLM query format & security notes
├── .github/workflows/ci.yml     # CI: tests (with Postgres) on Python 3.10/3.12/3.13 + lint
├── Dockerfile                   # API + UI + workers image
├── docker-compose.yml           # Engram + Postgres 16 / pgvector
├── .env.example                 # Environment variable template
├── pyproject.toml               # Package metadata & tool config
├── render.yaml                  # Render deployment blueprint
├── LICENSE
└── README.md
```

## Getting Started

### Prerequisites

- Python 3.10+
- Postgres 16 with [pgvector](https://github.com/pgvector/pgvector): either `docker compose up -d db` locally, or a [Supabase](https://supabase.com) project (pgvector is built in)
- An [NVIDIA NIM](https://build.nvidia.com) API key

### Installation

```bash
git clone https://github.com/aradhyap21/Engram.git
cd Engram
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

### Configuration

Copy the template and fill in your values:

```bash
cp .env.example .env
```

```env
DATABASE_URL=postgresql://engram:engram@localhost:5432/engram
NVIDIA_API_KEY=your-nim-api-key
```

- **`DATABASE_URL`** is a Postgres connection string.
  - Local: `docker compose up -d db` starts Postgres 16 with pgvector, and the value above connects to it.
  - Supabase: Project Settings → Database → **Connect** → **Session pooler**, with your database password filled in and `?sslmode=require` on the end. The pooler works over IPv4; the direct connection is IPv6-only.
  - Keep it only in `.env` (git ignores it) and in your host's secret settings.
- **`NVIDIA_API_KEY`** comes from [build.nvidia.com](https://build.nvidia.com).

### Models

[`backend/models.py`](backend/models.py) picks the NVIDIA models. NVIDIA retires models without notice (a retired one answers **410 Gone**), so they can be changed in `.env` without touching code:

| Setting | Default | Used for |
|---|---|---|
| `ENGRAM_CHAT_MODEL` | `nvidia/nemotron-3.5-lightning-30b-a3b` | extraction, entity resolution, conflict detection, synthesis, RLM |
| `ENGRAM_EMBEDDING_MODEL` | `nvidia/nemotron-3.5-embed-1b` | entity matching |
| `ENGRAM_CHAT_THINKING` | `off` | Nemotron's "thinking" mode; on, it can use up the token budget and return empty answers |

A replacement chat model must support forced tool calls. If you change the embedding model on a database that already has nodes, their stored embeddings won't match the new model's.

### Database

Engram manages its own schema. On startup it applies any pending migrations from [`backend/migrations/`](backend/migrations/), each once, in order, recorded in a `schema_migrations` table. To run them by hand, or check what is applied:

```bash
python -m backend.migrate            # apply pending migrations
python -m backend.migrate --status   # list applied and pending
```

Set `ENGRAM_AUTO_MIGRATE=0` to stop the app migrating on startup, for example when a deploy step runs `python -m backend.migrate` instead.

<details>
<summary>Upgrading a database from an older version (Supabase REST setup)</summary>

Point `DATABASE_URL` at the same Supabase project and start Engram. The first migration adopts the existing `nodes` and `edges` tables: it adds only the columns they are missing and keeps every row. The second enables pgvector and copies the stored JSON embeddings into a vector column. `SUPABASE_URL` and `SUPABASE_KEY` are no longer used.

Earlier versions also wrote decayed weights back into `edges.weight` on every retrieval, so weights shrank each time. Weights are now always stored as `1.0`; undo the old damage with:

```sql
update public.edges set weight = 1.0 where weight <> 1.0;
```

</details>

### Run

```bash
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

Then open **http://localhost:8000** — the API serves the web UI itself. Interactive API docs are at `http://localhost:8000/docs`.

Use `--host 0.0.0.0` only if other machines need access, and then turn on sign-in or set `ENGRAM_API_KEY` (see [Accounts and access](#accounts-and-access)).

Or run everything in Docker (Postgres included), with `NVIDIA_API_KEY` in `.env`:

```bash
docker compose up --build
```

Uploads are processed by background workers inside the API process (`ENGRAM_WORKERS`, default 2). For big backlogs, run more workers as separate processes, on any machine that reaches the database:

```bash
python -m backend.jobs
```

### Accounts and access

Every memory lives in a **workspace**; nothing crosses between workspaces (the app filters every query, and Postgres row-level security backs that up). Each person has a role in a workspace:

| Role | Can |
|---|---|
| viewer | search, ask, see the graph, sources and jobs |
| editor | + store text, upload files, decide review items, run deep queries |
| admin | + forget sources, set retention, invite members, manage API keys, read the audit log |
| owner | + make other owners |

Ways in, chosen by configuration:

- **Open (local development)** — with no sign-in and no `ENGRAM_API_KEY` configured, anyone who can reach the server is the owner of every workspace.
- **Supabase Auth sign-in** — set `SUPABASE_URL`, `SUPABASE_ANON_KEY` and `SUPABASE_JWT_SECRET` (Supabase → Project Settings → API). The UI shows a sign-in screen (password or emailed link). The first person to sign in owns the `default` workspace; admins invite others by email in the **Admin** tab. With `ENGRAM_SIGNUP=open`, anyone who signs up gets a workspace of their own instead.
- **Workspace API keys** — admins create keys in the Admin tab (or `POST /workspace/api-keys`). A key belongs to one workspace with one role, is shown once, and is stored only as a hash. Send it as `X-API-Key: egk_…`.
- **`ENGRAM_API_KEY`** — one server-wide key that acts as an owner of every workspace (kept from earlier versions; good for scripts and single-user servers).

Pick a workspace with the `X-Workspace` header (slug or id); the UI has a switcher in the top bar.

> In production, connect as a database role **without** superuser or `BYPASSRLS`, so row-level security applies. The per-entity lock that keeps concurrent uploads from creating duplicates uses session advisory locks, so use a direct connection or Supabase's *session* pooler, not a transaction pooler.

### Web UI

Open `http://localhost:8000` while the API is running. It is plain HTML, CSS and JavaScript with no build step; the graph is drawn with a bundled copy of [Cytoscape.js](https://js.cytoscape.org) (`frontend/vendor/`).

- **Graph workspace** — the whole memory graph, always visible. Brightness shows memory strength, faded edges have decayed, dashed red edges are invalidated facts. Pan, zoom, search and filter by entity type.
- **Store** — type text, or drop any number of PDF, Word, `.txt` or `.md` files. Files are queued and processed in the background; each shows a live progress bar, and new memories appear in the graph as they finish.
- **Ask** — find causal paths (highlighted in the graph) or synthesize an insight. The percentage next to a path is its memory strength.
- **Deep** — Recursive Language Model query over a long document (turned off on the Render deployment; see below).
- **Review** — decide on entities that entity resolution flagged: merge, keep separate or delete.
- **Sources** — every document and text the graph came from, with its status and how many nodes and edges it added. **Forget** removes a source's facts, and the entities nothing else mentions.
- **Admin** (admins only) — retention period, members and roles, API keys, and the audit log.
- **Workspace switcher and sign-in** in the top bar, when the server has more than one workspace or uses Supabase Auth.
- **Node detail** — click a node for its strength, recalls, aliases, connections and forgetting curve.

A hand-drawn, rotoscoped loader plays while the app connects. The status pill in the top bar shows whether the API is reachable; click it to change the address (default `http://localhost:8000`) or enter an API key.

## Deploy

[`render.yaml`](render.yaml) deploys Engram to [Render](https://render.com) (free plan) straight from this repository:

1. Sign in to Render with GitHub and allow it to access this repository.
2. **New → Blueprint**, pick the repository and branch `main`.
3. Render asks for `DATABASE_URL` and `NVIDIA_API_KEY`; paste them from your `.env`. Use the Supabase **Session pooler** connection string: Render has no IPv6. To let people sign in, also fill in the three `SUPABASE_*` values (or leave them empty and use the API key).
4. When the service is live, copy the generated `ENGRAM_API_KEY` from its **Environment** tab.
5. Open `https://<your-service>.onrender.com`, click the status pill and paste that key.

The blueprint is set up for a public server:

- `ENGRAM_API_KEY` is **required**: the backend has full access to your database, so without it (or Supabase sign-in) anyone with the URL could read and change your memories. With either set, only the page, `/health`, `/ready`, `/metrics`, `/auth/config` and the API docs (`/docs`) load without credentials; every data route answers 401.
- `ENGRAM_RLM_ENABLED=0`: the Deep tab runs model-written code, so it is off on any server others can reach ([why](docs/rlm/security.md)).
- Uvicorn trusts Render's proxy headers, so the UI works over HTTPS.

Every push to `main` redeploys. Free instances sleep when idle; the first request after that takes about 30 seconds.

## API

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Liveness probe — returns `{"status": "ok"}` |
| `/ready` | GET | Readiness probe — checks the database |
| `/metrics` | GET | Prometheus metrics (requests, latency, jobs) |
| `/memory` | POST | Store text as graph nodes and edges |
| `/memory/retrieve?query=` | GET | Top-5 paths for a query: paths whose relations match the question first, then by memory strength; replaced facts are marked `superseded` and ranked lower |
| `/memory/synthesize?query=` | GET | LLM insight from retrieved paths (also returns the paths) |
| `/memory/upload` | POST | Queue one or more files (multipart `files`, or `file`): PDF, Word `.docx`, `.txt`, `.md`. Answers `202` with a job per file; files over `ENGRAM_MAX_UPLOAD_MB` (default 100) or of other types are listed under `rejected` |
| `/jobs`, `/jobs/{id}` | GET | Upload jobs with status, progress (`progress_done` of `progress_total` chunks) and result |
| `/jobs/{id}/retry` | POST | Re-run a failed job (editor) |
| `/sources` | GET | Documents and texts in the workspace, with node and edge counts |
| `/sources/{id}` | DELETE | Forget a source: its facts, and entities nothing else mentions (admin) |
| `/me`, `/workspaces` | GET | The caller's role and workspace; the workspaces they can switch to |
| `/workspaces` | POST | Create a workspace |
| `/workspace` | PATCH | Rename, or set `retention_days` (admin) |
| `/workspace/members[/{user_id}]` | GET POST PATCH DELETE | Invite by email, change roles, remove (admin) |
| `/workspace/api-keys[/{id}]` | GET POST DELETE | Create (the key is returned once) and revoke API keys (admin) |
| `/retention/run` | POST | Apply the retention period now (admin; it also runs hourly) |
| `/audit` | GET | Audit log, newest first (admin) |
| `/graph` | GET | Every node and edge with current decayed weights, for the UI (read-only) |
| `/review` | GET | Entities flagged `NEEDS_REVIEW`, each with its most similar existing entities |
| `/review/{id}` | POST | Resolve a review item: `{"action": "keep" \| "merge" \| "delete", "target_id": "…"}` |
| `/rlm/query` | POST | Recursive Language Model query over supplied context ([format](docs/rlm/query-structure.md)) |

### Example

```bash
# Store a memory
curl -X POST http://localhost:8000/memory \
  -H "Content-Type: application/json" \
  -d '{"text": "The Industrial Revolution caused urbanization and led to the invention of the steam engine by James Watt."}'

# Retrieve related paths
curl "http://localhost:8000/memory/retrieve?query=steam%20engine"

# Synthesize an insight
curl "http://localhost:8000/memory/synthesize?query=urbanization"

# Upload several documents, then follow a job
curl -F files=@handbook.pdf -F files=@contracts.docx -F files=@notes.md http://localhost:8000/memory/upload
curl http://localhost:8000/jobs/<job_id>
```

## Testing

```bash
pytest                    # unit tests (no API keys or network needed)
pytest -m integration     # tests that call the real NVIDIA API (reads NVIDIA_API_KEY from .env)
pytest --cov=backend      # with coverage (requires pytest-cov)
```

Unit tests never touch NVIDIA, and no test touches the database in `DATABASE_URL`.

`tests/test_pipeline_corpus.py` runs the whole pipeline on a sample company corpus (a `.txt`, a `.md`, a `.docx` with a table, a PDF and a 120-page PDF), uploaded in one request and ingested by three workers at once, and checks that the graph is exactly the one the documents describe: each entity once, each fact one edge tagged with its document, everything connected, then forget and retention. It replaces the LLM with a deterministic stand-in (`tests/corpus.py`), so it tests the pipeline, not the model. Generate the files to try by hand with `python -m tests.corpus OUT_DIR [PAGES]`.

Database tests run against a **throwaway** Postgres named by `ENGRAM_TEST_DATABASE_URL`: its Engram tables are dropped and re-created for each run. Without it, those tests are skipped.

```bash
docker compose up -d db
docker compose exec db createdb -U engram engram_test
ENGRAM_TEST_DATABASE_URL=postgresql://engram:engram@localhost:5432/engram_test pytest
```

> **Windows:** if Smart App Control is on, it blocks a compiled module of the `hypothesis` test library and pytest crashes as it finishes, hiding the summary. Run `pytest -p no:hypothesispytest`; no test uses hypothesis.

[GitHub Actions](.github/workflows/ci.yml) runs the whole suite, including the database tests on a Postgres + pgvector service, on Python 3.10, 3.12 and 3.13, and a lint check (`ruff check backend tests --select E7,E9,F`, plus a syntax check of the frontend JavaScript) on every pull request and every push to `main`.

Integration scripts call the real NVIDIA API (a few small requests). They wipe Engram's tables first, so they only run against `ENGRAM_TEST_DATABASE_URL` and refuse to start without it:

```bash
python -m tests.integration.run_entity_resolution
python -m tests.integration.run_conflict_detection
```

## Security

- **Browser access** is limited to localhost and the API's own address; requests from other websites are refused. Add trusted origins with `ENGRAM_CORS_ORIGINS`.
- **Sign-in and keys**: see [Accounts and access](#accounts-and-access). Without Supabase Auth or `ENGRAM_API_KEY`, the server is open; only run it that way on your own machine.
- **Workspaces** are isolated by the app and by Postgres row-level security; API keys are stored as SHA-256 hashes, shown once, and can be revoked.
- **Audit log**: uploads, forgets, retention runs, review decisions, merges, deletions, member and key changes are recorded with who did them.
- **Database**: only the backend connects to Postgres, through `DATABASE_URL`. Keep that string out of the frontend and out of git; with Supabase, the browser never needs any Supabase key.
- **RLM deep query** runs LLM-written Python. It is isolated at the OS level — no secrets in its environment, resource limits and, on Linux, no network — but it is not a hardened sandbox. On Windows only the environment, working-directory, time and output limits apply. Read [docs/rlm/security.md](docs/rlm/security.md), and set `ENGRAM_RLM_ENABLED=0` on any server other people can reach.

All settings are listed in [`.env.example`](.env.example).

## Roadmap

Engram is heading from a memory graph towards one memory for a whole company: a replacement for RAG first, then an AI CRM built on the same core.

| Stage | Goal | What it adds |
|---|---|---|
| **Today** | Temporal memory graph for a team | Store text and many PDFs / Word files at once; ask, explain and deep-query; review queue; forgetting curve; workspaces, roles, sign-in, sources, forget, retention, audit |
| **Next** | Replace RAG | Answers cited from the original documents; graph + vector + keyword search; connectors for email, Google Drive / SharePoint and Slack / Teams; an MCP server so AI agents can read and write company memory |
| **Then** | AI CRM that updates itself | Contacts, companies and deals kept up to date from emails and meetings; changes reviewed, every fact sourced; import from HubSpot / Salesforce |
| **Later** | One memory for the whole company | Collections and per-source permissions inside a workspace; SSO / SCIM; self-hosted or cloud |

Phase 0 (the foundation) is in: Postgres + pgvector, workspaces with row-level security, Supabase sign-in, roles and API keys, a background upload queue for many and very large files, sources with "forget", retention, an audit log, metrics and a Docker image.

## License

Released under the [MIT License](LICENSE).
