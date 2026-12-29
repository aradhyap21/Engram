<p align="center"><img src="frontend/brand/engram-logo@2x.png" alt="Engram" height="64"></p>

# Engram

AI-powered memory engine that stores knowledge as a causal graph and retrieves it using Ebbinghaus forgetting-curve decay.

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688)
![License](https://img.shields.io/badge/license-MIT-green)

## Engram in 90 seconds

[![Engram overview: what it is, how to use it, what makes it different and where it is going](docs/media/engram-overview.gif)](docs/media/engram-overview.mp4)

What Engram is, how to use it, what makes it different from RAG, and where it's going. The preview above is a silent GIF; [**watch the full video with narration (MP4, 1080p, 90 s)**](docs/media/engram-overview.mp4). The app screens in it use demo data.

## Overview

Engram turns plain text into a structured knowledge graph. An LLM (NVIDIA NIM) extracts entities and relationships, which are resolved against existing knowledge, checked for temporal conflicts, and persisted in PostgreSQL (for example Supabase), or in a local SQLite file for development. Retrieval runs Dijkstra over edges whose weights fade over time following the Ebbinghaus forgetting curve, and an LLM can synthesize insights from the resulting paths.

## Features

- **Entity extraction** — LLM-powered extraction of entities and relationships from text
- **Entity resolution** — embedding search + LLM scoring with `MERGE` / `CREATE_NEW` / `RELATED_SUBENTITY` / `NEEDS_REVIEW` outcomes, so no silent duplicates
- **Temporal conflict detection** — exclusive facts (e.g. `lives_in`, `current_employer`) invalidate older edges instead of overwriting them
- **Decay-aware retrieval** — Ebbinghaus decay (`R = e^(-t/S)`) weakens edges over time; frequently retrieved memories grow stronger
- **Causal paths** — pure-Python multi-source Dijkstra finds the most relevant paths
- **Time- and question-aware ranking** — a newer fact outranks the one it replaced (`lives_in Seattle (2024)` over `lived_in Boston (2021)`, by `valid_at`), and paths whose relations match the question come first ("Where does … live?" → `lives_in`)
- **Insight synthesis** — LLM generates non-obvious insights from retrieved paths
- **Recursive Language Model (RLM)** — answer questions over long context by letting an LLM write code and recurse on slices of the data

## Architecture

```
Browser (frontend/)
    └── HTTP → FastAPI (backend/main.py)
            ├── ai.py                    NVIDIA NIM — extraction, embeddings, synthesis
            ├── models.py                which NVIDIA models to use (overridable)
            ├── entity_resolution_v2.py  multi-candidate entity resolution
            ├── conflict_detection.py    temporal conflict detection
            ├── graph.py                 Dijkstra + Ebbinghaus decay
            ├── memory.py                data layer (nodes, edges, review)
            ├── db.py                    PostgreSQL / SQLite connection
            ├── upload.py                PDF / Word text extraction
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
│   ├── memory.py                # Data layer
│   ├── db.py                    # PostgreSQL / SQLite connection
│   ├── upload.py                # Document parsing
│   ├── migrate.py               # Schema migrations (python -m backend.migrate)
│   ├── migrations/              # Versioned SQL, one folder per database
│   └── rlm/                     # Recursive Language Model engine & routes
├── frontend/                    # Web UI (no build step; Cytoscape.js in vendor/)
├── tests/                       # Unit tests (pytest)
│   └── integration/             # Manual end-to-end scripts (need NVIDIA_API_KEY)
├── docs/
│   ├── architecture.md          # Design & module reference
│   ├── media/                   # Narrated overview video (MP4) and its GIF preview
│   └── rlm/                     # RLM query format & security notes
├── .github/workflows/ci.yml     # CI: tests on Python 3.10/3.12/3.13 (SQLite + Postgres), lint, Docker
├── .env.example                 # Environment variable template
├── pyproject.toml               # Package metadata & tool config
├── Dockerfile                   # API + web UI image
├── docker-compose.yml           # Image + Postgres (pgvector)
├── render.yaml                  # Render deployment blueprint
├── LICENSE
└── README.md
```

## Getting Started

### Prerequisites

- Python 3.10+
- PostgreSQL 13+ with the [pgvector](https://github.com/pgvector/pgvector) extension (0.7+ recommended), for example a [Supabase](https://supabase.com) project, where it is built in (optional: without it Engram uses a local SQLite file)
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
NVIDIA_API_KEY=your-nim-api-key
DATABASE_URL=postgresql://postgres.your-project-ref:your-db-password@aws-0-region.pooler.supabase.com:5432/postgres
```

- **`DATABASE_URL`** is a PostgreSQL connection string. On Supabase: **Connect** (top bar) → **Session pooler** → copy the URI and put your database password in it. The direct connection works too where the host has IPv6; the transaction pooler (port 6543) also works. Leave `DATABASE_URL` out to use a local SQLite file (`backend/memorymesh.db`, or `ENGRAM_SQLITE_PATH`), which is fine for trying Engram on one machine. The connection string contains the database password: keep it only in `.env` (git ignores it) and in your host's secret settings.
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

The schema is created and upgraded by versioned migrations in [`backend/migrations/`](backend/migrations). The API applies any pending ones when it starts, so a new, empty database needs no setup. To apply them yourself (and start the API with `ENGRAM_AUTO_MIGRATE=0`):

```bash
python -m backend.migrate            # apply pending migrations
python -m backend.migrate --status   # list applied and pending ones
```

The migrations enable the `vector` extension; outside Supabase, a database user that may not create extensions needs a superuser to run `create extension vector;` once. Migrations are recorded in a `schema_migrations` table and applied in one transaction, so a failed upgrade changes nothing. They also enable row-level security on Supabase, which keeps the public REST API closed; Engram connects as the tables' owner, which RLS does not restrict.

<details>
<summary>Upgrading a database created by an older version</summary>

Engram used to reach Supabase through its REST API with `SUPABASE_URL` and `SUPABASE_KEY`. It now connects to Postgres directly: set `DATABASE_URL` (see Configuration) and remove the two old settings. Engram refuses to start while `SUPABASE_URL` is set without `DATABASE_URL`, so it can't silently switch to an empty SQLite file.

A database created from the old `backend/schema.sql` is adopted by the first migration as it is: the missing `reasoning` column is added and edge weights that older versions decayed in place are reset to `1.0`. No manual SQL is needed.

</details>

Without `DATABASE_URL` the backend uses a local SQLite file (`backend/memorymesh.db`, created on first use and ignored by git). It no longer switches to SQLite when Postgres is unreachable: requests answer 503 instead, so data never splits between two databases.

### Run

```bash
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

Then open **http://localhost:8000** — the API serves the web UI itself. Interactive API docs are at `http://localhost:8000/docs`.

File uploads are stored by a background worker that runs inside the API (`ENGRAM_WORKERS`, default 1 thread). To run workers in their own process instead, start the API with `ENGRAM_WORKERS=0` and run `python -m backend.jobs`; several API instances and workers can share one Postgres queue.

Use `--host 0.0.0.0` only if other machines need access, and then set `ENGRAM_API_KEY` (see [Security](#security)).

### Web UI

Open `http://localhost:8000` while the API is running. It is plain HTML, CSS and JavaScript with no build step; the graph is drawn with a bundled copy of [Cytoscape.js](https://js.cytoscape.org) (`frontend/vendor/`).

- **Graph workspace** — the whole memory graph, always visible. Brightness shows memory strength, faded edges have decayed, dashed red edges are invalidated facts. Pan, zoom, search and filter by entity type.
- **Store** — type text or drop a PDF, Word, `.txt` or `.md` file. New memories appear in the graph.
- **Ask** — find causal paths (highlighted in the graph) or synthesize an insight. The percentage next to a path is its memory strength.
- **Deep** — Recursive Language Model query over a long document (turned off on the Render deployment; see below).
- **Review** — decide on entities that entity resolution flagged: merge, keep separate or delete.
- **Node detail** — click a node for its strength, recalls, aliases, connections and forgetting curve.

A hand-drawn, rotoscoped loader plays while the app connects. The status pill in the top bar shows whether the API is reachable; click it to change the address (default `http://localhost:8000`) or enter an API key.

## Docker

The [`Dockerfile`](Dockerfile) builds one image that runs the API and the web UI, hosted or self-hosted. [`docker-compose.yml`](docker-compose.yml) starts it with its own Postgres (pgvector):

```bash
cp .env.example .env          # set NVIDIA_API_KEY and POSTGRES_PASSWORD; set ENGRAM_API_KEY if others can reach it
docker compose up --build     # http://localhost:8000
```

To use an existing database instead, run the image alone: `docker run -p 8000:8000 --env-file .env engram`. The image logs one JSON object per line, answers `/health` (alive) and `/ready` (database reachable), and serves Prometheus metrics at `/metrics` (set `ENGRAM_METRICS_TOKEN` and scrape with `Authorization: Bearer <token>`). Behind a TLS proxy, set `FORWARDED_ALLOW_IPS` to the proxy's address.

## Deploy

[`render.yaml`](render.yaml) deploys Engram to [Render](https://render.com) (free plan) straight from this repository:

1. Sign in to Render with GitHub and allow it to access this repository.
2. **New → Blueprint**, pick the repository and branch `main`.
3. Render asks for `DATABASE_URL` (on Supabase, the **Session pooler** string: Render has no IPv6) and `NVIDIA_API_KEY`; paste them from your `.env`.
4. When the service is live, copy the generated `ENGRAM_API_KEY` from its **Environment** tab.
5. Open `https://<your-service>.onrender.com`, click the status pill and paste that key.

The blueprint is set up for a public server:

- `ENGRAM_API_KEY` is **required**: the backend holds the database password, so without it anyone with the URL could read and change your memories. Without it, only the page, `/health` and the API docs (`/docs`) load; every data route answers 401.
- `ENGRAM_RLM_ENABLED=0`: the Deep tab runs model-written code, so it is off on any server others can reach ([why](docs/rlm/security.md)).
- Uvicorn trusts Render's proxy headers, so the UI works over HTTPS.

Every push to `main` redeploys. Free instances sleep when idle; the first request after that takes about 30 seconds.

## API

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Liveness probe — returns `{"status": "ok"}` |
| `/ready` | GET | Readiness probe — 200 when the database answers, 503 when not |
| `/metrics` | GET | Prometheus metrics: requests by route and status, durations, jobs by status (`ENGRAM_METRICS_TOKEN`) |
| `/memory` | POST | Store text as graph nodes and edges: `{"text", "collection"}` (`collection` optional: a name or id; its facts are readable only by its groups) |
| `/memory/retrieve?query=` | GET | Top-5 paths for a query: paths whose relations match the question first, then by memory strength; replaced facts are marked `superseded` and ranked lower |
| `/memory/synthesize?query=` | GET | LLM insight from retrieved paths (also returns the paths) |
| `/memory/upload` | POST | Queue a PDF or Word file (multipart `file`, optional `collection`) for storing; answers **202** with `{"job": …}`. Long documents are split into chunks |
| `/jobs/{id}` | GET | A background job's `status` (`queued`, `running`, `succeeded`, `failed`), `progress` (`done` of `total` chunks) and, when done, its `result` (`chunks`, `chunks_failed`, `nodes_stored`, `edges_stored`, `node_ids`) |
| `/jobs` | GET | The workspace's recent jobs |
| `/graph` | GET | Every node and edge with current decayed weights, for the UI (read-only) |
| `/review` | GET | Entities flagged `NEEDS_REVIEW`, each with its most similar existing entities |
| `/review/{id}` | POST | Resolve a review item: `{"action": "keep" \| "merge" \| "delete", "target_id": "…", "reason": "…"}` (the reason goes to the audit log) |
| `/auth/providers` | GET | The sign-in providers this server offers, and whether sign-in is required |
| `/auth/login?provider=` | GET | Starts sign-in: redirects to the provider (Google, Microsoft, Okta or another OIDC provider) |
| `/auth/callback` | GET | Where the provider sends the person back; opens a session (an HttpOnly cookie) and returns to the UI |
| `/auth/me` | GET | The signed-in person, their workspaces and role, and the current workspace |
| `/auth/workspace` | POST | Switch the session to another of the person's workspaces `{"workspace_id"}` |
| `/auth/logout` | POST | Ends the session |
| `/workspace` | GET | The workspace, actor and scopes of the key sent |
| `/workspace/keys` | GET, POST | List keys / create one `{"name", "scopes"}` (the response shows the key once); `admin` scope |
| `/workspace/keys/{id}` | DELETE | Revoke a key; `admin` scope |
| `/workspace/members` | GET, POST | List members / add or change one `{"email", "role"}`; `admin` scope |
| `/workspace/members/{user_id}` | DELETE | Remove a member; `admin` scope |
| `/collections` | GET | The collections you may read and store facts in |
| `/workspace/collections` | GET, POST | List collections (with their groups and fact counts) / create one `{"name"}`; `admin` scope |
| `/workspace/collections/{id}/groups` | POST | Limit a collection to groups `{"group_ids"}` (an empty list opens it to every member); `admin` scope |
| `/workspace/collections/{id}` | DELETE | Delete an empty collection; `admin` scope |
| `/workspace/groups` | GET, POST | List groups with their members / create one `{"name"}`; `admin` scope |
| `/workspace/groups/{id}` | DELETE | Delete a group; `admin` scope |
| `/workspace/groups/{id}/members` | POST | Add a workspace member to a group `{"email"}`; `admin` scope |
| `/workspace/groups/{id}/members/{user_id}` | DELETE | Take someone out of a group; `admin` scope |
| `/audit?entity_id=&limit=&before=` | GET | The workspace's audit log, newest first: who created, merged, edited, invalidated or deleted what, when and why, with the row before and after |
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
```

## Testing

```bash
pytest                    # unit tests (no API keys or network needed)
pytest -m integration     # tests that call the real NVIDIA API (reads NVIDIA_API_KEY from .env)
pytest --cov=backend      # with coverage (requires pytest-cov)
```

Unit tests never touch your database or NVIDIA: they use a throwaway SQLite file, even if `.env` sets `DATABASE_URL`. To also run the data-layer tests on PostgreSQL, point `ENGRAM_TEST_DATABASE_URL` at an empty, disposable database (its tables are dropped): `ENGRAM_TEST_DATABASE_URL=postgresql://postgres@localhost:5432/engram_test pytest`. CI does this.

> **Windows:** if Smart App Control is on, it blocks a compiled module of the `hypothesis` test library and pytest crashes as it finishes, hiding the summary. Run `pytest -p no:hypothesispytest`; no test uses hypothesis.

[GitHub Actions](.github/workflows/ci.yml) runs the unit tests on Python 3.10, 3.12 and 3.13 and a lint check (`ruff check backend tests --select E7,E9,F`, plus a syntax check of the frontend JavaScript) on every pull request and every push to `main`.

Integration scripts call the real NVIDIA API (a few small requests) and always use a fresh SQLite file, never your database:

```bash
python -m tests.integration.run_entity_resolution
python -m tests.integration.run_conflict_detection
```

## Security

- **Browser access** is limited to localhost and the API's own address; requests from other websites are refused. Add trusted origins with `ENGRAM_CORS_ORIGINS`.
- **API keys**: every data route takes a key in the `X-API-Key` header (or `Authorization: Bearer`). A **workspace key** (`egk_…`) works only in its workspace and only with its scopes: `read` (ask, graph, review list, audit log), `write` (store, upload, review decisions, deep query) and `admin` (manage the workspace's keys and members). `ENGRAM_API_KEY` is one key for the default workspace with every scope; while it is unset, requests without a key are allowed and act in the default workspace (local use only). Enter a key in the web UI's connection settings (the status pill). Only a hash of each key is stored.
- **Sign-in (OIDC)**: set `ENGRAM_OIDC_PROVIDERS` (a JSON list of `{"name", "issuer", "client_id", "client_secret"}`, for example Google `https://accounts.google.com`, Microsoft `https://login.microsoftonline.com/<tenant id>/v2.0` or Okta `https://<domain>.okta.com`) and `ENGRAM_SECRET_KEY`, and register `<ENGRAM_PUBLIC_URL>/auth/callback` with each provider. People then sign in from the web UI's settings. The ID token's signature, issuer, audience, expiry and nonce are checked, and PKCE is used. Once sign-in is on, a request needs a session or a key: local mode without a key ends. A person signs in to the workspaces an admin added their verified e-mail to, and works with the scopes of their role there. Sessions last 14 days and only a hash of the session token is stored.
- **Roles**: people are members of a workspace as viewer (read), editor (read, write), admin (also manages keys and members) or owner (also manages owners; a workspace always keeps one). Members are added by e-mail and get access once sign-in links their account.
- **Administration**: `python -m backend.admin` creates workspaces and keys and sets members from the server (`python -m backend.admin --help`); with an `admin` key the same is available at `/workspace/keys` and `/workspace/members`.
- **Workspaces**: every memory belongs to a workspace, and every query is limited to one. On PostgreSQL, row-level security enforces that again inside the database (requests run as the `engram_app` role the migrations create; the database user in `DATABASE_URL` needs the `CREATEROLE` privilege once, which Supabase's `postgres` user has). A request works in the workspace of the key it sent.
- **Collections**: facts can be stored in a collection (for example HR or Sales; choose it in the web UI's store form, or send `collection`). A collection limited to groups is read only by members of those groups; one without groups, and facts stored without a collection, by every member. Admins, owners and workspace API keys read every collection. People and things (entities) are shared across collections, so duplicates are still found, but a person sees an entity only through a fact they may read (or when it was first stored in a collection they may read). Retrieval, the graph, the review queue and the audit log all leave out what a person may not read, and nobody can change or delete facts they cannot see. On PostgreSQL a row-level security policy enforces this again for facts and audit entries.
- **Audit log**: every create, merge, edit, invalidate and delete is recorded (who, when, why, before and after) in the same transaction as the change; requests can add to it but never change or delete it. Read it at `/audit`.
- **Database**: only the backend connects to Postgres; the connection string never reaches the browser. On Supabase keep row-level security on so the public REST API (`anon` key) can't read or change your data.
- **RLM deep query** runs LLM-written Python. It is isolated at the OS level — no secrets in its environment, resource limits and, on Linux, no network — but it is not a hardened sandbox. On Windows only the environment, working-directory, time and output limits apply. Read [docs/rlm/security.md](docs/rlm/security.md), and set `ENGRAM_RLM_ENABLED=0` on any server other people can reach.

All settings are listed in [`.env.example`](.env.example).

## Roadmap

Engram is heading from a memory graph towards one memory for a whole company: a replacement for RAG first, then an AI CRM built on the same core. Each phase ships on its own.

| Phase | Goal | What it adds |
|---|---|---|
| **Today** | Temporal memory graph | Store text, PDFs and Word files; ask, explain and deep-query; review queue; forgetting curve |
| **0 · Foundations** (in progress) | Safe for a real company | Workspaces with row-level security, sign-in (OIDC) and roles, per-workspace API keys, access by collection, an audit log, pgvector search, background jobs, versioned migrations, Docker image, logs and metrics |
| **1 · Replace RAG** | Cited answers from company knowledge | Original documents kept; graph + vector + keyword search; answers cited from the sources; edit and forget; a versioned API and an MCP server; connectors for Google Drive / SharePoint, email and Slack / Teams |
| **2 · AI CRM** | A CRM that updates itself | Contacts, companies and deals kept up to date from emails and meetings; changes reviewed, every fact sourced; import from HubSpot / Salesforce |
| **3 · Expand** | One memory for the whole company | Other departments on the same memory; company-wide retention and "forget a person"; hosted, self-hosted or both |

## License

Released under the [MIT License](LICENSE).
