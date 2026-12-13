# Engram

AI-powered memory engine that stores knowledge as a causal graph and retrieves it using Ebbinghaus forgetting-curve decay.

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688)
![License](https://img.shields.io/badge/license-MIT-green)

## Overview

Engram turns plain text into a structured knowledge graph. An LLM (NVIDIA NIM) extracts entities and relationships, which are resolved against existing knowledge, checked for temporal conflicts, and persisted in PostgreSQL (Supabase) with a local SQLite fallback. Retrieval runs Dijkstra over edges whose weights fade over time following the Ebbinghaus forgetting curve, and an LLM can synthesize insights from the resulting paths.

## Features

- **Entity extraction** — LLM-powered extraction of entities and relationships from text
- **Entity resolution** — embedding search + LLM scoring with `MERGE` / `CREATE_NEW` / `RELATED_SUBENTITY` / `NEEDS_REVIEW` outcomes, so no silent duplicates
- **Temporal conflict detection** — exclusive facts (e.g. `lives_in`, `current_employer`) invalidate older edges instead of overwriting them
- **Decay-aware retrieval** — Ebbinghaus decay (`R = e^(-t/S)`) weakens edges over time; frequently retrieved memories grow stronger
- **Causal paths** — pure-Python multi-source Dijkstra finds the most relevant paths
- **Insight synthesis** — LLM generates non-obvious insights from retrieved paths
- **Recursive Language Model (RLM)** — answer questions over long context by letting an LLM write code and recurse on slices of the data

## Architecture

```
Browser (frontend/)
    └── HTTP → FastAPI (backend/main.py)
            ├── ai.py                    NVIDIA NIM — extraction, embeddings, synthesis
            ├── entity_resolution_v2.py  multi-candidate entity resolution
            ├── conflict_detection.py    temporal conflict detection
            ├── graph.py                 Dijkstra + Ebbinghaus decay
            ├── memory.py                Supabase / SQLite data layer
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
│   ├── entity_resolution_v2.py  # Entity resolution
│   ├── conflict_detection.py    # Temporal conflict detection
│   ├── graph.py                 # Decay + Dijkstra engine
│   ├── memory.py                # Data layer
│   ├── upload.py                # Document parsing
│   ├── schema.sql               # Database schema
│   └── rlm/                     # Recursive Language Model engine & routes
├── frontend/                    # Web UI (no build step; Cytoscape.js in vendor/)
├── tests/                       # Unit tests (pytest)
│   └── integration/             # Manual end-to-end scripts (need NVIDIA_API_KEY)
├── docs/
│   ├── architecture.md          # Design & module reference
│   ├── rlm/                     # RLM query format & security notes
│   └── reports/                 # Code-quality metrics report
├── scripts/                     # Developer tooling (radon report)
├── .env.example                 # Environment variable template
├── pyproject.toml               # Package metadata & tool config
├── LICENSE
└── README.md
```

## Getting Started

### Prerequisites

- Python 3.10+
- A [Supabase](https://supabase.com) project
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
SUPABASE_URL=https://your-project.supabase.co
SUPABASE_KEY=your-anon-key
NVIDIA_API_KEY=your-nim-api-key
```

### Database

Run [`backend/schema.sql`](backend/schema.sql) in the Supabase SQL editor.

If you created the tables before the `reasoning` column was added, run:

```sql
alter table public.nodes add column if not exists reasoning text;
```

Earlier versions wrote decayed weights back into `edges.weight` on every retrieval, so weights shrank each time. Weights are always stored as `1.0`, so you can undo that with:

```sql
update public.edges set weight = 1.0 where weight <> 1.0;
```

### Run

```bash
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

Then open **http://localhost:8000** — the API serves the web UI itself. Interactive API docs are at `http://localhost:8000/docs`.

Use `--host 0.0.0.0` only if other machines need access, and then set `ENGRAM_API_KEY` (see [Security](#security)).

### Web UI

Open `http://localhost:8000` while the API is running. It is plain HTML, CSS and JavaScript with no build step; the graph is drawn with a bundled copy of [Cytoscape.js](https://js.cytoscape.org) (`frontend/vendor/`).

- **Graph workspace** — the whole memory graph, always visible. Brightness shows memory strength, faded edges have decayed, dashed red edges are invalidated facts. Pan, zoom, search and filter by entity type.
- **Store** — type text or drop a PDF, Word, `.txt` or `.md` file. New memories appear in the graph.
- **Ask** — find causal paths (highlighted in the graph) or synthesize an insight.
- **Deep** — Recursive Language Model query over a long document.
- **Review** — decide on entities that entity resolution flagged: merge, keep separate or delete.
- **Node detail** — click a node for its strength, recalls, aliases, connections and forgetting curve.

A hand-drawn, rotoscoped loader plays while the app connects. The status pill in the top bar shows whether the API is reachable; click it to change the address (default `http://localhost:8000`).

## API

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Liveness probe — returns `{"status": "ok"}` |
| `/memory` | POST | Store text as graph nodes and edges |
| `/memory/retrieve?query=` | GET | Top-5 paths for a query, ranked by how strongly every link is remembered |
| `/memory/synthesize?query=` | GET | LLM insight from retrieved paths (also returns the paths) |
| `/memory/upload` | POST | Store a PDF or Word file (multipart `file`); long documents are split into chunks |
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
```

## Testing

```bash
pytest                    # unit tests (no API keys or network needed)
pytest -m integration     # tests that call the real NVIDIA API (needs NVIDIA_API_KEY)
pytest --cov=backend      # with coverage (requires pytest-cov)
```

[GitHub Actions](.github/workflows/ci.yml) runs the unit tests on Python 3.10, 3.12 and 3.13 and a lint check (`ruff check backend tests --select E7,E9,F`, plus a syntax check of the frontend JavaScript) on every pull request and every push to `main`.

Integration scripts call the real NVIDIA API and use the local SQLite fallback:

```bash
python -m tests.integration.run_entity_resolution
python -m tests.integration.run_conflict_detection
```

## Security

- **Browser access** is limited to localhost and the API's own address; requests from other websites are refused. Add trusted origins with `ENGRAM_CORS_ORIGINS`.
- **API key**: set `ENGRAM_API_KEY` to require an `X-API-Key` header on every API route except `/health`. Enter the key in the web UI's connection settings (the status pill).
- **RLM deep query** runs LLM-written Python. It is isolated at the OS level — no secrets in its environment, resource limits and, on Linux, no network — but it is not a hardened sandbox. Read [docs/rlm/security.md](docs/rlm/security.md), and set `ENGRAM_RLM_ENABLED=0` on any server other people can reach.

All settings are listed in [`.env.example`](.env.example).

## License

Released under the [MIT License](LICENSE).
