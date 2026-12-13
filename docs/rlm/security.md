# Security & Sandboxing for RLM

The Recursive Language Model (RLM) endpoint runs Python code written by an LLM in response to user-supplied data and questions. Treat that code as untrusted: a document can contain instructions that persuade the model to write hostile code (prompt injection).

## Layers of protection

### 1. Who can reach the endpoint (`backend/main.py`, `backend/rlm/routes.py`)

- **Origin check**: requests whose `Origin` header is not localhost/127.0.0.1, the API's own address or an origin listed in `ENGRAM_CORS_ORIGINS` are refused with 403. A web page you visit therefore cannot use your local Engram through your browser, including multipart uploads that CORS alone would not stop.
- **CORS** is limited to the same origins (it used to allow `*`).
- **API key**: when `ENGRAM_API_KEY` is set, every API route except `/health` requires `X-API-Key: <key>` (or `Authorization: Bearer <key>`).
- **Bind to localhost** unless you need remote access: `uvicorn backend.main:app --host 127.0.0.1`.
- **Off switch**: `ENGRAM_RLM_ENABLED=0` disables the endpoint (403).
- **Bounded requests**: callers may lower the caps but never exceed the server maximums (depth 10, 50 LLM calls, 300 s, 500k tokens, 2M characters of context). At most `ENGRAM_RLM_MAX_CONCURRENT` (default 2) queries run at once; extra requests get 429.

### 2. Python-level restrictions (`_SANDBOX_BOOTSTRAP` in `engine.py`)

`open` is removed, imports are limited to an allow-list and dangerous modules are blanked. **These can be bypassed** (for example through `object.__subclasses__()`); they only raise the bar. The real protection is the next layer.

### 3. Operating-system isolation (`engine.py`)

The sandbox is assumed to be escaped, so the process it runs in is constrained:

| Protection | Effect after an escape | Platforms |
|---|---|---|
| Minimal environment (`PATH`, `LANG`, `PYTHONIOENCODING`, `PYTHONDONTWRITEBYTECODE`) | No API keys or other secrets to steal | All |
| `python -I` in an empty temporary directory, deleted afterwards | No project files in reach of relative paths; `PYTHON*` variables and user site-packages ignored | All |
| `RLIMIT_FSIZE = 0` | Writing to any file kills the process | Linux, macOS |
| `RLIMIT_AS` = 512 MB | Memory bombs fail | Linux |
| `RLIMIT_CPU` = wall-clock cap + 1 s | CPU-bound loops are killed by the kernel | Linux, macOS |
| `RLIMIT_NOFILE` = 32 | Few files or sockets can be opened | Linux, macOS |
| `RLIMIT_NPROC` = 0 | Cannot start processes (no shell, no `curl`) | Linux, macOS, **when the server is not running as root** |
| Private network namespace (`unshare -rn`) | No network at all | Linux with unprivileged user namespaces (`ENGRAM_RLM_NETNS=off` disables) |
| Own process group, killed when the run ends | Nothing left running afterwards | Linux, macOS |
| Output capped at 100,000 characters | Output floods are cut off | All |

The limits are applied by the child itself before any untrusted code runs, as hard limits it cannot raise again.

`tests/test_rlm_sandbox.py` escapes the Python layer and checks each of these.

## What is still not covered

- **Windows**: only the environment, working-directory, time and output protections apply. An escaped process can read files your user can read and reach the network.
- **Running as root** ignores `RLIMIT_NPROC`, so an escaped process can start others (still with no secrets and, on Linux, no network). Run Engram as an ordinary user.
- **Read access**: an escaped process can read any file the server's user can read, using absolute paths.
- **No network namespace** (macOS, some hardened Linux kernels): an escaped process can make outbound connections.

## Before exposing RLM to untrusted users

Run the sandbox in a dedicated, disposable container or microVM (for example gVisor or Firecracker) with no network, a read-only filesystem and cgroup CPU and memory limits, set `ENGRAM_API_KEY`, and serve the API over HTTPS. Until then, keep `ENGRAM_RLM_ENABLED=0` on any server other people can reach.
