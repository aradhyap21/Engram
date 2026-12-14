"""
Shared test setup.

backend.ai and backend.main refuse to import without NVIDIA_API_KEY. Tests
never talk to NVIDIA (calls are mocked, or marked `integration` and skipped
by default), so a placeholder is enough.

Tests never touch your database either: DATABASE_URL, SUPABASE_URL and
SUPABASE_KEY are blanked before anything imports the backend (load_dotenv
does not override variables that are already set, even to ""), so the
backend uses a throwaway SQLite file. Tests that need Postgres read
ENGRAM_TEST_DATABASE_URL instead (see tests/test_memory.py).
"""

import os
import tempfile

os.environ.setdefault("NVIDIA_API_KEY", "test-nvidia-key")
for _var in ("DATABASE_URL", "SUPABASE_URL", "SUPABASE_KEY"):
    os.environ[_var] = ""
# Tests run queued jobs themselves (backend.jobs.run_pending), never in threads.
os.environ["ENGRAM_WORKERS"] = "0"
os.environ["ENGRAM_SQLITE_PATH"] = os.path.join(tempfile.mkdtemp(prefix="engram-test-"), "test.db")


def pytest_configure(config):
    """
    `pytest -m integration` calls the real NVIDIA API, so it needs the real
    key from .env; the placeholder above would make every call fail with 401.
    Runs before test modules (and backend.ai's client) are imported. The
    database stays the throwaway SQLite file, so integration tests cannot
    write to your database.
    """
    markexpr = config.getoption("markexpr", "") or ""
    if "integration" in markexpr and "not integration" not in markexpr:
        from dotenv import dotenv_values

        key = os.environ.get("NVIDIA_API_KEY")
        if not key or key == "test-nvidia-key":
            real = dotenv_values(os.path.join(os.path.dirname(__file__), "..", ".env")).get(
                "NVIDIA_API_KEY"
            )
            if real:
                os.environ["NVIDIA_API_KEY"] = real
