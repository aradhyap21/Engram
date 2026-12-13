"""
Shared test setup.

backend.ai, backend.memory and backend.main refuse to import without these
variables. Tests never talk to Supabase or NVIDIA (anything that would is
mocked, or marked `integration` and skipped by default), so placeholders
are enough; real values from the environment are left untouched.
"""

import os

os.environ.setdefault("SUPABASE_URL", "http://test.supabase.invalid")
os.environ.setdefault("SUPABASE_KEY", "test-key")
os.environ.setdefault("NVIDIA_API_KEY", "test-nvidia-key")


def pytest_configure(config):
    """
    `pytest -m integration` calls the real NVIDIA API, so it needs the real
    key from .env; the placeholder above would make every call fail with 401.
    Runs before test modules (and backend.ai's client) are imported. Supabase
    stays a placeholder, so integration tests cannot write to the database.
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
