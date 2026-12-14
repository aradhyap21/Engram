"""
Shared test setup.

backend.ai and backend.main refuse to import without these variables. Unit
tests never talk to NVIDIA or a real database (anything that would is mocked,
marked `integration`, or uses the `pg` fixture below), so placeholders are
enough; real values from the environment are left untouched.

Database tests use the `pg` fixture: a real Postgres with pgvector, wiped
and migrated for the run. Point ENGRAM_TEST_DATABASE_URL at a THROWAWAY
database to run them (its tables are dropped); without it they are skipped.

    docker compose up -d db
    ENGRAM_TEST_DATABASE_URL=postgresql://engram:engram@localhost:5432/engram pytest
"""

import os

import pytest

os.environ.setdefault("DATABASE_URL", "postgresql://placeholder.invalid/engram")
os.environ.setdefault("NVIDIA_API_KEY", "test-nvidia-key")

TEST_DATABASE_URL = os.getenv("ENGRAM_TEST_DATABASE_URL", "").strip()


@pytest.fixture(scope="session")
def _migrated_test_db():
    """Drop Engram's tables in the test database and apply every migration once."""
    if not TEST_DATABASE_URL:
        pytest.skip("set ENGRAM_TEST_DATABASE_URL to a throwaway Postgres to run database tests")
    from backend import db, migrate

    previous = os.environ.get("DATABASE_URL")
    os.environ["DATABASE_URL"] = TEST_DATABASE_URL
    db.execute("drop table if exists edges, nodes, audit_log, jobs, sources, api_keys, memberships, users, "
               "workspaces, schema_migrations cascade")
    migrate.migrate()
    yield
    db.close_pool()
    if previous is not None:
        os.environ["DATABASE_URL"] = previous


@pytest.fixture
def pg(_migrated_test_db, monkeypatch):
    """
    The `db` module pointed at the test database, with empty tables, acting
    as an owner of the "default" workspace.
    """
    from backend import auth, context, db

    monkeypatch.setenv("DATABASE_URL", TEST_DATABASE_URL)
    with context.system_scope():
        db.execute("truncate edges, nodes, audit_log, jobs, sources, api_keys, memberships, users")
        db.execute("delete from workspaces where slug <> 'default'")
    auth._default_ws = None
    with context.acting_as(context.Principal(auth.default_workspace_id(), "owner", "test")):
        yield db
    auth._default_ws = None


FAKE_WORKSPACE = "00000000-0000-4000-8000-000000000001"


@pytest.fixture(autouse=True)
def _no_database_for_unit_tests(request, monkeypatch):
    """
    Route tests that mock the data layer don't have a database, but every
    request is resolved to a workspace first. Give them a fixed one and make
    the source bookkeeping in POST /memory a no-op. Tests using `pg` (or
    marked `real_db`) get the real thing.
    """
    if "pg" in request.fixturenames or request.node.get_closest_marker("real_db"):
        return
    from backend import auth, jobs

    monkeypatch.setattr(auth, "default_workspace_id", lambda: FAKE_WORKSPACE)
    monkeypatch.setattr(jobs, "create_text_source", lambda text: None)
    monkeypatch.setattr(jobs, "finish_text_source", lambda *a, **k: None)
    monkeypatch.setattr("backend.audit.record", lambda *a, **k: None)


def pytest_configure(config):
    """
    `pytest -m integration` calls the real NVIDIA API, so it needs the real
    key from .env; the placeholder above would make every call fail with 401.
    Runs before test modules (and backend.ai's client) are imported. DATABASE_URL
    stays a placeholder, so integration tests cannot write to your database.
    """
    config.addinivalue_line("markers", "real_db: uses the test database through its own fixtures")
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
