"""
OS-level hardening of the RLM sandbox.

Each test runs code that first escapes the Python-level restrictions (the
well-known object.__subclasses__() route) and then checks that the OS-level
protections still hold.
"""

import os
import sys

import pytest

os.environ.setdefault("SUPABASE_URL", "http://test.supabase.co")
os.environ.setdefault("SUPABASE_KEY", "test-key")
os.environ.setdefault("NVIDIA_API_KEY", "test-nvidia-key")

from backend.rlm.engine import (  # noqa: E402
    SANDBOX_MAX_OUTPUT_CHARS,
    RLMConfig,
    RLMEngine,
    network_isolation_prefix,
)

posix_only = pytest.mark.skipif(os.name != "posix", reason="POSIX resource limits")

# Gives the sandboxed code the real `os` module namespace as `o`.
ESCAPE = (
    "w = [c for c in ().__class__.__base__.__subclasses__() if c.__name__ == '_wrap_close'][0]\n"
    "o = w.__init__.__globals__\n"
)


def run(code: str, seconds: float = 20) -> str:
    return RLMEngine(RLMConfig(max_wall_clock_seconds=seconds))._run_sandbox(code, "ctx", 1)


def test_escape_finds_no_secrets(monkeypatch):
    monkeypatch.setenv("ENGRAM_TEST_SECRET", "do-not-leak")
    out = run(ESCAPE + "print(sorted(o['environ']))")
    assert "ENGRAM_TEST_SECRET" not in out
    assert "NVIDIA_API_KEY" not in out
    assert "SUPABASE_KEY" not in out
    assert "PATH" in out


def test_runs_in_an_empty_temporary_directory():
    out = run(ESCAPE + "print(o['getcwd'](), o['listdir']('.'))")
    cwd, listing = out.strip().rsplit(" ", 1)
    assert "engram-rlm-" in cwd
    assert listing == "[]"
    assert not os.path.exists(cwd)  # removed afterwards


def test_context_and_normal_code_still_work():
    engine = RLMEngine(RLMConfig(max_wall_clock_seconds=20))
    out = engine._run_sandbox("print(len(CONTEXT_DATA), CONTEXT_DATA[:5])", "hello world", 1)
    assert out.strip() == "11 hello"


@posix_only
def test_file_writes_are_blocked():
    out = run(ESCAPE + "fd = o['open']('x.txt', o['O_WRONLY'] | o['O_CREAT'])\no['write'](fd, b'data')\nprint('WROTE')")
    assert "WROTE" not in out


@posix_only
@pytest.mark.skipif(sys.platform == "darwin", reason="macOS ignores RLIMIT_AS")
def test_memory_is_capped():
    out = run("x = bytearray(1024 * 1024 * 1024)\nprint('ALLOCATED')")
    assert "ALLOCATED" not in out


@posix_only
@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root ignores RLIMIT_NPROC")
def test_cannot_start_processes():
    out = run(ESCAPE + "print('rc', o['system']('echo SPAWNED'))")
    assert "SPAWNED" not in out


@pytest.mark.skipif(not network_isolation_prefix(), reason="no unprivileged network namespace here")
def test_no_network_access():
    code = (
        "s = [c for c in ().__class__.__base__.__subclasses__() if c.__name__ == 'socket']\n"
        + ESCAPE
        + "print('rc', o['system']('python3 -I -c \"import socket; socket.create_connection((\\'1.1.1.1\\', 80), 3)\"'))"
    )
    out = run(code)
    assert "Network is unreachable" in out or "rc 0" not in out


def test_output_is_truncated():
    out = run("print('A' * (5 * 100_000))")
    assert "Output truncated" in out
    assert len(out) < SANDBOX_MAX_OUTPUT_CHARS * 2


def test_infinite_loop_is_stopped_by_the_time_cap():
    engine = RLMEngine(RLMConfig(max_wall_clock_seconds=3))
    out = engine._run_sandbox("while True:\n    pass", "ctx", 1)
    assert "Capped" in out
    assert engine.stats.capped
