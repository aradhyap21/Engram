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
