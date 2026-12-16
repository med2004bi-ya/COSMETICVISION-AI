"""Pytest configuration.

Sets an isolated temporary storage directory and forces mock mode BEFORE the
application modules are imported, so tests never touch the real database,
storage folder, or Gemini API.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

_TEST_STORAGE = Path(tempfile.mkdtemp(prefix="cosmeticvision_test_"))

os.environ["STORAGE_DIR"] = str(_TEST_STORAGE)
os.environ["GEMINI_MOCK_MODE"] = "true"
os.environ["GEMINI_API_KEY"] = ""
os.environ["LOG_LEVEL"] = "WARNING"
os.environ.pop("DATABASE_URL", None)

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.database import SessionLocal, init_db  # noqa: E402
from app.main import app  # noqa: E402


def pytest_sessionfinish(session, exitstatus) -> None:  # noqa: ARG001
    shutil.rmtree(_TEST_STORAGE, ignore_errors=True)


@pytest.fixture(scope="session")
def test_storage() -> Path:
    return _TEST_STORAGE


@pytest.fixture(scope="session")
def client():
    """TestClient with lifespan enabled (initializes the database)."""
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture()
def db_session():
    """Function-scoped database session bound to the test database."""
    init_db()
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()
