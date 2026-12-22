"""Database engine, session factory and initialization helpers.

Synchronous SQLAlchemy 2.0 with SQLite. SQLite is a good fit for the MVP:
simple deployment, no server, and sufficient for sequential background
processing of inspection batches.
"""

from __future__ import annotations

import logging
from collections.abc import Generator

from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from .config import Settings, get_settings

logger = logging.getLogger(__name__)


class Base(DeclarativeBase):
    """Declarative base for all ORM models."""


def build_engine(settings: Settings) -> Engine:
    """Create the SQLAlchemy engine for the configured database URL."""
    url = settings.sqlalchemy_database_url

    if url.startswith("sqlite"):
        # Make sure the directory of a file-based SQLite database exists.
        if settings.database_url is None:
            settings.database_path.parent.mkdir(parents=True, exist_ok=True)

        engine = create_engine(
            url,
            connect_args={"check_same_thread": False},
            future=True,
        )

        @event.listens_for(engine, "connect")
        def _set_sqlite_pragmas(dbapi_connection, _connection_record) -> None:
            cursor = dbapi_connection.cursor()
            try:
                # Enforce foreign keys (disabled by default in SQLite).
                cursor.execute("PRAGMA foreign_keys=ON")
                # Wait instead of failing immediately when another thread writes.
                cursor.execute("PRAGMA busy_timeout=5000")
            finally:
                cursor.close()

        return engine

    return create_engine(url, future=True)


settings: Settings = get_settings()
engine: Engine = build_engine(settings)

SessionLocal = sessionmaker(
    bind=engine,
    class_=Session,
    autoflush=False,
    autocommit=False,
    expire_on_commit=False,
)


def ensure_storage_dirs() -> None:
    """Create runtime storage directories (uploads, outputs, crops, evidence)."""
    for directory in (
        settings.storage_path,
        settings.uploads_dir,
        settings.outputs_dir,
        settings.crops_dir,
        settings.evidence_dir,
        settings.lime_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def init_db() -> None:
    """Create runtime directories and all database tables (idempotent)."""
    # Import models so they are registered on Base.metadata before create_all.
    from . import models  # noqa: F401

    ensure_storage_dirs()
    Base.metadata.create_all(bind=engine)
    logger.info("Database schema ready (%s tables)", len(Base.metadata.tables))


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a database session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def check_database_connection() -> bool:
    """Return True when a trivial query succeeds against the database."""
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
        return True
    except SQLAlchemyError:
        logger.exception("Database connectivity check failed")
        return False
