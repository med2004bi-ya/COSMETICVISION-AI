"""Health endpoint: reports API status, YOLO availability, Gemini config and DB status.

Never returns secret values or internal filesystem paths.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import logging
from datetime import datetime, timezone

from fastapi import APIRouter, Depends

from ..config import Settings, get_settings
from ..database import check_database_connection
from ..schemas import DatabaseHealth, GeminiHealth, HealthResponse, YoloHealth

logger = logging.getLogger(__name__)

router = APIRouter(tags=["health"])


def _package_version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def _database_health(settings: Settings) -> DatabaseHealth:
    ok = check_database_connection()
    engine_name = settings.sqlalchemy_database_url.split(":", 1)[0] or "unknown"
    return DatabaseHealth(
        status="ok" if ok else "error",
        engine=engine_name,
        detail=None if ok else "Database connection failed.",
    )


def _yolo_health(settings: Settings) -> YoloHealth:
    """Check that Ultralytics imports and whether the weights file is present.

    The YOLO model is intentionally NOT loaded here: loading torch weights is
    slow and the health endpoint must stay fast. Actual loading is verified by
    the CV service (Phase 3).
    """
    installed = False
    version: str | None = None
    try:
        ultralytics = importlib.import_module("ultralytics")
        installed = True
        version = getattr(ultralytics, "__version__", None)
    except Exception:  # pragma: no cover - depends on environment
        logger.exception("Ultralytics import failed during health check")

    weights_present = settings.yolo_model_file.is_file()
    return YoloHealth(
        available=installed and weights_present,
        installed=installed,
        version=version,
        model=settings.yolo_model_path,
        weights_present=weights_present,
    )


def _gemini_health(settings: Settings) -> GeminiHealth:
    sdk_installed = False
    try:
        importlib.import_module("google.genai")
        sdk_installed = True
    except Exception:  # pragma: no cover - depends on environment
        logger.exception("google-genai import failed during health check")

    return GeminiHealth(
        mock_mode=settings.gemini_mock_mode,
        api_key_configured=settings.gemini_api_key_configured,
        model=settings.gemini_model,
        api_version=settings.gemini_api_version,
        sdk_installed=sdk_installed,
        sdk_version=_package_version("google-genai"),
        mode=settings.gemini_effective_mode,  # type: ignore[arg-type]
    )


@router.get("/health", response_model=HealthResponse, summary="Application health")
def get_health(settings: Settings = Depends(get_settings)) -> HealthResponse:
    database = _database_health(settings)
    yolo = _yolo_health(settings)
    gemini = _gemini_health(settings)

    # Degraded when the database is down or the configured AI mode cannot run:
    # mock mode needs nothing; live mode needs the SDK and an API key.
    gemini_ok = (
        True
        if gemini.mode == "mock"
        else (gemini.sdk_installed and gemini.api_key_configured)
    )
    overall_ok = database.status == "ok" and gemini_ok

    return HealthResponse(
        status="ok" if overall_ok else "degraded",
        app=settings.app_name,
        version=settings.app_version,
        environment=settings.app_env,
        timestamp=datetime.now(timezone.utc),
        database=database,
        yolo=yolo,
        gemini=gemini,
    )
