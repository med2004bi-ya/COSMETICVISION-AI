"""Shared FastAPI dependencies for the Phase 5 routers."""

from __future__ import annotations

from fastapi import Request

from .config import Settings, get_settings
from .services.job_manager import InspectionJobManager, get_job_manager
from .services.lime_service import LimeJobManager, get_lime_job_manager


def get_app_settings() -> Settings:
    """Base settings from the environment (FastAPI dependency)."""
    return get_settings()


def get_job_manager_dependency(request: Request) -> InspectionJobManager:
    """Return the app's job manager (overridable in tests via dependency_overrides)."""
    manager = getattr(request.app.state, "job_manager", None)
    if manager is not None:
        return manager
    return get_job_manager()


def get_lime_job_manager_dependency(request: Request) -> LimeJobManager:
    """Return the app's LIME job manager (overridable in tests)."""
    manager = getattr(request.app.state, "lime_job_manager", None)
    if manager is not None:
        return manager
    return get_lime_job_manager()
