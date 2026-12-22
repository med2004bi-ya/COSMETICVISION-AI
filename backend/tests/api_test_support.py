"""Shared setup helpers for Phase 5 API tests."""

from __future__ import annotations

import shutil
from typing import Any

from app.database import SessionLocal, init_db
from app.dependencies import get_app_settings, get_job_manager_dependency
from app.main import app
from app.models import InspectionBatch, ProductInspection
from app.services.inspection_pipeline import InspectionPipeline
from app.services.settings_store import get_effective_settings
from tests.pipeline_fakes import (
    FakeAnalyzer,
    FakeDecisionService,
    InlineJobManager,
    make_gemini_result,
    make_step_settings,
)


def wipe_database() -> None:
    init_db()
    with SessionLocal() as db:
        db.query(ProductInspection).delete()
        db.query(InspectionBatch).delete()
        db.commit()


def wipe_storage() -> None:
    storage = get_effective_settings().storage_path
    for name in ("uploads", "crops", "outputs", "evidence", "lime"):
        shutil.rmtree(storage / name, ignore_errors=True)
        (storage / name).mkdir(parents=True, exist_ok=True)
    (storage / "runtime_settings.json").unlink(missing_ok=True)


def reset_all() -> None:
    wipe_database()
    wipe_storage()


def clear_dependency_overrides() -> None:
    from app.dependencies import get_lime_job_manager_dependency

    app.dependency_overrides.pop(get_job_manager_dependency, None)
    app.dependency_overrides.pop(get_lime_job_manager_dependency, None)
    app.dependency_overrides.pop(get_app_settings, None)


def install_manager(
    analyzer: FakeAnalyzer,
    *,
    decisions: FakeDecisionService | None = None,
    use_real_decision_service: bool = False,
    fail_submit: bool = False,
    **settings_overrides: Any,
):
    """Install a fake pipeline + inline job manager through dependency overrides.

    Returns ``(manager, settings, decision_service_or_none)``.
    """
    if use_real_decision_service:
        settings_overrides.setdefault("gemini_mock_mode", True)
        settings_overrides.setdefault("gemini_api_key", None)
    settings = make_step_settings(**settings_overrides)
    if use_real_decision_service:
        pipeline = InspectionPipeline(settings, analyzer=analyzer)
        service = None
    else:
        service = decisions or FakeDecisionService(default=make_gemini_result())
        pipeline = InspectionPipeline(
            settings, analyzer=analyzer, decision_service=service
        )
    manager = InlineJobManager(pipeline, fail_submit=fail_submit)
    app.dependency_overrides[get_job_manager_dependency] = lambda: manager
    app.dependency_overrides[get_app_settings] = lambda: settings
    return manager, settings, service


def upload_video(
    client,
    *,
    filename: str = "conveyor.mp4",
    content: bytes = b"fake-video-bytes",
    content_type: str = "video/mp4",
):
    return client.post(
        "/api/inspections", files={"file": (filename, content, content_type)}
    )


def seed_batch(status: str = "PENDING", **fields: Any) -> int:
    init_db()
    values: dict[str, Any] = {
        "original_video_filename": "seed.mp4",
        "original_video_path": "uploads/seed.mp4",
    }
    values.update(fields)
    with SessionLocal() as db:
        batch = InspectionBatch(status=status, **values)
        db.add(batch)
        db.commit()
        db.refresh(batch)
        return batch.id
