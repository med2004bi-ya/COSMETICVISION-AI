"""Tests for the Phase 5 background job manager and startup recovery."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest

from app.database import SessionLocal
from app.dependencies import get_app_settings, get_job_manager_dependency
from app.main import app
from app.models import InspectionBatch, ProductInspection
from app.services.inspection_pipeline import InspectionPipeline, InspectionPipelineError
from app.services.job_manager import (
    CachedPipelineProvider,
    InspectionJobManager,
    mark_batch_failed,
    mark_interrupted_batches,
)
from app.services.settings_store import get_effective_settings, update_runtime_settings
from tests.api_test_support import (
    clear_dependency_overrides,
    install_manager,
    reset_all,
    seed_batch,
    upload_video,
)
from tests.pipeline_fakes import (
    FakeAnalyzer,
    FakeDecisionService,
    make_gemini_result,
    make_step_settings,
    TrackSpec,
)


@pytest.fixture(autouse=True)
def isolated_state():
    reset_all()
    yield
    clear_dependency_overrides()
    reset_all()


class StaticProvider:
    def __init__(self, pipeline) -> None:
        self.pipeline = pipeline

    def get_pipeline(self):
        return self.pipeline


class RecordingPipeline:
    def __init__(self, behavior=None) -> None:
        self.behavior = behavior
        self.processed: list[int] = []

    def process_batch(self, batch_id, *, allow_reprocess=False, progress_callback=None):
        self.processed.append(batch_id)
        if self.behavior is not None:
            return self.behavior(batch_id)
        return SimpleNamespace(status="COMPLETED")


def make_manager(pipeline) -> InspectionJobManager:
    return InspectionJobManager(StaticProvider(pipeline))


# ---------------------------------------------------------------------------
# Worker behaviour
# ---------------------------------------------------------------------------
def test_submit_runs_pipeline_and_clears_pending():
    pipeline = RecordingPipeline()
    manager = make_manager(pipeline)
    try:
        assert manager.submit(7) is True
        assert manager.wait(7, timeout=5) is True
        assert pipeline.processed == [7]
        assert manager.is_active(7) is False
        assert manager.active_batch_ids() == []
        # After completion the same id can be submitted again.
        assert manager.submit(7) is True
        assert manager.wait(7, timeout=5) is True
        assert pipeline.processed == [7, 7]
    finally:
        manager.shutdown(wait=True)


def test_duplicate_submit_is_rejected_while_batch_is_active():
    started = threading.Event()
    release = threading.Event()

    def behavior(batch_id):
        started.set()
        assert release.wait(timeout=5)
        return SimpleNamespace(status="COMPLETED")

    pipeline = RecordingPipeline(behavior)
    manager = make_manager(pipeline)
    try:
        assert manager.submit(1) is True
        assert started.wait(timeout=5)
        assert manager.is_active(1) is True
        assert manager.submit(1) is False
        assert manager.active_batch_ids() == [1]
        release.set()
        assert manager.wait(1, timeout=5) is True
        assert pipeline.processed == [1]
    finally:
        release.set()
        manager.shutdown(wait=True)


def test_pipeline_and_unexpected_errors_do_not_kill_the_worker():
    def behavior(batch_id):
        if batch_id == 1:
            raise InspectionPipelineError("failed", code="processing_failed", batch_id=1)
        if batch_id == 2:
            raise RuntimeError("boom")
        return SimpleNamespace(status="COMPLETED")

    pipeline = RecordingPipeline(behavior)
    manager = make_manager(pipeline)
    try:
        manager.submit(1)
        manager.submit(2)
        manager.submit(3)
        assert manager.wait(3, timeout=5) is True
        assert manager.wait(1, timeout=5) is True
        assert manager.wait(2, timeout=5) is True
        assert pipeline.processed == [1, 2, 3]
        assert manager.active_batch_ids() == []
    finally:
        manager.shutdown(wait=True)


def test_submit_after_shutdown_raises():
    manager = make_manager(RecordingPipeline())
    manager.shutdown(wait=True)
    with pytest.raises(RuntimeError):
        manager.submit(1)


def test_wait_unknown_batch_returns_true():
    manager = make_manager(RecordingPipeline())
    try:
        assert manager.wait(999, timeout=1) is True
    finally:
        manager.shutdown(wait=True)


# ---------------------------------------------------------------------------
# Cached pipeline provider
# ---------------------------------------------------------------------------
def test_cached_provider_reuses_pipeline_until_settings_change():
    created: list[float] = []

    def factory(settings):
        created.append(settings.defect_non_conforme_threshold)
        return ("pipeline", settings.defect_non_conforme_threshold)

    provider = CachedPipelineProvider(
        settings_provider=get_effective_settings, pipeline_factory=factory
    )
    first = provider.get_pipeline()
    assert provider.get_pipeline() is first
    assert created == [0.75]

    update_runtime_settings({"defect_non_conforme_threshold": 0.9})
    second = provider.get_pipeline()
    assert second is not first
    assert second == ("pipeline", 0.9)
    assert created == [0.75, 0.9]
    assert provider.get_pipeline() is second
    assert created == [0.75, 0.9]


# ---------------------------------------------------------------------------
# Startup recovery / failure helper
# ---------------------------------------------------------------------------
def _add_product(batch_id: int, track_id: int, verdict: str) -> None:
    severity = {"CONFORME": "NONE", "NON_CONFORME": "HIGH", "A_VERIFIER": "LOW"}[verdict]
    with SessionLocal() as db:
        db.add(
            ProductInspection(
                batch_id=batch_id,
                track_id=track_id,
                frame_number=1,
                timestamp_seconds=0.1,
                crop_path=None,
                yolo_confidence=0.8,
                verdict=verdict,
                severity=severity,
                defect_scores={},
                detected_defects=[],
                gemini_response={"skipped": True, "reason": "no_acceptable_crop"},
                is_mock=False,
            )
        )
        db.commit()


def test_mark_interrupted_batches_fails_pending_and_processing_only():
    pending_id = seed_batch("PENDING")
    processing_id = seed_batch(
        "PROCESSING", total_frames=0, processed_frames=5, is_mock=True
    )
    _add_product(processing_id, 1, "CONFORME")
    _add_product(processing_id, 2, "A_VERIFIER")
    completed_id = seed_batch(
        "COMPLETED",
        total_frames=10,
        processed_frames=10,
        total_products=1,
        inspected_products=1,
        conforming_count=1,
    )

    assert mark_interrupted_batches() == 2

    with SessionLocal() as db:
        pending = db.get(InspectionBatch, pending_id)
        processing = db.get(InspectionBatch, processing_id)
        completed = db.get(InspectionBatch, completed_id)

    assert pending.status == "FAILED"
    assert pending.error_message.startswith("interrupted:")
    assert pending.completed_at is not None
    assert pending.inspected_products == 0

    assert processing.status == "FAILED"
    assert processing.error_message.startswith("interrupted:")
    assert processing.inspected_products == 2
    assert processing.conforming_count == 1
    assert processing.non_conforming_count == 0
    assert processing.verification_count == 1
    assert processing.total_products == 2
    assert processing.total_frames == 5
    assert processing.processed_frames == 5

    assert completed.status == "COMPLETED"
    assert completed.error_message is None

    # Idempotent: nothing left to recover.
    assert mark_interrupted_batches() == 0


def test_mark_batch_failed_sets_failed_state():
    batch_id = seed_batch("PENDING")
    mark_batch_failed(batch_id, "processing_unavailable: worker stopped.")
    with SessionLocal() as db:
        batch = db.get(InspectionBatch, batch_id)
    assert batch.status == "FAILED"
    assert batch.error_message == "processing_unavailable: worker stopped."
    assert batch.completed_at is not None
    mark_batch_failed(999999, "ignored")  # unknown batch is a no-op


# ---------------------------------------------------------------------------
# Real background worker through the API
# ---------------------------------------------------------------------------
def test_upload_is_processed_by_real_background_worker(client):
    analyzer = FakeAnalyzer([TrackSpec(1)], total_frames=6)
    decisions = FakeDecisionService({1: make_gemini_result()})
    settings = make_step_settings()
    pipeline = InspectionPipeline(
        settings, analyzer=analyzer, decision_service=decisions
    )
    manager = InspectionJobManager(StaticProvider(pipeline))
    app.dependency_overrides[get_job_manager_dependency] = lambda: manager
    try:
        response = upload_video(client)
        assert response.status_code == 202
        batch_id = response.json()["id"]
        # The response is returned before/while the worker runs.
        assert response.json()["status"] in {"PENDING", "PROCESSING", "COMPLETED"}

        deadline = time.monotonic() + 10.0
        status = None
        while time.monotonic() < deadline:
            status = client.get(f"/api/inspections/{batch_id}").json()["status"]
            if status in {"COMPLETED", "FAILED"}:
                break
            time.sleep(0.05)
        assert status == "COMPLETED"

        results = client.get(f"/api/inspections/{batch_id}/results").json()
        assert results["batch"]["status"] == "COMPLETED"
        assert results["batch"]["inspected_products"] == 1
        assert results["products"][0]["verdict"] == "CONFORME"
        assert results["products"][0]["crop_url"] is not None
        assert manager.active_batch_ids() == []
    finally:
        manager.shutdown(wait=True)
        app.dependency_overrides.pop(get_job_manager_dependency, None)
        app.dependency_overrides.pop(get_app_settings, None)
