"""API tests for upload, status, progress, outputs, reports and history (Phase 5)."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.database import SessionLocal
from app.models import InspectionBatch, ProductInspection
from app.services.gemini_decision import GeminiQuotaExceededError
from app.services.questions import ALL_QUESTION_KEYS
from app.services.reporting import csv_columns
from app.services.video_analyzer import VideoAnalysisError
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
    TrackSpec,
)
from app.services.settings_store import get_effective_settings


@pytest.fixture(autouse=True)
def isolated_state():
    reset_all()
    yield
    clear_dependency_overrides()
    reset_all()


def _storage_dir() -> Path:
    return get_effective_settings().storage_path


# ---------------------------------------------------------------------------
# Upload validation
# ---------------------------------------------------------------------------
def test_upload_runs_pipeline_and_returns_batch_summary(client):
    analyzer = FakeAnalyzer([TrackSpec(1), TrackSpec(2, acceptable=False)], total_frames=12)
    decisions = FakeDecisionService({1: make_gemini_result()})
    manager, settings, _ = install_manager(analyzer, decisions=decisions)

    response = upload_video(client)
    assert response.status_code == 202
    body = response.json()
    batch_id = body["id"]

    assert body["original_filename"] == "conveyor.mp4"
    assert body["status"] == "COMPLETED"
    assert body["is_mock"] is False
    assert body["total_frames"] == 12
    assert body["processed_frames"] == 12
    assert body["total_products"] == 2
    assert body["inspected_products"] == 2
    assert body["conforming_count"] == 1
    assert body["non_conforming_count"] == 0
    assert body["verification_count"] == 1
    assert body["progress_percent"] == 100.0
    assert body["stage"] == "completed"
    assert body["error_message"] is None
    assert body["created_at"]
    assert body["completed_at"]
    assert body["video_url"] == f"/api/inspections/{batch_id}/video"
    assert body["results_url"] == f"/api/inspections/{batch_id}/results"
    assert body["report_csv_url"] == f"/api/inspections/{batch_id}/report/csv"
    assert body["report_json_url"] == f"/api/inspections/{batch_id}/report/json"

    # No storage paths or secrets leak through the response.
    text = response.text
    assert "test-secret-key" not in text
    assert str(settings.storage_path) not in text
    assert "uploads/" not in text
    assert "crops/" not in text

    assert manager.submitted == [batch_id]
    # Only the acceptable crop was sent to the decision service.
    assert [call[1] for call in decisions.calls] == [1]
    uploaded = list(settings.uploads_dir.iterdir())
    assert len(uploaded) == 1 and uploaded[0].suffix == ".mp4"
    assert uploaded[0].name != "conveyor.mp4"

    with SessionLocal() as db:
        batch = db.get(InspectionBatch, batch_id)
        assert batch.original_video_filename == "conveyor.mp4"
        assert batch.original_video_path.startswith("uploads/upload_")
        assert batch.status == "COMPLETED"


@pytest.mark.parametrize("filename", ["malware.exe", "notes.txt", "noextension"])
def test_upload_rejects_unsupported_extension(client, filename):
    install_manager(FakeAnalyzer([]))
    response = upload_video(client, filename=filename)
    assert response.status_code == 415
    assert response.json()["error"]["code"] == "unsupported_media_type"
    assert list(_storage_dir().joinpath("uploads").iterdir()) == []
    with SessionLocal() as db:
        assert db.query(InspectionBatch).count() == 0


def test_upload_rejects_empty_file(client):
    install_manager(FakeAnalyzer([]))
    response = upload_video(client, content=b"")
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "empty_file"
    assert list(_storage_dir().joinpath("uploads").iterdir()) == []
    with SessionLocal() as db:
        assert db.query(InspectionBatch).count() == 0


def test_upload_rejects_file_above_size_limit(client):
    install_manager(FakeAnalyzer([]), max_upload_size_mb=1)
    response = upload_video(client, content=b"x" * (1024 * 1024 + 1))
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "file_too_large"
    assert list(_storage_dir().joinpath("uploads").iterdir()) == []
    with SessionLocal() as db:
        assert db.query(InspectionBatch).count() == 0


def test_upload_sanitizes_path_traversal_filename(client):
    install_manager(FakeAnalyzer([TrackSpec(1)]))
    response = upload_video(client, filename=r"..\..\evil.mp4")
    assert response.status_code == 202
    body = response.json()
    assert body["original_filename"] == "evil.mp4"
    with SessionLocal() as db:
        batch = db.get(InspectionBatch, body["id"])
        assert batch.original_video_filename == "evil.mp4"
        stored = batch.original_video_path
    storage = _storage_dir().resolve()
    stored_path = (storage / stored).resolve()
    assert stored_path.is_file()
    assert stored_path.is_relative_to(storage / "uploads")


def test_upload_without_file_is_validation_error(client):
    install_manager(FakeAnalyzer([]))
    response = client.post("/api/inspections")
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


def test_upload_returns_503_when_worker_cannot_start(client):
    manager, _, _ = install_manager(FakeAnalyzer([]), fail_submit=True)
    manager.fail_submit = True
    response = upload_video(client)
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "processing_unavailable"
    with SessionLocal() as db:
        batch = db.query(InspectionBatch).one()
        assert batch.status == "FAILED"
        assert batch.error_message.startswith("processing_unavailable:")
        assert batch.completed_at is not None


class _FailingAnalyzer:
    def analyze_video(self, video_path, **kwargs):
        raise VideoAnalysisError("Video could not be decoded.", code="video_not_found")


def test_processing_failure_is_exposed_as_failed_batch(client):
    install_manager(_FailingAnalyzer())
    response = upload_video(client)
    assert response.status_code == 202
    body = response.json()
    assert body["status"] == "FAILED"
    assert body["stage"] == "failed"
    assert body["error_message"].startswith("video_not_found:")
    assert body["video_url"] is None
    assert body["inspected_products"] == 0

    batch_id = body["id"]
    assert client.get(f"/api/inspections/{batch_id}").json()["status"] == "FAILED"
    assert client.get(f"/api/inspections/{batch_id}/progress").json()["stage"] == "failed"
    results = client.get(f"/api/inspections/{batch_id}/results")
    assert results.status_code == 200
    assert results.json()["products"] == []
    for suffix in ("video", "report/csv", "report/json"):
        error = client.get(f"/api/inspections/{batch_id}/{suffix}")
        assert error.status_code == 409
        assert error.json()["error"]["code"] == "batch_not_completed"


# ---------------------------------------------------------------------------
# Status and progress
# ---------------------------------------------------------------------------
def test_unknown_batch_returns_404_on_every_read_endpoint(client):
    for suffix in ("", "/progress", "/results", "/video", "/report/csv", "/report/json"):
        response = client.get(f"/api/inspections/999999{suffix}")
        assert response.status_code == 404, suffix
        assert response.json()["error"]["code"] == "batch_not_found"
    crop = client.get("/api/inspections/999999/products/1/crop")
    assert crop.status_code == 404
    assert crop.json()["error"]["code"] == "batch_not_found"


def test_progress_stages_and_percentages(client):
    pending_id = seed_batch("PENDING")
    processing_id = seed_batch(
        "PROCESSING", total_frames=160, processed_frames=80, is_mock=True
    )
    deciding_id = seed_batch(
        "PROCESSING", total_frames=160, processed_frames=160, total_products=4
    )
    starting_id = seed_batch("PROCESSING", total_frames=0, processed_frames=0)
    completed_id = seed_batch(
        "COMPLETED",
        total_frames=160,
        processed_frames=160,
        total_products=1,
        inspected_products=1,
        conforming_count=1,
        is_mock=True,
    )

    pending = client.get(f"/api/inspections/{pending_id}/progress").json()
    assert pending["stage"] == "queued"
    assert pending["progress_percent"] == 0.0
    assert pending["status"] == "PENDING"

    analyzing = client.get(f"/api/inspections/{processing_id}/progress").json()
    assert analyzing["stage"] == "analyzing"
    assert analyzing["progress_percent"] == 50.0
    assert analyzing["processed_frames"] == 80
    assert analyzing["total_frames"] == 160
    assert analyzing["is_mock"] is True
    assert analyzing["batch_id"] == processing_id

    deciding = client.get(f"/api/inspections/{deciding_id}/progress").json()
    assert deciding["stage"] == "deciding"
    assert deciding["progress_percent"] == 99.0
    assert deciding["total_products"] == 4
    assert deciding["inspected_products"] == 0

    starting = client.get(f"/api/inspections/{starting_id}/progress").json()
    assert starting["stage"] == "analyzing"
    assert starting["progress_percent"] == 0.0

    completed = client.get(f"/api/inspections/{completed_id}/progress").json()
    assert completed["stage"] == "completed"
    assert completed["progress_percent"] == 100.0

    detail = client.get(f"/api/inspections/{processing_id}").json()
    assert detail["stage"] == "analyzing"
    assert detail["video_url"] is None
    assert detail["original_filename"] == "seed.mp4"


# ---------------------------------------------------------------------------
# Results, crops, video
# ---------------------------------------------------------------------------
def test_results_expose_decisions_fallbacks_without_secrets_or_paths(client):
    specs = [
        TrackSpec(1),
        TrackSpec(2),
        TrackSpec(3),
        TrackSpec(4, acceptable=False, last_confidence=0.42),
        TrackSpec(5, write_crop=False),
        TrackSpec(6),
    ]
    analyzer = FakeAnalyzer(specs, total_frames=12)
    decisions = FakeDecisionService(
        {
            1: make_gemini_result(),
            2: make_gemini_result({"scratches_cracks": 0.90}),
            3: make_gemini_result({"image_clarity_insufficient": 0.90}),
            6: GeminiQuotaExceededError(
                "quota exceeded for key test-secret-key", status_code=429, attempts=4
            ),
        }
    )
    _, settings, _ = install_manager(analyzer, decisions=decisions)
    upload = upload_video(client)
    batch_id = upload.json()["id"]

    response = client.get(f"/api/inspections/{batch_id}/results")
    assert response.status_code == 200
    body = response.json()
    assert body["batch"]["id"] == batch_id
    products = body["products"]
    assert [item["track_id"] for item in products] == [1, 2, 3, 4, 5, 6]

    clean, scratched, unclear, no_crop, missing_file, api_error = products
    assert clean["verdict"] == "CONFORME"
    assert clean["severity"] == "NONE"
    assert clean["is_mock"] is False
    assert clean["decision_source"] == "gemini"
    assert clean["gemini_error_code"] is None
    assert clean["detected_defects"] == []
    assert clean["decision_reasons"]
    assert clean["crop_url"] == f"/api/inspections/{batch_id}/products/1/crop"
    assert set(clean["defect_scores"]) == set(ALL_QUESTION_KEYS)
    assert clean["defect_scores"]["scratches_cracks"] == {
        "probability": 0.05,
        "confidence": 0.95,
    }

    assert scratched["verdict"] == "NON_CONFORME"
    assert scratched["severity"] == "HIGH"
    assert scratched["detected_defects"] == ["scratches_cracks"]

    assert unclear["verdict"] == "A_VERIFIER"
    assert unclear["severity"] == "LOW"
    assert any("clarity" in reason for reason in unclear["decision_reasons"])

    assert no_crop["verdict"] == "A_VERIFIER"
    assert no_crop["crop_url"] is None
    assert no_crop["decision_source"] == "fallback"
    assert no_crop["decision_reasons"] == ["no_acceptable_crop"]
    assert no_crop["defect_scores"] == {}
    assert no_crop["yolo_confidence"] == pytest.approx(0.42)

    assert missing_file["verdict"] == "A_VERIFIER"
    assert missing_file["crop_url"] is None
    assert missing_file["decision_source"] == "fallback"
    assert missing_file["decision_reasons"] == ["crop_file_missing"]

    assert api_error["verdict"] == "A_VERIFIER"
    assert api_error["decision_source"] == "fallback"
    assert api_error["gemini_error_code"] == "quota_exceeded"
    assert api_error["decision_reasons"] == ["gemini_error:quota_exceeded"]
    assert api_error["crop_url"] is not None
    assert api_error["defect_scores"] == {}

    # Only acceptable, existing crops reached the Gemini service.
    assert [call[1] for call in decisions.calls] == [1, 2, 3, 6]

    text = response.text
    assert "test-secret-key" not in text
    assert str(settings.storage_path) not in text
    assert "gemini_response" not in products[0]
    assert "crop_path" not in products[0]


def test_crop_endpoint_returns_jpeg_and_handles_missing_crops(client):
    analyzer = FakeAnalyzer([TrackSpec(1, width=40, height=90), TrackSpec(4, acceptable=False)])
    install_manager(analyzer)
    batch_id = upload_video(client).json()["id"]

    response = client.get(f"/api/inspections/{batch_id}/products/1/crop")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("image/jpeg")
    assert "inline" in response.headers["content-disposition"]
    assert response.headers["x-content-type-options"] == "nosniff"
    decoded = cv2.imdecode(np.frombuffer(response.content, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None and decoded.shape == (90, 40, 3)

    no_crop = client.get(f"/api/inspections/{batch_id}/products/4/crop")
    assert no_crop.status_code == 404
    assert no_crop.json()["error"]["code"] == "crop_not_available"

    unknown_product = client.get(f"/api/inspections/{batch_id}/products/999/crop")
    assert unknown_product.status_code == 404
    assert unknown_product.json()["error"]["code"] == "product_not_found"


def test_crop_endpoint_rejects_path_traversal_in_stored_path(client):
    install_manager(FakeAnalyzer([]))
    batch_id = upload_video(client).json()["id"]
    with SessionLocal() as db:
        db.add(
            ProductInspection(
                batch_id=batch_id,
                track_id=9,
                frame_number=0,
                timestamp_seconds=0.0,
                crop_path="../../outside.jpg",
                yolo_confidence=0.5,
                verdict="A_VERIFIER",
                severity="LOW",
                defect_scores={},
                detected_defects=[],
                gemini_response={"skipped": True, "reason": "no_acceptable_crop"},
                is_mock=False,
            )
        )
        db.commit()
    response = client.get(f"/api/inspections/{batch_id}/products/9/crop")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "crop_not_available"


def test_video_endpoint_serves_annotated_video_only_when_completed(client):
    _, settings, _ = install_manager(FakeAnalyzer([TrackSpec(1)]))
    batch_id = upload_video(client).json()["id"]

    payload = b"fake-annotated-mp4-bytes"
    response = client.get(f"/api/inspections/{batch_id}/video")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("video/mp4")
    assert response.headers["accept-ranges"] == "bytes"
    assert response.headers["cache-control"] == "no-cache"
    disposition = response.headers["content-disposition"]
    assert "inline" in disposition
    assert f"batch_{batch_id:04d}_annotated.mp4" in disposition
    assert response.content == payload

    # HTTP Range (used by browsers to seek inside the video).
    ranged = client.get(
        f"/api/inspections/{batch_id}/video", headers={"Range": "bytes=0-3"}
    )
    assert ranged.status_code == 206
    assert ranged.headers["content-type"].startswith("video/mp4")
    assert ranged.headers["accept-ranges"] == "bytes"
    assert ranged.headers["content-range"] == f"bytes 0-3/{len(payload)}"
    assert ranged.content == payload[:4]

    # Malformed / unsatisfiable range is rejected by the file response.
    unsatisfiable = client.get(
        f"/api/inspections/{batch_id}/video", headers={"Range": "bytes=999-1000"}
    )
    assert unsatisfiable.status_code == 416

    # Completed batch whose annotated file is empty -> 404 (never serve a partial file).
    annotated = settings.storage_path / "outputs" / f"batch_{batch_id:04d}" / "annotated.mp4"
    annotated.write_bytes(b"")
    empty = client.get(f"/api/inspections/{batch_id}/video")
    assert empty.status_code == 404
    assert empty.json()["error"]["code"] == "video_not_available"

    # Completed batch whose annotated file vanished -> 404.
    annotated.unlink()
    missing = client.get(f"/api/inspections/{batch_id}/video")
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "video_not_available"

    pending_id = seed_batch("PENDING")
    pending = client.get(f"/api/inspections/{pending_id}/video")
    assert pending.status_code == 409
    assert pending.json()["error"]["code"] == "batch_not_completed"


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------
def test_csv_report_contains_all_products_and_scores(client):
    analyzer = FakeAnalyzer([TrackSpec(1), TrackSpec(2), TrackSpec(4, acceptable=False)])
    decisions = FakeDecisionService(
        {
            1: make_gemini_result(),
            2: make_gemini_result({"scratches_cracks": 0.90}),
        }
    )
    install_manager(analyzer, decisions=decisions)
    batch_id = upload_video(client).json()["id"]

    response = client.get(f"/api/inspections/{batch_id}/report/csv")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/csv")
    assert "attachment" in response.headers["content-disposition"]
    assert f"batch_{batch_id:04d}_report.csv" in response.headers["content-disposition"]
    assert response.headers["x-content-type-options"] == "nosniff"

    text = response.content.decode("utf-8-sig")
    rows = list(csv.reader(io.StringIO(text)))
    assert rows[0] == csv_columns()
    assert len(rows) == 4  # header + 3 products

    header = rows[0]
    by_track = {row[header.index("track_id")]: dict(zip(header, row)) for row in rows[1:]}
    assert set(by_track) == {"1", "2", "4"}
    assert by_track["1"]["verdict"] == "CONFORME"
    assert by_track["1"]["severity"] == "NONE"
    assert by_track["1"]["is_mock"] == "False"
    assert by_track["1"]["original_filename"] == "conveyor.mp4"
    assert by_track["2"]["verdict"] == "NON_CONFORME"
    assert by_track["2"]["detected_defects"] == "scratches_cracks"
    assert by_track["2"]["scratches_cracks_probability"] == "0.9000"
    assert by_track["2"]["scratches_cracks_confidence"] == "0.9000"
    assert by_track["4"]["verdict"] == "A_VERIFIER"
    assert by_track["4"]["decision_source"] == "fallback"
    assert by_track["4"]["decision_reasons"] == "no_acceptable_crop"
    assert by_track["4"]["scratches_cracks_probability"] == ""

    pending_id = seed_batch("PENDING")
    assert client.get(f"/api/inspections/{pending_id}/report/csv").status_code == 409


def test_json_report_structure_and_headers(client):
    analyzer = FakeAnalyzer([TrackSpec(1), TrackSpec(2)])
    decisions = FakeDecisionService(
        {1: make_gemini_result(), 2: make_gemini_result({"scratches_cracks": 0.90})}
    )
    _, settings, _ = install_manager(analyzer, decisions=decisions)
    batch_id = upload_video(client).json()["id"]

    response = client.get(f"/api/inspections/{batch_id}/report/json")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/json")
    assert "attachment" in response.headers["content-disposition"]
    assert f"batch_{batch_id:04d}_report.json" in response.headers["content-disposition"]
    payload = response.json()
    assert set(payload) == {"generated_at", "batch", "products"}
    assert payload["generated_at"]
    assert payload["batch"]["id"] == batch_id
    assert payload["batch"]["conforming_count"] == 1
    assert payload["batch"]["non_conforming_count"] == 1
    assert [product["track_id"] for product in payload["products"]] == [1, 2]
    assert payload["products"][1]["verdict"] == "NON_CONFORME"
    assert "test-secret-key" not in response.text
    assert str(settings.storage_path) not in response.text

    failed_id = seed_batch("FAILED", error_message="x: y")
    failed = client.get(f"/api/inspections/{failed_id}/report/json")
    assert failed.status_code == 409
    assert failed.json()["error"]["code"] == "batch_not_completed"


def test_mock_mode_results_are_labelled_simulated(client):
    analyzer = FakeAnalyzer([TrackSpec(1)])
    install_manager(analyzer, use_real_decision_service=True)
    response = upload_video(client)
    assert response.status_code == 202
    batch_id = response.json()["id"]
    assert response.json()["is_mock"] is True

    results = client.get(f"/api/inspections/{batch_id}/results").json()
    assert results["batch"]["is_mock"] is True
    product = results["products"][0]
    assert product["is_mock"] is True
    assert product["decision_source"] == "gemini"
    assert product["verdict"] in {"CONFORME", "NON_CONFORME", "A_VERIFIER"}
    assert set(product["defect_scores"]) == set(ALL_QUESTION_KEYS)
    assert product["decision_reasons"]

    with SessionLocal() as db:
        row = db.query(ProductInspection).filter_by(batch_id=batch_id).one()
        assert row.is_mock is True
        assert row.gemini_response["simulated"] is True
        assert "SIMULATED" in row.gemini_response["note"]


# ---------------------------------------------------------------------------
# History
# ---------------------------------------------------------------------------
def test_history_pagination_ordering_and_status_filter(client):
    first = seed_batch("COMPLETED", total_frames=10, processed_frames=10)
    second = seed_batch("FAILED", error_message="video_not_found: missing")
    third = seed_batch("COMPLETED", total_frames=20, processed_frames=20)
    fourth = seed_batch("PENDING")

    response = client.get("/api/history")
    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 4
    assert body["page"] == 1
    assert body["limit"] == 20
    assert [item["id"] for item in body["items"]] == [fourth, third, second, first]

    page = client.get("/api/history", params={"page": 2, "limit": 2}).json()
    assert page["total"] == 4
    assert page["page"] == 2
    assert page["limit"] == 2
    assert [item["id"] for item in page["items"]] == [second, first]

    completed = client.get("/api/history", params={"status": "COMPLETED"}).json()
    assert completed["total"] == 2
    assert [item["id"] for item in completed["items"]] == [third, first]
    assert all(item["status"] == "COMPLETED" for item in completed["items"])
    assert completed["items"][0]["results_url"] == f"/api/inspections/{third}/results"

    failed = client.get("/api/history", params={"status": "FAILED"}).json()
    assert failed["total"] == 1
    assert failed["items"][0]["error_message"] == "video_not_found: missing"

    assert client.get("/api/history", params={"status": "UNKNOWN"}).status_code == 422
    assert client.get("/api/history", params={"page": 0}).status_code == 422
    assert client.get("/api/history", params={"limit": 101}).status_code == 422
