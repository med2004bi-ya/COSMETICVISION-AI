"""Integration test: real YOLOv8n + ByteTrack + mock Gemini + SQLite pipeline.

Runs the complete Phase 4 pipeline (in Gemini mock mode, so **no API call**) on
``backend/samples/sample_conveyor.mp4`` and verifies persisted batches/products,
storage files and the annotated video. Skipped if the weights or sample video
are missing. Takes roughly 15-20 s on CPU.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import pytest

from app.config import BACKEND_DIR, Settings
from app.database import SessionLocal, init_db
from app.models import InspectionBatch, ProductExplanation, ProductInspection
from app.services.inspection_pipeline import InspectionPipeline
from app.services.questions import ALL_QUESTION_KEYS

WEIGHTS = BACKEND_DIR / "yolov8n.pt"
SAMPLE_VIDEO = BACKEND_DIR / "samples" / "sample_conveyor.mp4"

pytestmark = pytest.mark.skipif(
    not WEIGHTS.is_file() or not SAMPLE_VIDEO.is_file(),
    reason="requires backend/yolov8n.pt and backend/samples/sample_conveyor.mp4",
)


@pytest.fixture(autouse=True)
def clean_database():
    init_db()
    with SessionLocal() as session:
        session.query(ProductInspection).delete()
        session.query(InspectionBatch).delete()
        session.commit()
    yield
    with SessionLocal() as session:
        session.query(ProductInspection).delete()
        session.query(InspectionBatch).delete()
        session.commit()


def test_sample_video_mock_pipeline_persists_products_and_outputs(tmp_path: Path):
    settings = Settings(
        _env_file=None,
        storage_dir=tmp_path,
        gemini_mock_mode=True,
        gemini_api_key=None,
        yolo_model_path=str(WEIGHTS),
        yolo_confidence=0.35,
        yolo_tracker="bytetrack.yaml",
        max_missing_frames=15,
        inspection_zone_x_min=0.35,
        inspection_zone_x_max=0.65,
        min_crop_width=64,
        min_crop_height=64,
        min_crop_sharpness=15.0,
    )
    pipeline = InspectionPipeline(settings)
    batch_id = pipeline.create_batch(SAMPLE_VIDEO, "sample_conveyor.mp4")

    progress: list[tuple[int, int | None]] = []
    result = pipeline.process_batch(
        batch_id,
        progress_callback=lambda processed, total: progress.append((processed, total)),
    )

    assert result.status == "COMPLETED"
    assert result.total_frames == 160
    assert result.processed_frames == 160
    assert result.total_products == 4
    assert result.inspected_products == 4
    assert (
        result.conforming_count + result.non_conforming_count + result.verification_count
        == 4
    )
    assert result.is_mock is True
    assert len(progress) == 160
    assert progress[0] == (1, 160) and progress[-1] == (160, 160)

    assert result.annotated_video_path == f"outputs/batch_{batch_id:04d}/annotated.mp4"
    annotated_path = tmp_path / result.annotated_video_path
    assert annotated_path.is_file()
    assert annotated_path.stat().st_size > 10_000

    with SessionLocal() as db:
        batch = db.get(InspectionBatch, batch_id)
        products = (
            db.query(ProductInspection)
            .filter(ProductInspection.batch_id == batch_id)
            .order_by(ProductInspection.track_id)
            .all()
        )
        explanations = {
            explanation.product_id: explanation
            for explanation in db.query(ProductExplanation)
            .filter(
                ProductExplanation.product_id.in_([product.id for product in products])
            )
            .all()
        }

    assert batch is not None
    assert batch.status == "COMPLETED"
    assert batch.total_frames == 160
    assert batch.processed_frames == 160
    assert batch.total_products == 4
    assert batch.inspected_products == 4
    assert batch.is_mock is True
    assert batch.error_message is None
    assert batch.annotated_video_path == result.annotated_video_path
    assert batch.original_video_filename == "sample_conveyor.mp4"
    assert Path(batch.original_video_path).name == "sample_conveyor.mp4"

    assert len(products) == 4
    assert len(explanations) == 4
    assert batch.conforming_count == sum(p.verdict == "CONFORME" for p in products)
    assert batch.non_conforming_count == sum(p.verdict == "NON_CONFORME" for p in products)
    assert batch.verification_count == sum(p.verdict == "A_VERIFIER" for p in products)

    evidence_dir = tmp_path / "evidence" / f"batch_{batch_id:04d}"
    for product in products:
        assert product.track_id > 0
        assert 0 <= product.frame_number < 160
        assert product.timestamp_seconds == pytest.approx(product.frame_number / 15.0)
        assert product.crop_path is not None
        assert product.crop_path.startswith(f"crops/batch_{batch_id:04d}/")
        crop_file = tmp_path / product.crop_path
        assert crop_file.is_file()
        saved = cv2.imread(str(crop_file))
        assert saved is not None and saved.shape[2] == 3
        assert product.verdict in {"CONFORME", "NON_CONFORME", "A_VERIFIER"}
        assert product.is_mock is True
        assert product.gemini_response["simulated"] is True
        assert "SIMULATED" in product.gemini_response["note"]
        assert product.gemini_response["decision"]["verdict"] == product.verdict
        assert set(product.defect_scores) == set(ALL_QUESTION_KEYS)

        explanation = explanations[product.id]
        assert "SIMULÉ" in explanation.explanation
        assert "preuve causale" in explanation.explanation
        assert explanation.model_information["decision_source"] == "simulated"
        assert explanation.model_information["is_mock"] is True
        assert explanation.model_information["mode"] == "mock"
        assert explanation.model_information["yolo_model"] == "yolov8n.pt"
        assert explanation.model_information["scores_calibrated"] is False
        assert explanation.model_information["gemini_internal_reasoning_available"] is False
        assert explanation.model_information["defect_localization_available"] is False
        assert explanation.decision_thresholds["defect_non_conforme"] == 0.75
        assert explanation.decision_thresholds["defect_verifier"] == 0.35
        assert explanation.decision_thresholds["clarity_insufficient"] == 0.50
        assert explanation.decision_thresholds["source"] == "snapshot_at_decision_time"
        assert len(explanation.criteria_results) == 7
        assert all(item["available"] for item in explanation.criteria_results)
        assert [step["key"] for step in explanation.decision_trace["steps"]] == [
            "image",
            "criteria",
            "scores",
            "decision_rules",
            "final_verdict",
            "justification",
        ]

        evidence = explanation.evidence_images
        assert evidence["original"]["available"] is True
        assert evidence["annotated"]["available"] is True
        assert evidence["crop"]["available"] is True
        assert evidence["crop"]["path"] == product.crop_path
        assert evidence["crop"]["sent_to_gemini_api"] is False
        assert evidence["crop"]["used_as_decision_input"] is True
        assert evidence["original"]["path"].startswith(f"evidence/batch_{batch_id:04d}/")
        assert evidence["annotated"]["path"].startswith(f"evidence/batch_{batch_id:04d}/")
        assert evidence["annotated"]["bbox"] is not None
        assert "pas le défaut" in evidence["annotated"]["note"]

        original_evidence_path = tmp_path / evidence["original"]["path"]
        annotated_evidence_path = tmp_path / evidence["annotated"]["path"]
        assert original_evidence_path.is_file()
        assert annotated_evidence_path.is_file()
        original = cv2.imread(str(original_evidence_path))
        annotated = cv2.imread(str(annotated_evidence_path))
        assert original is not None and original.shape == (540, 960, 3)
        assert annotated is not None and annotated.shape == (540, 960, 3)
        assert not (original == annotated).all()
        assert explanation.quality_information["available"] is True
        assert explanation.quality_information["bbox"] == evidence["annotated"]["bbox"]
        assert explanation.quality_information["frame_size"] == {
            "width": 960,
            "height": 540,
        }
        assert str(tmp_path) not in json.dumps(evidence)
        assert str(tmp_path) not in json.dumps(explanation.quality_information)

    assert len(list(evidence_dir.glob("*.jpg"))) == 8
    assert {p.name for p in evidence_dir.glob("*.jpg")} == {
        f"track_{product.track_id:04d}_{kind}.jpg"
        for product in products
        for kind in ("original", "annotated")
    }

    capture = cv2.VideoCapture(str(annotated_path))
    assert capture.isOpened()
    assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == 160
    assert capture.get(cv2.CAP_PROP_FRAME_WIDTH) == 960
    assert capture.get(cv2.CAP_PROP_FRAME_HEIGHT) == 540
    assert capture.get(cv2.CAP_PROP_FPS) == pytest.approx(15.0)
    decoded = 0
    while True:
        ok, _frame = capture.read()
        if not ok:
            break
        decoded += 1
    capture.release()
    assert decoded == 160
