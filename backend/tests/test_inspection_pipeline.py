"""Unit tests for the Phase 4 inspection pipeline (CV -> Gemini -> SQLite).

A fake analyzer and a fake decision service keep these tests fast and fully
deterministic. No YOLO model is loaded and no Gemini API is called.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from app.config import Settings
from app.database import SessionLocal, init_db
from app.models import InspectionBatch, ProductExplanation, ProductInspection
from app.services.best_crop import CropCandidateSummary, CropQuality
from app.services.gemini_decision import (
    GeminiInspectionResult,
    GeminiQuotaExceededError,
    QuestionScore,
)
from app.services.inspection_pipeline import (
    InspectionPipeline,
    InspectionPipelineError,
    PipelineResult,
)
from app.services.questions import ALL_QUESTION_KEYS
from app.services.video_analyzer import (
    FINALIZATION_INSPECTION_ZONE,
    FINALIZATION_MISSING_FRAMES,
    FINALIZATION_VIDEO_END,
    FinalizedTrack,
    VideoAnalysisError,
    VideoAnalysisResult,
)

FRAME_WIDTH = 160
FRAME_HEIGHT = 120
FPS = 10.0


# ---------------------------------------------------------------------------
# Isolation
# ---------------------------------------------------------------------------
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


def make_settings(storage_dir: Path, **overrides: Any) -> Settings:
    base = {
        "_env_file": None,
        "storage_dir": storage_dir,
        "gemini_mock_mode": False,
        "gemini_api_key": "test-secret-key",
        "yolo_model_path": "yolov8n.pt",
        "max_missing_frames": 15,
        "min_crop_width": 16,
        "min_crop_height": 16,
        "min_crop_sharpness": 0.0,
    }
    base.update(overrides)
    return Settings(**base)


def create_video_file(storage_dir: Path, name: str = "input.mp4") -> Path:
    path = storage_dir / "uploads" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"fake video bytes")
    return path


def create_real_video_file(storage_dir: Path, name: str = "real_input.mp4") -> Path:
    path = storage_dir / "uploads" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (FRAME_WIDTH, FRAME_HEIGHT)
    )
    assert writer.isOpened()
    for _ in range(12):
        frame = np.full((FRAME_HEIGHT, FRAME_WIDTH, 3), 110, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path


# ---------------------------------------------------------------------------
# Fake analyzer
# ---------------------------------------------------------------------------
@dataclass
class TrackSpec:
    track_id: int
    acceptable: bool = True
    write_crop: bool = True
    frame_number: int = 5
    bbox: tuple[int, int, int, int] = (10, 10, 50, 100)
    confidence: float = 0.90
    width: int = 40
    height: int = 90
    last_frame: int = 8
    last_confidence: float = 0.80
    finalization_reason: str = FINALIZATION_INSPECTION_ZONE


def make_quality(spec: TrackSpec) -> CropQuality:
    return CropQuality(
        sharpness=250.0,
        sharpness_score=0.625,
        area_ratio=(spec.width * spec.height) / (FRAME_WIDTH * FRAME_HEIGHT),
        area_score=0.5,
        visibility=1.0,
        edge_distance=0.9,
        detection_confidence=spec.confidence,
        resolution_score=1.0,
        quality_score=0.9,
        acceptable=spec.acceptable,
        rejection_reasons=() if spec.acceptable else ("crop_too_blurry",),
        width=spec.width,
        height=spec.height,
    )


@dataclass
class FakeAnalyzer:
    specs: list[TrackSpec] = field(default_factory=list)
    total_frames: int | None = 12
    processed_frames: int | None = None
    fps: float = FPS
    error: Exception | None = None
    calls: list[dict[str, Any]] = field(default_factory=list)

    def analyze_video(
        self,
        video_path: str | Path,
        *,
        annotated_output_path: str | Path | None = None,
        crop_output_dir: str | Path | None = None,
        progress_callback=None,
    ) -> VideoAnalysisResult:
        self.calls.append(
            {
                "video_path": Path(video_path),
                "annotated_output_path": annotated_output_path,
                "crop_output_dir": crop_output_dir,
            }
        )
        if self.error is not None:
            raise self.error

        processed = self.processed_frames
        if processed is None:
            processed = self.total_frames if self.total_frames is not None else 12

        annotated_path: Path | None = None
        if annotated_output_path is not None:
            annotated_path = Path(annotated_output_path).resolve()
            annotated_path.parent.mkdir(parents=True, exist_ok=True)
            annotated_path.write_bytes(b"fake annotated video")

        crops_dir = Path(crop_output_dir) if crop_output_dir is not None else None
        tracks: list[FinalizedTrack] = []
        for spec in self.specs:
            timestamp = spec.frame_number / self.fps
            crop_path: Path | None = None
            best = None
            if spec.acceptable:
                best = CropCandidateSummary(
                    track_id=spec.track_id,
                    frame_number=spec.frame_number,
                    timestamp_seconds=timestamp,
                    bbox=spec.bbox,
                    confidence=spec.confidence,
                    width=spec.width,
                    height=spec.height,
                    quality=make_quality(spec),
                )
                if crops_dir is not None:
                    crops_dir.mkdir(parents=True, exist_ok=True)
                    crop_path = crops_dir / f"track_{spec.track_id:04d}.jpg"
                    if spec.write_crop:
                        image = np.full(
                            (spec.height, spec.width, 3), 120, dtype=np.uint8
                        )
                        assert cv2.imwrite(str(crop_path), image)
            tracks.append(
                FinalizedTrack(
                    track_id=spec.track_id,
                    finalization_reason=spec.finalization_reason,
                    first_frame=0,
                    last_frame=spec.last_frame,
                    frames_seen=max(1, spec.last_frame),
                    candidates_evaluated=max(1, spec.last_frame),
                    best_crop=best,
                    crop_path=crop_path,
                    last_confidence=spec.last_confidence,
                )
            )

        if progress_callback is not None:
            for index in range(1, processed + 1):
                progress_callback(index, self.total_frames)

        return VideoAnalysisResult(
            video_path=Path(video_path).resolve(),
            annotated_video_path=annotated_path,
            fps=self.fps,
            width=FRAME_WIDTH,
            height=FRAME_HEIGHT,
            total_frames=self.total_frames,
            processed_frames=processed,
            duration_seconds=processed / self.fps,
            detections_total=sum(max(1, s.last_frame) for s in self.specs),
            unique_tracks=len(tracks),
            finalized_tracks=tracks,
            finalization_counts={
                FINALIZATION_INSPECTION_ZONE: len(tracks),
                FINALIZATION_MISSING_FRAMES: 0,
                FINALIZATION_VIDEO_END: 0,
            },
            tracks_without_acceptable_crop=sum(1 for t in tracks if t.best_crop is None),
        )


# ---------------------------------------------------------------------------
# Fake Gemini decision service
# ---------------------------------------------------------------------------
def make_gemini_result(
    probabilities: dict[str, float] | None = None,
    *,
    is_mock: bool = False,
    mode: str = "live",
) -> GeminiInspectionResult:
    values = {key: 0.05 for key in ALL_QUESTION_KEYS}
    if probabilities:
        values.update(probabilities)
    scores = {
        key: QuestionScore(
            probability=value, confidence=round(max(value, 1.0 - value), 4)
        )
        for key, value in values.items()
    }
    raw: dict[str, Any] = {
        "simulated": is_mock,
        "mock": is_mock,
        "mode": mode,
        "model": "test-model" if not is_mock else "mock",
        "api_version": None if is_mock else "v1beta",
        "answers": {
            key: {"type": "noul", "noul": value, "confidence": max(value, 1.0 - value)}
            for key, value in values.items()
        },
        "usage": None if is_mock else {"total_input_tokens": 100},
        "latency_ms": 0 if is_mock else 12,
        "attempts": 0 if is_mock else 1,
    }
    if is_mock:
        raw["note"] = "SIMULATED: test result."
    return GeminiInspectionResult(
        scores=scores,
        is_mock=is_mock,
        mode=mode,
        model="mock" if is_mock else "test-model",
        api_version=None if is_mock else "v1beta",
        latency_ms=0 if is_mock else 12,
        attempts=0 if is_mock else 1,
        usage=None if is_mock else {"total_input_tokens": 100},
        raw=raw,
    )


@dataclass
class FakeDecisionService:
    results: dict[int, Any] = field(default_factory=dict)
    default: Any | None = None
    calls: list[tuple[Path, int | None]] = field(default_factory=list)

    def analyze_crop(self, crop_path: str | Path, *, track_id: int | None = None):
        self.calls.append((Path(crop_path), track_id))
        result = self.results.get(track_id, self.default)
        if isinstance(result, BaseException):
            raise result
        if result is None:
            raise AssertionError(f"no fake decision configured for track {track_id}")
        return result


def make_pipeline(
    tmp_path: Path,
    analyzer: FakeAnalyzer,
    decision_service: FakeDecisionService | None = None,
    **settings_overrides: Any,
) -> InspectionPipeline:
    settings = make_settings(tmp_path, **settings_overrides)
    return InspectionPipeline(
        settings,
        analyzer=analyzer,
        decision_service=decision_service or FakeDecisionService(),
    )


# ---------------------------------------------------------------------------
# Batch registration
# ---------------------------------------------------------------------------
def test_create_batch_registers_pending_batch_with_storage_relative_path(tmp_path):
    pipeline = make_pipeline(tmp_path, FakeAnalyzer([]))
    video = create_video_file(tmp_path)

    batch_id = pipeline.create_batch(video, r"C:\incoming\clip.mp4")

    with SessionLocal() as db:
        batch = db.get(InspectionBatch, batch_id)
        assert batch is not None
        assert batch.status == "PENDING"
        assert batch.original_video_filename == "clip.mp4"
        assert batch.original_video_path == "uploads/input.mp4"
        assert batch.annotated_video_path is None
        assert batch.total_frames == 0
        assert batch.processed_frames == 0
        assert batch.total_products == 0
        assert batch.inspected_products == 0
        assert batch.conforming_count == 0
        assert batch.non_conforming_count == 0
        assert batch.verification_count == 0
        assert batch.is_mock is None
        assert batch.error_message is None
        assert batch.completed_at is None


def test_create_batch_missing_video_raises_typed_error(tmp_path):
    pipeline = make_pipeline(tmp_path, FakeAnalyzer([]))
    with pytest.raises(InspectionPipelineError) as excinfo:
        pipeline.create_batch(tmp_path / "missing.mp4")
    assert excinfo.value.code == "video_not_found"


# ---------------------------------------------------------------------------
# Successful processing
# ---------------------------------------------------------------------------
def test_process_batch_persists_products_counts_and_outputs(tmp_path):
    specs = [
        TrackSpec(1, frame_number=5, confidence=0.91, last_frame=8, last_confidence=0.85),
        TrackSpec(2, frame_number=6, confidence=0.88, last_frame=9, last_confidence=0.82),
        TrackSpec(3, frame_number=7, confidence=0.87, last_frame=10, last_confidence=0.80),
        TrackSpec(4, acceptable=False, last_frame=11, last_confidence=0.42),
    ]
    analyzer = FakeAnalyzer(specs, total_frames=12)
    decisions = FakeDecisionService(
        {
            1: make_gemini_result(),
            2: make_gemini_result({"scratches_cracks": 0.90}),
            3: make_gemini_result({"image_clarity_insufficient": 0.90}),
        }
    )
    pipeline = make_pipeline(tmp_path, analyzer, decisions)
    batch_id = pipeline.create_batch(create_video_file(tmp_path), "clip.mp4")

    progress: list[tuple[int, int | None]] = []
    result = pipeline.process_batch(
        batch_id, progress_callback=lambda processed, total: progress.append((processed, total))
    )

    assert isinstance(result, PipelineResult)
    assert result.status == "COMPLETED"
    assert result.total_frames == 12
    assert result.processed_frames == 12
    assert result.duration_seconds == pytest.approx(1.2)
    assert result.total_products == 4
    assert result.inspected_products == 4
    assert result.conforming_count == 1
    assert result.non_conforming_count == 1
    assert result.verification_count == 2
    assert result.is_mock is False
    assert result.annotated_video_path == f"outputs/batch_{batch_id:04d}/annotated.mp4"
    assert (tmp_path / result.annotated_video_path).is_file()
    assert progress == [(index, 12) for index in range(1, 13)]

    # Exactly one Gemini call per acceptable crop; the no-crop track is skipped.
    assert [call[1] for call in decisions.calls] == [1, 2, 3]
    assert all(path.is_file() for path, _track_id in decisions.calls)

    with SessionLocal() as db:
        batch = db.get(InspectionBatch, batch_id)
        assert batch is not None
        assert batch.status == "COMPLETED"
        assert batch.completed_at is not None
        assert batch.error_message is None
        assert batch.total_frames == 12
        assert batch.processed_frames == 12
        assert batch.total_products == 4
        assert batch.inspected_products == 4
        assert batch.conforming_count == 1
        assert batch.non_conforming_count == 1
        assert batch.verification_count == 2
        assert batch.is_mock is False
        assert batch.annotated_video_path == result.annotated_video_path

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

    assert [product.track_id for product in products] == [1, 2, 3, 4]
    assert len(explanations) == 4
    first, second, third, fourth = products

    # CONFORME product.
    assert first.verdict == "CONFORME"
    assert first.severity == "NONE"
    assert first.defect_scores["scratches_cracks"]["probability"] == pytest.approx(0.05)
    assert first.detected_defects == []
    assert first.crop_path == f"crops/batch_{batch_id:04d}/track_0001.jpg"
    assert (tmp_path / first.crop_path).is_file()
    assert first.frame_number == 5
    assert first.timestamp_seconds == pytest.approx(0.5)
    assert first.yolo_confidence == pytest.approx(0.91)
    assert first.sharpness_score == pytest.approx(250.0)
    assert first.visibility_score == pytest.approx(1.0)
    assert first.is_mock is False
    assert first.gemini_response["decision"]["verdict"] == "CONFORME"

    # NON_CONFORME product.
    assert second.verdict == "NON_CONFORME"
    assert second.severity == "HIGH"
    assert second.detected_defects == ["scratches_cracks"]
    assert second.gemini_response["decision"]["verdict"] == "NON_CONFORME"

    # Clarity gate -> A_VERIFIER.
    assert third.verdict == "A_VERIFIER"
    assert third.severity == "LOW"
    assert "clarity_insufficient" in " ".join(
        third.gemini_response["decision"]["reasons"]
    )

    # No acceptable crop -> A_VERIFIER without any Gemini call.
    assert fourth.verdict == "A_VERIFIER"
    assert fourth.severity == "LOW"
    assert fourth.crop_path is None
    assert fourth.defect_scores == {}
    assert fourth.detected_defects == []
    assert fourth.frame_number == 11
    assert fourth.timestamp_seconds == pytest.approx(1.1)
    assert fourth.yolo_confidence == pytest.approx(0.42)
    assert fourth.sharpness_score is None
    assert fourth.visibility_score is None
    assert fourth.is_mock is False
    assert fourth.gemini_response["skipped"] is True
    assert fourth.gemini_response["reason"] == "no_acceptable_crop"
    assert fourth.gemini_response["decision"]["verdict"] == "A_VERIFIER"

    assert [summary.track_id for summary in result.products] == [1, 2, 3, 4]
    assert result.to_dict()["products"][1]["verdict"] == "NON_CONFORME"
    assert json.loads(json.dumps(result.to_dict()))["status"] == "COMPLETED"

    # XAI traces are recorded for every product, including fallback products.
    first_explanation = explanations[first.id]
    assert "Verdict CONFORME" in first_explanation.explanation
    assert len(first_explanation.criteria_results) == 7
    assert all(item["available"] for item in first_explanation.criteria_results)
    assert [step["key"] for step in first_explanation.decision_trace["steps"]] == [
        "image",
        "criteria",
        "scores",
        "decision_rules",
        "final_verdict",
        "justification",
    ]
    assert first_explanation.decision_thresholds["defect_non_conforme"] == 0.75
    assert first_explanation.model_information["decision_source"] == "gemini"
    assert first_explanation.model_information["yolo_model"] == "yolov8n.pt"
    assert first_explanation.evidence_images["crop"]["available"] is True
    assert first_explanation.evidence_images["crop"]["path"] == first.crop_path
    assert first_explanation.evidence_images["crop"]["sent_to_gemini_api"] is True
    # The fake source file is not a decodable video: evidence is honestly unavailable.
    assert first_explanation.evidence_images["original"]["available"] is False
    assert first_explanation.evidence_images["annotated"]["available"] is False

    second_explanation = explanations[second.id]
    assert "Verdict NON_CONFORME" in second_explanation.explanation
    assert second_explanation.decision_reasons[0]["code"] == "defect_above_non_conforme"

    third_explanation = explanations[third.id]
    assert "Verdict A_VERIFIER" in third_explanation.explanation
    assert third_explanation.decision_reasons[0]["code"] == "clarity_insufficient"

    fourth_explanation = explanations[fourth.id]
    assert fourth_explanation.model_information["decision_source"] == "fallback"
    assert all(
        item["result"] == "non_evalue" for item in fourth_explanation.criteria_results
    )
    assert "Aucun crop acceptable" in fourth_explanation.explanation
    assert fourth_explanation.evidence_images["crop"]["available"] is False
    assert fourth_explanation.evidence_images["crop"]["reason"] == "no_acceptable_crop"


def test_mock_mode_uses_simulated_decisions_and_labels_products(tmp_path):
    analyzer = FakeAnalyzer([TrackSpec(1)], total_frames=6)
    settings = make_settings(
        tmp_path, gemini_mock_mode=True, gemini_api_key=None
    )
    # Real GeminiDecisionService in mock mode: no client and no API call.
    pipeline = InspectionPipeline(settings, analyzer=analyzer)
    batch_id = pipeline.create_batch(create_video_file(tmp_path), "clip.mp4")

    result = pipeline.process_batch(batch_id)

    assert result.status == "COMPLETED"
    assert result.inspected_products == 1
    assert result.is_mock is True

    with SessionLocal() as db:
        batch = db.get(InspectionBatch, batch_id)
        product = (
            db.query(ProductInspection)
            .filter(ProductInspection.batch_id == batch_id)
            .one()
        )
        explanation = (
            db.query(ProductExplanation)
            .filter(ProductExplanation.product_id == product.id)
            .one()
        )

    assert batch.is_mock is True
    assert product.is_mock is True
    assert product.gemini_response["simulated"] is True
    assert product.gemini_response["mock"] is True
    assert "SIMULATED" in product.gemini_response["note"]
    assert product.gemini_response["decision"]["verdict"] == product.verdict
    assert set(product.defect_scores) == set(ALL_QUESTION_KEYS)
    assert product.verdict in {"CONFORME", "NON_CONFORME", "A_VERIFIER"}
    assert "SIMULÉ" in explanation.explanation
    assert explanation.model_information["decision_source"] == "simulated"
    assert explanation.model_information["is_mock"] is True
    assert explanation.evidence_images["crop"]["sent_to_gemini_api"] is False


def test_missing_crop_file_falls_back_without_calling_gemini(tmp_path):
    analyzer = FakeAnalyzer([TrackSpec(1, write_crop=False, confidence=0.77)])
    decisions = FakeDecisionService()
    pipeline = make_pipeline(tmp_path, analyzer, decisions)
    batch_id = pipeline.create_batch(create_video_file(tmp_path), "clip.mp4")

    result = pipeline.process_batch(batch_id)

    assert result.verification_count == 1
    assert decisions.calls == []
    with SessionLocal() as db:
        product = (
            db.query(ProductInspection)
            .filter(ProductInspection.batch_id == batch_id)
            .one()
        )
    assert product.verdict == "A_VERIFIER"
    assert product.crop_path is None
    assert product.gemini_response["skipped"] is True
    assert product.gemini_response["reason"] == "crop_file_missing"
    # Detection/crop metadata is still preserved for traceability.
    assert product.frame_number == 5
    assert product.yolo_confidence == pytest.approx(0.77)
    assert product.sharpness_score == pytest.approx(250.0)


# ---------------------------------------------------------------------------
# Gemini failure handling
# ---------------------------------------------------------------------------
def test_gemini_error_falls_back_to_a_verifier_and_sanitizes_message(tmp_path):
    error = GeminiQuotaExceededError(
        "quota exceeded for key test-secret-key; retry later",
        status_code=429,
        attempts=4,
    )
    analyzer = FakeAnalyzer([TrackSpec(1)])
    decisions = FakeDecisionService({1: error})
    pipeline = make_pipeline(
        tmp_path,
        analyzer,
        decisions,
        gemini_mock_mode=False,
        gemini_api_key="test-secret-key",
    )
    batch_id = pipeline.create_batch(create_video_file(tmp_path), "clip.mp4")

    result = pipeline.process_batch(batch_id)

    assert result.status == "COMPLETED"
    assert result.verification_count == 1
    assert result.conforming_count == 0
    with SessionLocal() as db:
        product = (
            db.query(ProductInspection)
            .filter(ProductInspection.batch_id == batch_id)
            .one()
        )
        batch = db.get(InspectionBatch, batch_id)

    assert product.verdict == "A_VERIFIER"
    assert product.severity == "LOW"
    assert product.defect_scores == {}
    assert product.detected_defects == []
    assert product.is_mock is False
    assert product.crop_path is not None
    error_info = product.gemini_response["error"]
    assert error_info["code"] == "quota_exceeded"
    assert error_info["status_code"] == 429
    assert error_info["attempts"] == 4
    assert "test-secret-key" not in error_info["message"]
    assert "***" in error_info["message"]
    assert product.gemini_response["decision"]["verdict"] == "A_VERIFIER"
    assert batch.status == "COMPLETED"


def test_unconfigured_live_mode_marks_products_a_verifier(tmp_path):
    analyzer = FakeAnalyzer([TrackSpec(1)])
    settings = make_settings(
        tmp_path, gemini_mock_mode=False, gemini_api_key=None
    )
    pipeline = InspectionPipeline(settings, analyzer=analyzer)
    batch_id = pipeline.create_batch(create_video_file(tmp_path), "clip.mp4")

    result = pipeline.process_batch(batch_id)

    assert result.status == "COMPLETED"
    assert result.verification_count == 1
    with SessionLocal() as db:
        product = (
            db.query(ProductInspection)
            .filter(ProductInspection.batch_id == batch_id)
            .one()
        )
    assert product.verdict == "A_VERIFIER"
    assert product.gemini_response["error"]["code"] == "not_configured"
    assert product.gemini_response["mode"] == "unconfigured"


# ---------------------------------------------------------------------------
# Batch-level errors and idempotency
# ---------------------------------------------------------------------------
def test_analyzer_failure_marks_batch_failed_and_raises(tmp_path):
    analyzer = FakeAnalyzer(
        [], error=VideoAnalysisError("Video file not found: 'missing.mp4'.", code="video_not_found")
    )
    pipeline = make_pipeline(tmp_path, analyzer)
    batch_id = pipeline.create_batch(create_video_file(tmp_path), "clip.mp4")

    with pytest.raises(InspectionPipelineError) as excinfo:
        pipeline.process_batch(batch_id)

    assert excinfo.value.code == "video_not_found"
    assert excinfo.value.batch_id == batch_id
    with SessionLocal() as db:
        batch = db.get(InspectionBatch, batch_id)
        products = (
            db.query(ProductInspection)
            .filter(ProductInspection.batch_id == batch_id)
            .all()
        )
    assert batch.status == "FAILED"
    assert batch.error_message.startswith("video_not_found:")
    assert batch.completed_at is not None
    assert batch.inspected_products == 0
    assert batch.conforming_count == batch.non_conforming_count == 0
    assert batch.verification_count == 0
    assert products == []


def test_ffmpeg_unavailable_marks_batch_failed_without_annotated_video(tmp_path):
    analyzer = FakeAnalyzer(
        [],
        error=VideoAnalysisError(
            "FFmpeg is not available: install it or the imageio-ffmpeg package.",
            code="ffmpeg_unavailable",
        ),
    )
    pipeline = make_pipeline(tmp_path, analyzer)
    batch_id = pipeline.create_batch(create_video_file(tmp_path), "clip.mp4")

    with pytest.raises(InspectionPipelineError) as excinfo:
        pipeline.process_batch(batch_id)

    assert excinfo.value.code == "ffmpeg_unavailable"
    with SessionLocal() as db:
        batch = db.get(InspectionBatch, batch_id)
    assert batch.status == "FAILED"
    assert batch.annotated_video_path is None
    assert batch.error_message.startswith("ffmpeg_unavailable:")


def test_unknown_batch_raises_batch_not_found(tmp_path):
    pipeline = make_pipeline(tmp_path, FakeAnalyzer([]))
    with pytest.raises(InspectionPipelineError) as excinfo:
        pipeline.process_batch(999_999)
    assert excinfo.value.code == "batch_not_found"


def test_processed_batch_requires_allow_reprocess(tmp_path):
    analyzer = FakeAnalyzer([TrackSpec(1)])
    decisions = FakeDecisionService({1: make_gemini_result()})
    pipeline = make_pipeline(tmp_path, analyzer, decisions)
    batch_id = pipeline.create_batch(create_video_file(tmp_path), "clip.mp4")

    first = pipeline.process_batch(batch_id)
    assert first.inspected_products == 1
    stale_evidence = tmp_path / "evidence" / f"batch_{batch_id:04d}" / "stale.jpg"
    stale_evidence.parent.mkdir(parents=True, exist_ok=True)
    stale_evidence.write_bytes(b"old evidence")

    with pytest.raises(InspectionPipelineError) as excinfo:
        pipeline.process_batch(batch_id)
    assert excinfo.value.code == "batch_already_processed"
    assert len(decisions.calls) == 1

    second = pipeline.process_batch(batch_id, allow_reprocess=True)
    assert second.inspected_products == 1
    assert second.status == "COMPLETED"
    assert len(decisions.calls) == 2
    assert not stale_evidence.exists()

    with SessionLocal() as db:
        products = (
            db.query(ProductInspection)
            .filter(ProductInspection.batch_id == batch_id)
            .all()
        )
        batch = db.get(InspectionBatch, batch_id)
        explanations = db.query(ProductExplanation).all()
    assert len(products) == 1
    assert len(explanations) == 1
    assert explanations[0].product_id == products[0].id
    assert batch.inspected_products == 1
    assert batch.conforming_count == 1


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------
def test_zero_tracks_completes_with_zero_counts(tmp_path):
    analyzer = FakeAnalyzer([], total_frames=4)
    decisions = FakeDecisionService()
    pipeline = make_pipeline(tmp_path, analyzer, decisions)
    batch_id = pipeline.create_batch(create_video_file(tmp_path), "clip.mp4")

    result = pipeline.process_batch(batch_id)

    assert result.status == "COMPLETED"
    assert result.total_products == 0
    assert result.inspected_products == 0
    assert result.conforming_count == 0
    assert result.non_conforming_count == 0
    assert result.verification_count == 0
    assert result.annotated_video_path is not None
    assert decisions.calls == []
    with SessionLocal() as db:
        assert (
            db.query(ProductInspection)
            .filter(ProductInspection.batch_id == batch_id)
            .count()
            == 0
        )


def test_unknown_total_frames_falls_back_to_processed_count(tmp_path):
    analyzer = FakeAnalyzer([TrackSpec(1)], total_frames=None, processed_frames=7)
    pipeline = make_pipeline(tmp_path, analyzer, FakeDecisionService({1: make_gemini_result()}))
    batch_id = pipeline.create_batch(create_video_file(tmp_path), "clip.mp4")

    result = pipeline.process_batch(batch_id)

    assert result.total_frames == 7
    assert result.processed_frames == 7
    with SessionLocal() as db:
        batch = db.get(InspectionBatch, batch_id)
    assert batch.total_frames == 7
    assert batch.processed_frames == 7


# ---------------------------------------------------------------------------
# XAI evidence / non-blocking hook
# ---------------------------------------------------------------------------
def test_pipeline_captures_original_and_yolo_annotated_evidence_frames(tmp_path):
    video = create_real_video_file(tmp_path)
    analyzer = FakeAnalyzer([TrackSpec(1, frame_number=5)], total_frames=12)
    decisions = FakeDecisionService({1: make_gemini_result()})
    pipeline = make_pipeline(tmp_path, analyzer, decisions)
    batch_id = pipeline.create_batch(video, "real_input.mp4")

    result = pipeline.process_batch(batch_id)
    assert result.status == "COMPLETED"

    with SessionLocal() as db:
        product = (
            db.query(ProductInspection)
            .filter(ProductInspection.batch_id == batch_id)
            .one()
        )
        explanation = (
            db.query(ProductExplanation)
            .filter(ProductExplanation.product_id == product.id)
            .one()
        )

    evidence = explanation.evidence_images
    assert evidence["original"]["available"] is True
    assert evidence["annotated"]["available"] is True
    assert evidence["crop"]["available"] is True
    original_path = tmp_path / evidence["original"]["path"]
    annotated_path = tmp_path / evidence["annotated"]["path"]
    assert original_path.is_file()
    assert annotated_path.is_file()
    assert original_path.parent == tmp_path / "evidence" / f"batch_{batch_id:04d}"
    original = cv2.imread(str(original_path))
    annotated = cv2.imread(str(annotated_path))
    assert original is not None and original.shape == (FRAME_HEIGHT, FRAME_WIDTH, 3)
    assert annotated is not None and annotated.shape == (FRAME_HEIGHT, FRAME_WIDTH, 3)
    assert not (original == annotated).all()
    assert evidence["annotated"]["bbox"] == {"x1": 10, "y1": 10, "x2": 50, "y2": 100}
    assert "pas le défaut" in evidence["annotated"]["note"]
    assert explanation.quality_information["crop_quality"]["quality_score"] == 0.9
    assert str(tmp_path) not in json.dumps(evidence)


def test_xai_failure_does_not_fail_inspection_batch(tmp_path, monkeypatch):
    analyzer = FakeAnalyzer([TrackSpec(1)], total_frames=6)
    decisions = FakeDecisionService({1: make_gemini_result()})
    pipeline = make_pipeline(tmp_path, analyzer, decisions)

    def broken_record(*args, **kwargs):
        raise RuntimeError("simulated XAI failure")

    monkeypatch.setattr(pipeline._xai, "record_for_product", broken_record)
    batch_id = pipeline.create_batch(create_video_file(tmp_path), "clip.mp4")

    result = pipeline.process_batch(batch_id)
    assert result.status == "COMPLETED"
    assert result.inspected_products == 1
    with SessionLocal() as db:
        assert db.query(ProductInspection).filter_by(batch_id=batch_id).count() == 1
        assert db.query(ProductExplanation).count() == 0
