"""Unit tests for the internal XAI service (evidence capture, trace, persistence)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from app.config import Settings
from app.database import SessionLocal, init_db
from app.models import (
    BatchStatus,
    InspectionBatch,
    ProductExplanation,
    ProductInspection,
    Severity,
    Verdict,
)
from app.services.best_crop import CropCandidateSummary, CropQuality
from app.services.decision_engine import DecisionThresholds, evaluate_decision
from app.services.questions import ALL_QUESTION_KEYS, CLARITY_QUESTION_KEY
from app.services.xai_service import XaiService, infer_legacy_thresholds

THRESHOLDS = DecisionThresholds(
    defect_non_conforme=0.75,
    defect_verifier=0.35,
    clarity_insufficient=0.50,
)
FRAME_WIDTH = 160
FRAME_HEIGHT = 120
FPS = 10.0
SECRET_KEY = "secret-xai-key-never-stored"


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
        "gemini_api_key": SECRET_KEY,
        "yolo_model_path": "yolov8n.pt",
        "yolo_tracker": "bytetrack.yaml",
        "min_crop_width": 16,
        "min_crop_height": 16,
        "min_crop_sharpness": 0.0,
    }
    base.update(overrides)
    return Settings(**base)


def write_video(path: Path, frame_count: int = 12) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (FRAME_WIDTH, FRAME_HEIGHT)
    )
    assert writer.isOpened()
    for index in range(frame_count):
        frame = np.full((FRAME_HEIGHT, FRAME_WIDTH, 3), 60 + index * 10, dtype=np.uint8)
        frame[:, 20:60, :] = (40, 120, 200)
        writer.write(frame)
    writer.release()
    return path


def make_quality(bbox=(20, 20, 60, 100)) -> CropQuality:
    width = bbox[2] - bbox[0]
    height = bbox[3] - bbox[1]
    return CropQuality(
        sharpness=250.0,
        sharpness_score=0.625,
        area_ratio=(width * height) / (FRAME_WIDTH * FRAME_HEIGHT),
        area_score=0.5,
        visibility=1.0,
        edge_distance=0.9,
        detection_confidence=0.91,
        resolution_score=1.0,
        quality_score=0.9,
        acceptable=True,
        rejection_reasons=(),
        width=width,
        height=height,
    )


def make_crop(
    *,
    track_id: int = 1,
    frame_number: int = 5,
    bbox=(20, 20, 60, 100),
) -> CropCandidateSummary:
    return CropCandidateSummary(
        track_id=track_id,
        frame_number=frame_number,
        timestamp_seconds=frame_number / FPS,
        bbox=bbox,
        confidence=0.91,
        width=bbox[2] - bbox[0],
        height=bbox[3] - bbox[1],
        quality=make_quality(bbox),
    )


def scores_for(**overrides: float) -> dict[str, dict[str, float]]:
    values = {key: 0.05 for key in ALL_QUESTION_KEYS}
    values.update(overrides)
    return {
        key: {"probability": value, "confidence": round(max(value, 1.0 - value), 4)}
        for key, value in values.items()
    }


def make_raw(
    scores: dict[str, dict[str, float]],
    decision: dict[str, Any],
    *,
    is_mock: bool = False,
) -> dict[str, Any]:
    raw: dict[str, Any] = {
        "simulated": is_mock,
        "mock": is_mock,
        "mode": "mock" if is_mock else "live",
        "model": "mock" if is_mock else "test-model",
        "api_version": None if is_mock else "v1beta",
        "answers": {
            key: {"type": "noul", "noul": entry["probability"], "confidence": entry["confidence"]}
            for key, entry in scores.items()
        },
        "usage": None if is_mock else {"total_input_tokens": 100},
        "latency_ms": 0 if is_mock else 12,
        "attempts": 0 if is_mock else 1,
        "decision": decision,
    }
    if is_mock:
        raw["note"] = "SIMULATED: test result."
    return raw


def make_product_row(
    settings: Settings,
    *,
    track_id: int = 1,
    crop_path: str | None = None,
    write_crop: bool = True,
    scores: dict[str, dict[str, float]] | None = None,
    is_mock: bool = False,
    skipped: bool = False,
    skip_reason: str | None = None,
    error_code: str | None = None,
    verdict_override: str | None = None,
    severity_override: str | None = None,
) -> tuple[int, int]:
    scores = scores_for() if scores is None else scores
    if skipped or error_code:
        detected: tuple[str, ...] = ()
        if verdict_override is not None:
            verdict = verdict_override
        else:
            verdict = Verdict.A_VERIFIER.value
        severity = severity_override or Severity.LOW.value
        reasons: tuple[str, ...] = (
            (skip_reason,) if skip_reason else (f"gemini_error:{error_code}",)
        )
        decision_summary = {
            "verdict": verdict,
            "severity": severity,
            "detected_defects": [],
            "reasons": list(reasons),
            "max_defect_probability": None,
            "clarity_probability": None,
        }
    else:
        outcome = evaluate_decision(scores, THRESHOLDS)
        verdict = verdict_override or outcome.verdict
        severity = severity_override or outcome.severity
        detected = outcome.detected_defects if verdict_override is None else ()
        decision_summary = outcome.to_summary_dict()
        if verdict_override is not None:
            decision_summary["verdict"] = verdict
            decision_summary["severity"] = severity
            decision_summary["detected_defects"] = list(detected)

    if skipped:
        raw: dict[str, Any] = {
            "skipped": True,
            "reason": skip_reason,
            "mode": "live",
            "decision": decision_summary,
        }
    elif error_code:
        raw = {
            "skipped": False,
            "mode": "live",
            "error": {
                "code": error_code,
                "message": "sanitised error detail",
                "status_code": 429,
                "attempts": 4,
            },
            "decision": decision_summary,
        }
    else:
        raw = make_raw(scores, decision_summary, is_mock=is_mock)

    with SessionLocal() as db:
        batch = InspectionBatch(
            original_video_filename="source.mp4",
            original_video_path="uploads/source.mp4",
            status=BatchStatus.COMPLETED.value,
        )
        db.add(batch)
        db.flush()

        stored_crop: str | None = None
        if crop_path is not None:
            crop_file = settings.storage_path / crop_path
            if write_crop:
                crop_file.parent.mkdir(parents=True, exist_ok=True)
                image = np.full((80, 40, 3), 120, dtype=np.uint8)
                assert cv2.imwrite(str(crop_file), image)
            stored_crop = crop_path

        product = ProductInspection(
            batch_id=batch.id,
            track_id=track_id,
            frame_number=5,
            timestamp_seconds=5 / FPS,
            crop_path=stored_crop,
            yolo_confidence=0.91,
            sharpness_score=250.0,
            visibility_score=1.0,
            verdict=verdict,
            defect_scores={} if (skipped or error_code) else scores,
            detected_defects=list(detected),
            severity=severity,
            gemini_response=raw,
            is_mock=is_mock,
        )
        db.add(product)
        db.commit()
        return int(batch.id), int(product.id)


def record(
    settings: Settings,
    *,
    product_id: int,
    source: Path | None,
    best_crop: CropCandidateSummary | None,
):
    service = XaiService(settings)
    with SessionLocal() as db:
        product = db.get(ProductInspection, product_id)
        assert product is not None
        row = service.record_for_product(
            db,
            product,
            source_video_path=source,
            frame_width=FRAME_WIDTH,
            frame_height=FRAME_HEIGHT,
            fps=FPS,
            best_crop=best_crop,
            thresholds=THRESHOLDS,
        )
        db.commit()
        db.refresh(row)
        _ = row.product  # load for detached assertions in tests
        return row


def test_live_product_records_evidence_criteria_trace_and_explanation(tmp_path):
    settings = make_settings(tmp_path)
    source = write_video(tmp_path / "uploads" / "source.mp4")
    batch_id, product_id = make_product_row(settings, track_id=1, crop_path=None)
    with SessionLocal() as db:
        product = db.get(ProductInspection, product_id)
        assert product is not None
        actual_rel = f"crops/batch_{batch_id:04d}/track_0001.jpg"
        target = settings.storage_path / actual_rel
        target.parent.mkdir(parents=True, exist_ok=True)
        assert cv2.imwrite(str(target), np.full((80, 40, 3), 120, dtype=np.uint8))
        product.crop_path = actual_rel
        db.commit()

    row = record(
        settings,
        product_id=product_id,
        source=source,
        best_crop=make_crop(track_id=1),
    )

    with SessionLocal() as db:
        stored = db.get(ProductExplanation, row.id)
        assert stored is not None

    # Textual explanation: deterministic French with scientific guardrails.
    assert "Verdict CONFORME" in stored.explanation
    assert "Critères conformes" in stored.explanation
    assert "preuve causale" in stored.explanation
    assert "raisonnement interne de Gemini" in stored.explanation
    assert "probabilités calibrées" in stored.explanation
    assert "SIMULÉ" not in stored.explanation
    assert SECRET_KEY not in stored.explanation

    # Criteria.
    assert [item["key"] for item in stored.criteria_results] == list(ALL_QUESTION_KEYS)
    assert all(item["available"] for item in stored.criteria_results)
    for item in stored.criteria_results:
        assert item["probability"] == 0.05
        assert item["confidence"] == pytest.approx(0.95)
        assert "ne sont pas des probabilités calibrées" in item["score_interpretation"]
        if item["key"] == CLARITY_QUESTION_KEY:
            assert item["result"] == "qualite_acceptable"
        else:
            assert item["result"] == "conforme"

    # Decision reasons / thresholds snapshot.
    assert [reason["code"] for reason in stored.decision_reasons] == [
        "all_defects_below_threshold",
        "clarity_acceptable",
    ]
    assert stored.decision_thresholds["defect_non_conforme"] == 0.75
    assert stored.decision_thresholds["defect_verifier"] == 0.35
    assert stored.decision_thresholds["clarity_insufficient"] == 0.50
    assert stored.decision_thresholds["source"] == "snapshot_at_decision_time"
    assert stored.decision_thresholds["calibrated"] is False

    # Trace order and content.
    trace = stored.decision_trace
    assert trace["no_llm_generation"] is True
    assert trace["schema_version"] == "1.0"
    assert [step["key"] for step in trace["steps"]] == [
        "image",
        "criteria",
        "scores",
        "decision_rules",
        "final_verdict",
        "justification",
    ]
    assert trace["steps"][2]["details"]["available_count"] == 7
    assert trace["steps"][2]["details"]["calibrated"] is False
    assert trace["steps"][4]["details"]["verdict"] == "CONFORME"
    assert trace["steps"][4]["details"]["decision_source"] == "gemini"
    assert trace["steps"][5]["details"]["text"] == stored.explanation
    assert trace["steps"][5]["details"]["is_causal_proof"] is False

    # Model metadata: no API key, no absolute server path, no invented XAI.
    model_info = stored.model_information
    assert model_info["decision_source"] == "gemini"
    assert model_info["is_mock"] is False
    assert model_info["mode"] == "live"
    assert model_info["yolo_model"] == "yolov8n.pt"
    assert model_info["gemini_model"] == "test-model"
    assert model_info["scores_calibrated"] is False
    assert model_info["gemini_internal_reasoning_available"] is False
    assert model_info["defect_localization_available"] is False
    serialized = json.dumps(
        {
            "explanation": stored.explanation,
            "criteria": stored.criteria_results,
            "evidence": stored.evidence_images,
            "reasons": stored.decision_reasons,
            "trace": stored.decision_trace,
            "quality": stored.quality_information,
            "model": stored.model_information,
        }
    )
    assert SECRET_KEY not in serialized
    assert str(tmp_path) not in serialized
    assert "GEMINI_API_KEY" not in serialized

    # Visual evidence: original frame, YOLO-bbox annotated frame, crop.
    evidence = stored.evidence_images
    assert evidence["original"]["available"] is True
    assert evidence["annotated"]["available"] is True
    assert evidence["crop"]["available"] is True
    assert evidence["original"]["path"].startswith(f"evidence/batch_{batch_id:04d}/")
    assert evidence["annotated"]["path"].startswith(f"evidence/batch_{batch_id:04d}/")
    assert evidence["crop"]["path"] == f"crops/batch_{batch_id:04d}/track_0001.jpg"
    assert evidence["annotated"]["bbox"] == {"x1": 20, "y1": 20, "x2": 60, "y2": 100}
    assert "pas le défaut" in evidence["annotated"]["note"]
    assert evidence["crop"]["used_as_decision_input"] is True
    assert evidence["crop"]["sent_to_gemini_api"] is True

    original_file = tmp_path / evidence["original"]["path"]
    annotated_file = tmp_path / evidence["annotated"]["path"]
    assert original_file.is_file()
    assert annotated_file.is_file()
    original = cv2.imread(str(original_file))
    annotated = cv2.imread(str(annotated_file))
    assert original is not None and original.shape == (FRAME_HEIGHT, FRAME_WIDTH, 3)
    assert annotated is not None and annotated.shape == (FRAME_HEIGHT, FRAME_WIDTH, 3)
    # The YOLO box must be drawn on the annotated copy only.
    assert not np.array_equal(original, annotated)
    interior_delta = np.abs(
        original[25:95, 25:55].astype(int) - annotated[25:95, 25:55].astype(int)
    ).mean()
    assert interior_delta < 10.0

    # Quality metadata.
    quality = stored.quality_information
    assert quality["available"] is True
    assert quality["bbox"] == {"x1": 20, "y1": 20, "x2": 60, "y2": 100}
    assert quality["crop_quality"]["quality_score"] == 0.9
    assert quality["frame_size"] == {"width": FRAME_WIDTH, "height": FRAME_HEIGHT}
    assert quality["defect_localization_available"] is False
    assert "pas le défaut" in quality["bbox_note"]

    assert stored.xai_created_at is not None
    assert stored.schema_version == "1.0"


def test_mock_product_marks_simulation_and_does_not_claim_gemini_call(tmp_path):
    settings = make_settings(tmp_path, gemini_mock_mode=True, gemini_api_key=None)
    source = write_video(tmp_path / "uploads" / "source.mp4")
    scores = scores_for(scratches_cracks=0.88)
    batch_id, product_id = make_product_row(
        settings,
        track_id=1,
        crop_path=None,
        scores=scores,
        is_mock=True,
    )
    actual_rel = f"crops/batch_{batch_id:04d}/track_0001.jpg"
    target = settings.storage_path / actual_rel
    target.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(target), np.full((80, 40, 3), 120, dtype=np.uint8))
    with SessionLocal() as db:
        product = db.get(ProductInspection, product_id)
        assert product is not None
        product.crop_path = actual_rel
        db.commit()

    row = record(
        settings,
        product_id=product_id,
        source=source,
        best_crop=make_crop(track_id=1),
    )

    assert "SIMULÉ" in row.explanation
    assert "aucune prédiction réelle de l'IA" in row.explanation
    scratches = next(
        item for item in row.criteria_results if item["key"] == "scratches_cracks"
    )
    assert scratches["result"] == "defaut_confirme"
    assert scratches["probability"] == 0.88
    assert row.model_information["decision_source"] == "simulated"
    assert row.model_information["is_mock"] is True
    assert row.model_information["mode"] == "mock"
    assert row.model_information["gemini_model"] == "mock"
    assert row.evidence_images["crop"]["sent_to_gemini_api"] is False
    assert row.evidence_images["crop"]["used_as_decision_input"] is True
    assert "SIMULATED" in row.model_information["simulation_note"]


def test_clarity_gate_criteria_and_text_do_not_confirm_defect(tmp_path):
    settings = make_settings(tmp_path)
    source = write_video(tmp_path / "uploads" / "source.mp4")
    scores = scores_for(image_clarity_insufficient=0.90, scratches_cracks=0.80)
    batch_id, product_id = make_product_row(settings, scores=scores)
    actual_rel = f"crops/batch_{batch_id:04d}/track_0001.jpg"
    target = settings.storage_path / actual_rel
    target.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(target), np.full((80, 40, 3), 120, dtype=np.uint8))
    with SessionLocal() as db:
        product = db.get(ProductInspection, product_id)
        assert product is not None
        product.crop_path = actual_rel
        db.commit()

    row = record(
        settings, product_id=product_id, source=source, best_crop=make_crop(track_id=1)
    )
    assert row.product.verdict == "A_VERIFIER"
    clarity = next(
        item for item in row.criteria_results if item["key"] == CLARITY_QUESTION_KEY
    )
    scratches = next(
        item for item in row.criteria_results if item["key"] == "scratches_cracks"
    )
    assert clarity["result"] == "qualite_insuffisante"
    assert scratches["result"] == "signal_non_confirme"
    assert "Défauts retenus" not in row.explanation
    assert "qualité d'image est jugée insuffisante" in row.explanation


def test_no_acceptable_crop_keeps_original_frame_but_no_annotated_bbox(tmp_path):
    settings = make_settings(tmp_path)
    source = write_video(tmp_path / "uploads" / "source.mp4")
    batch_id, product_id = make_product_row(
        settings,
        crop_path=None,
        skipped=True,
        skip_reason="no_acceptable_crop",
    )

    row = record(settings, product_id=product_id, source=source, best_crop=None)

    assert row.product.verdict == "A_VERIFIER"
    assert all(item["result"] == "non_evalue" for item in row.criteria_results)
    assert all(item["probability"] is None for item in row.criteria_results)
    evidence = row.evidence_images
    assert evidence["original"]["available"] is True
    assert (tmp_path / evidence["original"]["path"]).is_file()
    assert evidence["annotated"]["available"] is False
    assert evidence["annotated"]["reason"] == "bbox_unavailable"
    assert evidence["crop"]["available"] is False
    assert evidence["crop"]["reason"] == "no_acceptable_crop"
    assert evidence["crop"]["used_as_decision_input"] is False
    assert evidence["crop"]["sent_to_gemini_api"] is False
    assert row.model_information["decision_source"] == "fallback"
    assert "Aucun crop acceptable" in row.explanation
    assert "Défauts retenus" not in row.explanation
    assert row.decision_reasons[0]["code"] == "no_acceptable_crop"
    assert row.quality_information["available"] is False
    assert row.quality_information["bbox"] is None


def test_missing_source_video_marks_evidence_unavailable_without_failing(tmp_path):
    settings = make_settings(tmp_path)
    batch_id, product_id = make_product_row(settings)
    actual_rel = f"crops/batch_{batch_id:04d}/track_0001.jpg"
    target = settings.storage_path / actual_rel
    target.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(target), np.full((80, 40, 3), 120, dtype=np.uint8))
    with SessionLocal() as db:
        product = db.get(ProductInspection, product_id)
        assert product is not None
        product.crop_path = actual_rel
        db.commit()

    row = record(
        settings,
        product_id=product_id,
        source=tmp_path / "uploads" / "missing.mp4",
        best_crop=make_crop(track_id=1),
    )

    evidence = row.evidence_images
    assert evidence["original"]["available"] is False
    assert evidence["original"]["reason"] == "source_video_not_found"
    assert evidence["annotated"]["available"] is False
    assert evidence["annotated"]["reason"] == "source_video_not_found"
    assert evidence["crop"]["available"] is True
    assert row.explanation
    assert row.criteria_results


def test_gemini_error_fallback_records_attempted_call_and_code(tmp_path):
    settings = make_settings(tmp_path)
    source = write_video(tmp_path / "uploads" / "source.mp4")
    batch_id, product_id = make_product_row(settings, error_code="quota_exceeded")
    actual_rel = f"crops/batch_{batch_id:04d}/track_0001.jpg"
    target = settings.storage_path / actual_rel
    target.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(target), np.full((80, 40, 3), 120, dtype=np.uint8))
    with SessionLocal() as db:
        product = db.get(ProductInspection, product_id)
        assert product is not None
        product.crop_path = actual_rel
        db.commit()

    row = record(
        settings, product_id=product_id, source=source, best_crop=make_crop(track_id=1)
    )

    assert row.product.verdict == "A_VERIFIER"
    assert all(item["result"] == "non_evalue" for item in row.criteria_results)
    assert "quota_exceeded" in row.criteria_results[0]["uncertainty_note"]
    assert row.decision_reasons[0]["code"] == "gemini_error"
    assert "quota_exceeded" in row.explanation
    assert row.evidence_images["crop"]["used_as_decision_input"] is True
    # The error metadata records 4 attempts: a live HTTP call was attempted.
    assert row.evidence_images["crop"]["sent_to_gemini_api"] is True
    assert row.model_information["decision_source"] == "fallback"


def test_cleanup_batch_evidence_only_removes_target_batch(tmp_path):
    settings = make_settings(tmp_path)
    service = XaiService(settings)
    target = tmp_path / "evidence" / "batch_0007" / "track_0001_original.jpg"
    other = tmp_path / "evidence" / "batch_0008" / "track_0001_original.jpg"
    target.parent.mkdir(parents=True)
    other.parent.mkdir(parents=True)
    target.write_bytes(b"x")
    other.write_bytes(b"y")

    service.cleanup_batch_evidence(7)

    assert not target.parent.exists()
    assert other.is_file()


def test_record_requires_flushed_product(tmp_path):
    settings = make_settings(tmp_path)
    service = XaiService(settings)
    with SessionLocal() as db:
        batch = InspectionBatch(
            original_video_filename="source.mp4",
            original_video_path="uploads/source.mp4",
        )
        db.add(batch)
        db.flush()
        product = ProductInspection(
            batch_id=batch.id,
            track_id=1,
            frame_number=0,
            timestamp_seconds=0.0,
            yolo_confidence=0.9,
            verdict=Verdict.A_VERIFIER.value,
            defect_scores={},
            detected_defects=[],
            severity=Severity.LOW.value,
            gemini_response={},
            is_mock=False,
        )
        with pytest.raises(ValueError):
            service.record_for_product(
                db,
                product,
                source_video_path=None,
                frame_width=None,
                frame_height=None,
                fps=None,
                best_crop=None,
                thresholds=THRESHOLDS,
            )
        db.rollback()


def test_infer_legacy_thresholds_recovers_custom_values_from_reasons():
    thresholds, complete = infer_legacy_thresholds(
        [
            "clarity_insufficient: Qualité et visibilité P=0.800 >= 0.60",
            "defect_signal_not_confirmed_due_to_clarity: scratches_cracks "
            "P=0.900 >= 0.80",
            "all_defects_below_threshold: max=0.100 < 0.30",
        ],
        THRESHOLDS,
    )
    assert complete is True
    assert thresholds.clarity_insufficient == 0.60
    assert thresholds.defect_non_conforme == 0.80
    assert thresholds.defect_verifier == 0.30


def test_infer_legacy_thresholds_handles_clarity_acceptable_reason():
    thresholds, complete = infer_legacy_thresholds(
        [
            "all_defects_below_threshold: max=0.050 < 0.35",
            "clarity_acceptable: P(clarity insufficient)=0.050 < 0.45",
        ],
        THRESHOLDS,
    )
    assert complete is False
    assert thresholds.defect_verifier == 0.35
    assert thresholds.clarity_insufficient == 0.45
    # The unused non-conformity threshold comes from the labelled fallback.
    assert thresholds.defect_non_conforme == 0.75


def test_infer_legacy_thresholds_rejects_inconsistent_or_missing_values():
    thresholds, complete = infer_legacy_thresholds(["no_acceptable_crop"], THRESHOLDS)
    assert complete is False
    assert thresholds == THRESHOLDS

    inconsistent, complete = infer_legacy_thresholds(
        [
            "defect_requires_verification: scratches_cracks P=0.900 >= 0.80",
            "defect_above_non_conforme: scratches_cracks P=0.950 >= 0.60",
        ],
        THRESHOLDS,
    )
    assert complete is False
    assert inconsistent == THRESHOLDS
