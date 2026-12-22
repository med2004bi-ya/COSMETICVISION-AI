"""API tests for the Explainable AI (XAI) read endpoints."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from app.database import SessionLocal
from app.models import ProductExplanation, ProductInspection
from app.services.questions import ALL_QUESTION_KEYS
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
    TrackSpec,
    make_gemini_result,
)

FRAME_WIDTH = 160
FRAME_HEIGHT = 120
FPS = 10.0


@pytest.fixture(autouse=True)
def isolated_state():
    reset_all()
    yield
    clear_dependency_overrides()
    reset_all()


def make_video_bytes(tmp_path: Path) -> bytes:
    path = tmp_path / "source.mp4"
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (FRAME_WIDTH, FRAME_HEIGHT)
    )
    assert writer.isOpened()
    for index in range(12):
        frame = np.full((FRAME_HEIGHT, FRAME_WIDTH, 3), 70 + index * 5, dtype=np.uint8)
        frame[:, 20:60, :] = (40, 120, 200)
        writer.write(frame)
    writer.release()
    data = path.read_bytes()
    path.unlink()
    return data


def make_scores(**overrides: float) -> dict[str, dict[str, float]]:
    values = {key: 0.05 for key in ALL_QUESTION_KEYS}
    values.update(overrides)
    return {
        key: {"probability": value, "confidence": round(max(value, 1.0 - value), 4)}
        for key, value in values.items()
    }


def _decode_image(content: bytes) -> np.ndarray:
    decoded = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None
    return decoded


# ---------------------------------------------------------------------------
# Persisted XAI (new products)
# ---------------------------------------------------------------------------
def test_xai_endpoints_expose_persisted_trace_and_evidence(client, tmp_path):
    analyzer = FakeAnalyzer([TrackSpec(1, frame_number=5)], total_frames=12)
    decisions = FakeDecisionService({1: make_gemini_result()})
    _, settings, _ = install_manager(analyzer, decisions=decisions)
    upload = upload_video(client, content=make_video_bytes(tmp_path))
    assert upload.status_code == 202
    batch_id = upload.json()["id"]
    base = f"/api/inspections/{batch_id}/products/1/xai"

    response = client.get(base)
    assert response.status_code == 200
    body = response.json()
    assert body["batch_id"] == batch_id
    assert body["product_id"] == 1
    assert body["track_id"] == 1
    assert body["frame_number"] == 5
    assert body["verdict"] == "CONFORME"
    assert body["severity"] == "NONE"
    assert body["detected_defects"] == []
    assert body["persisted"] is True
    assert body["legacy"] is False
    assert body["warnings"] == []
    assert body["schema_version"] == "1.0"
    assert body["xai_created_at"]

    # Deterministic French textual explanation + scientific caveats.
    assert "Verdict CONFORME" in body["explanation"]
    assert "Critères conformes" in body["explanation"]
    assert "preuve causale" in body["explanation"]
    assert "raisonnement interne de Gemini" in body["explanation"]
    assert "probabilités calibrées" in body["explanation"]
    assert "localise le flacon, pas le défaut" in body["explanation"]

    # 7 criteria with declared scores / API confidence and no invented value.
    criteria = body["criteria_results"]
    assert [item["key"] for item in criteria] == list(ALL_QUESTION_KEYS)
    assert len(criteria) == 7
    for item in criteria:
        assert item["available"] is True
        assert item["probability"] == 0.05
        assert item["confidence"] == pytest.approx(0.95)
        assert "ne sont pas des probabilités calibrées" in item["score_interpretation"]
        if item["key"] == "image_clarity_insufficient":
            assert item["result"] == "qualite_acceptable"
        else:
            assert item["result"] == "conforme"
            assert item["thresholds"] == {
                "defect_verifier": 0.35,
                "defect_non_conforme": 0.75,
            }

    assert [reason["code"] for reason in body["decision_reasons"]] == [
        "all_defects_below_threshold",
        "clarity_acceptable",
    ]
    thresholds = body["decision_thresholds"]
    assert thresholds["defect_non_conforme"] == 0.75
    assert thresholds["defect_verifier"] == 0.35
    assert thresholds["clarity_insufficient"] == 0.50
    assert thresholds["source"] == "snapshot_at_decision_time"
    assert thresholds["calibrated"] is False

    trace = body["decision_trace"]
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
    assert trace["steps"][5]["details"]["text"] == body["explanation"]

    # Evidence metadata: API URLs only, never stored filesystem paths.
    evidence = body["evidence_images"]
    for kind in ("original", "annotated", "crop"):
        item = evidence[kind]
        assert item["available"] is True
        assert item["image_url"] == f"{base}/evidence/{kind}"
        assert item["reason"] is None
        assert "path" not in item
    assert evidence["original"]["width"] == FRAME_WIDTH
    assert evidence["original"]["height"] == FRAME_HEIGHT
    assert evidence["annotated"]["bbox"] == {"x1": 10, "y1": 10, "x2": 50, "y2": 100}
    assert "pas le défaut" in evidence["annotated"]["note"]
    assert evidence["crop"]["used_as_decision_input"] is True
    assert evidence["crop"]["sent_to_gemini_api"] is True
    assert evidence["crop"]["width"] == 40
    assert evidence["crop"]["height"] == 90

    quality = body["quality_information"]
    assert quality["available"] is True
    assert quality["frame"]["frame_number"] == 5
    assert quality["frame"]["fps"] == FPS
    assert quality["frame_size"] == {"width": FRAME_WIDTH, "height": FRAME_HEIGHT}
    assert quality["bbox"] == evidence["annotated"]["bbox"]
    assert quality["crop_quality"]["quality_score"] == 0.9
    assert quality["defect_localization_available"] is False
    assert "pas le défaut" in quality["bbox_note"]

    model = body["model_information"]
    assert model["decision_source"] == "gemini"
    assert model["is_mock"] is False
    assert model["mode"] == "live"
    assert model["yolo_model"] == "yolov8n.pt"
    assert model["yolo_tracker"] == "bytetrack.yaml"
    assert model["gemini_model"] == "test-model"
    assert model["gemini_api_version"] == "v1beta"
    assert model["scores_calibrated"] is False
    assert model["gemini_internal_reasoning_available"] is False
    assert model["defect_localization_available"] is False
    assert "flacon" in model["roles"]["yolo"]
    assert body["guardrails"] == {
        "scores_calibrated": False,
        "is_causal_proof": False,
        "gemini_internal_reasoning_available": False,
        "defect_localization_available": False,
        "yolo_bbox_localizes": "bottle_only",
        "text_generated_from": "structured_results",
    }

    # No secret, storage path or raw storage path in the JSON payload.
    text = response.text
    assert "test-secret-key" not in text
    assert str(settings.storage_path) not in text
    assert "crops/" not in text
    assert f"evidence/batch_{batch_id:04d}" not in text
    assert "gemini_response" not in body

    # Sub-resources expose the focused subsets.
    criteria_body = client.get(f"{base}/criteria").json()
    assert criteria_body["criteria_results"] == body["criteria_results"]
    assert criteria_body["verdict"] == "CONFORME"
    assert criteria_body["persisted"] is True
    assert "ne sont pas des probabilités calibrées" in criteria_body["score_interpretation"]

    evidence_body = client.get(f"{base}/evidence").json()
    assert evidence_body["evidence_images"] == evidence
    assert evidence_body["persisted"] is True

    trace_body = client.get(f"{base}/trace").json()
    assert trace_body["decision_trace"] == trace
    assert trace_body["decision_thresholds"] == thresholds
    assert trace_body["decision_reasons"] == body["decision_reasons"]
    assert trace_body["verdict"] == "CONFORME"

    # Evidence image serving: content type/headers + real decodable JPEGs.
    original_response = client.get(evidence["original"]["image_url"])
    assert original_response.status_code == 200
    assert original_response.headers["content-type"].startswith("image/jpeg")
    assert "inline" in original_response.headers["content-disposition"]
    assert original_response.headers["x-content-type-options"] == "nosniff"
    assert original_response.headers["cache-control"] == "no-store"
    assert f"batch_{batch_id:04d}_track_0001_original.jpg" in original_response.headers[
        "content-disposition"
    ]
    original = _decode_image(original_response.content)
    assert original.shape == (FRAME_HEIGHT, FRAME_WIDTH, 3)

    annotated_response = client.get(evidence["annotated"]["image_url"])
    assert annotated_response.status_code == 200
    annotated = _decode_image(annotated_response.content)
    assert annotated.shape == (FRAME_HEIGHT, FRAME_WIDTH, 3)
    assert not np.array_equal(original, annotated)

    crop_response = client.get(evidence["crop"]["image_url"])
    assert crop_response.status_code == 200
    crop = _decode_image(crop_response.content)
    assert crop.shape == (90, 40, 3)


def test_xai_mock_result_is_labelled_simulated_and_not_sent_to_api(client, tmp_path):
    analyzer = FakeAnalyzer([TrackSpec(1)], total_frames=12)
    install_manager(analyzer, use_real_decision_service=True)
    upload = upload_video(client, content=make_video_bytes(tmp_path))
    assert upload.status_code == 202
    batch_id = upload.json()["id"]
    body = client.get(f"/api/inspections/{batch_id}/products/1/xai").json()

    assert body["persisted"] is True
    assert "SIMULÉ" in body["explanation"]
    assert "aucune prédiction réelle de l'IA" in body["explanation"]
    model = body["model_information"]
    assert model["decision_source"] == "simulated"
    assert model["is_mock"] is True
    assert model["mode"] == "mock"
    assert model["gemini_model"] == "mock"
    evidence = body["evidence_images"]
    assert evidence["crop"]["available"] is True
    assert evidence["crop"]["used_as_decision_input"] is True
    assert evidence["crop"]["sent_to_gemini_api"] is False


def test_xai_fallback_without_crop_does_not_invent_evidence_or_defects(client, tmp_path):
    analyzer = FakeAnalyzer([TrackSpec(1, acceptable=False)], total_frames=12)
    install_manager(analyzer)
    upload = upload_video(client, content=make_video_bytes(tmp_path))
    assert upload.status_code == 202
    batch_id = upload.json()["id"]
    base = f"/api/inspections/{batch_id}/products/1/xai"
    body = client.get(base).json()

    assert body["verdict"] == "A_VERIFIER"
    assert body["persisted"] is True
    assert all(item["result"] == "non_evalue" for item in body["criteria_results"])
    assert all(item["probability"] is None for item in body["criteria_results"])
    assert body["decision_reasons"][0]["code"] == "no_acceptable_crop"
    assert "Aucun crop acceptable" in body["explanation"]
    assert "Défauts retenus" not in body["explanation"]

    evidence = body["evidence_images"]
    assert evidence["original"]["available"] is True
    assert evidence["original"]["image_url"] is not None
    assert evidence["annotated"]["available"] is False
    assert evidence["annotated"]["reason"] == "bbox_unavailable"
    assert evidence["annotated"]["image_url"] is None
    assert evidence["crop"]["available"] is False
    assert evidence["crop"]["reason"] == "no_acceptable_crop"
    assert evidence["crop"]["used_as_decision_input"] is False
    assert evidence["crop"]["sent_to_gemini_api"] is False
    assert body["model_information"]["decision_source"] == "fallback"

    missing_crop = client.get(f"{base}/evidence/crop")
    assert missing_crop.status_code == 404
    assert missing_crop.json()["error"]["code"] == "evidence_image_not_available"


# ---------------------------------------------------------------------------
# Legacy products (no persisted ProductExplanation): read-only reconstruction
# ---------------------------------------------------------------------------
def test_legacy_product_without_explanation_is_reconstructed_read_only(client):
    _, settings, _ = install_manager(FakeAnalyzer([]))
    batch_id = seed_batch(
        "COMPLETED",
        total_frames=12,
        processed_frames=12,
        total_products=1,
        inspected_products=1,
        verification_count=1,
    )
    crop_rel = f"crops/batch_{batch_id:04d}/track_0001.jpg"
    crop_file = settings.storage_path / crop_rel
    crop_file.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(crop_file), np.full((90, 40, 3), 130, dtype=np.uint8))

    scores = make_scores(scratches_cracks=0.42)
    with SessionLocal() as db:
        product = ProductInspection(
            batch_id=batch_id,
            track_id=1,
            frame_number=5,
            timestamp_seconds=0.5,
            crop_path=crop_rel,
            yolo_confidence=0.9,
            sharpness_score=245.0,
            visibility_score=0.97,
            verdict="A_VERIFIER",
            severity="MEDIUM",
            defect_scores=scores,
            detected_defects=["scratches_cracks"],
            gemini_response={
                "answers": {},
                "simulated": False,
                "mock": False,
                "mode": "live",
                "model": "test-model",
                "api_version": "v1beta",
                "attempts": 1,
                "decision": {
                    "verdict": "A_VERIFIER",
                    "severity": "MEDIUM",
                    "detected_defects": ["scratches_cracks"],
                    "reasons": [
                        "defect_requires_verification: scratches_cracks "
                        "P=0.420 >= 0.35"
                    ],
                    "max_defect_probability": 0.42,
                    "clarity_probability": 0.05,
                },
            },
            is_mock=False,
            explanation=None,
        )
        db.add(product)
        db.commit()
        product_id = product.id

    base = f"/api/inspections/{batch_id}/products/1/xai"
    response = client.get(base)
    assert response.status_code == 200
    body = response.json()
    assert body["persisted"] is False
    assert body["legacy"] is True
    assert body["warnings"]
    assert body["xai_created_at"] is None
    assert body["product_id"] == product_id
    assert body["verdict"] == "A_VERIFIER"
    assert "Verdict A_VERIFIER" in body["explanation"]
    assert "preuve causale" in body["explanation"]
    assert "Défauts retenus" not in body["explanation"]

    criteria = body["criteria_results"]
    assert len(criteria) == 7
    scratches = next(item for item in criteria if item["key"] == "scratches_cracks")
    assert scratches["result"] == "defaut_a_verifier"
    assert scratches["probability"] == 0.42
    assert scratches["confidence"] == pytest.approx(0.58)
    reason = body["decision_reasons"][0]
    assert reason["code"] == "defect_requires_verification"
    assert reason["threshold"] == 0.35

    thresholds = body["decision_thresholds"]
    assert thresholds["defect_verifier"] == 0.35
    assert thresholds["source"] == (
        "reconstructed_from_stored_reasons_and_current_settings"
    )
    assert thresholds["legacy_reconstruction"] is True

    evidence = body["evidence_images"]
    assert evidence["original"]["available"] is False
    assert evidence["original"]["image_url"] is None
    assert evidence["original"]["reason"] == "legacy_xai_not_recorded"
    assert evidence["annotated"]["available"] is False
    assert evidence["annotated"]["reason"] == "legacy_xai_not_recorded"
    assert evidence["annotated"]["bbox"] is None
    assert evidence["crop"]["available"] is True
    assert evidence["crop"]["image_url"] == f"{base}/evidence/crop"
    assert evidence["crop"]["reason"] is None
    assert evidence["crop"]["used_as_decision_input"] is True
    assert "path" not in evidence["crop"]
    assert "path" not in evidence["original"]
    assert "path" not in evidence["annotated"]

    assert body["quality_information"]["available"] is False
    assert body["quality_information"]["reason"] == "legacy_xai_not_persisted"
    assert body["quality_information"]["defect_localization_available"] is False
    assert body["model_information"]["decision_source"] == "gemini"

    trace = body["decision_trace"]
    assert [step["key"] for step in trace["steps"]] == [
        "image",
        "criteria",
        "scores",
        "decision_rules",
        "final_verdict",
        "justification",
    ]
    assert trace["steps"][5]["details"]["text"] == body["explanation"]

    # Read-only: no ProductExplanation row was created and no evidence files.
    with SessionLocal() as db:
        assert (
            db.query(ProductExplanation)
            .filter(ProductExplanation.product_id == product_id)
            .count()
            == 0
        )
    assert not (settings.evidence_dir / f"batch_{batch_id:04d}").exists()

    # Legacy crop is still servable through the secure evidence route; absent
    # original/annotated evidence returns 404 rather than fabricated images.
    crop_response = client.get(evidence["crop"]["image_url"])
    assert crop_response.status_code == 200
    assert _decode_image(crop_response.content).shape == (90, 40, 3)
    for kind in ("original", "annotated"):
        missing = client.get(f"{base}/evidence/{kind}")
        assert missing.status_code == 404
        assert missing.json()["error"]["code"] == "evidence_image_not_available"

    # Invalid kind is a request validation error.
    invalid = client.get(f"{base}/evidence/heatmap")
    assert invalid.status_code == 422
    assert invalid.json()["error"]["code"] == "validation_error"

    text = response.text
    assert str(settings.storage_path) not in text
    assert "crops/" not in text


# ---------------------------------------------------------------------------
# Evidence integrity / path traversal protection
# ---------------------------------------------------------------------------
def test_xai_evidence_rejects_tampered_paths_and_never_serves_outside_files(client):
    _, settings, _ = install_manager(FakeAnalyzer([]))
    batch_id = seed_batch("COMPLETED")
    storage = settings.storage_path
    image = np.full((20, 20, 3), 200, dtype=np.uint8)
    ok, buffer = cv2.imencode(".jpg", image)
    assert ok
    jpeg = buffer.tobytes()

    uploads_decoy = storage / "uploads" / "secret.jpg"
    uploads_decoy.parent.mkdir(parents=True, exist_ok=True)
    uploads_decoy.write_bytes(jpeg)
    cross_batch = storage / "evidence" / "batch_9999" / "track_0001_original.jpg"
    cross_batch.parent.mkdir(parents=True, exist_ok=True)
    cross_batch.write_bytes(jpeg)

    with SessionLocal() as db:
        product = ProductInspection(
            batch_id=batch_id,
            track_id=1,
            frame_number=5,
            timestamp_seconds=0.5,
            crop_path="uploads/secret.jpg",
            yolo_confidence=0.9,
            verdict="A_VERIFIER",
            severity="LOW",
            defect_scores={},
            detected_defects=[],
            gemini_response={"skipped": True, "reason": "no_acceptable_crop"},
            is_mock=False,
        )
        db.add(product)
        db.flush()
        db.add(
            ProductExplanation(
                product_id=product.id,
                explanation="Justification de test.",
                criteria_results=[],
                evidence_images={
                    "original": {
                        "available": True,
                        "path": "uploads/secret.jpg",
                        "reason": None,
                        "width": 20,
                        "height": 20,
                        "note": "tampered",
                    },
                    "annotated": {
                        "available": True,
                        "path": "evidence/batch_9999/track_0001_original.jpg",
                        "reason": None,
                        "width": 20,
                        "height": 20,
                        "bbox": None,
                        "note": "tampered",
                    },
                    "crop": {
                        "available": True,
                        "path": "uploads/secret.jpg",
                        "reason": None,
                        "width": 20,
                        "height": 20,
                        "bbox": None,
                        "used_as_decision_input": True,
                        "sent_to_gemini_api": False,
                        "note": "tampered",
                    },
                },
                decision_reasons=[],
                decision_thresholds={"source": "snapshot_at_decision_time"},
                decision_trace={"steps": []},
                quality_information={},
                model_information={},
                schema_version="1.0",
            )
        )
        db.commit()

    base = f"/api/inspections/{batch_id}/products/1/xai"
    response = client.get(f"{base}/evidence")
    assert response.status_code == 200
    body = response.json()
    evidence = body["evidence_images"]
    for kind in ("original", "annotated", "crop"):
        item = evidence[kind]
        assert item["available"] is False
        assert item["image_url"] is None
        assert item["reason"] == "invalid_evidence_path"
        assert "path" not in item
    serialized = json.dumps(evidence)
    assert "secret.jpg" not in serialized
    assert "batch_9999" not in serialized
    assert "uploads" not in serialized

    for kind in ("original", "annotated", "crop"):
        missing = client.get(f"{base}/evidence/{kind}")
        assert missing.status_code == 404
        assert missing.json()["error"]["code"] == "evidence_image_not_available"


def test_xai_evidence_marks_deleted_or_empty_files_unavailable(client, tmp_path):
    analyzer = FakeAnalyzer([TrackSpec(1, frame_number=5)], total_frames=12)
    _, settings, _ = install_manager(analyzer)
    upload = upload_video(client, content=make_video_bytes(tmp_path))
    assert upload.status_code == 202
    batch_id = upload.json()["id"]
    with SessionLocal() as db:
        explanation = db.query(ProductExplanation).one()
        stored_original = explanation.evidence_images["original"]["path"]
    assert isinstance(stored_original, str)

    original_file = settings.storage_path / stored_original
    assert original_file.is_file()
    original_file.unlink()

    base = f"/api/inspections/{batch_id}/products/1/xai"
    evidence = client.get(f"{base}/evidence").json()["evidence_images"]
    assert evidence["original"]["available"] is False
    assert evidence["original"]["image_url"] is None
    assert evidence["original"]["reason"] == "file_missing"
    assert evidence["annotated"]["available"] is True
    assert evidence["crop"]["available"] is True

    missing = client.get(f"{base}/evidence/original")
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "evidence_image_not_available"

    original_file.write_bytes(b"")
    evidence = client.get(f"{base}/evidence").json()["evidence_images"]
    assert evidence["original"]["available"] is False
    assert evidence["original"]["reason"] == "file_empty"
    empty = client.get(f"{base}/evidence/original")
    assert empty.status_code == 404
    assert empty.json()["error"]["code"] == "evidence_image_not_available"


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------
def test_xai_endpoints_return_404_for_unknown_batch_or_product(client):
    suffix_list = ("", "/criteria", "/evidence", "/trace", "/evidence/original")
    for suffix in suffix_list:
        response = client.get(f"/api/inspections/999999/products/1/xai{suffix}")
        assert response.status_code == 404
        assert response.json()["error"]["code"] == "batch_not_found"

    batch_id = seed_batch("COMPLETED")
    for suffix in suffix_list:
        response = client.get(f"/api/inspections/{batch_id}/products/99/xai{suffix}")
        assert response.status_code == 404
        assert response.json()["error"]["code"] == "product_not_found"
