"""Tests for SQLAlchemy models, constraints and database initialization."""

from __future__ import annotations

import pytest
from sqlalchemy import inspect
from sqlalchemy.exc import IntegrityError

from app.database import SessionLocal, check_database_connection, engine, init_db
from app.models import (
    BatchStatus,
    InspectionBatch,
    ProductExplanation,
    ProductInspection,
    Severity,
    Verdict,
)


def _clear_tables() -> None:
    with SessionLocal() as session:
        session.query(ProductInspection).delete()
        session.query(InspectionBatch).delete()
        session.commit()


@pytest.fixture(autouse=True)
def clean_database():
    init_db()
    _clear_tables()
    yield
    _clear_tables()


def _make_batch(**overrides) -> InspectionBatch:
    data = {
        "original_video_filename": "conveyor_sample.mp4",
        "original_video_path": "uploads/abc123.mp4",
        "status": BatchStatus.PENDING.value,
        "total_frames": 300,
    }
    data.update(overrides)
    return InspectionBatch(**data)


def _make_product(batch_id: int, **overrides) -> ProductInspection:
    data = {
        "batch_id": batch_id,
        "track_id": 1,
        "frame_number": 42,
        "timestamp_seconds": 1.4,
        "crop_path": "crops/batch_1/track_1.jpg",
        "yolo_confidence": 0.91,
        "sharpness_score": 245.3,
        "visibility_score": 0.97,
        "verdict": Verdict.A_VERIFIER.value,
        "defect_scores": {"scratches_cracks": {"probability": 0.42, "confidence": 0.58}},
        "detected_defects": ["scratches_cracks"],
        "severity": Severity.MEDIUM.value,
        "is_mock": True,
    }
    data.update(overrides)
    return ProductInspection(**data)


def _make_explanation(product_id: int, **overrides) -> ProductExplanation:
    data = {
        "product_id": product_id,
        "explanation": "Verdict A_VERIFIER (sévérité moyenne). Justification structurée.",
        "criteria_results": [{"key": "scratches_cracks", "result": "defaut_a_verifier"}],
        "evidence_images": {"original": {"available": False}, "crop": {"available": True}},
        "decision_reasons": [{"code": "defect_requires_verification"}],
        "decision_thresholds": {"defect_verifier": 0.35, "calibrated": False},
        "decision_trace": {"steps": [], "no_llm_generation": True},
        "quality_information": {"available": False, "defect_localization_available": False},
        "model_information": {"decision_source": "gemini", "is_mock": True},
        "schema_version": "1.0",
    }
    data.update(overrides)
    return ProductExplanation(**data)


def test_database_connection_ok():
    assert check_database_connection() is True


def test_tables_and_indexes_exist():
    inspector = inspect(engine)
    tables = set(inspector.get_table_names())
    assert {"inspection_batches", "product_inspections", "product_explanations"} <= tables

    batch_indexes = {idx["name"] for idx in inspector.get_indexes("inspection_batches")}
    assert "ix_batch_status_created" in batch_indexes

    product_indexes = {idx["name"] for idx in inspector.get_indexes("product_inspections")}
    assert "ix_product_batch_verdict" in product_indexes

    product_uniques = {uc["name"] for uc in inspector.get_unique_constraints("product_inspections")}
    assert "uq_product_batch_track" in product_uniques

    product_fks = inspector.get_foreign_keys("product_inspections")
    assert any(fk["referred_table"] == "inspection_batches" for fk in product_fks)

    explanation_uniques = {
        uc["name"] for uc in inspector.get_unique_constraints("product_explanations")
    }
    assert "uq_explanation_product" in explanation_uniques
    explanation_fks = inspector.get_foreign_keys("product_explanations")
    assert any(
        fk["referred_table"] == "product_inspections"
        and fk["options"].get("ondelete") == "CASCADE"
        for fk in explanation_fks
    )


def test_storage_directories_created(test_storage):
    init_db()
    for sub in ("uploads", "outputs", "crops", "evidence"):
        assert (test_storage / sub).is_dir()


def test_init_db_is_idempotent():
    init_db()
    init_db()
    assert check_database_connection() is True


def test_batch_defaults_and_product_roundtrip(db_session):
    batch = _make_batch()
    db_session.add(batch)
    db_session.commit()
    db_session.refresh(batch)

    assert batch.id is not None
    assert batch.status == "PENDING"
    assert batch.processed_frames == 0
    assert batch.total_products == 0
    assert batch.inspected_products == 0
    assert batch.conforming_count == batch.non_conforming_count == batch.verification_count == 0
    assert batch.is_mock is None
    assert batch.created_at is not None
    assert batch.completed_at is None
    assert batch.annotated_video_path is None
    assert batch.products == []

    product = _make_product(batch.id)
    db_session.add(product)
    db_session.commit()
    db_session.expire_all()

    stored = db_session.get(ProductInspection, product.id)
    assert stored is not None
    assert stored.batch.id == batch.id
    assert stored.track_id == 1
    assert stored.verdict == "A_VERIFIER"
    assert stored.severity == "MEDIUM"
    assert stored.defect_scores["scratches_cracks"]["probability"] == pytest.approx(0.42)
    assert stored.detected_defects == ["scratches_cracks"]
    assert stored.is_mock is True
    assert stored.gemini_response is None
    assert stored.explanation is None

    db_session.refresh(batch)
    assert [p.id for p in batch.products] == [stored.id]


def test_duplicate_track_in_same_batch_is_rejected(db_session):
    batch = _make_batch()
    db_session.add(batch)
    db_session.commit()

    db_session.add(_make_product(batch.id, track_id=7))
    db_session.commit()

    db_session.add(_make_product(batch.id, track_id=7, verdict=Verdict.CONFORME.value))
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()


def test_same_track_id_allowed_in_different_batches(db_session):
    first = _make_batch(original_video_filename="a.mp4")
    second = _make_batch(original_video_filename="b.mp4")
    db_session.add_all([first, second])
    db_session.commit()

    db_session.add_all([_make_product(first.id, track_id=3), _make_product(second.id, track_id=3)])
    db_session.commit()

    assert db_session.query(ProductInspection).filter_by(track_id=3).count() == 2


def test_invalid_verdict_is_rejected(db_session):
    batch = _make_batch()
    db_session.add(batch)
    db_session.commit()

    db_session.add(_make_product(batch.id, verdict="UNKNOWN"))
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()


def test_invalid_severity_is_rejected(db_session):
    batch = _make_batch()
    db_session.add(batch)
    db_session.commit()

    db_session.add(_make_product(batch.id, severity="CATASTROPHIC"))
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()


def test_yolo_confidence_bounds_enforced(db_session):
    batch = _make_batch()
    db_session.add(batch)
    db_session.commit()

    db_session.add(_make_product(batch.id, yolo_confidence=1.5))
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()


def test_batch_counts_must_sum_to_inspected(db_session):
    batch = _make_batch(
        inspected_products=2,
        conforming_count=1,
        non_conforming_count=0,
        verification_count=0,
    )
    db_session.add(batch)
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()


def test_batch_invalid_status_rejected(db_session):
    db_session.add(_make_batch(status="ARCHIVED"))
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()


def test_foreign_key_enforced(db_session):
    db_session.add(_make_product(batch_id=999_999))
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()


def test_deleting_batch_cascades_to_products(db_session):
    batch = _make_batch()
    db_session.add(batch)
    db_session.commit()
    db_session.add_all([_make_product(batch.id, track_id=1), _make_product(batch.id, track_id=2)])
    db_session.commit()
    assert db_session.query(ProductInspection).count() == 2

    db_session.delete(batch)
    db_session.commit()
    assert db_session.query(ProductInspection).count() == 0


def test_product_explanation_roundtrip_and_one_to_one_constraint(db_session):
    batch = _make_batch()
    db_session.add(batch)
    db_session.commit()
    product = _make_product(batch.id)
    db_session.add(product)
    db_session.commit()

    explanation = _make_explanation(product.id)
    db_session.add(explanation)
    db_session.commit()
    db_session.expire_all()

    stored_product = db_session.get(ProductInspection, product.id)
    assert stored_product is not None
    assert stored_product.explanation is not None
    assert stored_product.explanation.id == explanation.id
    assert stored_product.explanation.explanation.startswith("Verdict A_VERIFIER")
    assert stored_product.explanation.criteria_results[0]["result"] == "defaut_a_verifier"
    assert stored_product.explanation.evidence_images["crop"]["available"] is True
    assert stored_product.explanation.decision_reasons[0]["code"] == "defect_requires_verification"
    assert stored_product.explanation.decision_thresholds["calibrated"] is False
    assert stored_product.explanation.decision_trace["no_llm_generation"] is True
    assert stored_product.explanation.quality_information["defect_localization_available"] is False
    assert stored_product.explanation.model_information["is_mock"] is True
    assert stored_product.explanation.xai_created_at is not None
    assert stored_product.explanation.schema_version == "1.0"

    db_session.add(_make_explanation(product.id, explanation="Duplicate trace."))
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()


def test_deleting_product_cascades_to_explanation(db_session):
    batch = _make_batch()
    db_session.add(batch)
    db_session.commit()
    product = _make_product(batch.id)
    db_session.add(product)
    db_session.commit()
    db_session.add(_make_explanation(product.id))
    db_session.commit()
    assert db_session.query(ProductExplanation).count() == 1

    db_session.delete(product)
    db_session.commit()
    assert db_session.query(ProductExplanation).count() == 0


def test_deleting_batch_cascades_to_products_and_explanations(db_session):
    batch = _make_batch()
    db_session.add(batch)
    db_session.commit()
    first = _make_product(batch.id, track_id=1)
    second = _make_product(batch.id, track_id=2)
    db_session.add_all([first, second])
    db_session.commit()
    db_session.add_all(
        [_make_explanation(first.id), _make_explanation(second.id)]
    )
    db_session.commit()
    assert db_session.query(ProductExplanation).count() == 2

    db_session.delete(batch)
    db_session.commit()
    assert db_session.query(ProductInspection).count() == 0
    assert db_session.query(ProductExplanation).count() == 0


def test_explanation_requires_non_empty_text(db_session):
    batch = _make_batch()
    db_session.add(batch)
    db_session.commit()
    product = _make_product(batch.id)
    db_session.add(product)
    db_session.commit()

    db_session.add(_make_explanation(product.id, explanation=""))
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()


def test_no_api_key_columns_in_schema():
    inspector = inspect(engine)
    for table in ("inspection_batches", "product_inspections", "product_explanations"):
        columns = {col["name"] for col in inspector.get_columns(table)}
        assert not any("key" in name or "secret" in name or "token" in name for name in columns)
