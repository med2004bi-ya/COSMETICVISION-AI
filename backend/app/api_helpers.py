"""Helpers that turn ORM rows into safe API payloads.

Storage paths, raw Gemini payloads and secrets are never returned directly;
products reference their crop/video through API URLs instead.
"""

from __future__ import annotations

from pathlib import Path

from .config import Settings
from .models import BatchStatus, InspectionBatch, ProductInspection
from .schemas import (
    BatchSummary,
    DefectScoreOut,
    ProductInspectionOut,
    ProgressStageLiteral,
)


def batch_base_url(batch_id: int) -> str:
    return f"/api/inspections/{batch_id}"


def progress_state(batch: InspectionBatch) -> tuple[float, ProgressStageLiteral]:
    """Return ``(progress_percent, stage)`` for a batch row."""
    status = batch.status
    total = max(0, int(batch.total_frames or 0))
    processed = max(0, int(batch.processed_frames or 0))

    if status == BatchStatus.COMPLETED.value:
        return 100.0, "completed"
    if status == BatchStatus.PENDING.value:
        return 0.0, "queued"
    if status == BatchStatus.FAILED.value:
        percent = (
            round(min(100.0, processed / total * 100.0), 1) if total > 0 else 0.0
        )
        return percent, "failed"
    # PROCESSING
    if total <= 0:
        return 0.0, "analyzing"
    if processed >= total:
        # Frames are analysed; per-bottle Gemini decisions are running.
        return 99.0, "deciding"
    return round(min(99.0, processed / total * 100.0), 1), "analyzing"


def batch_to_summary(batch: InspectionBatch) -> BatchSummary:
    percent, stage = progress_state(batch)
    base = batch_base_url(batch.id)
    video_url = (
        f"{base}/video"
        if batch.status == BatchStatus.COMPLETED.value and batch.annotated_video_path
        else None
    )
    return BatchSummary(
        id=batch.id,
        original_filename=batch.original_video_filename,
        status=batch.status,
        is_mock=batch.is_mock,
        created_at=batch.created_at,
        completed_at=batch.completed_at,
        total_frames=int(batch.total_frames or 0),
        processed_frames=int(batch.processed_frames or 0),
        total_products=int(batch.total_products or 0),
        inspected_products=int(batch.inspected_products or 0),
        conforming_count=int(batch.conforming_count or 0),
        non_conforming_count=int(batch.non_conforming_count or 0),
        verification_count=int(batch.verification_count or 0),
        progress_percent=percent,
        stage=stage,
        error_message=batch.error_message,
        video_url=video_url,
        results_url=f"{base}/results",
        report_csv_url=f"{base}/report/csv",
        report_json_url=f"{base}/report/json",
    )


def _scores(value: object) -> dict[str, DefectScoreOut]:
    scores: dict[str, DefectScoreOut] = {}
    if not isinstance(value, dict):
        return scores
    for key, entry in value.items():
        if not isinstance(entry, dict):
            continue
        try:
            scores[str(key)] = DefectScoreOut(
                probability=float(entry["probability"]),
                confidence=float(entry["confidence"]),
            )
        except (KeyError, TypeError, ValueError):
            continue
    return scores


def product_to_out(product: ProductInspection) -> ProductInspectionOut:
    raw = product.gemini_response if isinstance(product.gemini_response, dict) else {}
    decision = raw.get("decision") if isinstance(raw.get("decision"), dict) else {}
    raw_reasons = decision.get("reasons")
    reasons = (
        [str(reason) for reason in raw_reasons]
        if isinstance(raw_reasons, list)
        else []
    )
    error = raw.get("error") if isinstance(raw.get("error"), dict) else None
    error_code = str(error["code"]) if error and error.get("code") else None
    is_fallback = bool(raw.get("skipped")) or error is not None or not raw
    crop_url = (
        f"{batch_base_url(product.batch_id)}/products/{product.track_id}/crop"
        if product.crop_path
        else None
    )
    return ProductInspectionOut(
        id=product.id,
        batch_id=product.batch_id,
        track_id=product.track_id,
        frame_number=product.frame_number,
        timestamp_seconds=product.timestamp_seconds,
        crop_url=crop_url,
        yolo_confidence=product.yolo_confidence,
        sharpness_score=product.sharpness_score,
        visibility_score=product.visibility_score,
        verdict=product.verdict,
        severity=product.severity,
        defect_scores=_scores(product.defect_scores),
        detected_defects=[str(item) for item in (product.detected_defects or [])],
        decision_reasons=reasons,
        is_mock=bool(product.is_mock),
        decision_source="fallback" if is_fallback else "gemini",
        gemini_error_code=error_code,
    )


def resolve_storage_file(settings: Settings, stored_path: str | None) -> Path | None:
    """Resolve a stored path inside ``STORAGE_DIR`` or return None.

    Guards against path traversal and missing files.
    """
    if not stored_path:
        return None
    storage = settings.storage_path.resolve()
    candidate = Path(stored_path)
    if not candidate.is_absolute():
        candidate = storage / candidate
    try:
        resolved = candidate.resolve()
    except OSError:
        return None
    if not resolved.is_relative_to(storage):
        return None
    if not resolved.is_file():
        return None
    return resolved
