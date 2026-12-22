"""Explainable AI (XAI) read endpoints for inspected products.

Every response is derived from persisted structured results (or, for products
created before XAI persistence, reconstructed read-only from the stored product
row). Stored filesystem paths are never returned: evidence images are exposed
through dedicated API URLs and served only after strict storage-layout checks.

Endpoints (under ``/api``):

- ``GET /inspections/{batch_id}/products/{track_id}/xai``: full product XAI view
- ``GET .../xai/criteria``: per-criterion results and uncertainty notes
- ``GET .../xai/evidence``: evidence image metadata + API URLs
- ``GET .../xai/evidence/{kind}``: JPEG evidence (original / annotated / crop)
- ``GET .../xai/trace``: decision rules, thresholds and ordered trace
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

from fastapi import APIRouter, Depends
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from ..config import Settings
from ..database import get_db
from ..dependencies import get_app_settings
from ..errors import APIError
from ..models import InspectionBatch, ProductExplanation, ProductInspection
from ..schemas import (
    ProductXaiResponse,
    XaiBBoxOut,
    XaiCriteriaResponse,
    XaiCriterionResultOut,
    XaiDecisionReasonOut,
    XaiDecisionThresholdsOut,
    XaiDecisionTraceOut,
    XaiEvidenceImageOut,
    XaiEvidenceKindLiteral,
    XaiEvidenceOut,
    XaiEvidenceResponse,
    XaiFrameInfoOut,
    XaiFrameSizeOut,
    XaiGuardrailsOut,
    XaiModelInformationOut,
    XaiQualityInformationOut,
    XaiTraceResponse,
    XaiTraceStepOut,
)
from ..services.decision_engine import DecisionThresholds
from ..services.explanation_generator import SCORE_INTERPRETATION
from ..services.settings_store import get_effective_settings
from ..services.xai_service import (
    build_legacy_xai_payload,
    resolve_evidence_file,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/inspections", tags=["xai"])


# ---------------------------------------------------------------------------
# Lookup / storage helpers
# ---------------------------------------------------------------------------
def _get_batch_or_404(db: Session, batch_id: int) -> InspectionBatch:
    batch = db.get(InspectionBatch, batch_id)
    if batch is None:
        raise APIError(
            404, "batch_not_found", f"Inspection batch {batch_id} was not found."
        )
    return batch


def _get_product_or_404(
    db: Session, batch_id: int, track_id: int
) -> ProductInspection:
    _get_batch_or_404(db, batch_id)
    product = (
        db.query(ProductInspection)
        .filter(
            ProductInspection.batch_id == batch_id,
            ProductInspection.track_id == track_id,
        )
        .one_or_none()
    )
    if product is None:
        raise APIError(
            404,
            "product_not_found",
            f"Product with track id {track_id} was not found in batch {batch_id}.",
        )
    return product


def _get_xai_payload(
    db: Session, product: ProductInspection, settings: Settings
) -> dict[str, Any]:
    row = (
        db.query(ProductExplanation)
        .filter(ProductExplanation.product_id == product.id)
        .one_or_none()
    )
    if row is not None:
        return {
            "explanation": row.explanation,
            "criteria_results": row.criteria_results,
            "evidence_images": row.evidence_images,
            "decision_reasons": row.decision_reasons,
            "decision_thresholds": row.decision_thresholds,
            "decision_trace": row.decision_trace,
            "quality_information": row.quality_information,
            "model_information": row.model_information,
            "schema_version": row.schema_version,
            "xai_created_at": row.xai_created_at,
            "persisted": True,
            "legacy": False,
            "warnings": [],
        }

    # Legacy batch/product created before XAI persistence: deterministic,
    # read-only reconstruction (no DB row, no file writes, no invented images).
    effective = get_effective_settings(settings)
    return build_legacy_xai_payload(
        product,
        settings=effective,
        fallback_thresholds=DecisionThresholds.from_settings(effective),
    )


def _warnings(raw: Any) -> list[str]:
    if not isinstance(raw, list):
        return []
    return [str(item) for item in raw if isinstance(item, str) and item.strip()]


# ---------------------------------------------------------------------------
# Normalisation (never exposes stored paths, survives partial legacy data)
# ---------------------------------------------------------------------------
def _bbox_out(value: Any) -> XaiBBoxOut | None:
    if not isinstance(value, Mapping):
        return None
    try:
        return XaiBBoxOut(
            x1=int(value["x1"]),
            y1=int(value["y1"]),
            x2=int(value["x2"]),
            y2=int(value["y2"]),
        )
    except (KeyError, TypeError, ValueError):
        return None


def _optional_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _optional_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _criteria_out(raw: Any) -> list[XaiCriterionResultOut]:
    if not isinstance(raw, list):
        return []
    items: list[XaiCriterionResultOut] = []
    for entry in raw:
        if not isinstance(entry, Mapping):
            continue
        try:
            items.append(XaiCriterionResultOut.model_validate(entry))
        except Exception:  # noqa: BLE001 - malformed stored entry is skipped
            logger.warning("Skipping malformed XAI criterion entry")
    return items


def _reasons_out(raw: Any) -> list[XaiDecisionReasonOut]:
    if not isinstance(raw, list):
        return []
    items: list[XaiDecisionReasonOut] = []
    for entry in raw:
        if not isinstance(entry, Mapping):
            continue
        try:
            items.append(XaiDecisionReasonOut.model_validate(entry))
        except Exception:  # noqa: BLE001 - malformed stored entry is skipped
            logger.warning("Skipping malformed XAI decision reason entry")
    return items


def _thresholds_out(raw: Any) -> XaiDecisionThresholdsOut:
    if not isinstance(raw, Mapping):
        return XaiDecisionThresholdsOut(source="unavailable")
    data = dict(raw)
    data.setdefault("source", "snapshot_at_decision_time")
    data.setdefault("calibrated", False)
    try:
        return XaiDecisionThresholdsOut.model_validate(data)
    except Exception:  # noqa: BLE001 - defensive fallback
        return XaiDecisionThresholdsOut(source="unavailable")


def _trace_out(raw: Any) -> XaiDecisionTraceOut:
    data = dict(raw) if isinstance(raw, Mapping) else {}
    raw_steps = data.get("steps") if isinstance(data.get("steps"), list) else []
    steps: list[XaiTraceStepOut] = []
    for index, entry in enumerate(raw_steps, start=1):
        if not isinstance(entry, Mapping):
            continue
        details = entry.get("details")
        try:
            steps.append(
                XaiTraceStepOut(
                    order=int(entry.get("order", index)),
                    key=str(entry.get("key") or f"step_{index}"),
                    title=str(entry.get("title") or ""),
                    details=dict(details) if isinstance(details, Mapping) else {},
                )
            )
        except (TypeError, ValueError):
            continue
    return XaiDecisionTraceOut(
        schema_version=str(data.get("schema_version") or "1.0"),
        steps=steps,
        generated_from=str(
            data.get("generated_from") or "structured_inspection_results"
        ),
        no_llm_generation=bool(data.get("no_llm_generation", True)),
    )


def _evidence_out(
    settings: Settings, product: ProductInspection, raw: Any
) -> XaiEvidenceOut:
    raw_map = raw if isinstance(raw, Mapping) else {}
    batch_id = int(product.batch_id)
    track_id = int(product.track_id)
    base = f"/api/inspections/{batch_id}/products/{track_id}"

    def item(kind: XaiEvidenceKindLiteral) -> XaiEvidenceImageOut:
        meta = raw_map.get(kind)
        meta_map = meta if isinstance(meta, Mapping) else {}
        stored_path = meta_map.get("path")
        stored_available = bool(meta_map.get("available"))
        resolved, resolve_reason = resolve_evidence_file(
            settings,
            kind=kind,
            stored_path=stored_path if isinstance(stored_path, str) else None,
            batch_id=batch_id,
            track_id=track_id,
        )

        if stored_available and resolved is not None:
            available = True
            image_url: str | None = f"{base}/xai/evidence/{kind}"
            reason: str | None = None
        else:
            available = False
            image_url = None
            if stored_available:
                reason = resolve_reason or "file_missing"
            else:
                stored_reason = meta_map.get("reason")
                reason = (
                    str(stored_reason)
                    if stored_reason
                    else "evidence_not_captured"
                )

        used_as_decision = meta_map.get("used_as_decision_input")
        sent_to_gemini = meta_map.get("sent_to_gemini_api")
        return XaiEvidenceImageOut(
            kind=kind,
            available=available,
            image_url=image_url,
            reason=reason,
            width=_optional_int(meta_map.get("width")),
            height=_optional_int(meta_map.get("height")),
            bbox=_bbox_out(meta_map.get("bbox")),
            note=str(meta_map.get("note") or ""),
            used_as_decision_input=(
                used_as_decision if isinstance(used_as_decision, bool) else None
            ),
            sent_to_gemini_api=(
                sent_to_gemini if isinstance(sent_to_gemini, bool) else None
            ),
        )

    return XaiEvidenceOut(
        original=item("original"),
        annotated=item("annotated"),
        crop=item("crop"),
    )


def _quality_out(product: ProductInspection, raw: Any) -> XaiQualityInformationOut:
    data = raw if isinstance(raw, Mapping) else {}
    frame_raw = data.get("frame") if isinstance(data.get("frame"), Mapping) else {}
    frame_size_raw = (
        data.get("frame_size") if isinstance(data.get("frame_size"), Mapping) else {}
    )
    crop_quality = data.get("crop_quality")
    frame_number = _optional_int(frame_raw.get("frame_number"))
    timestamp_seconds = _optional_float(frame_raw.get("timestamp_seconds"))
    yolo_confidence = _optional_float(data.get("yolo_confidence"))
    return XaiQualityInformationOut(
        available=bool(data.get("available")),
        frame=XaiFrameInfoOut(
            frame_number=(
                frame_number if frame_number is not None else int(product.frame_number)
            ),
            timestamp_seconds=(
                timestamp_seconds
                if timestamp_seconds is not None
                else float(product.timestamp_seconds)
            ),
            fps=_optional_float(frame_raw.get("fps")),
        ),
        frame_size=XaiFrameSizeOut(
            width=_optional_int(frame_size_raw.get("width")),
            height=_optional_int(frame_size_raw.get("height")),
        ),
        yolo_confidence=(
            yolo_confidence
            if yolo_confidence is not None
            else float(product.yolo_confidence)
        ),
        sharpness_score=_optional_float(data.get("sharpness_score")),
        visibility_score=_optional_float(data.get("visibility_score")),
        bbox=_bbox_out(data.get("bbox")),
        bbox_note=str(data.get("bbox_note") or ""),
        crop_quality=dict(crop_quality) if isinstance(crop_quality, Mapping) else None,
        reason=str(data["reason"]) if data.get("reason") else None,
        defect_localization_available=bool(
            data.get("defect_localization_available", False)
        ),
    )


def _model_out(raw: Any) -> XaiModelInformationOut:
    data = raw if isinstance(raw, Mapping) else {}
    raw_roles = data.get("roles")
    roles = (
        {str(key): str(value) for key, value in raw_roles.items()}
        if isinstance(raw_roles, Mapping)
        else {}
    )
    simulation_note = data.get("simulation_note")
    mock_archetype = data.get("mock_archetype")
    api_version = data.get("gemini_api_version")
    return XaiModelInformationOut(
        decision_source=str(data.get("decision_source") or "fallback"),
        is_mock=bool(data.get("is_mock")),
        mode=str(data.get("mode") or "unknown"),
        yolo_model=str(data.get("yolo_model") or "unknown"),
        yolo_tracker=str(data.get("yolo_tracker") or "unknown"),
        gemini_model=str(data.get("gemini_model") or "unknown"),
        gemini_api_version=str(api_version) if api_version is not None else None,
        scores_calibrated=bool(data.get("scores_calibrated", False)),
        gemini_internal_reasoning_available=bool(
            data.get("gemini_internal_reasoning_available", False)
        ),
        defect_localization_available=bool(
            data.get("defect_localization_available", False)
        ),
        roles=roles,
        simulation_note=(
            str(simulation_note) if simulation_note is not None else None
        ),
        mock_archetype=str(mock_archetype) if mock_archetype is not None else None,
    )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@router.get(
    "/{batch_id}/products/{track_id}/xai",
    response_model=ProductXaiResponse,
    summary="Full Explainable AI view for one inspected product",
)
def get_product_xai(
    batch_id: int,
    track_id: int,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
) -> ProductXaiResponse:
    product = _get_product_or_404(db, batch_id, track_id)
    payload = _get_xai_payload(db, product, settings)
    return ProductXaiResponse(
        batch_id=int(product.batch_id),
        product_id=int(product.id),
        track_id=int(product.track_id),
        frame_number=int(product.frame_number),
        timestamp_seconds=float(product.timestamp_seconds),
        verdict=product.verdict,
        severity=product.severity,
        detected_defects=[str(item) for item in (product.detected_defects or [])],
        explanation=str(payload.get("explanation") or ""),
        criteria_results=_criteria_out(payload.get("criteria_results")),
        decision_reasons=_reasons_out(payload.get("decision_reasons")),
        decision_thresholds=_thresholds_out(payload.get("decision_thresholds")),
        decision_trace=_trace_out(payload.get("decision_trace")),
        evidence_images=_evidence_out(settings, product, payload.get("evidence_images")),
        quality_information=_quality_out(product, payload.get("quality_information")),
        model_information=_model_out(payload.get("model_information")),
        guardrails=XaiGuardrailsOut(),
        schema_version=str(payload.get("schema_version") or "1.0"),
        xai_created_at=payload.get("xai_created_at"),
        persisted=bool(payload.get("persisted")),
        legacy=bool(payload.get("legacy")),
        warnings=_warnings(payload.get("warnings")),
    )


@router.get(
    "/{batch_id}/products/{track_id}/xai/criteria",
    response_model=XaiCriteriaResponse,
    summary="Per-criterion XAI results for one inspected product",
)
def get_product_xai_criteria(
    batch_id: int,
    track_id: int,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
) -> XaiCriteriaResponse:
    product = _get_product_or_404(db, batch_id, track_id)
    payload = _get_xai_payload(db, product, settings)
    return XaiCriteriaResponse(
        batch_id=int(product.batch_id),
        product_id=int(product.id),
        track_id=int(product.track_id),
        verdict=product.verdict,
        severity=product.severity,
        detected_defects=[str(item) for item in (product.detected_defects or [])],
        criteria_results=_criteria_out(payload.get("criteria_results")),
        score_interpretation=SCORE_INTERPRETATION,
        persisted=bool(payload.get("persisted")),
        legacy=bool(payload.get("legacy")),
        warnings=_warnings(payload.get("warnings")),
    )


@router.get(
    "/{batch_id}/products/{track_id}/xai/evidence",
    response_model=XaiEvidenceResponse,
    summary="XAI evidence image metadata for one inspected product",
)
def get_product_xai_evidence(
    batch_id: int,
    track_id: int,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
) -> XaiEvidenceResponse:
    product = _get_product_or_404(db, batch_id, track_id)
    payload = _get_xai_payload(db, product, settings)
    return XaiEvidenceResponse(
        batch_id=int(product.batch_id),
        product_id=int(product.id),
        track_id=int(product.track_id),
        evidence_images=_evidence_out(settings, product, payload.get("evidence_images")),
        persisted=bool(payload.get("persisted")),
        legacy=bool(payload.get("legacy")),
        warnings=_warnings(payload.get("warnings")),
    )


@router.get(
    "/{batch_id}/products/{track_id}/xai/evidence/{kind}",
    response_class=FileResponse,
    summary="XAI evidence image (original frame, YOLO-bottle-annotated frame or crop)",
)
def get_product_xai_evidence_image(
    batch_id: int,
    track_id: int,
    kind: XaiEvidenceKindLiteral,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
) -> FileResponse:
    product = _get_product_or_404(db, batch_id, track_id)
    payload = _get_xai_payload(db, product, settings)
    raw_evidence = payload.get("evidence_images")
    raw_map = raw_evidence if isinstance(raw_evidence, Mapping) else {}
    meta = raw_map.get(kind)
    meta_map = meta if isinstance(meta, Mapping) else {}

    if not meta_map.get("available"):
        raise APIError(
            404,
            "evidence_image_not_available",
            f"The XAI evidence image '{kind}' is not available for this product.",
        )

    stored_path = meta_map.get("path")
    path, _reason = resolve_evidence_file(
        settings,
        kind=kind,
        stored_path=stored_path if isinstance(stored_path, str) else None,
        batch_id=int(product.batch_id),
        track_id=int(product.track_id),
    )
    if path is None:
        raise APIError(
            404,
            "evidence_image_not_available",
            f"The XAI evidence image '{kind}' is not available for this product.",
        )

    return FileResponse(
        path,
        media_type="image/jpeg",
        filename=(
            f"batch_{int(product.batch_id):04d}_track_{int(product.track_id):04d}_{kind}.jpg"
        ),
        content_disposition_type="inline",
        headers={
            "X-Content-Type-Options": "nosniff",
            "Cache-Control": "no-store",
        },
    )


@router.get(
    "/{batch_id}/products/{track_id}/xai/trace",
    response_model=XaiTraceResponse,
    summary="Persisted decision trace for one inspected product",
)
def get_product_xai_trace(
    batch_id: int,
    track_id: int,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
) -> XaiTraceResponse:
    product = _get_product_or_404(db, batch_id, track_id)
    payload = _get_xai_payload(db, product, settings)
    return XaiTraceResponse(
        batch_id=int(product.batch_id),
        product_id=int(product.id),
        track_id=int(product.track_id),
        verdict=product.verdict,
        severity=product.severity,
        decision_thresholds=_thresholds_out(payload.get("decision_thresholds")),
        decision_reasons=_reasons_out(payload.get("decision_reasons")),
        decision_trace=_trace_out(payload.get("decision_trace")),
        schema_version=str(payload.get("schema_version") or "1.0"),
        xai_created_at=payload.get("xai_created_at"),
        persisted=bool(payload.get("persisted")),
        legacy=bool(payload.get("legacy")),
        warnings=_warnings(payload.get("warnings")),
    )
