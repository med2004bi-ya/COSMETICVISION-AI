"""On-demand LIME explanation endpoints.

LIME is never launched automatically. These endpoints expose availability,
explicit job creation/cancellation, cached results and strictly validated PNG
artifacts. Responses never include API keys or server storage paths.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, Response
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from ..config import Settings
from ..database import get_db
from ..dependencies import get_app_settings, get_lime_job_manager_dependency
from ..errors import APIError
from ..models import InspectionBatch, LimeExplanation, ProductInspection
from ..schemas import (
    LimeContributionOut,
    LimeDefaultsOut,
    LimeExplanationOut,
    LimeExplanationSummaryOut,
    LimeGuardrailsOut,
    LimeImageKindLiteral,
    LimeImageOut,
    LimeImagesOut,
    LimeJobCreateRequest,
    LimeJobErrorOut,
    LimeJobOut,
    LimeJobStartResponse,
    LimeModelInformationOut,
    LimeParametersOut,
    LimePerturbationSummaryOut,
    LimePlainLanguageOut,
    LimeStatusResponse,
)
from ..services.lime_explainer import LimeParameters
from ..services.lime_explanation_service import (
    ExplanationThresholds,
    build_lime_plain_language,
)
from ..services.lime_service import (
    LIME_CRITERIA,
    LimeJob,
    LimeJobConflictError,
    LimeJobManager,
    LimeJobNotFoundError,
    build_lime_cache_key,
    check_lime_availability,
    stored_criterion_probability,
)
from ..services.questions import criterion_label_fr, normalize_criterion_key
from ..services.xai_service import resolve_evidence_file

router = APIRouter(prefix="/inspections", tags=["lime"])

_LIME_IMAGE_KINDS: tuple[str, ...] = ("original", "segmentation", "heatmap", "overlay")


# ---------------------------------------------------------------------------
# Lookup helpers
# ---------------------------------------------------------------------------
def _get_product_or_404(
    db: Session, batch_id: int, track_id: int
) -> ProductInspection:
    batch = db.get(InspectionBatch, batch_id)
    if batch is None:
        raise APIError(404, "batch_not_found", f"Inspection batch {batch_id} was not found.")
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


def _latest_explanation(
    db: Session, product_id: int, criterion: str
) -> LimeExplanation | None:
    return (
        db.query(LimeExplanation)
        .filter(
            LimeExplanation.product_id == product_id,
            LimeExplanation.criterion == criterion,
        )
        .order_by(LimeExplanation.created_at.desc(), LimeExplanation.id.desc())
        .first()
    )


def _explanation_by_id(db: Session, explanation_id: int) -> LimeExplanation | None:
    return db.get(LimeExplanation, explanation_id)


# ---------------------------------------------------------------------------
# Artifact path validation
# ---------------------------------------------------------------------------
def _resolve_lime_artifact(
    settings: Settings,
    row: LimeExplanation,
    product: ProductInspection,
    kind: str,
) -> tuple[Path | None, str | None]:
    if kind not in _LIME_IMAGE_KINDS:
        return None, "invalid_lime_image_kind"
    artifacts = row.artifacts if isinstance(row.artifacts, Mapping) else {}
    meta = artifacts.get(kind)
    if not isinstance(meta, Mapping):
        return None, "artifact_not_recorded"
    stored_path = meta.get("path")
    if not isinstance(stored_path, str) or not stored_path:
        return None, "no_stored_path"
    if row.criterion not in LIME_CRITERIA:
        return None, "invalid_lime_criterion"
    expected = (
        settings.lime_dir
        / f"batch_{int(product.batch_id):04d}"
        / f"track_{int(product.track_id):04d}"
        / row.criterion
        / row.cache_key
        / f"{kind}.png"
    )
    try:
        expected_resolved = expected.resolve()
        candidate = Path(stored_path)
        if not candidate.is_absolute():
            candidate = settings.storage_path.resolve() / candidate
        resolved = candidate.resolve()
    except OSError:
        return None, "invalid_lime_path"
    if resolved != expected_resolved:
        return None, "invalid_lime_path"
    if not resolved.is_file():
        return None, "file_missing"
    try:
        if resolved.stat().st_size <= 0:
            return None, "file_empty"
    except OSError:
        return None, "file_missing"
    return resolved, None


# ---------------------------------------------------------------------------
# Response builders
# ---------------------------------------------------------------------------
def _images_out(
    settings: Settings,
    row: LimeExplanation,
    product: ProductInspection,
) -> LimeImagesOut:
    base = (
        f"/api/inspections/{int(product.batch_id)}/products/{int(product.track_id)}"
        f"/lime/explanations/{row.criterion}/images"
    )
    artifacts = row.artifacts if isinstance(row.artifacts, Mapping) else {}

    def item(kind: LimeImageKindLiteral) -> LimeImageOut:
        meta = artifacts.get(kind)
        meta_map = meta if isinstance(meta, Mapping) else {}
        resolved, _reason = _resolve_lime_artifact(settings, row, product, kind)
        available = resolved is not None
        return LimeImageOut(
            kind=kind,
            available=available,
            image_url=f"{base}/{kind}" if available else None,
            width=(
                int(meta_map["width"])
                if isinstance(meta_map.get("width"), int)
                else None
            ),
            height=(
                int(meta_map["height"])
                if isinstance(meta_map.get("height"), int)
                else None
            ),
        )

    return LimeImagesOut(
        original=item("original"),
        segmentation=item("segmentation"),
        heatmap=item("heatmap"),
        overlay=item("overlay"),
    )


def _contributions_out(raw: Any) -> list[LimeContributionOut]:
    if not isinstance(raw, list):
        return []
    items: list[LimeContributionOut] = []
    for entry in raw:
        if not isinstance(entry, Mapping):
            continue
        try:
            items.append(LimeContributionOut.model_validate(entry))
        except Exception:  # noqa: BLE001 - malformed stored entry skipped
            continue
    return items


def _summary_out(
    settings: Settings,
    row: LimeExplanation,
    product: ProductInspection,
) -> LimeExplanationSummaryOut:
    params = LimeParametersOut.model_validate(row.parameters or {})
    summary = row.perturbation_summary if isinstance(row.perturbation_summary, Mapping) else {}
    model_info = LimeModelInformationOut.model_validate(row.model_information or {})
    label = criterion_label_fr(row.criterion)
    top_regions = _contributions_out(row.top_regions)
    top_region = top_regions[0] if top_regions else None
    heatmap_url = _images_out(settings, row, product).heatmap.image_url
    return LimeExplanationSummaryOut(
        id=int(row.id),
        criterion=row.criterion,
        criterion_label=label,
        created_at=row.created_at,
        parameters=params,
        stored_score_points=(
            round(row.original_probability * 100.0, 4)
            if row.original_probability is not None
            else None
        ),
        reference_score_points=round(row.reference_probability * 100.0, 4),
        local_model_r2=float(row.local_model_r2),
        api_calls_successful=int(summary.get("api_calls_successful") or 0),
        duration_ms=int(summary.get("duration_ms") or 0),
        heatmap_url=heatmap_url,
        top_region_superpixel_id=(
            int(top_region.superpixel_id) if top_region is not None else None
        ),
        top_region_direction=(
            top_region.direction if top_region is not None else None
        ),
        top_region_contribution_points=(
            float(top_region.contribution_points) if top_region is not None else None
        ),
        is_live=(
            model_info.gemini_mode == "live"
            and not model_info.is_mock
            and not model_info.simulated
        ),
    )


def _explanation_out(
    settings: Settings,
    row: LimeExplanation,
    product: ProductInspection,
) -> LimeExplanationOut:
    summary_raw = (
        dict(row.perturbation_summary)
        if isinstance(row.perturbation_summary, Mapping)
        else {}
    )
    summary = LimePerturbationSummaryOut.model_validate(summary_raw)
    model_info = LimeModelInformationOut.model_validate(row.model_information or {})
    label = model_info.criterion_label or criterion_label_fr(row.criterion)
    stored_probability = row.original_probability
    contributions_out = _contributions_out(row.contributions)
    top_regions_out = _contributions_out(row.top_regions)
    parameters_out = LimeParametersOut.model_validate(row.parameters or {})
    images_out = _images_out(settings, row, product)
    stability_raw = dict(row.stability) if isinstance(row.stability, Mapping) else None
    image_width = images_out.original.width
    image_height = images_out.original.height
    plain_language = LimePlainLanguageOut.model_validate(
        build_lime_plain_language(
            criterion=row.criterion,
            criterion_label=label,
            stored_score_points=(
                round(stored_probability * 100.0, 4)
                if stored_probability is not None
                else None
            ),
            reference_score_points=round(float(row.reference_probability) * 100.0, 4),
            local_model_r2=float(row.local_model_r2),
            contributions=[item.model_dump() for item in contributions_out],
            top_regions=[item.model_dump() for item in top_regions_out],
            parameters=parameters_out.model_dump(),
            perturbation_summary=summary.model_dump(),
            image_width=image_width,
            image_height=image_height,
            stability=stability_raw,
            thresholds=ExplanationThresholds.from_settings(settings),
        )
    )
    return LimeExplanationOut(
        id=int(row.id),
        batch_id=int(product.batch_id),
        product_id=int(product.id),
        track_id=int(product.track_id),
        criterion=row.criterion,
        criterion_label=label,
        stored_probability=stored_probability,
        stored_score_points=(
            round(stored_probability * 100.0, 4)
            if stored_probability is not None
            else None
        ),
        reference_probability=float(row.reference_probability),
        reference_score_points=round(float(row.reference_probability) * 100.0, 4),
        local_pred_probability=float(row.local_pred_probability),
        local_pred_score_points=round(float(row.local_pred_probability) * 100.0, 4),
        intercept_probability=float(row.intercept_probability),
        intercept_score_points=round(float(row.intercept_probability) * 100.0, 4),
        local_model_r2=float(row.local_model_r2),
        contributions=contributions_out,
        top_regions=top_regions_out,
        perturbation_summary=summary,
        parameters=parameters_out,
        model_information=model_info,
        images=images_out,
        stability=stability_raw,
        caveats=[str(item) for item in (row.caveats or []) if isinstance(item, str)],
        guardrails=LimeGuardrailsOut(),
        plain_language=plain_language,
        schema_version=str(row.schema_version or "1.0"),
        created_at=row.created_at,
    )


def _job_out(
    db: Session,
    settings: Settings,
    job: LimeJob,
    *,
    include_explanation: bool = True,
) -> LimeJobOut:
    explanation_out: LimeExplanationOut | None = None
    if include_explanation and job.explanation_id is not None:
        row = _explanation_by_id(db, int(job.explanation_id))
        if row is not None:
            product = db.get(ProductInspection, row.product_id)
            if product is not None:
                explanation_out = _explanation_out(settings, row, product)
    error = (
        LimeJobErrorOut(code=job.error_code, message=job.error_message or "")
        if job.error_code
        else None
    )
    label = criterion_label_fr(job.criterion)
    return LimeJobOut(
        job_id=job.job_id,
        batch_id=int(job.batch_id),
        product_id=int(job.product_id),
        track_id=int(job.track_id),
        criterion=job.criterion,
        criterion_label=label,
        status=job.status,  # type: ignore[arg-type]
        phase=job.phase,
        completed=int(job.completed),
        total=int(job.total),
        progress_percent=job.progress_percent(),
        parameters=LimeParametersOut.model_validate(job.parameters.to_dict()),
        created_at=job.created_at,
        started_at=job.started_at,
        finished_at=job.finished_at,
        error=error,
        explanation_id=job.explanation_id,
        explanation=explanation_out,
    )


def _defaults_out(settings: Settings) -> LimeDefaultsOut:
    return LimeDefaultsOut(
        default_perturbations=settings.lime_default_perturbations,
        min_perturbations=settings.lime_min_perturbations,
        max_perturbations=settings.lime_max_perturbations,
        default_superpixels=settings.lime_default_superpixels,
        min_superpixels=settings.lime_min_superpixels,
        max_superpixels=settings.lime_max_superpixels,
        default_seed=settings.lime_default_seed,
        weak_threshold=settings.lime_weak_contribution_threshold,
        mask_mode=settings.lime_mask_mode,
        jpeg_quality=settings.lime_jpeg_quality,
        compactness=settings.lime_compactness,
    )


def _normalize_criterion_or_422(criterion: str) -> str:
    canonical = normalize_criterion_key(criterion)
    if canonical not in LIME_CRITERIA:
        raise APIError(
            422,
            "unsupported_criterion",
            f"Criterion '{criterion}' is not supported by LIME.",
        )
    return canonical


def _validate_parameters(
    body: LimeJobCreateRequest, settings: Settings
) -> LimeParameters:
    num_perturbations = (
        int(body.num_perturbations)
        if body.num_perturbations is not None
        else settings.lime_default_perturbations
    )
    if not (
        settings.lime_min_perturbations
        <= num_perturbations
        <= settings.lime_max_perturbations
    ):
        raise APIError(
            422,
            "invalid_lime_parameters",
            "num_perturbations is outside the configured LIME range.",
        )
    num_superpixels = (
        int(body.num_superpixels)
        if body.num_superpixels is not None
        else settings.lime_default_superpixels
    )
    if not (
        settings.lime_min_superpixels
        <= num_superpixels
        <= settings.lime_max_superpixels
    ):
        raise APIError(
            422,
            "invalid_lime_parameters",
            "num_superpixels is outside the configured LIME range.",
        )
    seed = int(body.seed) if body.seed is not None else settings.lime_default_seed
    return LimeParameters(
        num_perturbations=num_perturbations,
        num_superpixels=num_superpixels,
        seed=seed,
        mask_mode=settings.lime_mask_mode,
        weak_threshold=settings.lime_weak_contribution_threshold,
        jpeg_quality=settings.lime_jpeg_quality,
        compactness=settings.lime_compactness,
    )


def _cache_key_for_product(
    settings: Settings, product: ProductInspection, parameters: LimeParameters
) -> str | None:
    crop_path, _reason = resolve_evidence_file(
        settings,
        kind="crop",
        stored_path=product.crop_path,
        batch_id=int(product.batch_id),
        track_id=int(product.track_id),
    )
    if crop_path is None:
        return None
    try:
        import hashlib

        crop_sha256 = hashlib.sha256(crop_path.read_bytes()).hexdigest()
    except OSError:
        return None
    return build_lime_cache_key(
        settings=settings, crop_sha256=crop_sha256, parameters=parameters
    )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@router.get(
    "/{batch_id}/products/{track_id}/lime",
    response_model=LimeStatusResponse,
    summary="LIME availability, cached explanations and active job for one product",
)
def get_lime_status(
    batch_id: int,
    track_id: int,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
    manager: LimeJobManager = Depends(get_lime_job_manager_dependency),
) -> LimeStatusResponse:
    product = _get_product_or_404(db, batch_id, track_id)
    available, reason, message = check_lime_availability(product, settings)
    rows = (
        db.query(LimeExplanation)
        .filter(LimeExplanation.product_id == int(product.id))
        .order_by(LimeExplanation.created_at.desc(), LimeExplanation.id.desc())
        .limit(30)
        .all()
    )
    active = manager.active_job_for_product(int(product.id))
    stored_scores: dict[str, float] = {}
    for criterion in LIME_CRITERIA:
        probability = stored_criterion_probability(product, criterion)
        if probability is not None:
            stored_scores[criterion] = probability
    return LimeStatusResponse(
        batch_id=int(product.batch_id),
        product_id=int(product.id),
        track_id=int(product.track_id),
        available=available,
        reason=reason,
        message=message,
        gemini_mode=settings.gemini_effective_mode,
        gemini_model=settings.gemini_model,
        supported_criteria=list(LIME_CRITERIA),
        ui_criteria=list(LIME_CRITERIA),
        defaults=_defaults_out(settings),
        active_job=_job_out(db, settings, active) if active is not None else None,
        explanations=[_summary_out(settings, row, product) for row in rows],
        stored_scores=stored_scores,
    )


@router.post(
    "/{batch_id}/products/{track_id}/lime/jobs",
    response_model=LimeJobStartResponse,
    summary="Start (or reuse) an on-demand LIME explanation job",
)
def create_lime_job(
    batch_id: int,
    track_id: int,
    body: LimeJobCreateRequest,
    response: Response,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
    manager: LimeJobManager = Depends(get_lime_job_manager_dependency),
) -> LimeJobStartResponse:
    product = _get_product_or_404(db, batch_id, track_id)
    criterion = _normalize_criterion_or_422(body.criterion)
    parameters = _validate_parameters(body, settings)
    available, reason, message = check_lime_availability(
        product, settings, criterion=criterion
    )
    if not available:
        raise APIError(409, reason or "lime_unavailable", message or "LIME indisponible.")

    cache_key = _cache_key_for_product(settings, product, parameters)
    if not body.force and cache_key is not None:
        cached_row = (
            db.query(LimeExplanation)
            .filter(
                LimeExplanation.product_id == int(product.id),
                LimeExplanation.criterion == criterion,
                LimeExplanation.cache_key == cache_key,
            )
            .one_or_none()
        )
        if cached_row is not None:
            response.status_code = 200
            return LimeJobStartResponse(
                status="completed",
                cached=True,
                explanation=_explanation_out(settings, cached_row, product),
            )

    try:
        job, _created = manager.start_job(
            product_id=int(product.id),
            batch_id=int(product.batch_id),
            track_id=int(product.track_id),
            criterion=criterion,
            parameters=parameters,
        )
    except LimeJobConflictError as exc:
        raise APIError(409, "lime_job_conflict", exc.message) from exc
    response.status_code = 202
    job_payload = _job_out(db, settings, job)
    return LimeJobStartResponse(
        job_id=job.job_id,
        status=job.status,  # type: ignore[arg-type]
        cached=False,
        job=job_payload,
        explanation=job_payload.explanation,
    )


@router.get(
    "/{batch_id}/products/{track_id}/lime/jobs/{job_id}",
    response_model=LimeJobOut,
    summary="Status/progress of one LIME job",
)
def get_lime_job(
    batch_id: int,
    track_id: int,
    job_id: str,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
    manager: LimeJobManager = Depends(get_lime_job_manager_dependency),
) -> LimeJobOut:
    product = _get_product_or_404(db, batch_id, track_id)
    try:
        job = manager.get_job(job_id)
    except LimeJobNotFoundError as exc:
        raise APIError(404, "lime_job_not_found", "LIME job was not found.") from exc
    if job.product_id != int(product.id):
        raise APIError(404, "lime_job_not_found", "LIME job was not found for this product.")
    return _job_out(db, settings, job)


@router.post(
    "/{batch_id}/products/{track_id}/lime/jobs/{job_id}/cancel",
    response_model=LimeJobOut,
    summary="Request cooperative cancellation of a LIME job",
)
def cancel_lime_job(
    batch_id: int,
    track_id: int,
    job_id: str,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
    manager: LimeJobManager = Depends(get_lime_job_manager_dependency),
) -> LimeJobOut:
    product = _get_product_or_404(db, batch_id, track_id)
    try:
        job = manager.get_job(job_id)
    except LimeJobNotFoundError as exc:
        raise APIError(404, "lime_job_not_found", "LIME job was not found.") from exc
    if job.product_id != int(product.id):
        raise APIError(404, "lime_job_not_found", "LIME job was not found for this product.")
    manager.cancel_job(job_id)
    return _job_out(db, settings, job)


@router.get(
    "/{batch_id}/products/{track_id}/lime/explanations/{criterion}",
    response_model=LimeExplanationOut,
    summary="Latest persisted LIME explanation for one criterion",
)
def get_lime_explanation(
    batch_id: int,
    track_id: int,
    criterion: str,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
) -> LimeExplanationOut:
    product = _get_product_or_404(db, batch_id, track_id)
    canonical = normalize_criterion_key(criterion)
    if canonical not in LIME_CRITERIA:
        raise APIError(404, "lime_explanation_not_found", "LIME explanation was not found.")
    row = _latest_explanation(db, int(product.id), canonical)
    if row is None:
        raise APIError(
            404,
            "lime_explanation_not_found",
            f"No LIME explanation is stored for criterion '{criterion}'.",
        )
    return _explanation_out(settings, row, product)


@router.get(
    "/{batch_id}/products/{track_id}/lime/explanations/{criterion}/images/{kind}",
    response_class=FileResponse,
    summary="LIME artifact image (original, segmentation, heatmap or overlay)",
)
def get_lime_explanation_image(
    batch_id: int,
    track_id: int,
    criterion: str,
    kind: LimeImageKindLiteral,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
) -> FileResponse:
    product = _get_product_or_404(db, batch_id, track_id)
    canonical = normalize_criterion_key(criterion)
    if canonical not in LIME_CRITERIA:
        raise APIError(404, "lime_image_not_available", "LIME image is not available.")
    row = _latest_explanation(db, int(product.id), canonical)
    if row is None:
        raise APIError(404, "lime_image_not_available", "LIME image is not available.")
    path, _reason = _resolve_lime_artifact(settings, row, product, kind)
    if path is None:
        raise APIError(404, "lime_image_not_available", "LIME image is not available.")
    return FileResponse(
        path,
        media_type="image/png",
        filename=(
            f"batch_{int(product.batch_id):04d}_track_{int(product.track_id):04d}_"
            f"{canonical}_{kind}.png"
        ),
        content_disposition_type="inline",
        headers={
            "X-Content-Type-Options": "nosniff",
            "Cache-Control": "no-store",
        },
    )
