"""Pydantic schemas for API requests and responses.

Covers the health payload, the shared error envelope (Phase 1) and the
inspection, progress, results, report, history and settings payloads
(Phase 5). Secret values and server-side storage paths are never part of a
response schema.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

BatchStatusLiteral = Literal["PENDING", "PROCESSING", "COMPLETED", "FAILED"]
VerdictLiteral = Literal["CONFORME", "NON_CONFORME", "A_VERIFIER"]
SeverityLiteral = Literal["NONE", "LOW", "MEDIUM", "HIGH"]
ProgressStageLiteral = Literal[
    "queued", "analyzing", "deciding", "completed", "failed"
]


# --------------------------------------------------------------------------
# Error envelope (consistent across all endpoints)
# --------------------------------------------------------------------------
class ErrorDetail(BaseModel):
    code: str = Field(description="Machine-readable error code.")
    message: str = Field(description="Human-readable error message (no secrets or paths).")
    details: list[dict] | None = Field(default=None, description="Optional field-level details.")


class ErrorResponse(BaseModel):
    error: ErrorDetail


# --------------------------------------------------------------------------
# Health
# --------------------------------------------------------------------------
class DatabaseHealth(BaseModel):
    status: Literal["ok", "error"]
    engine: str = Field(description="Database engine type, e.g. 'sqlite'.")
    detail: str | None = None


class YoloHealth(BaseModel):
    available: bool = Field(description="True when Ultralytics is importable and the model can be loaded.")
    installed: bool
    version: str | None = None
    model: str
    weights_present: bool


class GeminiHealth(BaseModel):
    mock_mode: bool
    api_key_configured: bool = Field(description="True when a key is present. The key itself is never returned.")
    model: str
    api_version: str
    sdk_installed: bool
    sdk_version: str | None = None
    mode: Literal["mock", "live", "unconfigured"] = Field(
        description="Effective mode: 'mock' (no API calls), 'live' (real API), 'unconfigured' (live requested but no key)."
    )


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    app: str
    version: str
    environment: str
    timestamp: datetime
    database: DatabaseHealth
    yolo: YoloHealth
    gemini: GeminiHealth


class RootResponse(BaseModel):
    name: str
    version: str
    docs: str
    health: str


# --------------------------------------------------------------------------
# Inspections (batches)
# --------------------------------------------------------------------------
class BatchSummary(BaseModel):
    id: int
    original_filename: str = Field(description="Original upload filename (no storage path).")
    status: BatchStatusLiteral
    is_mock: bool | None = Field(
        default=None,
        description="True when the batch was analysed in Gemini mock mode (SIMULATED). Null until processing starts.",
    )
    created_at: datetime
    completed_at: datetime | None = None
    total_frames: int
    processed_frames: int
    total_products: int
    inspected_products: int
    conforming_count: int
    non_conforming_count: int
    verification_count: int
    progress_percent: float = Field(ge=0.0, le=100.0)
    stage: ProgressStageLiteral
    error_message: str | None = None
    video_url: str | None = Field(
        default=None, description="Annotated video URL; available once the batch is COMPLETED."
    )
    results_url: str
    report_csv_url: str
    report_json_url: str


class BatchProgressResponse(BaseModel):
    batch_id: int
    status: BatchStatusLiteral
    stage: ProgressStageLiteral
    total_frames: int
    processed_frames: int
    progress_percent: float = Field(ge=0.0, le=100.0)
    total_products: int
    inspected_products: int
    is_mock: bool | None = None
    error_message: str | None = None


class DefectScoreOut(BaseModel):
    probability: float = Field(ge=0.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)


class ProductInspectionOut(BaseModel):
    id: int
    batch_id: int
    track_id: int
    frame_number: int
    timestamp_seconds: float
    crop_url: str | None = Field(
        default=None, description="Best-crop image URL; null when no acceptable crop exists."
    )
    yolo_confidence: float
    sharpness_score: float | None = None
    visibility_score: float | None = None
    verdict: VerdictLiteral
    severity: SeverityLiteral
    defect_scores: dict[str, DefectScoreOut]
    detected_defects: list[str]
    decision_reasons: list[str]
    is_mock: bool = Field(
        description="True when the decision is SIMULATED (Gemini mock mode), not a real AI prediction."
    )
    decision_source: Literal["gemini", "fallback"] = Field(
        description="'fallback' when no Gemini analysis was possible (verdict is then A_VERIFIER)."
    )
    gemini_error_code: str | None = None


class InspectionResultsResponse(BaseModel):
    batch: BatchSummary
    products: list[ProductInspectionOut]


class InspectionReportResponse(BaseModel):
    generated_at: datetime
    batch: BatchSummary
    products: list[ProductInspectionOut]


class HistoryResponse(BaseModel):
    items: list[BatchSummary]
    total: int
    page: int
    limit: int


# --------------------------------------------------------------------------
# Settings (non-secret view; only decision thresholds are writable)
# --------------------------------------------------------------------------
class SettingsGeminiOut(BaseModel):
    mock_mode: bool
    api_key_configured: bool = Field(
        description="True when a backend key is present. The key itself is never returned."
    )
    model: str
    api_version: str
    mode: Literal["mock", "live", "unconfigured"]


class SettingsResponse(BaseModel):
    app_name: str
    app_version: str
    environment: str
    gemini: SettingsGeminiOut
    defect_non_conforme_threshold: float
    defect_verifier_threshold: float
    clarity_insufficient_threshold: float
    default_thresholds: dict[str, float]
    thresholds_overridden: bool
    inspection_zone_x_min: float
    inspection_zone_x_max: float
    yolo_model: str
    yolo_confidence: float
    max_missing_frames: int
    min_crop_width: int
    min_crop_height: int
    min_crop_sharpness: float
    max_upload_size_mb: int
    allowed_video_extensions: list[str]


class SettingsUpdateRequest(BaseModel):
    """Only decision thresholds may be changed at runtime."""

    model_config = ConfigDict(extra="forbid")

    defect_non_conforme_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    defect_verifier_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    clarity_insufficient_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    reset: bool = Field(
        default=False, description="Reset stored threshold overrides to the .env/default values."
    )


# --------------------------------------------------------------------------
# Explainable AI (XAI)
# --------------------------------------------------------------------------
XaiEvidenceKindLiteral = Literal["original", "annotated", "crop"]


class XaiBBoxOut(BaseModel):
    x1: int
    y1: int
    x2: int
    y2: int


class XaiCriterionResultOut(BaseModel):
    key: str
    label: str
    kind: str
    available: bool
    probability: float | None = None
    confidence: float | None = None
    flagged: bool = False
    thresholds: dict[str, float] = Field(default_factory=dict)
    result: str
    result_label: str
    threshold_comparison: str | None = None
    score_interpretation: str | None = None
    uncertainty_note: str = ""
    note: str = ""


class XaiDecisionReasonOut(BaseModel):
    code: str
    criterion: str | None = None
    keys: list[str] = Field(default_factory=list)
    probability: float | None = None
    maximum: float | None = None
    threshold: float | None = None
    raw: str
    text_fr: str


class XaiDecisionThresholdsOut(BaseModel):
    defect_non_conforme: float | None = None
    defect_verifier: float | None = None
    clarity_insufficient: float | None = None
    source: str = "snapshot_at_decision_time"
    calibrated: bool = False
    legacy_reconstruction: bool | None = None


class XaiTraceStepOut(BaseModel):
    order: int
    key: str
    title: str
    details: dict[str, Any] = Field(default_factory=dict)


class XaiDecisionTraceOut(BaseModel):
    schema_version: str = "1.0"
    steps: list[XaiTraceStepOut]
    generated_from: str = "structured_inspection_results"
    no_llm_generation: bool = True


class XaiEvidenceImageOut(BaseModel):
    kind: XaiEvidenceKindLiteral
    available: bool
    image_url: str | None = None
    reason: str | None = None
    width: int | None = None
    height: int | None = None
    bbox: XaiBBoxOut | None = None
    note: str = ""
    used_as_decision_input: bool | None = None
    sent_to_gemini_api: bool | None = None


class XaiEvidenceOut(BaseModel):
    original: XaiEvidenceImageOut
    annotated: XaiEvidenceImageOut
    crop: XaiEvidenceImageOut


class XaiFrameInfoOut(BaseModel):
    frame_number: int
    timestamp_seconds: float
    fps: float | None = None


class XaiFrameSizeOut(BaseModel):
    width: int | None = None
    height: int | None = None


class XaiQualityInformationOut(BaseModel):
    available: bool
    frame: XaiFrameInfoOut
    frame_size: XaiFrameSizeOut
    yolo_confidence: float
    sharpness_score: float | None = None
    visibility_score: float | None = None
    bbox: XaiBBoxOut | None = None
    bbox_note: str = ""
    crop_quality: dict[str, Any] | None = None
    reason: str | None = None
    defect_localization_available: bool = False


class XaiModelInformationOut(BaseModel):
    decision_source: str
    is_mock: bool
    mode: str
    yolo_model: str
    yolo_tracker: str
    gemini_model: str
    gemini_api_version: str | None = None
    scores_calibrated: bool = False
    gemini_internal_reasoning_available: bool = False
    defect_localization_available: bool = False
    roles: dict[str, str] = Field(default_factory=dict)
    simulation_note: str | None = None
    mock_archetype: str | None = None


class XaiGuardrailsOut(BaseModel):
    scores_calibrated: bool = False
    is_causal_proof: bool = False
    gemini_internal_reasoning_available: bool = False
    defect_localization_available: bool = False
    yolo_bbox_localizes: Literal["bottle_only"] = "bottle_only"
    text_generated_from: Literal["structured_results"] = "structured_results"


class ProductXaiResponse(BaseModel):
    batch_id: int
    product_id: int
    track_id: int
    frame_number: int
    timestamp_seconds: float
    verdict: VerdictLiteral
    severity: SeverityLiteral
    detected_defects: list[str]
    explanation: str
    criteria_results: list[XaiCriterionResultOut]
    decision_reasons: list[XaiDecisionReasonOut]
    decision_thresholds: XaiDecisionThresholdsOut
    decision_trace: XaiDecisionTraceOut
    evidence_images: XaiEvidenceOut
    quality_information: XaiQualityInformationOut
    model_information: XaiModelInformationOut
    guardrails: XaiGuardrailsOut
    schema_version: str
    xai_created_at: datetime | None = None
    persisted: bool = Field(
        description="True when the trace was persisted by the XAI pipeline; False for read-only legacy reconstruction."
    )
    legacy: bool = Field(
        description="True when the product predates persisted XAI traces (reconstructed read-only, never invented evidence)."
    )
    warnings: list[str] = Field(default_factory=list)


class XaiCriteriaResponse(BaseModel):
    batch_id: int
    product_id: int
    track_id: int
    verdict: VerdictLiteral
    severity: SeverityLiteral
    detected_defects: list[str]
    criteria_results: list[XaiCriterionResultOut]
    score_interpretation: str
    persisted: bool
    legacy: bool
    warnings: list[str] = Field(default_factory=list)


class XaiEvidenceResponse(BaseModel):
    batch_id: int
    product_id: int
    track_id: int
    evidence_images: XaiEvidenceOut
    persisted: bool
    legacy: bool
    warnings: list[str] = Field(default_factory=list)


class XaiTraceResponse(BaseModel):
    batch_id: int
    product_id: int
    track_id: int
    verdict: VerdictLiteral
    severity: SeverityLiteral
    decision_thresholds: XaiDecisionThresholdsOut
    decision_reasons: list[XaiDecisionReasonOut]
    decision_trace: XaiDecisionTraceOut
    schema_version: str
    xai_created_at: datetime | None = None
    persisted: bool
    legacy: bool
    warnings: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------
# LIME on-demand explanations
# --------------------------------------------------------------------------
LimeDirectionLiteral = Literal["positive", "negative", "weak"]
LimeImageKindLiteral = Literal["original", "segmentation", "heatmap", "overlay"]
LimeJobStatusLiteral = Literal["queued", "running", "completed", "failed", "cancelled"]


class LimeParametersOut(BaseModel):
    num_perturbations: int
    num_superpixels: int
    seed: int
    mask_mode: str
    weak_threshold: float
    jpeg_quality: int
    compactness: float = 10.0


class LimeDefaultsOut(BaseModel):
    default_perturbations: int
    min_perturbations: int
    max_perturbations: int
    default_superpixels: int
    min_superpixels: int
    max_superpixels: int
    default_seed: int
    weak_threshold: float
    mask_mode: str
    jpeg_quality: int
    compactness: float


class LimeContributionOut(BaseModel):
    superpixel_id: int
    rank: int
    area_pixels: int
    area_ratio: float
    centroid_x: float
    centroid_y: float
    bbox: XaiBBoxOut
    contribution: float = Field(description="LIME local weight in P(true) probability units.")
    contribution_points: float = Field(description="Local weight in displayed points (P(true) x 100).")
    direction: LimeDirectionLiteral


class LimeImageOut(BaseModel):
    kind: LimeImageKindLiteral
    available: bool
    image_url: str | None = None
    width: int | None = None
    height: int | None = None


class LimeImagesOut(BaseModel):
    original: LimeImageOut
    segmentation: LimeImageOut
    heatmap: LimeImageOut
    overlay: LimeImageOut


class LimePerturbationSummaryOut(BaseModel):
    requested_perturbations: int
    requested_superpixels: int
    actual_superpixels: int
    unique_masks_evaluated: int
    api_calls_successful: int
    api_calls_attempted: int
    retries: int
    cache_hits: int
    tokens: dict[str, int] | None = None
    duration_ms: int
    api_latency_ms_avg: float | None = None
    api_latency_ms_max: int | None = None
    reference_probability: float | None = None
    reference_score_points: float | None = None
    all_masked_probability: float | None = None
    all_masked_score_points: float | None = None
    all_masked_delta_points: float | None = None
    min_probability: float | None = None
    max_probability: float | None = None
    mean_probability: float | None = None
    std_probability: float | None = None
    min_score_points: float | None = None
    max_score_points: float | None = None
    mean_score_points: float | None = None
    std_score_points: float | None = None
    changed_count: int = 0
    changed_threshold_points: float = 1.0
    clarity_mean_probability: float | None = None
    clarity_max_probability: float | None = None
    score_delta_vs_stored_points: float | None = None


class LimeModelInformationOut(BaseModel):
    gemini_model: str
    gemini_api_version: str | None = None
    gemini_mode: str
    is_mock: bool = False
    simulated: bool = False
    prompt_reused: bool = True
    shared_context_reused: bool = True
    questions_count: int
    image_resolution: str
    score_target: str
    score_display: str
    scores_calibrated: bool = False
    lime_version: str | None = None
    skimage_version: str | None = None
    segmentation: str
    mask_mode: str
    image_encoding: str
    jpeg_quality: int
    actual_superpixels: int
    criterion_label: str
    criteria_available: list[str] = Field(default_factory=list)


class LimeGuardrailsOut(BaseModel):
    scores_calibrated: bool = False
    is_causal_proof: bool = False
    defect_localization_available: bool = False
    influential_regions_are_certain_localization: bool = False
    gemini_internal_reasoning_available: bool = False
    perturbation_analysis: Literal["local_occlusion_sensitivity"] = "local_occlusion_sensitivity"


LimeFidelityLevelLiteral = Literal["low", "moderate", "good", "unavailable"]


class LimePlainRegionOut(BaseModel):
    superpixel_id: int
    rank: int
    contribution_points: float
    direction: LimeDirectionLiteral
    simple_effect: str
    position_label: str
    position_available: bool


class LimeFidelityOut(BaseModel):
    level: LimeFidelityLevelLiteral
    label: str
    description: str
    r2: float | None = None
    is_warning: bool = False


class LimeNarrativeWarningOut(BaseModel):
    code: str
    severity: Literal["warning", "info"]
    message: str


class LimeNarrativeThresholdsOut(BaseModel):
    r2_low: float
    r2_good: float
    min_perturbations: int
    recommended_perturbations: int
    min_superpixels: int
    recommended_superpixels_min: int
    recommended_superpixels_max: int


class LimePlainLanguageOut(BaseModel):
    summary: str
    interpretation: str
    top_regions: list[LimePlainRegionOut] = Field(default_factory=list)
    fidelity: LimeFidelityOut
    warnings: list[LimeNarrativeWarningOut] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    thresholds: LimeNarrativeThresholdsOut


class LimeExplanationOut(BaseModel):
    id: int
    batch_id: int
    product_id: int
    track_id: int
    criterion: str
    criterion_label: str
    stored_probability: float | None = None
    stored_score_points: float | None = None
    reference_probability: float
    reference_score_points: float
    local_pred_probability: float
    local_pred_score_points: float
    intercept_probability: float
    intercept_score_points: float
    local_model_r2: float
    contributions: list[LimeContributionOut]
    top_regions: list[LimeContributionOut]
    perturbation_summary: LimePerturbationSummaryOut
    parameters: LimeParametersOut
    model_information: LimeModelInformationOut
    images: LimeImagesOut
    stability: dict[str, Any] | None = None
    caveats: list[str] = Field(default_factory=list)
    guardrails: LimeGuardrailsOut
    plain_language: LimePlainLanguageOut | None = None
    schema_version: str
    created_at: datetime


class LimeExplanationSummaryOut(BaseModel):
    id: int
    criterion: str
    criterion_label: str
    created_at: datetime
    parameters: LimeParametersOut
    stored_score_points: float | None = None
    reference_score_points: float
    local_model_r2: float
    api_calls_successful: int
    duration_ms: int
    heatmap_url: str | None = None
    top_region_superpixel_id: int | None = None
    top_region_direction: LimeDirectionLiteral | None = None
    top_region_contribution_points: float | None = None
    is_live: bool = False


class LimeJobErrorOut(BaseModel):
    code: str
    message: str


class LimeJobOut(BaseModel):
    job_id: str
    batch_id: int
    product_id: int
    track_id: int
    criterion: str
    criterion_label: str
    status: LimeJobStatusLiteral
    phase: str
    completed: int
    total: int
    progress_percent: float = Field(ge=0.0, le=100.0)
    parameters: LimeParametersOut
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    error: LimeJobErrorOut | None = None
    explanation_id: int | None = None
    explanation: LimeExplanationOut | None = None


class LimeJobCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    criterion: str = Field(default="scratches_cracks")
    num_perturbations: int | None = Field(default=None, ge=2, le=500)
    num_superpixels: int | None = Field(default=None, ge=2, le=100)
    seed: int | None = Field(default=None, ge=0, le=2_147_483_647)
    force: bool = False


class LimeJobStartResponse(BaseModel):
    job_id: str | None = None
    status: LimeJobStatusLiteral
    cached: bool = False
    job: LimeJobOut | None = None
    explanation: LimeExplanationOut | None = None


class LimeStatusResponse(BaseModel):
    batch_id: int
    product_id: int
    track_id: int
    available: bool
    reason: str | None = None
    message: str | None = None
    gemini_mode: str
    gemini_model: str
    supported_criteria: list[str] = Field(default_factory=list)
    ui_criteria: list[str] = Field(default_factory=list)
    defaults: LimeDefaultsOut
    active_job: LimeJobOut | None = None
    explanations: list[LimeExplanationSummaryOut] = Field(default_factory=list)
    stored_scores: dict[str, float] = Field(default_factory=dict)
