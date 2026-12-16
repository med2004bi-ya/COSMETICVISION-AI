"""Pydantic schemas for API requests and responses.

Covers the health payload, the shared error envelope (Phase 1) and the
inspection, progress, results, report, history and settings payloads
(Phase 5). Secret values and server-side storage paths are never part of a
response schema.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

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
