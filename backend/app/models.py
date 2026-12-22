"""SQLAlchemy ORM models for CosmeticVision AI.

Two core entities plus one explainability entity:
- ``InspectionBatch``: one uploaded conveyor-belt video and its aggregate stats.
- ``ProductInspection``: one unique tracked bottle inside a batch, with its best
  crop, detection metadata, Gemini decision scores and final verdict.
- ``ProductExplanation``: the Explainable AI (XAI) trace for one product:
  French justification, per-criterion results, evidence image metadata,
  structured decision rules/thresholds and model information.

API keys are never stored in the database.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .database import Base


def utcnow() -> datetime:
    """Current UTC time as a naive datetime (SQLite does not store timezones)."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


class BatchStatus(str, Enum):
    PENDING = "PENDING"
    PROCESSING = "PROCESSING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class Verdict(str, Enum):
    CONFORME = "CONFORME"
    NON_CONFORME = "NON_CONFORME"
    A_VERIFIER = "A_VERIFIER"


class Severity(str, Enum):
    NONE = "NONE"
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


def _in_clause(column: str, values: tuple[str, ...]) -> str:
    quoted = ", ".join(f"'{value}'" for value in values)
    return f"{column} IN ({quoted})"


_BATCH_STATUS_VALUES = tuple(status.value for status in BatchStatus)
_VERDICT_VALUES = tuple(verdict.value for verdict in Verdict)
_SEVERITY_VALUES = tuple(severity.value for severity in Severity)


class InspectionBatch(Base):
    """One uploaded conveyor-belt inspection video."""

    __tablename__ = "inspection_batches"
    __table_args__ = (
        CheckConstraint(_in_clause("status", _BATCH_STATUS_VALUES), name="ck_batch_status"),
        CheckConstraint("total_frames >= 0", name="ck_batch_total_frames"),
        CheckConstraint("processed_frames >= 0", name="ck_batch_processed_frames"),
        CheckConstraint(
            "processed_frames <= total_frames OR total_frames = 0",
            name="ck_batch_processed_le_total",
        ),
        CheckConstraint(
            "total_products >= 0 AND inspected_products >= 0 "
            "AND conforming_count >= 0 AND non_conforming_count >= 0 "
            "AND verification_count >= 0",
            name="ck_batch_counts_non_negative",
        ),
        CheckConstraint(
            "conforming_count + non_conforming_count + verification_count = inspected_products",
            name="ck_batch_counts_sum",
        ),
        Index("ix_batch_status_created", "status", "created_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    original_video_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    # Server-side storage paths. NEVER returned to the frontend as-is.
    original_video_path: Mapped[str] = mapped_column(String(1024), nullable=False)
    annotated_video_path: Mapped[str | None] = mapped_column(String(1024), nullable=True)

    status: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        default=BatchStatus.PENDING.value,
        server_default=BatchStatus.PENDING.value,
    )
    total_frames: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    processed_frames: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")

    # total_products  = finalized unique bottles detected in the video
    # inspected_products = bottles that received a completed decision
    total_products: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    inspected_products: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    conforming_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    non_conforming_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    verification_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")

    # True when the batch was analysed in Gemini mock mode (simulated results).
    # Null until processing starts.
    is_mock: Mapped[bool | None] = mapped_column(Boolean, nullable=True, default=None)

    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utcnow, index=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)

    products: Mapped[list["ProductInspection"]] = relationship(
        back_populates="batch",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="ProductInspection.id",
    )

    def __repr__(self) -> str:  # pragma: no cover - debug helper
        return f"<InspectionBatch id={self.id} status={self.status} file={self.original_video_filename!r}>"


class ProductInspection(Base):
    """Inspection record for exactly one tracked bottle in a batch."""

    __tablename__ = "product_inspections"
    __table_args__ = (
        # Guarantees that the same tracked bottle is never inspected twice.
        UniqueConstraint("batch_id", "track_id", name="uq_product_batch_track"),
        CheckConstraint(_in_clause("verdict", _VERDICT_VALUES), name="ck_product_verdict"),
        CheckConstraint(_in_clause("severity", _SEVERITY_VALUES), name="ck_product_severity"),
        CheckConstraint("track_id >= 0", name="ck_product_track_id"),
        CheckConstraint("frame_number >= 0", name="ck_product_frame_number"),
        CheckConstraint("timestamp_seconds >= 0", name="ck_product_timestamp"),
        CheckConstraint(
            "yolo_confidence >= 0 AND yolo_confidence <= 1",
            name="ck_product_yolo_confidence",
        ),
        Index("ix_product_batch_verdict", "batch_id", "verdict"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    batch_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("inspection_batches.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    track_id: Mapped[int] = mapped_column(Integer, nullable=False)

    # Location of the selected best-quality frame for this bottle.
    frame_number: Mapped[int] = mapped_column(Integer, nullable=False)
    timestamp_seconds: Mapped[float] = mapped_column(Float, nullable=False)
    # Server-side storage path of the selected crop (relative to storage). NULL
    # when no acceptable crop could be selected (verdict is then A_VERIFIER).
    crop_path: Mapped[str | None] = mapped_column(String(1024), nullable=True)

    # Detection / crop quality metrics.
    yolo_confidence: Mapped[float] = mapped_column(Float, nullable=False)
    sharpness_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    visibility_score: Mapped[float | None] = mapped_column(Float, nullable=True)

    # Decision.
    verdict: Mapped[str] = mapped_column(String(20), nullable=False)
    # Structured JSON, e.g. {"scratches_cracks": {"probability": 0.12, "confidence": 0.88}, ...}
    defect_scores: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    # Structured JSON list of defect keys kept for reporting/analytics.
    detected_defects: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    severity: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        default=Severity.NONE.value,
        server_default=Severity.NONE.value,
    )
    # Raw (sanitised) Gemini decisions payload / metadata for traceability.
    gemini_response: Mapped[dict | None] = mapped_column(JSON, nullable=True)

    # True when the decision comes from mock mode (SIMULATED, not a real AI prediction).
    is_mock: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, server_default="0")
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utcnow)

    batch: Mapped["InspectionBatch"] = relationship(back_populates="products")
    explanation: Mapped["ProductExplanation | None"] = relationship(
        back_populates="product",
        cascade="all, delete-orphan",
        passive_deletes=True,
        uselist=False,
    )
    lime_explanations: Mapped[list["LimeExplanation"]] = relationship(
        back_populates="product",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="LimeExplanation.id",
    )

    def __repr__(self) -> str:  # pragma: no cover - debug helper
        return (
            f"<ProductInspection id={self.id} batch_id={self.batch_id} "
            f"track_id={self.track_id} verdict={self.verdict}>"
        )


class ProductExplanation(Base):
    """Persisted XAI trace for exactly one inspected product (1:1).

    All JSON payloads are derived deterministically from structured inspection
    results. No API key, raw storage path or invented defect localization is
    stored here.
    """

    __tablename__ = "product_explanations"
    __table_args__ = (
        UniqueConstraint("product_id", name="uq_explanation_product"),
        CheckConstraint("length(explanation) > 0", name="ck_explanation_not_empty"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    product_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("product_inspections.id", ondelete="CASCADE"),
        nullable=False,
    )

    # Deterministic French justification derived from structured results.
    explanation: Mapped[str] = mapped_column(Text, nullable=False)

    # Structured XAI payloads (JSON).
    # - criteria_results: the 7 criteria with status, P(true), API confidence, thresholds
    # - evidence_images: original / YOLO-annotated / crop metadata (storage-relative paths)
    # - decision_reasons: parsed decision-engine reasons with French explanations
    # - decision_thresholds: snapshot of the thresholds used for this decision
    # - decision_trace: ordered image -> criteria -> scores -> rules -> verdict trace
    # - quality_information: bbox, crop-quality metrics and frame metadata
    # - model_information: YOLO/Gemini model metadata, mode, simulated flag, roles
    criteria_results: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    evidence_images: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    decision_reasons: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    decision_thresholds: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    decision_trace: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    quality_information: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    model_information: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)

    xai_created_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=utcnow
    )
    schema_version: Mapped[str] = mapped_column(
        String(16), nullable=False, default="1.0", server_default="1.0"
    )

    product: Mapped["ProductInspection"] = relationship(back_populates="explanation")

    def __repr__(self) -> str:  # pragma: no cover - debug helper
        return (
            f"<ProductExplanation id={self.id} product_id={self.product_id} "
            f"schema_version={self.schema_version}>"
        )


class LimeExplanation(Base):
    """Persisted on-demand LIME explanation for one product and one criterion.

    LIME is an independent local perturbation analysis of the Gemini score: it
    never localizes defects with certainty and never stores API keys or
    absolute server paths. Artifacts are stored under ``storage/lime`` and
    exposed only through strict API URLs.
    """

    __tablename__ = "lime_explanations"
    __table_args__ = (
        UniqueConstraint(
            "product_id", "criterion", "cache_key", name="uq_lime_product_criterion_cache"
        ),
        CheckConstraint("length(criterion) > 0", name="ck_lime_criterion_not_empty"),
        Index("ix_lime_product_criterion", "product_id", "criterion", "created_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    product_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("product_inspections.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    criterion: Mapped[str] = mapped_column(String(64), nullable=False)
    cache_key: Mapped[str] = mapped_column(String(128), nullable=False)

    parameters: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    original_probability: Mapped[float | None] = mapped_column(Float, nullable=True)
    reference_probability: Mapped[float] = mapped_column(Float, nullable=False)
    local_pred_probability: Mapped[float] = mapped_column(Float, nullable=False)
    intercept_probability: Mapped[float] = mapped_column(Float, nullable=False)
    local_model_r2: Mapped[float] = mapped_column(Float, nullable=False)

    contributions: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    top_regions: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    perturbation_summary: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    model_information: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    stability: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    artifacts: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    caveats: Mapped[list] = mapped_column(JSON, nullable=False, default=list)

    schema_version: Mapped[str] = mapped_column(
        String(16), nullable=False, default="1.0", server_default="1.0"
    )
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utcnow, index=True)

    product: Mapped["ProductInspection"] = relationship(back_populates="lime_explanations")

    def __repr__(self) -> str:  # pragma: no cover - debug helper
        return (
            f"<LimeExplanation id={self.id} product_id={self.product_id} "
            f"criterion={self.criterion!r}>"
        )
