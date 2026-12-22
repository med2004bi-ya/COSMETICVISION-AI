"""Phase 4 inspection pipeline: CV result -> Gemini decision -> SQLite persistence.

This service connects the Phase 3 computer-vision pipeline to the Phase 2 Gemini
decision service and the database. It is deliberately independent of FastAPI so
it can be executed from a background task (Phase 5) or a standalone script.

For every finalized tracked bottle:

- if an acceptable best crop exists, exactly one Gemini decision request is made
  (or a clearly labelled simulated decision in mock mode);
- if no acceptable crop exists, no Gemini call is made and the product is stored
  as ``A_VERIFIER`` with reason ``no_acceptable_crop``;
- if the Gemini call fails, the product is stored as ``A_VERIFIER`` with
  sanitised error metadata. An uncertain product is NEVER stored as
  ``CONFORME``.

Batch lifecycle: ``PENDING`` -> ``PROCESSING`` -> ``COMPLETED`` | ``FAILED``.

Storage layout (paths are stored relative to ``STORAGE_DIR`` when possible):

- crops:    ``crops/batch_<id>/track_<track_id>.jpg``
- evidence: ``evidence/batch_<id>/track_<track_id>_original.jpg`` and
            ``track_<track_id>_annotated.jpg`` (XAI visual evidence)
- video:    ``outputs/batch_<id>/annotated.mp4``
"""

from __future__ import annotations

import logging
import math
import shutil
import threading
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from ..config import Settings, get_settings
from ..database import SessionLocal
from ..models import (
    BatchStatus,
    InspectionBatch,
    ProductInspection,
    Severity,
    Verdict,
    utcnow,
)
from .decision_engine import (
    DecisionThresholds,
    evaluate_decision,
    verifier_outcome,
)
from .gemini_decision import GeminiDecisionError, GeminiDecisionService
from .video_analyzer import FinalizedTrack, VideoAnalysisError, VideoAnalyzer
from .xai_service import XaiService

logger = logging.getLogger(__name__)

#: Commit progress to SQLite every N frames (and always on the final frame).
PROGRESS_COMMIT_INTERVAL = 10

#: Maximum number of characters stored in ``InspectionBatch.error_message``.
MAX_ERROR_MESSAGE_CHARS = 500

#: Maximum number of characters kept in an individual Gemini error message.
MAX_ERROR_DETAIL_CHARS = 300

#: Serialises batch processing in this process. YOLO/ByteTrack state and the
#: Gemini rate limiter are process-wide resources in the sequential MVP, so even
#: separately constructed pipelines must not process two videos at once.
_PROCESS_BATCH_LOCK = threading.Lock()


class InspectionPipelineError(Exception):
    """Typed error raised for pipeline orchestration failures."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "pipeline_error",
        batch_id: int | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.batch_id = batch_id


@dataclass(frozen=True)
class ProductDecisionSummary:
    """API-friendly summary of one persisted product decision."""

    track_id: int
    frame_number: int
    timestamp_seconds: float
    verdict: str
    severity: str
    detected_defects: tuple[str, ...]
    crop_path: str | None
    yolo_confidence: float
    is_mock: bool
    reasons: tuple[str, ...] = ()
    gemini_error_code: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_id": self.track_id,
            "frame_number": self.frame_number,
            "timestamp_seconds": round(self.timestamp_seconds, 4),
            "verdict": self.verdict,
            "severity": self.severity,
            "detected_defects": list(self.detected_defects),
            "crop_path": self.crop_path,
            "yolo_confidence": round(self.yolo_confidence, 4),
            "is_mock": self.is_mock,
            "reasons": list(self.reasons),
            "gemini_error_code": self.gemini_error_code,
        }


@dataclass(frozen=True)
class PipelineResult:
    """Outcome of processing one inspection batch."""

    batch_id: int
    status: str
    total_frames: int
    processed_frames: int
    duration_seconds: float
    total_products: int
    inspected_products: int
    conforming_count: int
    non_conforming_count: int
    verification_count: int
    is_mock: bool
    annotated_video_path: str | None
    products: list[ProductDecisionSummary]

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "status": self.status,
            "total_frames": self.total_frames,
            "processed_frames": self.processed_frames,
            "duration_seconds": round(self.duration_seconds, 3),
            "total_products": self.total_products,
            "inspected_products": self.inspected_products,
            "conforming_count": self.conforming_count,
            "non_conforming_count": self.non_conforming_count,
            "verification_count": self.verification_count,
            "is_mock": self.is_mock,
            "annotated_video_path": self.annotated_video_path,
            "products": [product.to_dict() for product in self.products],
        }


class InspectionPipeline:
    """Run the complete CV + Gemini + persistence workflow for one batch.

    Batch processing is serialised by a module-level lock: ``process_batch``
    calls are queued (even across pipeline instances) so the YOLO/ByteTrack
    tracker state and the Gemini rate limiter are never shared concurrently.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        analyzer: Any | None = None,
        decision_service: Any | None = None,
        session_factory: Callable[[], Session] | None = None,
        thresholds: DecisionThresholds | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._analyzer = analyzer if analyzer is not None else VideoAnalyzer(self._settings)
        self._decision_service = (
            decision_service
            if decision_service is not None
            else GeminiDecisionService(self._settings)
        )
        self._session_factory = session_factory or SessionLocal
        self._thresholds = thresholds or DecisionThresholds.from_settings(self._settings)
        self._xai = XaiService(self._settings)

    # ------------------------------------------------------------- properties
    @property
    def settings(self) -> Settings:
        return self._settings

    # ----------------------------------------------------------------- public
    def create_batch(
        self, video_path: str | Path, original_filename: str | None = None
    ) -> int:
        """Register a new ``PENDING`` batch for an existing video file."""
        path = Path(video_path)
        if not path.is_file():
            raise InspectionPipelineError(
                "Video file not found.", code="video_not_found"
            )
        path = path.resolve()

        filename = Path(original_filename).name if original_filename else path.name
        filename = (filename or path.name)[:255]

        with self._session_factory() as db:
            batch = InspectionBatch(
                original_video_filename=filename,
                original_video_path=self._store_path(path),
                status=BatchStatus.PENDING.value,
            )
            db.add(batch)
            db.commit()
            db.refresh(batch)
            logger.info("Batch registered: id=%s file=%s", batch.id, filename)
            return batch.id

    def process_batch(
        self,
        batch_id: int,
        *,
        allow_reprocess: bool = False,
        progress_callback: Callable[[int, "int | None"], None] | None = None,
    ) -> PipelineResult:
        """Analyze, decide and persist every finalized bottle of a batch.

        ``allow_reprocess=True`` clears previously stored products/outputs for
        this batch and runs it again (the default refuses to duplicate work and
        Gemini cost). Caller errors (unknown batch, already processed) raise
        ``InspectionPipelineError`` without changing the batch status.
        Processing errors mark the batch ``FAILED`` and raise
        ``InspectionPipelineError``.
        """
        with _PROCESS_BATCH_LOCK:
            return self._process_batch(
                batch_id,
                allow_reprocess=allow_reprocess,
                progress_callback=progress_callback,
            )

    # --------------------------------------------------------------- internals
    def _process_batch(
        self,
        batch_id: int,
        *,
        allow_reprocess: bool,
        progress_callback: Callable[[int, "int | None"], None] | None,
    ) -> PipelineResult:
        with self._session_factory() as db:
            batch = db.get(InspectionBatch, batch_id)
            if batch is None:
                raise InspectionPipelineError(
                    f"Batch {batch_id} was not found.",
                    code="batch_not_found",
                    batch_id=batch_id,
                )

            if not allow_reprocess:
                if batch.status == BatchStatus.PROCESSING.value:
                    raise InspectionPipelineError(
                        f"Batch {batch_id} is already being processed.",
                        code="batch_processing",
                        batch_id=batch_id,
                    )
                if batch.status == BatchStatus.COMPLETED.value:
                    raise InspectionPipelineError(
                        f"Batch {batch_id} has already been processed.",
                        code="batch_already_processed",
                        batch_id=batch_id,
                    )
                existing = (
                    db.query(ProductInspection)
                    .filter(ProductInspection.batch_id == batch_id)
                    .count()
                )
                if existing:
                    raise InspectionPipelineError(
                        f"Batch {batch_id} already has stored products; "
                        "use allow_reprocess=True to replace them.",
                        code="batch_already_processed",
                        batch_id=batch_id,
                    )
            else:
                db.query(ProductInspection).filter(
                    ProductInspection.batch_id == batch_id
                ).delete(synchronize_session=False)
                db.flush()

            crop_dir, annotated_path = self._batch_output_paths(batch_id)
            if allow_reprocess:
                shutil.rmtree(crop_dir, ignore_errors=True)
                self._xai.cleanup_batch_evidence(batch_id)
                try:
                    annotated_path.unlink()
                except FileNotFoundError:
                    pass
            crop_dir.mkdir(parents=True, exist_ok=True)
            annotated_path.parent.mkdir(parents=True, exist_ok=True)

            # Reset the batch to a clean PROCESSING state.
            batch.status = BatchStatus.PROCESSING.value
            batch.is_mock = bool(self._settings.gemini_mock_mode)
            batch.error_message = None
            batch.completed_at = None
            batch.total_frames = 0
            batch.processed_frames = 0
            batch.total_products = 0
            batch.inspected_products = 0
            batch.conforming_count = 0
            batch.non_conforming_count = 0
            batch.verification_count = 0
            batch.annotated_video_path = None
            db.commit()

            last_progress_commit = 0

            def on_progress(processed: int, total: "int | None") -> None:
                nonlocal last_progress_commit
                processed_int = max(0, int(processed))
                if total is not None:
                    total_int = max(processed_int, int(total))
                    batch.total_frames = max(int(batch.total_frames or 0), total_int)
                    batch.processed_frames = min(processed_int, int(batch.total_frames))
                if processed_int - last_progress_commit >= PROGRESS_COMMIT_INTERVAL or (
                    total is not None and processed_int >= int(total)
                ):
                    db.commit()
                    last_progress_commit = processed_int
                if progress_callback is not None:
                    progress_callback(processed_int, total)

            try:
                source = self._resolve_path(batch.original_video_path)
                analysis = self._analyzer.analyze_video(
                    source,
                    annotated_output_path=annotated_path,
                    crop_output_dir=crop_dir,
                    progress_callback=on_progress,
                )

                total_frames = (
                    analysis.total_frames
                    if analysis.total_frames is not None
                    else analysis.processed_frames
                )
                total_frames = max(int(total_frames), int(analysis.processed_frames), 0)
                batch.total_frames = total_frames
                batch.processed_frames = min(int(analysis.processed_frames), total_frames)
                batch.annotated_video_path = (
                    self._store_path(Path(analysis.annotated_video_path))
                    if analysis.annotated_video_path is not None
                    else None
                )
                batch.total_products = len(analysis.finalized_tracks)
                batch.inspected_products = 0
                batch.conforming_count = 0
                batch.non_conforming_count = 0
                batch.verification_count = 0
                db.commit()

                summaries: list[ProductDecisionSummary] = []
                counts: Counter[str] = Counter()

                for track in analysis.finalized_tracks:
                    product, summary = self._inspect_track(batch_id, track, analysis.fps)
                    db.add(product)
                    db.flush()
                    try:
                        self._xai.record_for_product(
                            db,
                            product,
                            source_video_path=source,
                            frame_width=int(analysis.width),
                            frame_height=int(analysis.height),
                            fps=float(analysis.fps),
                            best_crop=track.best_crop,
                            thresholds=self._thresholds,
                        )
                    except Exception:  # noqa: BLE001 - XAI must never break inspection
                        logger.exception(
                            "XAI trace unavailable: batch_id=%s track_id=%s",
                            batch_id,
                            product.track_id,
                        )

                    counts[product.verdict] += 1
                    batch.inspected_products = len(summaries) + 1
                    batch.conforming_count = counts.get(Verdict.CONFORME.value, 0)
                    batch.non_conforming_count = counts.get(Verdict.NON_CONFORME.value, 0)
                    batch.verification_count = counts.get(Verdict.A_VERIFIER.value, 0)
                    db.commit()
                    summaries.append(summary)

                batch.status = BatchStatus.COMPLETED.value
                batch.completed_at = utcnow()
                batch.error_message = None
                db.commit()

                result = PipelineResult(
                    batch_id=batch_id,
                    status=batch.status,
                    total_frames=int(batch.total_frames),
                    processed_frames=int(batch.processed_frames),
                    duration_seconds=float(analysis.duration_seconds),
                    total_products=int(batch.total_products),
                    inspected_products=int(batch.inspected_products),
                    conforming_count=int(batch.conforming_count),
                    non_conforming_count=int(batch.non_conforming_count),
                    verification_count=int(batch.verification_count),
                    is_mock=bool(batch.is_mock),
                    annotated_video_path=batch.annotated_video_path,
                    products=summaries,
                )
                logger.info(
                    "Batch completed: id=%s products=%d conforme=%d non_conforme=%d "
                    "a_verifier=%d mock=%s",
                    batch_id,
                    result.inspected_products,
                    result.conforming_count,
                    result.non_conforming_count,
                    result.verification_count,
                    result.is_mock,
                )
                return result
            except Exception as exc:  # noqa: BLE001 - converted into typed error
                db.rollback()
                self._mark_failed(db, batch_id, exc)
                code, _message = self._describe_failure(exc)
                logger.exception("Batch %s processing failed (%s)", batch_id, code)
                raise InspectionPipelineError(
                    f"Batch {batch_id} failed ({code}).",
                    code=code,
                    batch_id=batch_id,
                ) from exc

    def _inspect_track(
        self, batch_id: int, track: FinalizedTrack, fps: float
    ) -> tuple[ProductInspection, ProductDecisionSummary]:
        """Decide one finalized bottle and build its database row + summary."""
        best = track.best_crop
        crop_abs: Path | None = None
        crop_rel: str | None = None
        if track.crop_path is not None:
            candidate = self._resolve_path(track.crop_path)
            if candidate.is_file():
                crop_abs = candidate
                crop_rel = self._store_path(candidate)

        frame_number = max(
            0, int(best.frame_number if best is not None else track.last_frame)
        )
        if best is not None:
            timestamp = max(0.0, float(best.timestamp_seconds))
        elif math.isfinite(fps) and fps > 0:
            timestamp = max(0.0, float(track.last_frame) / fps)
        else:
            timestamp = 0.0

        yolo_confidence = best.confidence if best is not None else track.last_confidence
        yolo_confidence = min(1.0, max(0.0, float(yolo_confidence)))
        sharpness = best.quality.sharpness if best is not None else None
        visibility = best.quality.visibility if best is not None else None

        gemini_error_code: str | None = None
        if best is None or crop_abs is None:
            reason = "no_acceptable_crop" if best is None else "crop_file_missing"
            decision = verifier_outcome(reason)
            defect_scores: dict[str, Any] = {}
            is_mock = False
            gemini_response: dict[str, Any] = {
                "skipped": True,
                "reason": reason,
                "mode": self._settings.gemini_effective_mode,
                "decision": decision.to_summary_dict(),
            }
        else:
            try:
                gemini_result = self._decision_service.analyze_crop(
                    crop_abs, track_id=track.track_id
                )
            except GeminiDecisionError as exc:
                gemini_error_code = exc.code
                decision = verifier_outcome(
                    f"gemini_error:{exc.code}", severity=Severity.LOW.value
                )
                defect_scores = {}
                is_mock = False
                gemini_response = {
                    "skipped": False,
                    "mode": self._settings.gemini_effective_mode,
                    "error": {
                        "code": exc.code,
                        "message": self._sanitize_message(exc.message),
                        "status_code": exc.status_code,
                        "attempts": exc.attempts,
                    },
                    "decision": decision.to_summary_dict(),
                }
            else:
                defect_scores = gemini_result.to_score_dict()
                decision = evaluate_decision(defect_scores, self._thresholds)
                is_mock = bool(gemini_result.is_mock)
                gemini_response = dict(gemini_result.raw)
                gemini_response["decision"] = decision.to_summary_dict()

        product = ProductInspection(
            batch_id=batch_id,
            track_id=int(track.track_id),
            frame_number=frame_number,
            timestamp_seconds=timestamp,
            crop_path=crop_rel,
            yolo_confidence=yolo_confidence,
            sharpness_score=float(sharpness) if sharpness is not None else None,
            visibility_score=float(visibility) if visibility is not None else None,
            verdict=decision.verdict,
            defect_scores=defect_scores,
            detected_defects=list(decision.detected_defects),
            severity=decision.severity,
            gemini_response=gemini_response,
            is_mock=is_mock,
        )
        summary = ProductDecisionSummary(
            track_id=int(track.track_id),
            frame_number=frame_number,
            timestamp_seconds=timestamp,
            verdict=decision.verdict,
            severity=decision.severity,
            detected_defects=tuple(decision.detected_defects),
            crop_path=crop_rel,
            yolo_confidence=yolo_confidence,
            is_mock=is_mock,
            reasons=tuple(decision.reasons),
            gemini_error_code=gemini_error_code,
        )
        return product, summary

    def _mark_failed(self, db: Session, batch_id: int, exc: Exception) -> None:
        """Best-effort FAILED transition; never hides the original exception."""
        try:
            batch = db.get(InspectionBatch, batch_id)
            if batch is None:
                return
            products = (
                db.query(ProductInspection)
                .filter(ProductInspection.batch_id == batch_id)
                .all()
            )
            counts: Counter[str] = Counter(product.verdict for product in products)
            batch.inspected_products = len(products)
            batch.conforming_count = counts.get(Verdict.CONFORME.value, 0)
            batch.non_conforming_count = counts.get(Verdict.NON_CONFORME.value, 0)
            batch.verification_count = counts.get(Verdict.A_VERIFIER.value, 0)
            batch.total_products = max(int(batch.total_products or 0), len(products))

            # Keep the CHECK (processed <= total OR total = 0) constraint valid.
            if int(batch.total_frames or 0) == 0 and int(batch.processed_frames or 0) > 0:
                batch.total_frames = int(batch.processed_frames)
            elif int(batch.processed_frames or 0) > int(batch.total_frames or 0):
                batch.processed_frames = int(batch.total_frames or 0)

            code, message = self._describe_failure(exc)
            batch.status = BatchStatus.FAILED.value
            batch.completed_at = utcnow()
            batch.error_message = f"{code}: {message}"[:MAX_ERROR_MESSAGE_CHARS]
            db.commit()
        except Exception:  # pragma: no cover - defensive
            db.rollback()
            logger.exception("Could not mark batch %s as FAILED", batch_id)

    # ----------------------------------------------------------------- helpers
    def _batch_output_paths(self, batch_id: int) -> tuple[Path, Path]:
        crop_dir = self._settings.crops_dir / f"batch_{batch_id:04d}"
        annotated_path = (
            self._settings.outputs_dir / f"batch_{batch_id:04d}" / "annotated.mp4"
        )
        return crop_dir, annotated_path

    def _store_path(self, path: Path) -> str:
        """Store a path relative to STORAGE_DIR when possible (POSIX form)."""
        resolved = Path(path)
        if not resolved.is_absolute():
            resolved = self._settings.storage_path / resolved
        resolved = resolved.resolve()
        try:
            return resolved.relative_to(self._settings.storage_path).as_posix()
        except ValueError:
            return resolved.as_posix()

    def _resolve_path(self, value: str | Path) -> Path:
        path = Path(value)
        return path if path.is_absolute() else self._settings.storage_path / path

    def _sanitize_message(self, message: Any) -> str:
        """Remove the API key (if present) and clamp stored error text."""
        text = str(message)
        key = self._settings.gemini_api_key
        if key and key.strip():
            text = text.replace(key.strip(), "***")
        text = " ".join(text.split())
        if len(text) > MAX_ERROR_DETAIL_CHARS:
            text = text[: MAX_ERROR_DETAIL_CHARS - 3] + "..."
        return text

    def _describe_failure(self, exc: Exception) -> tuple[str, str]:
        if isinstance(exc, (VideoAnalysisError, GeminiDecisionError)):
            return exc.code, self._sanitize_message(exc.message)
        return (
            "processing_failed",
            f"{type(exc).__name__} while processing the batch.",
        )
