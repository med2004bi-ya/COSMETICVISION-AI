"""Background inspection job manager (Phase 5).

The FastAPI upload endpoint registers a batch and submits its id here. One
worker thread processes batches sequentially (matching the CPU MVP and the
pipeline's own global lock), so YOLO weights stay loaded between batches and
the API never blocks on video analysis.
"""

from __future__ import annotations

import logging
import threading
from collections import Counter
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor

from sqlalchemy.orm import Session

from ..config import Settings
from ..database import SessionLocal
from ..models import (
    BatchStatus,
    InspectionBatch,
    ProductInspection,
    Verdict,
    utcnow,
)
from .inspection_pipeline import InspectionPipeline, InspectionPipelineError
from .settings_store import get_effective_settings

logger = logging.getLogger(__name__)

#: Maximum characters stored in a batch error message written from the API.
MAX_ERROR_MESSAGE_CHARS = 500


class CachedPipelineProvider:
    """Build an :class:`InspectionPipeline` from effective settings and reuse it.

    The pipeline is rebuilt only when the effective settings that affect it
    change (for example a runtime decision threshold), so loaded YOLO weights
    stay warm between batches.
    """

    def __init__(
        self,
        settings_provider: Callable[[], Settings] = get_effective_settings,
        pipeline_factory: Callable[[Settings], InspectionPipeline] = InspectionPipeline,
    ) -> None:
        self._settings_provider = settings_provider
        self._pipeline_factory = pipeline_factory
        self._lock = threading.Lock()
        self._key: tuple[object, ...] | None = None
        self._pipeline: InspectionPipeline | None = None

    @staticmethod
    def _cache_key(settings: Settings) -> tuple[object, ...]:
        return (
            str(settings.storage_path),
            settings.sqlalchemy_database_url,
            settings.gemini_effective_mode,
            settings.gemini_model,
            settings.defect_non_conforme_threshold,
            settings.defect_verifier_threshold,
            settings.clarity_insufficient_threshold,
            settings.inspection_zone_x_min,
            settings.inspection_zone_x_max,
            settings.yolo_model_path,
        )

    def get_pipeline(self) -> InspectionPipeline:
        settings = self._settings_provider()
        key = self._cache_key(settings)
        with self._lock:
            if self._pipeline is None or key != self._key:
                self._pipeline = self._pipeline_factory(settings)
                self._key = key
            return self._pipeline


def _repair_progress(batch: InspectionBatch) -> None:
    """Keep the DB check constraints valid when finalising counters."""
    if int(batch.total_frames or 0) == 0 and int(batch.processed_frames or 0) > 0:
        batch.total_frames = int(batch.processed_frames)
    elif int(batch.processed_frames or 0) > int(batch.total_frames or 0):
        batch.processed_frames = int(batch.total_frames or 0)


def mark_interrupted_batches(
    session_factory: Callable[[], Session] = SessionLocal,
) -> int:
    """Mark batches left ``PENDING``/``PROCESSING`` by a previous process as ``FAILED``.

    Called once at startup: the in-memory job queue does not survive a restart,
    so those batches can never finish on their own.
    """
    with session_factory() as db:
        batches = (
            db.query(InspectionBatch)
            .filter(
                InspectionBatch.status.in_(
                    [BatchStatus.PENDING.value, BatchStatus.PROCESSING.value]
                )
            )
            .all()
        )
        if not batches:
            return 0
        for batch in batches:
            products = (
                db.query(ProductInspection)
                .filter(ProductInspection.batch_id == batch.id)
                .all()
            )
            counts = Counter(product.verdict for product in products)
            batch.inspected_products = len(products)
            batch.conforming_count = counts.get(Verdict.CONFORME.value, 0)
            batch.non_conforming_count = counts.get(Verdict.NON_CONFORME.value, 0)
            batch.verification_count = counts.get(Verdict.A_VERIFIER.value, 0)
            batch.total_products = max(int(batch.total_products or 0), len(products))
            _repair_progress(batch)
            batch.status = BatchStatus.FAILED.value
            batch.error_message = (
                "interrupted: processing was interrupted by a server restart."
            )
            batch.completed_at = utcnow()
        db.commit()
        logger.warning("Marked %d interrupted batch(es) as FAILED.", len(batches))
        return len(batches)


def mark_batch_failed(
    batch_id: int,
    message: str,
    session_factory: Callable[[], Session] = SessionLocal,
) -> None:
    """Best-effort FAILED transition used when a batch cannot be queued."""
    try:
        with session_factory() as db:
            batch = db.get(InspectionBatch, batch_id)
            if batch is None:
                return
            batch.status = BatchStatus.FAILED.value
            batch.error_message = message[:MAX_ERROR_MESSAGE_CHARS]
            batch.completed_at = utcnow()
            db.commit()
    except Exception:  # pragma: no cover - defensive
        logger.exception("Could not mark batch %s as FAILED", batch_id)


class InspectionJobManager:
    """Queue and run inspection batches on a single background worker."""

    def __init__(
        self,
        pipeline_provider: CachedPipelineProvider | None = None,
        *,
        max_workers: int = 1,
    ) -> None:
        self._provider = pipeline_provider or CachedPipelineProvider()
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="inspection-job"
        )
        self._lock = threading.Lock()
        self._pending: dict[int, Future[None]] = {}
        self._shutdown = False

    def get_pipeline(self) -> InspectionPipeline:
        return self._provider.get_pipeline()

    def submit(self, batch_id: int) -> bool:
        """Queue ``batch_id``; returns False when it is already queued/running."""
        with self._lock:
            if self._shutdown:
                raise RuntimeError("Job manager is shut down.")
            if batch_id in self._pending:
                return False
            future = self._executor.submit(self._run, batch_id)
            self._pending[batch_id] = future
            return True

    def is_active(self, batch_id: int) -> bool:
        with self._lock:
            future = self._pending.get(batch_id)
            return future is not None and not future.done()

    def active_batch_ids(self) -> list[int]:
        with self._lock:
            return [
                batch_id
                for batch_id, future in self._pending.items()
                if not future.done()
            ]

    def wait(self, batch_id: int, timeout: float | None = None) -> bool:
        """Wait for a queued batch to finish (mainly for tests/shutdown)."""
        with self._lock:
            future = self._pending.get(batch_id)
        if future is None:
            return True
        try:
            future.result(timeout=timeout)
        except Exception:  # pragma: no cover - _run already logs errors
            logger.exception("Inspection job for batch %s failed.", batch_id)
        return future.done()

    def shutdown(self, *, wait: bool = False) -> None:
        with self._lock:
            self._shutdown = True
            self._executor.shutdown(wait=wait, cancel_futures=True)

    def _run(self, batch_id: int) -> None:
        try:
            pipeline = self._provider.get_pipeline()
            pipeline.process_batch(batch_id)
        except InspectionPipelineError as exc:
            logger.warning(
                "Batch %s finished with pipeline error (%s).", batch_id, exc.code
            )
        except Exception:
            logger.exception("Unexpected error while processing batch %s.", batch_id)
        finally:
            with self._lock:
                self._pending.pop(batch_id, None)


_DEFAULT_LOCK = threading.Lock()
_default_manager: InspectionJobManager | None = None


def get_job_manager() -> InspectionJobManager:
    """Return the process-wide job manager (created on first use)."""
    global _default_manager
    with _DEFAULT_LOCK:
        if _default_manager is None:
            _default_manager = InspectionJobManager()
        return _default_manager


def shutdown_job_manager(*, wait: bool = False) -> None:
    """Shut down and forget the process-wide job manager (used on app exit)."""
    global _default_manager
    with _DEFAULT_LOCK:
        manager, _default_manager = _default_manager, None
    if manager is not None:
        manager.shutdown(wait=wait)
