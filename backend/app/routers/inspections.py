"""Inspection endpoints: upload, status, progress, results, outputs and reports.

The upload endpoint validates and stores the video, registers a batch and
queues it on the background worker; it returns HTTP 202 immediately. All
responses use API URLs (never storage paths) and never include secrets.
"""

from __future__ import annotations

import logging
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, Depends, File, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from sqlalchemy.orm import Session

from ..api_helpers import (
    batch_to_summary,
    product_to_out,
    progress_state,
    resolve_storage_file,
)
from ..config import Settings
from ..database import get_db
from ..dependencies import get_app_settings, get_job_manager_dependency
from ..errors import APIError
from ..models import BatchStatus, InspectionBatch, ProductInspection
from ..schemas import (
    BatchProgressResponse,
    BatchSummary,
    InspectionReportResponse,
    InspectionResultsResponse,
)
from ..services.job_manager import InspectionJobManager, mark_batch_failed
from ..services.reporting import build_csv_report, build_json_report

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/inspections", tags=["inspections"])

UPLOAD_CHUNK_SIZE = 1024 * 1024  # 1 MiB


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _sanitize_filename(raw: str | None) -> str:
    """Keep only the base name and printable characters of an uploaded name."""
    if not raw:
        return ""
    name = raw.replace("\\", "/").split("/")[-1].strip()
    name = "".join(ch for ch in name if ch.isprintable())
    if name in {"", ".", ".."}:
        return ""
    return name[:255]


def _get_batch_or_404(db: Session, batch_id: int) -> InspectionBatch:
    batch = db.get(InspectionBatch, batch_id)
    if batch is None:
        raise APIError(
            404, "batch_not_found", f"Inspection batch {batch_id} was not found."
        )
    return batch


def _require_completed(batch: InspectionBatch) -> None:
    if batch.status != BatchStatus.COMPLETED.value:
        raise APIError(
            409,
            "batch_not_completed",
            f"Batch {batch.id} is {batch.status}; this resource requires a COMPLETED batch.",
        )


def _products(db: Session, batch_id: int) -> list[ProductInspection]:
    return (
        db.query(ProductInspection)
        .filter(ProductInspection.batch_id == batch_id)
        .order_by(ProductInspection.id)
        .all()
    )


# ---------------------------------------------------------------------------
# Upload + queue
# ---------------------------------------------------------------------------
@router.post(
    "",
    response_model=BatchSummary,
    status_code=202,
    summary="Upload a conveyor video and queue inspection",
)
async def create_inspection(
    file: UploadFile = File(...),
    settings: Settings = Depends(get_app_settings),
    manager: InspectionJobManager = Depends(get_job_manager_dependency),
    db: Session = Depends(get_db),
) -> BatchSummary:
    filename = _sanitize_filename(file.filename)
    if not filename:
        raise APIError(400, "missing_filename", "The uploaded file has no filename.")
    extension = Path(filename).suffix.lower().lstrip(".")
    allowed = settings.allowed_video_extension_list
    if not extension or extension not in allowed:
        raise APIError(
            415,
            "unsupported_media_type",
            "Unsupported video format. Allowed extensions: "
            + ", ".join(f".{item}" for item in allowed)
            + ".",
        )

    settings.uploads_dir.mkdir(parents=True, exist_ok=True)
    destination = settings.uploads_dir / f"upload_{uuid4().hex}.{extension}"
    max_bytes = settings.max_upload_size_bytes
    total_bytes = 0
    batch_id: int | None = None
    try:
        with destination.open("wb") as output:
            while True:
                chunk = await file.read(UPLOAD_CHUNK_SIZE)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    raise APIError(
                        413,
                        "file_too_large",
                        f"Video exceeds the maximum upload size of {settings.max_upload_size_mb} MB.",
                    )
                output.write(chunk)
        if total_bytes == 0:
            raise APIError(400, "empty_file", "The uploaded file is empty.")

        pipeline = manager.get_pipeline()
        batch_id = pipeline.create_batch(destination, filename)
    except APIError:
        destination.unlink(missing_ok=True)
        raise
    except Exception:
        destination.unlink(missing_ok=True)
        logger.exception("Could not register uploaded video")
        raise APIError(
            500, "upload_failed", "The uploaded video could not be registered."
        )
    finally:
        await file.close()

    try:
        manager.submit(batch_id)
    except Exception:
        logger.exception("Could not queue batch %s", batch_id)
        mark_batch_failed(
            batch_id,
            "processing_unavailable: the inspection worker could not be started.",
        )
        raise APIError(
            503,
            "processing_unavailable",
            "The inspection worker is unavailable. Please retry later.",
        )

    db.expire_all()
    batch = _get_batch_or_404(db, batch_id)
    return batch_to_summary(batch)


# ---------------------------------------------------------------------------
# Status, progress, results
# ---------------------------------------------------------------------------
@router.get("/{batch_id}", response_model=BatchSummary, summary="Inspection batch status")
def get_inspection(batch_id: int, db: Session = Depends(get_db)) -> BatchSummary:
    batch = _get_batch_or_404(db, batch_id)
    return batch_to_summary(batch)


@router.get(
    "/{batch_id}/progress",
    response_model=BatchProgressResponse,
    summary="Inspection batch progress",
)
def get_inspection_progress(
    batch_id: int, db: Session = Depends(get_db)
) -> BatchProgressResponse:
    batch = _get_batch_or_404(db, batch_id)
    percent, stage = progress_state(batch)
    return BatchProgressResponse(
        batch_id=batch.id,
        status=batch.status,
        stage=stage,
        total_frames=int(batch.total_frames or 0),
        processed_frames=int(batch.processed_frames or 0),
        progress_percent=percent,
        total_products=int(batch.total_products or 0),
        inspected_products=int(batch.inspected_products or 0),
        is_mock=batch.is_mock,
        error_message=batch.error_message,
    )


@router.get(
    "/{batch_id}/results",
    response_model=InspectionResultsResponse,
    summary="Inspection batch results (available for any existing batch)",
)
def get_inspection_results(
    batch_id: int, db: Session = Depends(get_db)
) -> InspectionResultsResponse:
    batch = _get_batch_or_404(db, batch_id)
    products = [product_to_out(item) for item in _products(db, batch_id)]
    return InspectionResultsResponse(batch=batch_to_summary(batch), products=products)


# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------
@router.get(
    "/{batch_id}/video",
    response_class=FileResponse,
    summary="Annotated inspection video (COMPLETED batches only)",
)
def get_annotated_video(
    batch_id: int,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
) -> FileResponse:
    batch = _get_batch_or_404(db, batch_id)
    _require_completed(batch)
    path = resolve_storage_file(settings, batch.annotated_video_path)
    if path is None or not path.is_file() or path.stat().st_size <= 0:
        raise APIError(
            404, "video_not_available", "The annotated video is not available for this batch."
        )
    # The pipeline only publishes a validated H.264 / yuv420p MP4. Starlette's
    # FileResponse implements HTTP Range (206 / 416), which Chrome uses for
    # seeking; the explicit Accept-Ranges header makes that contract visible.
    return FileResponse(
        path,
        media_type="video/mp4",
        filename=f"batch_{batch_id:04d}_annotated.mp4",
        content_disposition_type="inline",
        headers={
            "X-Content-Type-Options": "nosniff",
            "Accept-Ranges": "bytes",
            "Cache-Control": "no-cache",
        },
    )


@router.get(
    "/{batch_id}/products/{track_id}/crop",
    response_class=FileResponse,
    summary="Best-crop image for one inspected product",
)
def get_product_crop(
    batch_id: int,
    track_id: int,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
) -> FileResponse:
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
    path = resolve_storage_file(settings, product.crop_path)
    if path is None:
        raise APIError(
            404,
            "crop_not_available",
            "No acceptable crop image is stored for this product.",
        )
    return FileResponse(
        path,
        media_type="image/jpeg",
        filename=f"batch_{batch_id:04d}_track_{track_id:04d}.jpg",
        content_disposition_type="inline",
        headers={"X-Content-Type-Options": "nosniff"},
    )


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------
@router.get(
    "/{batch_id}/report/csv",
    response_class=Response,
    summary="CSV inspection report (COMPLETED batches only)",
)
def get_csv_report(
    batch_id: int, db: Session = Depends(get_db)
) -> Response:
    batch = _get_batch_or_404(db, batch_id)
    _require_completed(batch)
    summary = batch_to_summary(batch)
    products = [product_to_out(item) for item in _products(db, batch_id)]
    content = build_csv_report(summary, products).encode("utf-8")
    filename = f"batch_{batch_id:04d}_report.csv"
    return Response(
        content=content,
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "X-Content-Type-Options": "nosniff",
        },
    )


@router.get(
    "/{batch_id}/report/json",
    response_model=InspectionReportResponse,
    summary="JSON inspection report (COMPLETED batches only)",
)
def get_json_report(
    batch_id: int, db: Session = Depends(get_db)
) -> JSONResponse:
    batch = _get_batch_or_404(db, batch_id)
    _require_completed(batch)
    summary = batch_to_summary(batch)
    products = [product_to_out(item) for item in _products(db, batch_id)]
    payload = build_json_report(summary, products)
    filename = f"batch_{batch_id:04d}_report.json"
    return JSONResponse(
        content=payload,
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "X-Content-Type-Options": "nosniff",
        },
    )
