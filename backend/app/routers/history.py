"""Inspection history endpoint (paginated list of batches)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from ..api_helpers import batch_to_summary
from ..database import get_db
from ..models import InspectionBatch
from ..schemas import BatchStatusLiteral, HistoryResponse

router = APIRouter(tags=["history"])


@router.get("/history", response_model=HistoryResponse, summary="Inspection history")
def list_history(
    page: int = Query(default=1, ge=1),
    limit: int = Query(default=20, ge=1, le=100),
    status: BatchStatusLiteral | None = Query(
        default=None, description="Optional status filter."
    ),
    db: Session = Depends(get_db),
) -> HistoryResponse:
    query = db.query(InspectionBatch)
    if status is not None:
        query = query.filter(InspectionBatch.status == status)
    total = query.count()
    rows = (
        query.order_by(InspectionBatch.created_at.desc(), InspectionBatch.id.desc())
        .offset((page - 1) * limit)
        .limit(limit)
        .all()
    )
    return HistoryResponse(
        items=[batch_to_summary(row) for row in rows],
        total=total,
        page=page,
        limit=limit,
    )
