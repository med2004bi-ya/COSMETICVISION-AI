"""CSV / JSON report builders for one inspection batch (Phase 5).

Both builders work on already-serialised API models, so reports never contain
storage paths, raw Gemini payloads or secrets. Verdicts stay in their French
codes (``CONFORME``, ``NON_CONFORME``, ``A_VERIFIER``).
"""

from __future__ import annotations

import csv
import io
from datetime import datetime, timezone

from ..schemas import BatchSummary, ProductInspectionOut
from .questions import ALL_QUESTION_KEYS

CSV_BASE_COLUMNS: tuple[str, ...] = (
    "batch_id",
    "original_filename",
    "batch_status",
    "batch_is_mock",
    "track_id",
    "verdict",
    "severity",
    "is_mock",
    "decision_source",
    "gemini_error_code",
    "detected_defects",
    "decision_reasons",
    "frame_number",
    "timestamp_seconds",
    "yolo_confidence",
    "sharpness_score",
    "visibility_score",
)

CSV_SCORE_COLUMNS: tuple[str, ...] = tuple(
    column
    for key in ALL_QUESTION_KEYS
    for column in (f"{key}_probability", f"{key}_confidence")
)


def csv_columns() -> list[str]:
    return [*CSV_BASE_COLUMNS, *CSV_SCORE_COLUMNS]


def _csv_safe(value: object) -> object:
    """Neutralise spreadsheet formula injection for text cells."""
    if not isinstance(value, str):
        return value
    if value[:1] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + value
    return value


def _fmt(value: float | None) -> str:
    return "" if value is None else f"{value:.4f}"


def build_csv_report(
    batch: BatchSummary, products: list[ProductInspectionOut]
) -> str:
    """Return the CSV report text (UTF-8 with BOM for spreadsheet apps)."""
    output = io.StringIO()
    output.write("\ufeff")
    writer = csv.writer(output, lineterminator="\r\n")
    writer.writerow(csv_columns())

    for product in products:
        row: list[object] = [
            batch.id,
            _csv_safe(batch.original_filename),
            batch.status,
            batch.is_mock,
            product.track_id,
            product.verdict,
            product.severity,
            product.is_mock,
            product.decision_source,
            product.gemini_error_code or "",
            _csv_safe("; ".join(product.detected_defects)),
            _csv_safe(" | ".join(product.decision_reasons)),
            product.frame_number,
            _fmt(product.timestamp_seconds),
            _fmt(product.yolo_confidence),
            _fmt(product.sharpness_score),
            _fmt(product.visibility_score),
        ]
        for key in ALL_QUESTION_KEYS:
            score = product.defect_scores.get(key)
            row.append(_fmt(score.probability) if score else "")
            row.append(_fmt(score.confidence) if score else "")
        writer.writerow([_csv_safe(cell) for cell in row])
    return output.getvalue()


def build_json_report(
    batch: BatchSummary, products: list[ProductInspectionOut]
) -> dict:
    """Return a JSON-serialisable report payload."""
    generated_at = datetime.now(timezone.utc).isoformat()
    return {
        "generated_at": generated_at,
        "batch": batch.model_dump(mode="json"),
        "products": [product.model_dump(mode="json") for product in products],
    }
