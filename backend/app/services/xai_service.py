"""Internal Explainable AI (XAI) service.

This module records, for every newly inspected product, a deterministic and
auditable explanation trace:

image/frame + YOLO bottle bbox + crop
  -> per-criterion results (P(true), API confidence, thresholds)
  -> available scores (declared, non-calibrated)
  -> decision-engine rules and threshold snapshot
  -> final verdict + severity
  -> French textual justification

Scientific guardrails:

- YOLO/ByteTrack boxes locate the **bottle only**, never a defect. Evidence
  images are saved with an explicit note; no heatmap, Grad-CAM or segmentation
  is invented.
- Gemini only returns structured ``noul`` answers; no internal reasoning or
  defect coordinates are available and none are fabricated.
- Evidence capture is best-effort: an unreadable source video is recorded as
  unavailable without failing the inspection batch.
- API keys and server absolute paths are never stored in XAI payloads.
"""

from __future__ import annotations

import logging
import math
import re
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from sqlalchemy.orm import Session

from ..config import Settings, get_settings
from ..models import ProductExplanation, ProductInspection, utcnow
from .best_crop import CropCandidateSummary
from .decision_engine import DecisionThresholds
from .explanation_generator import (
    SCHEMA_VERSION,
    SCORE_INTERPRETATION,
    build_criteria_results,
    build_decision_reasons,
    generate_explanation,
    thresholds_to_snapshot,
)

logger = logging.getLogger(__name__)

EVIDENCE_JPEG_QUALITY = 95
ANNOTATED_BBOX_COLOR = (0, 200, 255)
ANNOTATED_LABEL = "FLACON (YOLO) - PAS UN DEFAUT"
BBOX_NOTE = "La boîte YOLO localise le flacon, pas le défaut."


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------
def _storage_relative(settings: Settings, path: Path) -> str:
    resolved = path.resolve()
    return resolved.relative_to(settings.storage_path.resolve()).as_posix()


def _resolve_storage_file(settings: Settings, stored_path: str | None) -> Path | None:
    if not stored_path:
        return None
    candidate = Path(stored_path)
    storage = settings.storage_path.resolve()
    if not candidate.is_absolute():
        candidate = storage / candidate
    try:
        resolved = candidate.resolve()
    except OSError:
        return None
    if not resolved.is_relative_to(storage) or not resolved.is_file():
        return None
    return resolved


def resolve_evidence_file(
    settings: Settings,
    *,
    kind: str,
    stored_path: str | None,
    batch_id: int,
    track_id: int,
) -> tuple[Path | None, str | None]:
    """Resolve one XAI evidence file with strict storage-layout validation.

    Only the exact expected file for ``(batch_id, track_id, kind)`` under
    ``evidence/batch_<id>/`` (or ``crops/batch_<id>/`` for ``crop``) may be
    served. Traversal attempts, paths pointing to another batch/product or
    arbitrary storage files are rejected. Returns ``(path, None)`` when the
    file exists and is non-empty, otherwise ``(None, reason)``.
    """
    if kind not in {"original", "annotated", "crop"}:
        return None, "invalid_evidence_kind"
    if not stored_path:
        return None, "no_stored_path"

    batch_segment = f"batch_{int(batch_id):04d}"
    track_segment = f"track_{int(track_id):04d}"
    if kind == "crop":
        expected = settings.crops_dir / batch_segment / f"{track_segment}.jpg"
    else:
        expected = settings.evidence_dir / batch_segment / f"{track_segment}_{kind}.jpg"
    try:
        expected_resolved = expected.resolve()
        candidate = Path(stored_path)
        if not candidate.is_absolute():
            candidate = settings.storage_path.resolve() / candidate
        resolved = candidate.resolve()
    except OSError:
        return None, "invalid_evidence_path"
    if resolved != expected_resolved:
        return None, "invalid_evidence_path"
    if not resolved.is_file():
        return None, "file_missing"
    try:
        if resolved.stat().st_size <= 0:
            return None, "file_empty"
    except OSError:
        return None, "file_missing"
    return resolved, None


def _decision_source(product: ProductInspection, raw: Mapping[str, Any]) -> str:
    if raw.get("skipped") or isinstance(raw.get("error"), Mapping) or not raw:
        return "fallback"
    if bool(product.is_mock) or raw.get("simulated") is True or raw.get("mock") is True:
        return "simulated"
    return "gemini"


def _attempts_from_raw(raw: Mapping[str, Any]) -> int:
    attempts = raw.get("attempts")
    if isinstance(attempts, int) and not isinstance(attempts, bool):
        return attempts
    error = raw.get("error")
    if isinstance(error, Mapping):
        attempts = error.get("attempts")
        if isinstance(attempts, int) and not isinstance(attempts, bool):
            return attempts
    return 0


def _sent_to_gemini_api(
    raw: Mapping[str, Any], *, crop_available: bool, skipped: bool
) -> bool:
    """True only when a live Gemini API call was actually attempted."""
    if not crop_available or skipped:
        return False
    if raw.get("simulated") is True or raw.get("mock") is True or raw.get("mode") == "mock":
        return False
    return _attempts_from_raw(raw) > 0


def _model_information(
    settings: Settings,
    product: ProductInspection,
    raw: Mapping[str, Any],
    *,
    decision_source: str,
) -> dict[str, Any]:
    is_mock = bool(product.is_mock)
    if is_mock:
        mode = raw.get("mode") or "mock"
        gemini_model = raw.get("model") or "mock"
    else:
        mode = raw.get("mode") or settings.gemini_effective_mode
        gemini_model = raw.get("model") or settings.gemini_model
    info: dict[str, Any] = {
        "decision_source": decision_source,
        "is_mock": is_mock,
        "mode": str(mode),
        "yolo_model": Path(settings.yolo_model_path).name,
        "yolo_tracker": Path(settings.yolo_tracker).name,
        "gemini_model": str(gemini_model),
        "gemini_api_version": raw.get("api_version"),
        "scores_calibrated": False,
        "gemini_internal_reasoning_available": False,
        "defect_localization_available": False,
        "roles": {
            "yolo": "Localise le flacon et permet de sélectionner le meilleur crop ; ne localise pas les défauts.",
            "decision_engine": "Applique les seuils configurés aux scores structurés pour produire le verdict.",
            "gemini": (
                "Répond à 7 questions noul sur le crop ; aucune localisation ni "
                "raisonnement interne n'est disponible."
            ),
        },
    }
    if raw.get("note"):
        info["simulation_note"] = str(raw["note"])
    if raw.get("mock_archetype"):
        info["mock_archetype"] = str(raw["mock_archetype"])
    return info


# ---------------------------------------------------------------------------
# Evidence capture (best-effort, never fails the pipeline)
# ---------------------------------------------------------------------------
def _write_jpeg(path: Path, image: np.ndarray) -> bool:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        ok, buffer = cv2.imencode(
            ".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), EVIDENCE_JPEG_QUALITY]
        )
        if not ok:
            return False
        temp_path = path.with_name(f"{path.name}.tmp")
        temp_path.write_bytes(buffer.tobytes())
        temp_path.replace(path)
        return True
    except (OSError, cv2.error):
        logger.warning("Could not write XAI evidence image %s", path.name)
        try:
            path.with_name(f"{path.name}.tmp").unlink(missing_ok=True)
        except OSError:
            pass
        return False


def _read_frame(
    source_video_path: str | Path | None, frame_number: int
) -> tuple[np.ndarray | None, str | None]:
    """Read one 0-based frame from the source video, with sequential fallback."""
    if source_video_path is None:
        return None, "source_video_not_found"
    source = Path(source_video_path)
    if not source.is_file():
        return None, "source_video_not_found"

    target = max(0, int(frame_number))
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        capture.release()
        return None, "source_video_unreadable"
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, float(target))
        ok, frame = capture.read()
        if not ok or frame is None or getattr(frame, "size", 0) == 0:
            # Some codecs do not support direct frame seeking: read sequentially.
            capture.release()
            capture = cv2.VideoCapture(str(source))
            if not capture.isOpened():
                return None, "source_video_unreadable"
            frame = None
            for index in range(target + 1):
                ok, candidate = capture.read()
                if not ok or candidate is None:
                    break
                if index == target:
                    frame = candidate
            if frame is None or getattr(frame, "size", 0) == 0:
                return None, "frame_unavailable"
        return frame, None
    finally:
        capture.release()


def _annotate_bottle_bbox(
    frame: np.ndarray, bbox: tuple[int, int, int, int]
) -> tuple[np.ndarray | None, str | None]:
    """Return a copy of the frame with the bottle bbox drawn (never a defect box)."""
    try:
        x1, y1, x2, y2 = (int(round(float(value))) for value in bbox)
    except (TypeError, ValueError):
        return None, "invalid_bbox"
    height, width = frame.shape[:2]
    x1 = max(0, min(width - 1, x1))
    x2 = max(0, min(width - 1, x2))
    y1 = max(0, min(height - 1, y1))
    y2 = max(0, min(height - 1, y2))
    if x2 <= x1 or y2 <= y1:
        return None, "invalid_bbox"

    annotated = frame.copy()
    cv2.rectangle(annotated, (x1, y1), (x2, y2), ANNOTATED_BBOX_COLOR, 2)
    (tw, th), baseline = cv2.getTextSize(ANNOTATED_LABEL, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    text_x = max(2, min(x1, width - tw - 6))
    text_y = y1 - 6 if y1 - th - 8 >= 0 else min(height - 4, y2 + th + 4)
    cv2.rectangle(
        annotated,
        (text_x - 2, text_y - th - 3),
        (text_x + tw + 2, text_y + baseline + 1),
        (25, 25, 25),
        -1,
    )
    cv2.putText(
        annotated,
        ANNOTATED_LABEL,
        (text_x, text_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return annotated, None


def _bbox_dict(bbox: tuple[int, int, int, int] | None) -> dict[str, int] | None:
    if bbox is None:
        return None
    return {
        "x1": int(bbox[0]),
        "y1": int(bbox[1]),
        "x2": int(bbox[2]),
        "y2": int(bbox[3]),
    }


def _capture_evidence_images(
    settings: Settings,
    *,
    batch_id: int,
    track_id: int,
    product: ProductInspection,
    source_video_path: str | Path | None,
    best_crop: CropCandidateSummary | None,
    raw: Mapping[str, Any],
    skipped: bool,
) -> dict[str, Any]:
    evidence_dir = settings.evidence_dir / f"batch_{batch_id:04d}"
    original_meta: dict[str, Any] = {
        "available": False,
        "path": None,
        "reason": None,
        "width": None,
        "height": None,
        "note": "Image originale extraite de la vidéo à la frame analysée.",
    }
    annotated_meta: dict[str, Any] = {
        "available": False,
        "path": None,
        "reason": None,
        "width": None,
        "height": None,
        "bbox": _bbox_dict(best_crop.bbox if best_crop is not None else None),
        "note": BBOX_NOTE,
    }

    frame, frame_reason = _read_frame(source_video_path, product.frame_number)
    if frame is None:
        original_meta["reason"] = frame_reason
        annotated_meta["reason"] = frame_reason
        if best_crop is None:
            annotated_meta["reason"] = "bbox_unavailable"
    else:
        frame_h, frame_w = frame.shape[:2]
        original_meta["width"] = int(frame_w)
        original_meta["height"] = int(frame_h)
        annotated_meta["width"] = int(frame_w)
        annotated_meta["height"] = int(frame_h)
        if best_crop is None:
            original_meta["note"] = (
                "Image extraite à la frame suivie ; aucun crop acceptable n'a été sélectionné."
            )

        original_path = evidence_dir / f"track_{track_id:04d}_original.jpg"
        if _write_jpeg(original_path, frame):
            original_meta["available"] = True
            original_meta["path"] = _storage_relative(settings, original_path)
        else:
            original_meta["reason"] = "image_write_failed"

        if best_crop is None:
            annotated_meta["reason"] = "bbox_unavailable"
        else:
            annotated_frame, annotate_reason = _annotate_bottle_bbox(frame, best_crop.bbox)
            if annotated_frame is None:
                annotated_meta["reason"] = annotate_reason
            else:
                annotated_path = evidence_dir / f"track_{track_id:04d}_annotated.jpg"
                if _write_jpeg(annotated_path, annotated_frame):
                    annotated_meta["available"] = True
                    annotated_meta["path"] = _storage_relative(settings, annotated_path)
                else:
                    annotated_meta["reason"] = "image_write_failed"

    crop_file = _resolve_storage_file(settings, product.crop_path)
    crop_available = crop_file is not None
    crop_reason: str | None = None
    if not crop_available:
        crop_reason = "no_acceptable_crop" if best_crop is None else "crop_file_missing"
    used_as_decision_input = crop_available and not skipped
    sent_to_gemini = _sent_to_gemini_api(raw, crop_available=crop_available, skipped=skipped)
    crop_meta: dict[str, Any] = {
        "available": crop_available,
        "path": product.crop_path if crop_available else None,
        "reason": crop_reason,
        "width": int(best_crop.width) if best_crop is not None else None,
        "height": int(best_crop.height) if best_crop is not None else None,
        "bbox": _bbox_dict(best_crop.bbox if best_crop is not None else None),
        "used_as_decision_input": used_as_decision_input,
        "sent_to_gemini_api": sent_to_gemini,
        "note": (
            "Crop sélectionné comme meilleure vue du flacon ; utilisé comme entrée de la décision."
            if used_as_decision_input
            else "Crop non utilisé comme entrée de décision."
        ),
    }
    return {
        "original": original_meta,
        "annotated": annotated_meta,
        "crop": crop_meta,
    }


def _quality_information(
    product: ProductInspection,
    *,
    best_crop: CropCandidateSummary | None,
    frame_width: int | None,
    frame_height: int | None,
    fps: float | None,
) -> dict[str, Any]:
    quality = best_crop.quality.to_dict() if best_crop is not None else None
    return {
        "available": best_crop is not None,
        "frame": {
            "frame_number": int(product.frame_number),
            "timestamp_seconds": round(float(product.timestamp_seconds), 4),
            "fps": round(float(fps), 4) if fps is not None and math.isfinite(fps) else None,
        },
        "frame_size": {
            "width": int(frame_width) if frame_width is not None else None,
            "height": int(frame_height) if frame_height is not None else None,
        },
        "yolo_confidence": round(float(product.yolo_confidence), 4),
        "sharpness_score": (
            round(float(product.sharpness_score), 4)
            if product.sharpness_score is not None
            else None
        ),
        "visibility_score": (
            round(float(product.visibility_score), 4)
            if product.visibility_score is not None
            else None
        ),
        "bbox": _bbox_dict(best_crop.bbox if best_crop is not None else None),
        "bbox_note": BBOX_NOTE,
        "crop_quality": quality,
        "reason": None if best_crop is not None else "no_acceptable_crop",
        "defect_localization_available": False,
    }


def build_decision_trace(
    *,
    product: ProductInspection,
    criteria: list[dict[str, Any]],
    evidence_images: Mapping[str, Any],
    decision_thresholds: Mapping[str, Any],
    decision_reasons: list[dict[str, Any]],
    explanation: str,
    decision_source: str,
    is_mock: bool,
) -> dict[str, Any]:
    """Build the ordered decision trace persisted alongside the explanation."""
    available_scores = sum(1 for item in criteria if item.get("available"))
    original = evidence_images.get("original", {})
    annotated = evidence_images.get("annotated", {})
    crop = evidence_images.get("crop", {})

    steps = [
        {
            "order": 1,
            "key": "image",
            "title": "Image analysée",
            "details": {
                "frame_number": int(product.frame_number),
                "timestamp_seconds": round(float(product.timestamp_seconds), 4),
                "original_available": bool(original.get("available")),
                "annotated_available": bool(annotated.get("available")),
                "crop_available": bool(crop.get("available")),
                "bbox_note": BBOX_NOTE,
            },
        },
        {
            "order": 2,
            "key": "criteria",
            "title": "Résultats des critères",
            "details": {
                "criteria": [
                    {
                        "key": item.get("key"),
                        "label": item.get("label"),
                        "result": item.get("result"),
                        "probability": item.get("probability"),
                        "confidence": item.get("confidence"),
                    }
                    for item in criteria
                ],
            },
        },
        {
            "order": 3,
            "key": "scores",
            "title": "Scores disponibles",
            "details": {
                "available_count": available_scores,
                "total_count": len(criteria),
                "calibrated": False,
                "interpretation": SCORE_INTERPRETATION,
            },
        },
        {
            "order": 4,
            "key": "decision_rules",
            "title": "Règles de décision",
            "details": {
                "thresholds": dict(decision_thresholds),
                "reasons": decision_reasons,
            },
        },
        {
            "order": 5,
            "key": "final_verdict",
            "title": "Verdict final",
            "details": {
                "verdict": product.verdict,
                "severity": product.severity,
                "detected_defects": [str(item) for item in (product.detected_defects or [])],
                "decision_source": decision_source,
                "is_mock": is_mock,
            },
        },
        {
            "order": 6,
            "key": "justification",
            "title": "Justification",
            "details": {
                "generated_from": "structured_results",
                "is_causal_proof": False,
                "llm_internal_reasoning_available": False,
                "defect_localization_available": False,
                "text": explanation,
            },
        },
    ]
    return {
        "schema_version": SCHEMA_VERSION,
        "steps": steps,
        "generated_from": "structured_inspection_results",
        "no_llm_generation": True,
    }


# ---------------------------------------------------------------------------
# Legacy read-only reconstruction (products created before XAI persistence)
# ---------------------------------------------------------------------------
LEGACY_EVIDENCE_REASON = "legacy_xai_not_recorded"
LEGACY_WARNING = (
    "Trace XAI reconstruite en lecture seule à partir des résultats stockés : "
    "aucune image de preuve originale/annotée ni aucun instantané de seuils "
    "n'avait été enregistré lors de l'inspection."
)

_LEGACY_CLARITY_RE = re.compile(
    r"P(?:\([^)]*\))?=([0-9]*\.?[0-9]+)\s*(?:>=|<)\s*([0-9]*\.?[0-9]+)"
)
_LEGACY_P_RE = re.compile(
    r"P=([0-9]*\.?[0-9]+)\s*(?:>=|<)\s*([0-9]*\.?[0-9]+)"
)
_LEGACY_MAX_RE = re.compile(
    r"max=([0-9]*\.?[0-9]+)\s*(?:>=|<)\s*([0-9]*\.?[0-9]+)"
)


def infer_legacy_thresholds(
    raw_reasons: Any, fallback: DecisionThresholds
) -> tuple[DecisionThresholds, bool]:
    """Infer decision-time thresholds from stored decision reason strings.

    Legacy rows did not persist a threshold snapshot. When every used threshold
    can be recovered from the reasons, they are reused; missing values fall back
    to the provided effective thresholds and ``complete`` is False so the API
    explicitly labels the reconstruction.
    """
    if isinstance(raw_reasons, str):
        items: Sequence[Any] = [raw_reasons]
    elif isinstance(raw_reasons, Sequence):
        items = raw_reasons
    else:
        items = []

    found: dict[str, float] = {}
    for value in items:
        raw = str(value).strip()
        if not raw:
            continue
        if ":" in raw:
            code, rest = (part.strip() for part in raw.split(":", 1))
        else:
            code, rest = raw, ""
        key: str | None = None
        match: re.Match[str] | None = None
        if code in {"clarity_insufficient", "clarity_acceptable"}:
            key = "clarity_insufficient"
            match = _LEGACY_CLARITY_RE.search(rest)
        elif code in {
            "defect_signal_not_confirmed_due_to_clarity",
            "defect_above_non_conforme",
        }:
            key = "defect_non_conforme"
            match = _LEGACY_P_RE.search(rest)
        elif code in {
            "additional_defect_above_verifier",
            "defect_requires_verification",
        }:
            key = "defect_verifier"
            match = _LEGACY_P_RE.search(rest)
        elif code == "all_defects_below_threshold":
            key = "defect_verifier"
            match = _LEGACY_MAX_RE.search(rest)
        if key is None or match is None:
            continue
        try:
            threshold = float(match.group(2))
        except (TypeError, ValueError):
            continue
        if (
            math.isfinite(threshold)
            and 0.0 <= threshold <= 1.0
            and key not in found
        ):
            found[key] = threshold

    complete = len(found) == 3
    defect_non_conforme = found.get(
        "defect_non_conforme", fallback.defect_non_conforme
    )
    defect_verifier = found.get("defect_verifier", fallback.defect_verifier)
    clarity_insufficient = found.get(
        "clarity_insufficient", fallback.clarity_insufficient
    )
    if defect_verifier > defect_non_conforme:
        return fallback, False
    return (
        DecisionThresholds(
            defect_non_conforme=defect_non_conforme,
            defect_verifier=defect_verifier,
            clarity_insufficient=clarity_insufficient,
        ),
        complete,
    )


def _capture_legacy_evidence_images(
    settings: Settings,
    *,
    product: ProductInspection,
    raw: Mapping[str, Any],
    skipped: bool,
) -> dict[str, Any]:
    """Build honest evidence metadata for legacy products (no file writes)."""
    original_meta: dict[str, Any] = {
        "available": False,
        "path": None,
        "reason": LEGACY_EVIDENCE_REASON,
        "width": None,
        "height": None,
        "note": (
            "Image originale non disponible : ce produit est antérieur à "
            "l'enregistrement des preuves XAI."
        ),
    }
    annotated_meta: dict[str, Any] = {
        "available": False,
        "path": None,
        "reason": LEGACY_EVIDENCE_REASON,
        "width": None,
        "height": None,
        "bbox": None,
        "note": BBOX_NOTE,
    }

    crop_available = False
    crop_reason: str | None = "no_acceptable_crop"
    if product.crop_path:
        resolved, resolve_reason = resolve_evidence_file(
            settings,
            kind="crop",
            stored_path=product.crop_path,
            batch_id=int(product.batch_id),
            track_id=int(product.track_id),
        )
        if resolved is not None:
            crop_available = True
            crop_reason = None
        else:
            crop_reason = resolve_reason or "file_missing"
    crop_meta: dict[str, Any] = {
        "available": crop_available,
        "path": product.crop_path if crop_available else None,
        "reason": crop_reason,
        "width": None,
        "height": None,
        "bbox": None,
        "used_as_decision_input": bool(crop_available and not skipped),
        "sent_to_gemini_api": _sent_to_gemini_api(
            raw, crop_available=crop_available, skipped=skipped
        ),
        "note": (
            "Crop du produit enregistré avant la trace XAI ; utilisé comme "
            "entrée de la décision."
            if crop_available
            else "Crop non disponible pour ce produit antérieur à la trace XAI."
        ),
    }
    return {
        "original": original_meta,
        "annotated": annotated_meta,
        "crop": crop_meta,
    }


def _legacy_quality_information(product: ProductInspection) -> dict[str, Any]:
    return {
        "available": False,
        "frame": {
            "frame_number": int(product.frame_number),
            "timestamp_seconds": round(float(product.timestamp_seconds), 4),
            "fps": None,
        },
        "frame_size": {"width": None, "height": None},
        "yolo_confidence": round(float(product.yolo_confidence), 4),
        "sharpness_score": (
            round(float(product.sharpness_score), 4)
            if product.sharpness_score is not None
            else None
        ),
        "visibility_score": (
            round(float(product.visibility_score), 4)
            if product.visibility_score is not None
            else None
        ),
        "bbox": None,
        "bbox_note": BBOX_NOTE,
        "crop_quality": None,
        "reason": "legacy_xai_not_persisted",
        "defect_localization_available": False,
    }


def build_legacy_xai_payload(
    product: ProductInspection,
    *,
    settings: Settings,
    fallback_thresholds: DecisionThresholds,
) -> dict[str, Any]:
    """Reconstruct a read-only XAI payload for products with no saved trace.

    No database row or file is written. Persisted scores/verdicts/reasons are
    restated deterministically; original and annotated visual evidence are
    reported unavailable rather than fabricated.
    """
    raw: dict[str, Any] = (
        dict(product.gemini_response)
        if isinstance(product.gemini_response, Mapping)
        else {}
    )
    decision = raw.get("decision") if isinstance(raw.get("decision"), Mapping) else {}
    skipped = bool(raw.get("skipped"))
    fallback_reason = (
        str(raw.get("reason")) if skipped and raw.get("reason") else None
    )
    error_obj = raw.get("error") if isinstance(raw.get("error"), Mapping) else None
    gemini_error_code = (
        str(error_obj.get("code")) if error_obj and error_obj.get("code") else None
    )

    raw_reasons = decision.get("reasons") if isinstance(decision, Mapping) else None
    decision_reasons = build_decision_reasons(raw_reasons)
    if not decision_reasons:
        if fallback_reason:
            decision_reasons = build_decision_reasons([fallback_reason])
        elif gemini_error_code:
            decision_reasons = build_decision_reasons(
                [f"gemini_error:{gemini_error_code}"]
            )

    thresholds, thresholds_complete = infer_legacy_thresholds(
        raw_reasons, fallback_thresholds
    )
    criteria = build_criteria_results(
        product.defect_scores,
        verdict=product.verdict,
        detected_defects=product.detected_defects or [],
        thresholds=thresholds,
        fallback_reason=fallback_reason,
        gemini_error_code=gemini_error_code,
    )
    thresholds_snapshot = thresholds_to_snapshot(thresholds)
    thresholds_snapshot["source"] = (
        "reconstructed_from_stored_reasons"
        if thresholds_complete
        else "reconstructed_from_stored_reasons_and_current_settings"
    )
    thresholds_snapshot["legacy_reconstruction"] = True

    decision_source = _decision_source(product, raw)
    is_mock = bool(product.is_mock)
    explanation = generate_explanation(
        verdict=product.verdict,
        severity=product.severity,
        criteria=criteria,
        decision_reasons=decision_reasons,
        is_mock=is_mock,
        decision_source=decision_source,
    )
    evidence_images = _capture_legacy_evidence_images(
        settings, product=product, raw=raw, skipped=skipped
    )
    quality_information = _legacy_quality_information(product)
    model_information = _model_information(
        settings, product, raw, decision_source=decision_source
    )
    decision_trace = build_decision_trace(
        product=product,
        criteria=criteria,
        evidence_images=evidence_images,
        decision_thresholds=thresholds_snapshot,
        decision_reasons=decision_reasons,
        explanation=explanation,
        decision_source=decision_source,
        is_mock=is_mock,
    )
    return {
        "explanation": explanation,
        "criteria_results": criteria,
        "evidence_images": evidence_images,
        "decision_reasons": decision_reasons,
        "decision_thresholds": thresholds_snapshot,
        "decision_trace": decision_trace,
        "quality_information": quality_information,
        "model_information": model_information,
        "schema_version": SCHEMA_VERSION,
        "xai_created_at": None,
        "persisted": False,
        "legacy": True,
        "warnings": [LEGACY_WARNING],
    }


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------
class XaiService:
    """Capture XAI evidence/trace and persist it for a new product inspection."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()

    @property
    def settings(self) -> Settings:
        return self._settings

    def cleanup_batch_evidence(self, batch_id: int) -> None:
        """Remove evidence images for a batch (used on reprocessing)."""
        shutil.rmtree(
            self._settings.evidence_dir / f"batch_{int(batch_id):04d}",
            ignore_errors=True,
        )

    def record_for_product(
        self,
        db: Session,
        product: ProductInspection,
        *,
        source_video_path: str | Path | None,
        frame_width: int | None,
        frame_height: int | None,
        fps: float | None,
        best_crop: CropCandidateSummary | None,
        thresholds: DecisionThresholds,
    ) -> ProductExplanation:
        """Build and add the ``ProductExplanation`` row for a flushed product."""
        if product.id is None:
            raise ValueError("Product must be flushed before recording XAI trace.")

        raw: dict[str, Any] = (
            dict(product.gemini_response)
            if isinstance(product.gemini_response, Mapping)
            else {}
        )
        decision = raw.get("decision") if isinstance(raw.get("decision"), Mapping) else {}
        skipped = bool(raw.get("skipped"))
        fallback_reason = (
            str(raw.get("reason")) if skipped and raw.get("reason") else None
        )
        error_obj = raw.get("error") if isinstance(raw.get("error"), Mapping) else None
        gemini_error_code = (
            str(error_obj.get("code")) if error_obj and error_obj.get("code") else None
        )

        criteria = build_criteria_results(
            product.defect_scores,
            verdict=product.verdict,
            detected_defects=product.detected_defects or [],
            thresholds=thresholds,
            fallback_reason=fallback_reason,
            gemini_error_code=gemini_error_code,
        )

        raw_reasons = decision.get("reasons") if isinstance(decision, Mapping) else None
        decision_reasons = build_decision_reasons(raw_reasons)
        if not decision_reasons:
            if fallback_reason:
                decision_reasons = build_decision_reasons([fallback_reason])
            elif gemini_error_code:
                decision_reasons = build_decision_reasons(
                    [f"gemini_error:{gemini_error_code}"]
                )

        thresholds_snapshot = thresholds_to_snapshot(thresholds)
        decision_source = _decision_source(product, raw)
        is_mock = bool(product.is_mock)

        explanation = generate_explanation(
            verdict=product.verdict,
            severity=product.severity,
            criteria=criteria,
            decision_reasons=decision_reasons,
            is_mock=is_mock,
            decision_source=decision_source,
        )
        evidence_images = _capture_evidence_images(
            self._settings,
            batch_id=int(product.batch_id),
            track_id=int(product.track_id),
            product=product,
            source_video_path=source_video_path,
            best_crop=best_crop,
            raw=raw,
            skipped=skipped,
        )
        quality_information = _quality_information(
            product,
            best_crop=best_crop,
            frame_width=frame_width,
            frame_height=frame_height,
            fps=fps,
        )
        model_information = _model_information(
            self._settings, product, raw, decision_source=decision_source
        )
        decision_trace = build_decision_trace(
            product=product,
            criteria=criteria,
            evidence_images=evidence_images,
            decision_thresholds=thresholds_snapshot,
            decision_reasons=decision_reasons,
            explanation=explanation,
            decision_source=decision_source,
            is_mock=is_mock,
        )

        row = ProductExplanation(
            product_id=int(product.id),
            explanation=explanation,
            criteria_results=criteria,
            evidence_images=evidence_images,
            decision_reasons=decision_reasons,
            decision_thresholds=thresholds_snapshot,
            decision_trace=decision_trace,
            quality_information=quality_information,
            model_information=model_information,
            xai_created_at=utcnow(),
            schema_version=SCHEMA_VERSION,
        )
        db.add(row)
        return row
