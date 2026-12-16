"""Best-crop scoring and selection for tracked bottles.

YOLO locates bottles only; it does not detect defects. For each tracked bottle
we keep a small set of the highest-quality candidate crops seen so far and
select the best *acceptable* one when the track is finalized.

Quality score (weighted, all components normalised to [0, 1]):

- sharpness        (weight 0.45): variance of the Laplacian on the grayscale
                                   crop, divided by ``sharpness_reference``
- area             (weight 0.20): bbox area relative to frame area, divided by
                                   ``area_reference``
- visibility       (weight 0.15): fraction of the bbox that lies inside frame
- edge_distance    (weight 0.10): distance from bbox centre to the nearest
                                   frame border, normalised by half the
                                   shorter frame dimension
- detection_conf   (weight 0.10): YOLO confidence of the detection

Hard acceptance gates (a crop below any of them is never selected):

- crop width >= ``min_crop_width`` and height >= ``min_crop_height``
- Laplacian variance >= ``min_crop_sharpness``
- bbox visibility >= ``MIN_ACCEPTABLE_VISIBILITY`` (bottle not cut by frame edge)
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from ..config import Settings, get_settings

#: Maximum number of candidate crops kept in memory per tracked bottle.
MAX_RETAINED_CANDIDATES = 5

#: Component weights (must sum to 1.0).
WEIGHT_SHARPNESS = 0.45
WEIGHT_AREA = 0.20
WEIGHT_VISIBILITY = 0.15
WEIGHT_EDGE_DISTANCE = 0.10
WEIGHT_DETECTION_CONFIDENCE = 0.10

#: Normalisation references (initial engineering values).
DEFAULT_SHARPNESS_REFERENCE = 400.0
DEFAULT_AREA_REFERENCE = 0.08

#: A partially cut bottle is not an acceptable "clearest view" crop.
MIN_ACCEPTABLE_VISIBILITY = 0.98


def _clamp01(value: float) -> float:
    if not math.isfinite(value):
        return 0.0
    return min(1.0, max(0.0, float(value)))


@dataclass(frozen=True)
class CropQuality:
    """Quality assessment of one candidate crop."""

    sharpness: float
    sharpness_score: float
    area_ratio: float
    area_score: float
    visibility: float
    edge_distance: float
    detection_confidence: float
    resolution_score: float
    quality_score: float
    acceptable: bool
    rejection_reasons: tuple[str, ...]
    width: int
    height: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "sharpness": round(self.sharpness, 3),
            "sharpness_score": round(self.sharpness_score, 4),
            "area_ratio": round(self.area_ratio, 6),
            "area_score": round(self.area_score, 4),
            "visibility": round(self.visibility, 4),
            "edge_distance": round(self.edge_distance, 4),
            "detection_confidence": round(self.detection_confidence, 4),
            "resolution_score": round(self.resolution_score, 4),
            "quality_score": round(self.quality_score, 4),
            "acceptable": self.acceptable,
            "rejection_reasons": list(self.rejection_reasons),
            "width": self.width,
            "height": self.height,
        }


@dataclass
class CropCandidate:
    """One evaluated candidate crop (image + metadata)."""

    track_id: int
    frame_number: int
    timestamp_seconds: float
    bbox: tuple[int, int, int, int]
    confidence: float
    crop: np.ndarray
    quality: CropQuality

    def summary(self) -> "CropCandidateSummary":
        """Metadata-only view (no image array) for results and storage."""
        return CropCandidateSummary(
            track_id=self.track_id,
            frame_number=self.frame_number,
            timestamp_seconds=self.timestamp_seconds,
            bbox=self.bbox,
            confidence=self.confidence,
            width=self.quality.width,
            height=self.quality.height,
            quality=self.quality,
        )


@dataclass(frozen=True)
class CropCandidateSummary:
    """Metadata for a selected crop, safe to keep after the image is saved."""

    track_id: int
    frame_number: int
    timestamp_seconds: float
    bbox: tuple[int, int, int, int]
    confidence: float
    width: int
    height: int
    quality: CropQuality


class BestCropSelector:
    """Score candidate crops and pick the best acceptable one."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        min_width: int | None = None,
        min_height: int | None = None,
        min_sharpness: float | None = None,
        sharpness_reference: float = DEFAULT_SHARPNESS_REFERENCE,
        area_reference: float = DEFAULT_AREA_REFERENCE,
    ) -> None:
        resolved = settings or get_settings()
        self.min_width = int(resolved.min_crop_width if min_width is None else min_width)
        self.min_height = int(resolved.min_crop_height if min_height is None else min_height)
        self.min_sharpness = float(
            resolved.min_crop_sharpness if min_sharpness is None else min_sharpness
        )
        if self.min_width <= 0 or self.min_height <= 0:
            raise ValueError("min_width and min_height must be positive")
        if self.min_sharpness < 0:
            raise ValueError("min_sharpness must be >= 0")
        if sharpness_reference <= 0 or area_reference <= 0:
            raise ValueError("normalisation references must be > 0")
        self.sharpness_reference = float(sharpness_reference)
        self.area_reference = float(area_reference)

    # --------------------------------------------------------------- metrics
    def assess(
        self,
        crop: np.ndarray,
        *,
        bbox: tuple[float, float, float, float],
        frame_width: int,
        frame_height: int,
        detection_confidence: float,
    ) -> CropQuality:
        """Compute quality metrics for a crop of ``bbox`` inside the frame."""
        x1, y1, x2, y2 = (float(v) for v in bbox)
        frame_w = max(1, int(frame_width))
        frame_h = max(1, int(frame_height))

        raw_w = max(0.0, x2 - x1)
        raw_h = max(0.0, y2 - y1)
        raw_area = raw_w * raw_h
        inter_w = max(0.0, min(x2, float(frame_w)) - max(x1, 0.0))
        inter_h = max(0.0, min(y2, float(frame_h)) - max(y1, 0.0))
        inter_area = inter_w * inter_h
        visibility = _clamp01(inter_area / raw_area) if raw_area > 0 else 0.0

        if crop is not None and getattr(crop, "size", 0) > 0 and crop.ndim in (2, 3):
            height = int(crop.shape[0])
            width = int(crop.shape[1])
        else:
            height = 0
            width = 0

        # Sharpness: variance of the Laplacian on the grayscale crop.
        sharpness = 0.0
        if width > 0 and height > 0:
            if crop.ndim == 2:
                gray = crop
            else:
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            if gray.size > 0:
                sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
                if not math.isfinite(sharpness) or sharpness < 0:
                    sharpness = 0.0

        area_ratio = (float(width) * float(height)) / float(frame_w * frame_h)

        # Distance from bbox centre to the nearest frame border.
        cx = _clamp01(((x1 + x2) / 2.0) / frame_w) * frame_w
        cy = _clamp01(((y1 + y2) / 2.0) / frame_h) * frame_h
        nearest_border = min(cx, frame_w - cx, cy, frame_h - cy)
        edge_distance = _clamp01(nearest_border / (min(frame_w, frame_h) / 2.0))

        confidence = _clamp01(detection_confidence)

        sharpness_score = _clamp01(sharpness / self.sharpness_reference)
        area_score = _clamp01(area_ratio / self.area_reference)
        resolution_score = 0.0
        if width > 0 and height > 0:
            resolution_score = _clamp01(
                min(width / self.min_width, height / self.min_height)
            )

        quality_score = (
            WEIGHT_SHARPNESS * sharpness_score
            + WEIGHT_AREA * area_score
            + WEIGHT_VISIBILITY * visibility
            + WEIGHT_EDGE_DISTANCE * edge_distance
            + WEIGHT_DETECTION_CONFIDENCE * confidence
        )
        quality_score = _clamp01(quality_score)

        reasons: list[str] = []
        if width <= 0 or height <= 0 or raw_area <= 0:
            reasons.append("degenerate_bbox")
        else:
            if width < self.min_width:
                reasons.append("crop_below_min_width")
            if height < self.min_height:
                reasons.append("crop_below_min_height")
        if sharpness < self.min_sharpness:
            reasons.append("crop_too_blurry")
        if visibility < MIN_ACCEPTABLE_VISIBILITY:
            reasons.append("insufficient_visibility")

        return CropQuality(
            sharpness=sharpness,
            sharpness_score=sharpness_score,
            area_ratio=area_ratio,
            area_score=area_score,
            visibility=visibility,
            edge_distance=edge_distance,
            detection_confidence=confidence,
            resolution_score=resolution_score,
            quality_score=quality_score,
            acceptable=not reasons,
            rejection_reasons=tuple(reasons),
            width=width,
            height=height,
        )

    # ------------------------------------------------------------- selection
    @staticmethod
    def select_best(candidates: Sequence[CropCandidate]) -> CropCandidate | None:
        """Return the highest-scoring acceptable candidate (earliest on ties)."""
        acceptable = [c for c in candidates if c.quality.acceptable]
        if not acceptable:
            return None
        best = acceptable[0]
        for candidate in acceptable[1:]:
            if candidate.quality.quality_score > best.quality.quality_score:
                best = candidate
        return best
