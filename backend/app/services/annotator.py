"""OpenCV frame annotation for the uploaded conveyor video.

Draws the inspection zone, current ByteTrack boxes (id, confidence, best crop
quality) and a small HUD. Purely visual: no verdicts exist at this stage, and
YOLO/ByteTrack boxes locate bottles only (never defects).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

# BGR colours
COLOR_ZONE_TINT = (255, 190, 40)
COLOR_ZONE_LINE = (255, 210, 70)
COLOR_ACTIVE = (80, 230, 80)
COLOR_FINALIZED = (255, 170, 60)
COLOR_TEXT = (255, 255, 255)
COLOR_TEXT_BG = (25, 25, 25)
FONT = cv2.FONT_HERSHEY_SIMPLEX


@dataclass(frozen=True)
class OverlayTrack:
    """One detection to draw on the current frame."""

    track_id: int
    bbox: tuple[int, int, int, int]  # clipped pixel box x1, y1, x2, y2
    confidence: float
    best_quality: float | None = None
    finalized: bool = False


def _clamp_text_position(x: int, y: int, text_size: tuple[int, int], width: int, height: int) -> tuple[int, int]:
    tw, th = text_size
    x = max(2, min(x, width - tw - 4))
    y = max(th + 4, min(y, height - 4))
    return x, y


def _draw_label(
    image: np.ndarray,
    text: str,
    x: int,
    y: int,
    color: tuple[int, int, int],
    scale: float = 0.45,
    thickness: int = 1,
) -> None:
    height, width = image.shape[:2]
    (tw, th), baseline = cv2.getTextSize(text, FONT, scale, thickness)
    x, y = _clamp_text_position(x, y, (tw, th + baseline), width, height)
    cv2.rectangle(image, (x - 2, y - th - 3), (x + tw + 2, y + baseline + 1), COLOR_TEXT_BG, -1)
    cv2.putText(image, text, (x, y), FONT, scale, color, thickness, cv2.LINE_AA)


def annotate_frame(
    frame_bgr: np.ndarray,
    *,
    zone_x_min_px: float,
    zone_x_max_px: float,
    tracks: Sequence[OverlayTrack],
    frame_number: int,
    total_frames: int | None,
    active_count: int,
    finalized_count: int,
) -> np.ndarray:
    """Return an annotated copy of ``frame_bgr``."""
    image = frame_bgr.copy()
    height, width = image.shape[:2]

    # Translucent inspection zone band + boundary lines.
    zx1 = int(round(max(0.0, min(float(width), zone_x_min_px))))
    zx2 = int(round(max(0.0, min(float(width), zone_x_max_px))))
    if zx2 > zx1:
        tinted = image.copy()
        cv2.rectangle(tinted, (zx1, 0), (zx2, height), COLOR_ZONE_TINT, -1)
        image = cv2.addWeighted(tinted, 0.12, image, 0.88, 0)
        cv2.line(image, (zx1, 0), (zx1, height), COLOR_ZONE_LINE, 2)
        cv2.line(image, (zx2, 0), (zx2, height), COLOR_ZONE_LINE, 2)
        zone_label = "INSPECTION ZONE"
        (tw, _), _ = cv2.getTextSize(zone_label, FONT, 0.5, 1)
        _draw_label(
            image,
            zone_label,
            (zx1 + zx2) // 2 - tw // 2,
            26,
            COLOR_ZONE_LINE,
            scale=0.5,
        )

    # Track boxes.
    for track in tracks:
        x1, y1, x2, y2 = track.bbox
        x1 = max(0, min(width - 1, x1))
        x2 = max(0, min(width - 1, x2))
        y1 = max(0, min(height - 1, y1))
        y2 = max(0, min(height - 1, y2))
        color = COLOR_FINALIZED if track.finalized else COLOR_ACTIVE
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        quality_text = "--" if track.best_quality is None else f"{track.best_quality:.2f}"
        label = f"#{track.track_id}  {track.confidence:.2f}  Q:{quality_text}"
        if track.finalized:
            label += "  DONE"
        _draw_label(image, label, x1, max(14, y1 - 6), color)

    # HUD.
    total_text = str(total_frames) if total_frames else "?"
    hud = (
        f"Frame {frame_number + 1}/{total_text}  |  active: {active_count}  "
        f"|  finalized: {finalized_count}"
    )
    _draw_label(image, hud, 8, 24, COLOR_TEXT, scale=0.5)
    return image
