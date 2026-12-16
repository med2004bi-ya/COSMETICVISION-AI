"""YOLOv8n bottle detector + ByteTrack tracker wrapper.

Model: pretrained ``yolov8n.pt`` (COCO class 39 = ``bottle`` only). YOLO is
used strictly to locate bottles and to provide ByteTrack identities; it does
not detect caps, labels, defects or damage.

Verified against Ultralytics 8.4.x:
``model.track(frame, persist=True, classes=[39], conf=..., tracker="bytetrack.yaml", verbose=False)``
returns ``results[0].boxes`` with ``.xyxy`` (float tensor), ``.conf`` (float
tensor) and ``.id`` (float tensor or ``None`` when nothing is tracked).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..config import Settings, get_settings

logger = logging.getLogger(__name__)

#: COCO class id of "bottle" in the pretrained YOLOv8n model.
BOTTLE_CLASS_ID = 39


class BottleTrackerError(Exception):
    """Raised when the YOLO model cannot be loaded or tracking fails."""


@dataclass(frozen=True)
class Detection:
    """One tracked bottle detection in a single frame."""

    track_id: int
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels
    confidence: float


def _to_list(values: Any) -> list[Any]:
    """Convert a torch tensor / numpy array / list into a plain Python list."""
    if values is None:
        return []
    if hasattr(values, "detach"):
        values = values.detach()
    if hasattr(values, "cpu"):
        values = values.cpu()
    if hasattr(values, "numpy"):
        values = values.numpy()
    if hasattr(values, "tolist"):
        return list(values.tolist())
    return list(values)


class YoloBottleTracker:
    """Lazy loader for YOLOv8n and frame-by-frame ByteTrack bottle tracking."""

    def __init__(self, settings: Settings | None = None, *, model: Any | None = None) -> None:
        self._settings = settings or get_settings()
        self._model = model
        self._prepared = model is not None

    @property
    def settings(self) -> Settings:
        return self._settings

    @property
    def model(self) -> Any:
        """Load the YOLO model on first use (weights must already exist)."""
        if self._model is None:
            self._load_model()
        return self._model

    def _load_model(self) -> None:
        weights = self._settings.yolo_model_file
        if not weights.is_file():
            raise BottleTrackerError(
                "YOLO weights not found at "
                f"'{self._settings.yolo_model_path}'. Download yolov8n.pt into the "
                "backend/ directory (see backend/.env.example)."
            )
        try:
            from ultralytics import YOLO

            self._model = YOLO(str(weights))
        except Exception as exc:  # noqa: BLE001 - surface as a typed error
            logger.exception("Failed to load YOLO model from %s", weights)
            raise BottleTrackerError(f"Failed to load YOLO model: {exc}") from exc
        self._prepared = True
        logger.info(
            "YOLO model loaded: %s (class %d = bottle)",
            self._settings.yolo_model_path,
            BOTTLE_CLASS_ID,
        )

    # ---------------------------------------------------------------- state
    def reset(self) -> None:
        """Clear ByteTrack state so track ids restart for the next video."""
        predictor = getattr(self._model, "predictor", None)
        trackers = getattr(predictor, "trackers", None) or []
        for tracker in trackers:
            reset = getattr(tracker, "reset", None)
            if callable(reset):
                reset()

    # -------------------------------------------------------------- tracking
    def track_frame(self, frame_bgr: np.ndarray) -> list[Detection]:
        """Run detection + ByteTrack on one BGR frame and return detections."""
        if not isinstance(frame_bgr, np.ndarray) or frame_bgr.size == 0 or frame_bgr.ndim != 3:
            raise BottleTrackerError("track_frame expects a non-empty BGR image array.")
        try:
            results = self.model.track(
                frame_bgr,
                persist=True,
                classes=[BOTTLE_CLASS_ID],
                conf=float(self._settings.yolo_confidence),
                tracker=self._settings.yolo_tracker,
                verbose=False,
            )
        except BottleTrackerError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise BottleTrackerError(f"YOLO tracking failed on frame: {exc}") from exc

        if not results:
            return []
        result = results[0]
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []

        track_ids = _to_list(getattr(boxes, "id", None))
        if not track_ids:
            # Detections without ByteTrack ids cannot be attributed to a bottle.
            return []

        xyxy = _to_list(getattr(boxes, "xyxy", None))
        confidences = _to_list(getattr(boxes, "conf", None))
        classes = _to_list(getattr(boxes, "cls", None))

        detections: list[Detection] = []
        for index, raw_id in enumerate(track_ids):
            if index >= len(xyxy) or index >= len(confidences):
                break
            if classes and int(round(float(classes[index]))) != BOTTLE_CLASS_ID:
                continue
            try:
                track_id = int(round(float(raw_id)))
                box = tuple(float(v) for v in xyxy[index][:4])
                confidence = float(confidences[index])
            except (TypeError, ValueError):
                continue
            if len(box) != 4 or not all(np.isfinite(v) for v in box):
                continue
            if not np.isfinite(confidence):
                continue
            detections.append(
                Detection(
                    track_id=track_id,
                    bbox=(box[0], box[1], box[2], box[3]),
                    confidence=min(1.0, max(0.0, confidence)),
                )
            )

        detections.sort(key=lambda d: d.track_id)
        return detections
