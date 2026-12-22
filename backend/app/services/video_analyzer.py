"""Video analysis pipeline (Phase 3): YOLOv8n + ByteTrack + best crop + annotation.

This stage is purely computer vision. It does NOT call Gemini and does not make
any conformity decision: it detects/tracks bottles, selects the best acceptable
crop per unique tracked bottle and writes an annotated copy of the video.

A tracked bottle is finalized exactly once, when the first of these happens:

1. ``inspection_zone_passed`` - its centre has visited the central inspection
   zone (``INSPECTION_ZONE_X_MIN``..``_MAX`` of frame width) and then left it.
2. ``missing_frames`` - it has not been detected for ``MAX_MISSING_FRAMES``
   consecutive frames (last seen frame counts as present).
3. ``video_end`` - the video ends while the track is still active.

Finalized tracks are never updated again even if ByteTrack re-emits their id.
"""

from __future__ import annotations

import logging
import math
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..config import Settings, get_settings
from .annotator import OverlayTrack, annotate_frame
from .best_crop import (
    MAX_RETAINED_CANDIDATES,
    BestCropSelector,
    CropCandidate,
    CropCandidateSummary,
)
from .bottle_tracker import Detection, YoloBottleTracker
from .video_transcoder import FFmpegError, find_ffmpeg, transcode_to_h264

logger = logging.getLogger(__name__)

# Finalization reasons
FINALIZATION_INSPECTION_ZONE = "inspection_zone_passed"
FINALIZATION_MISSING_FRAMES = "missing_frames"
FINALIZATION_VIDEO_END = "video_end"

#: FourCC used by OpenCV for the temporary intermediate file. ``mp4v`` is not
#: decoded by Chrome/Edge/Firefox; FFmpeg converts it to H.264 MP4 (see
#: ``video_transcoder.py``) before the annotated video is published.
ANNOTATED_VIDEO_FOURCC = "mp4v"

#: Codec of the final annotated MP4 served to the browser.
ANNOTATED_VIDEO_CODEC = "h264"


def intermediate_annotated_path(final_path: Path) -> Path:
    """Path of the temporary OpenCV output next to the final annotated video."""
    return final_path.with_name(f"{final_path.stem}.raw{final_path.suffix or '.mp4'}")

#: JPEG quality for saved best-crop images.
CROP_JPEG_QUALITY = 95

ProgressCallback = Callable[[int, "int | None"], None]


class VideoAnalysisError(Exception):
    """Typed error raised by the video analysis pipeline."""

    def __init__(self, message: str, *, code: str = "video_error") -> None:
        super().__init__(message)
        self.message = message
        self.code = code


@dataclass(frozen=True)
class FinalizedTrack:
    """Summary of one unique tracked bottle and its selected best crop."""

    track_id: int
    finalization_reason: str
    first_frame: int
    last_frame: int
    frames_seen: int
    candidates_evaluated: int
    best_crop: CropCandidateSummary | None
    crop_path: Path | None
    #: YOLO confidence of the last detection of this track (used when no
    #: acceptable crop exists and the product must fall back to A_VERIFIER).
    last_confidence: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_id": self.track_id,
            "finalization_reason": self.finalization_reason,
            "first_frame": self.first_frame,
            "last_frame": self.last_frame,
            "frames_seen": self.frames_seen,
            "candidates_evaluated": self.candidates_evaluated,
            "last_confidence": round(self.last_confidence, 4),
            "crop_path": str(self.crop_path) if self.crop_path else None,
            "best_crop": (
                {
                    "frame_number": self.best_crop.frame_number,
                    "timestamp_seconds": round(self.best_crop.timestamp_seconds, 4),
                    "bbox": list(self.best_crop.bbox),
                    "confidence": round(self.best_crop.confidence, 4),
                    "width": self.best_crop.width,
                    "height": self.best_crop.height,
                    "quality": self.best_crop.quality.to_dict(),
                }
                if self.best_crop is not None
                else None
            ),
        }


@dataclass(frozen=True)
class VideoAnalysisResult:
    """Outcome of analyzing one video."""

    video_path: Path
    annotated_video_path: Path | None
    fps: float
    width: int
    height: int
    total_frames: int | None
    processed_frames: int
    duration_seconds: float
    detections_total: int
    unique_tracks: int
    finalized_tracks: list[FinalizedTrack]
    finalization_counts: dict[str, int]
    tracks_without_acceptable_crop: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "video_path": str(self.video_path),
            "annotated_video_path": (
                str(self.annotated_video_path) if self.annotated_video_path else None
            ),
            "fps": self.fps,
            "width": self.width,
            "height": self.height,
            "total_frames": self.total_frames,
            "processed_frames": self.processed_frames,
            "duration_seconds": round(self.duration_seconds, 3),
            "detections_total": self.detections_total,
            "unique_tracks": self.unique_tracks,
            "finalization_counts": dict(self.finalization_counts),
            "tracks_without_acceptable_crop": self.tracks_without_acceptable_crop,
            "finalized_tracks": [track.to_dict() for track in self.finalized_tracks],
        }


@dataclass
class _TrackState:
    track_id: int
    first_frame: int
    last_frame: int
    frames_seen: int = 0
    candidates_evaluated: int = 0
    zone_visited: bool = False
    prev_cx: float | None = None
    last_confidence: float = 0.0
    candidates: list[CropCandidate] = field(default_factory=list)
    best_quality_score: float | None = None

    def add_candidate(self, candidate: CropCandidate) -> None:
        """Keep only the best MAX_RETAINED_CANDIDATES acceptable crops."""
        if not candidate.quality.acceptable:
            return
        self.candidates.append(candidate)
        self.candidates.sort(key=lambda c: (-c.quality.quality_score, c.frame_number))
        del self.candidates[MAX_RETAINED_CANDIDATES:]
        if self.candidates:
            self.best_quality_score = self.candidates[0].quality.quality_score


class _AnnotatedVideoWriter:
    """Thin wrapper around cv2.VideoWriter with clear open-failure errors."""

    def __init__(self, path: Path, *, fps: float, width: int, height: int) -> None:
        self.path = path
        self._writer: Any = cv2.VideoWriter(
            str(path),
            cv2.VideoWriter_fourcc(*ANNOTATED_VIDEO_FOURCC),
            float(fps),
            (int(width), int(height)),
        )
        if not self._writer.isOpened():
            self._writer.release()
            raise VideoAnalysisError(
                f"Could not open annotated video writer for '{path.name}' "
                f"(codec '{ANNOTATED_VIDEO_FOURCC}').",
                code="annotated_writer_failed",
            )

    def write(self, frame_bgr: np.ndarray) -> None:
        self._writer.write(frame_bgr)

    def release(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None


class VideoAnalyzer:
    """Run the Phase 3 CV pipeline on one video file."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        tracker: Any | None = None,
        selector: BestCropSelector | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._tracker = tracker if tracker is not None else YoloBottleTracker(self._settings)
        self._selector = selector or BestCropSelector(self._settings)

    @property
    def settings(self) -> Settings:
        return self._settings

    # ---------------------------------------------------------------- public
    def analyze_video(
        self,
        video_path: str | Path,
        *,
        annotated_output_path: str | Path | None = None,
        crop_output_dir: str | Path | None = None,
        progress_callback: ProgressCallback | None = None,
    ) -> VideoAnalysisResult:
        """Analyze ``video_path`` and return finalized tracks + best crops.

        - ``annotated_output_path``: when given, an annotated H.264 MP4 is
          written (OpenCV writes a temporary mp4v file, then FFmpeg converts it
          to H.264 / yuv420p / +faststart). If FFmpeg is unavailable or the
          conversion fails, a ``VideoAnalysisError`` is raised and no final
          video is published.
        - ``crop_output_dir``: when given, each finalized bottle's best crop is
          saved as ``track_<id>.jpg`` (tracks without acceptable crop -> None).
        - ``progress_callback(processed_frames, total_frames)``: called after
          each frame (``total_frames`` may be None when unknown).
        """
        source = Path(video_path)
        if not source.is_file():
            raise VideoAnalysisError(
                f"Video file not found: '{source.name}'.", code="video_not_found"
            )
        source = source.resolve()

        annotated_path: Path | None = None
        intermediate_path: Path | None = None
        if annotated_output_path is not None:
            annotated_path = Path(annotated_output_path)
            if not annotated_path.is_absolute():
                annotated_path = annotated_path.resolve()
            annotated_path.parent.mkdir(parents=True, exist_ok=True)
            intermediate_path = intermediate_annotated_path(annotated_path)
            # Remove a stale intermediate left by a crashed previous run.
            intermediate_path.unlink(missing_ok=True)

        crops_dir: Path | None = None
        if crop_output_dir is not None:
            crops_dir = Path(crop_output_dir)
            if not crops_dir.is_absolute():
                crops_dir = crops_dir.resolve()
            crops_dir.mkdir(parents=True, exist_ok=True)

        capture = cv2.VideoCapture(str(source))
        if not capture.isOpened():
            capture.release()
            raise VideoAnalysisError(
                f"Could not open video file '{source.name}' (unsupported or corrupt).",
                code="video_unreadable",
            )

        writer: _AnnotatedVideoWriter | None = None
        completed = False
        try:
            fps_raw = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
            fps = fps_raw if math.isfinite(fps_raw) and 0.0 < fps_raw <= 1000.0 else 25.0
            reported_raw = float(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
            total_frames: int | None = (
                int(round(reported_raw)) if math.isfinite(reported_raw) and reported_raw > 0 else None
            )

            ok, frame = capture.read()
            if not ok or frame is None or getattr(frame, "size", 0) == 0:
                raise VideoAnalysisError(
                    "The video contains no decodable frames.", code="empty_video"
                )
            height, width = frame.shape[:2]

            if annotated_path is not None and intermediate_path is not None:
                writer = _AnnotatedVideoWriter(
                    intermediate_path, fps=fps, width=width, height=height
                )

            # Start every video with a clean ByteTrack state.
            reset = getattr(self._tracker, "reset", None)
            if callable(reset):
                reset()

            zone_min_px = self._settings.inspection_zone_x_min * width
            zone_max_px = self._settings.inspection_zone_x_max * width
            max_missing = self._settings.max_missing_frames

            active: dict[int, _TrackState] = {}
            completed: set[int] = set()
            finalized: list[FinalizedTrack] = []
            detections_total = 0
            frame_number = 0

            while ok and frame is not None:
                timestamp = frame_number / fps
                if frame.shape[0] != height or frame.shape[1] != width:
                    # Defensive: video streams should not change dimensions.
                    frame = cv2.resize(frame, (width, height))

                detections: list[Detection] = self._tracker.track_frame(frame)
                detections_total += len(detections)
                overlay_tracks: list[OverlayTrack] = []

                for detection in detections:
                    track_id = detection.track_id
                    if track_id in completed:
                        # A finalized bottle id is never updated or counted twice.
                        continue

                    state = active.get(track_id)
                    if state is None:
                        state = _TrackState(
                            track_id=track_id,
                            first_frame=frame_number,
                            last_frame=frame_number,
                        )
                        active[track_id] = state

                    state.last_frame = frame_number
                    state.frames_seen += 1
                    state.last_confidence = detection.confidence

                    # Integer, frame-clamped crop box.
                    x1, y1, x2, y2 = detection.bbox
                    ix1 = max(0, min(width, int(round(x1))))
                    iy1 = max(0, min(height, int(round(y1))))
                    ix2 = max(0, min(width, int(round(x2))))
                    iy2 = max(0, min(height, int(round(y2))))
                    if ix2 > ix1 and iy2 > iy1:
                        crop_view = frame[iy1:iy2, ix1:ix2]
                    else:
                        crop_view = np.empty((0, 0, 3), dtype=np.uint8)

                    quality = self._selector.assess(
                        crop_view,
                        bbox=detection.bbox,
                        frame_width=width,
                        frame_height=height,
                        detection_confidence=detection.confidence,
                    )
                    state.candidates_evaluated += 1
                    if quality.acceptable and crop_view.size > 0:
                        state.add_candidate(
                            CropCandidate(
                                track_id=track_id,
                                frame_number=frame_number,
                                timestamp_seconds=timestamp,
                                bbox=(ix1, iy1, ix2, iy2),
                                confidence=detection.confidence,
                                crop=crop_view.copy(),
                                quality=quality,
                            )
                        )

                    # Inspection zone: finalize once a tracked bottle has been in
                    # the zone and then leaves it (or crosses it in one step).
                    cx = (x1 + x2) / 2.0
                    passed = self._zone_passed(state, cx, zone_min_px, zone_max_px)
                    state.prev_cx = cx

                    finalized_now = False
                    if passed:
                        del active[track_id]
                        completed.add(track_id)
                        finalized.append(
                            self._finalize_track(
                                state, FINALIZATION_INSPECTION_ZONE, crops_dir
                            )
                        )
                        finalized_now = True

                    if ix2 > ix1 and iy2 > iy1:
                        overlay_tracks.append(
                            OverlayTrack(
                                track_id=track_id,
                                bbox=(ix1, iy1, ix2, iy2),
                                confidence=detection.confidence,
                                best_quality=state.best_quality_score,
                                finalized=finalized_now,
                            )
                        )

                # Finalize tracks that have been missing for enough frames.
                stale_ids = [
                    tid
                    for tid, state in active.items()
                    if frame_number - state.last_frame >= max_missing
                ]
                for tid in sorted(stale_ids):
                    state = active.pop(tid)
                    completed.add(tid)
                    finalized.append(
                        self._finalize_track(state, FINALIZATION_MISSING_FRAMES, crops_dir)
                    )

                if writer is not None:
                    annotated = annotate_frame(
                        frame,
                        zone_x_min_px=zone_min_px,
                        zone_x_max_px=zone_max_px,
                        tracks=overlay_tracks,
                        frame_number=frame_number,
                        total_frames=total_frames,
                        active_count=len(active),
                        finalized_count=len(finalized),
                    )
                    writer.write(annotated)

                processed = frame_number + 1
                if progress_callback is not None:
                    progress_callback(processed, total_frames)

                frame_number += 1
                ok, frame = capture.read()

            # Video end: finalize every still-active track.
            for tid in sorted(active):
                state = active.pop(tid)
                completed.add(tid)
                finalized.append(self._finalize_track(state, FINALIZATION_VIDEO_END, crops_dir))

            processed_frames = frame_number
            finalized.sort(key=lambda track: (track.first_frame, track.track_id))
            counts = Counter(track.finalization_reason for track in finalized)
            result = VideoAnalysisResult(
                video_path=source,
                annotated_video_path=annotated_path,
                fps=fps,
                width=int(width),
                height=int(height),
                total_frames=total_frames,
                processed_frames=processed_frames,
                duration_seconds=processed_frames / fps,
                detections_total=detections_total,
                unique_tracks=len(finalized),
                finalized_tracks=finalized,
                finalization_counts={
                    FINALIZATION_INSPECTION_ZONE: counts.get(FINALIZATION_INSPECTION_ZONE, 0),
                    FINALIZATION_MISSING_FRAMES: counts.get(FINALIZATION_MISSING_FRAMES, 0),
                    FINALIZATION_VIDEO_END: counts.get(FINALIZATION_VIDEO_END, 0),
                },
                tracks_without_acceptable_crop=sum(
                    1 for track in finalized if track.best_crop is None
                ),
            )
            completed = True
        finally:
            if writer is not None:
                writer.release()
            capture.release()
            if intermediate_path is not None and not completed:
                intermediate_path.unlink(missing_ok=True)

        if annotated_path is not None and intermediate_path is not None:
            ffmpeg = find_ffmpeg(self._settings.ffmpeg_binary)
            if ffmpeg is None:
                intermediate_path.unlink(missing_ok=True)
                raise VideoAnalysisError(
                    "FFmpeg is not available: install it or the imageio-ffmpeg package.",
                    code="ffmpeg_unavailable",
                )
            try:
                info = transcode_to_h264(
                    intermediate_path,
                    annotated_path,
                    ffmpeg=ffmpeg,
                )
            except FFmpegError as exc:
                raise VideoAnalysisError(
                    f"Annotated video conversion failed: {exc.message}",
                    code=exc.code,
                ) from exc
            finally:
                intermediate_path.unlink(missing_ok=True)
            logger.info(
                "Annotated video converted: file=%s codec=%s pix_fmt=%s "
                "duration=%.2fs size=%d",
                annotated_path.name,
                info.codec,
                info.pix_fmt,
                info.duration_seconds,
                info.size_bytes,
            )

        logger.info(
            "Video analyzed: file=%s frames=%d fps=%.2f detections=%d tracks=%d "
            "finalized=%s without_crop=%d",
            source.name,
            processed_frames,
            fps,
            detections_total,
            result.unique_tracks,
            result.finalization_counts,
            result.tracks_without_acceptable_crop,
        )
        return result

    # --------------------------------------------------------------- internals
    @staticmethod
    def _zone_passed(
        state: _TrackState, cx: float, zone_min_px: float, zone_max_px: float
    ) -> bool:
        if zone_min_px <= cx <= zone_max_px:
            state.zone_visited = True
            return False
        if state.zone_visited:
            return True
        prev = state.prev_cx
        if prev is not None:
            crossed = (prev < zone_min_px and cx > zone_max_px) or (
                prev > zone_max_px and cx < zone_min_px
            )
            if crossed:
                state.zone_visited = True
                return True
        return False

    def _finalize_track(
        self, state: _TrackState, reason: str, crops_dir: Path | None
    ) -> FinalizedTrack:
        best = self._selector.select_best(state.candidates)
        best_summary: CropCandidateSummary | None = None
        crop_path: Path | None = None
        if best is not None:
            best_summary = best.summary()
            if crops_dir is not None:
                crop_path = crops_dir / f"track_{state.track_id:04d}.jpg"
                try:
                    written = cv2.imwrite(
                        str(crop_path),
                        best.crop,
                        [int(cv2.IMWRITE_JPEG_QUALITY), CROP_JPEG_QUALITY],
                    )
                except cv2.error as exc:  # pragma: no cover - environment failure
                    raise VideoAnalysisError(
                        f"Could not save best crop for track {state.track_id}: {exc}",
                        code="crop_write_failed",
                    ) from exc
                if not written:
                    raise VideoAnalysisError(
                        f"Could not save best crop for track {state.track_id}.",
                        code="crop_write_failed",
                    )
        return FinalizedTrack(
            track_id=state.track_id,
            finalization_reason=reason,
            first_frame=state.first_frame,
            last_frame=state.last_frame,
            frames_seen=state.frames_seen,
            candidates_evaluated=state.candidates_evaluated,
            best_crop=best_summary,
            crop_path=crop_path,
            last_confidence=state.last_confidence,
        )
