"""Shared fakes for Phase 5 API tests (no YOLO model, no Gemini API call)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.config import Settings, get_settings
from app.services.best_crop import CropCandidateSummary, CropQuality
from app.services.gemini_decision import GeminiInspectionResult, QuestionScore
from app.services.inspection_pipeline import InspectionPipeline, InspectionPipelineError
from app.services.questions import ALL_QUESTION_KEYS
from app.services.video_analyzer import (
    FINALIZATION_INSPECTION_ZONE,
    FINALIZATION_MISSING_FRAMES,
    FINALIZATION_VIDEO_END,
    FinalizedTrack,
    VideoAnalysisResult,
)

FRAME_WIDTH = 160
FRAME_HEIGHT = 120
FPS = 10.0


def make_step_settings(**overrides: Any) -> Settings:
    """Effective-style test settings with a fake live Gemini key (never used)."""
    base = get_settings()
    data = base.model_dump()
    data.update(
        {
            "gemini_mock_mode": False,
            "gemini_api_key": "test-secret-key",
            "min_crop_width": 16,
            "min_crop_height": 16,
            "min_crop_sharpness": 0.0,
        }
    )
    data.update(overrides)
    return Settings(**data)


@dataclass
class TrackSpec:
    track_id: int
    acceptable: bool = True
    write_crop: bool = True
    frame_number: int = 5
    bbox: tuple[int, int, int, int] = (10, 10, 50, 100)
    confidence: float = 0.90
    width: int = 40
    height: int = 90
    last_frame: int = 8
    last_confidence: float = 0.80
    finalization_reason: str = FINALIZATION_INSPECTION_ZONE


def _quality(spec: TrackSpec) -> CropQuality:
    return CropQuality(
        sharpness=250.0,
        sharpness_score=0.625,
        area_ratio=(spec.width * spec.height) / (FRAME_WIDTH * FRAME_HEIGHT),
        area_score=0.5,
        visibility=1.0,
        edge_distance=0.9,
        detection_confidence=spec.confidence,
        resolution_score=1.0,
        quality_score=0.9,
        acceptable=spec.acceptable,
        rejection_reasons=() if spec.acceptable else ("crop_too_blurry",),
        width=spec.width,
        height=spec.height,
    )


@dataclass
class FakeAnalyzer:
    specs: list[TrackSpec] = field(default_factory=list)
    total_frames: int | None = 12
    processed_frames: int | None = None
    fps: float = FPS
    calls: list[dict[str, Any]] = field(default_factory=list)

    def analyze_video(
        self,
        video_path: str | Path,
        *,
        annotated_output_path: str | Path | None = None,
        crop_output_dir: str | Path | None = None,
        progress_callback=None,
    ) -> VideoAnalysisResult:
        self.calls.append({"video_path": Path(video_path)})
        processed = (
            self.processed_frames
            if self.processed_frames is not None
            else (self.total_frames if self.total_frames is not None else 12)
        )
        annotated_path: Path | None = None
        if annotated_output_path is not None:
            annotated_path = Path(annotated_output_path).resolve()
            annotated_path.parent.mkdir(parents=True, exist_ok=True)
            annotated_path.write_bytes(b"fake-annotated-mp4-bytes")
        crops_dir = Path(crop_output_dir) if crop_output_dir is not None else None

        tracks: list[FinalizedTrack] = []
        for spec in self.specs:
            best = None
            crop_path = None
            if spec.acceptable:
                best = CropCandidateSummary(
                    track_id=spec.track_id,
                    frame_number=spec.frame_number,
                    timestamp_seconds=spec.frame_number / self.fps,
                    bbox=spec.bbox,
                    confidence=spec.confidence,
                    width=spec.width,
                    height=spec.height,
                    quality=_quality(spec),
                )
                if crops_dir is not None:
                    crops_dir.mkdir(parents=True, exist_ok=True)
                    crop_path = crops_dir / f"track_{spec.track_id:04d}.jpg"
                    if spec.write_crop:
                        image = np.full(
                            (spec.height, spec.width, 3), 120, dtype=np.uint8
                        )
                        assert cv2.imwrite(str(crop_path), image)
            tracks.append(
                FinalizedTrack(
                    track_id=spec.track_id,
                    finalization_reason=spec.finalization_reason,
                    first_frame=0,
                    last_frame=spec.last_frame,
                    frames_seen=max(1, spec.last_frame),
                    candidates_evaluated=max(1, spec.last_frame),
                    best_crop=best,
                    crop_path=crop_path,
                    last_confidence=spec.last_confidence,
                )
            )

        if progress_callback is not None:
            for index in range(1, processed + 1):
                progress_callback(index, self.total_frames)

        return VideoAnalysisResult(
            video_path=Path(video_path).resolve(),
            annotated_video_path=annotated_path,
            fps=self.fps,
            width=FRAME_WIDTH,
            height=FRAME_HEIGHT,
            total_frames=self.total_frames,
            processed_frames=processed,
            duration_seconds=processed / self.fps,
            detections_total=sum(max(1, s.last_frame) for s in self.specs),
            unique_tracks=len(tracks),
            finalized_tracks=tracks,
            finalization_counts={
                FINALIZATION_INSPECTION_ZONE: len(tracks),
                FINALIZATION_MISSING_FRAMES: 0,
                FINALIZATION_VIDEO_END: 0,
            },
            tracks_without_acceptable_crop=sum(
                1 for track in tracks if track.best_crop is None
            ),
        )


def make_gemini_result(
    probabilities: dict[str, float] | None = None,
    *,
    is_mock: bool = False,
) -> GeminiInspectionResult:
    values = {key: 0.05 for key in ALL_QUESTION_KEYS}
    if probabilities:
        values.update(probabilities)
    scores = {
        key: QuestionScore(
            probability=value, confidence=round(max(value, 1.0 - value), 4)
        )
        for key, value in values.items()
    }
    raw: dict[str, Any] = {
        "simulated": is_mock,
        "mock": is_mock,
        "mode": "mock" if is_mock else "live",
        "model": "mock" if is_mock else "test-model",
        "api_version": None if is_mock else "v1beta",
        "answers": {},
        "usage": None if is_mock else {"total_input_tokens": 100},
        "latency_ms": 0 if is_mock else 12,
        "attempts": 0 if is_mock else 1,
    }
    if is_mock:
        raw["note"] = "SIMULATED: test result."
    return GeminiInspectionResult(
        scores=scores,
        is_mock=is_mock,
        mode="mock" if is_mock else "live",
        model="mock" if is_mock else "test-model",
        api_version=None if is_mock else "v1beta",
        latency_ms=0 if is_mock else 12,
        attempts=0 if is_mock else 1,
        usage=None if is_mock else {"total_input_tokens": 100},
        raw=raw,
    )


@dataclass
class FakeDecisionService:
    results: dict[int, Any] = field(default_factory=dict)
    default: Any | None = None
    calls: list[tuple[Path, int | None]] = field(default_factory=list)

    def analyze_crop(self, crop_path: str | Path, *, track_id: int | None = None):
        self.calls.append((Path(crop_path), track_id))
        result = self.results.get(track_id, self.default)
        if isinstance(result, BaseException):
            raise result
        if result is None:
            raise AssertionError(f"no fake decision configured for track {track_id}")
        return result


class InlineJobManager:
    """Synchronous test double for InspectionJobManager."""

    def __init__(self, pipeline: InspectionPipeline, *, fail_submit: bool = False) -> None:
        self.pipeline = pipeline
        self.fail_submit = fail_submit
        self.submitted: list[int] = []

    def get_pipeline(self) -> InspectionPipeline:
        return self.pipeline

    def submit(self, batch_id: int) -> bool:
        if self.fail_submit:
            raise RuntimeError("worker unavailable")
        self.submitted.append(batch_id)
        try:
            self.pipeline.process_batch(batch_id)
        except InspectionPipelineError:
            pass  # the pipeline already marked the batch FAILED
        return True
