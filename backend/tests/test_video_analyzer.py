"""Unit tests for the Phase 3 video analysis pipeline using a fake tracker.

These tests exercise frame iteration, ByteTrack-agnostic tracking logic, track
finalization rules, best-crop saving, annotated video writing and error
handling without loading YOLO or calling Gemini.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from app.config import Settings
from app.services import video_analyzer as video_analyzer_module
from app.services.best_crop import CropCandidate, CropQuality, MAX_RETAINED_CANDIDATES
from app.services.bottle_tracker import Detection
from app.services.video_transcoder import probe_video
from app.services.video_analyzer import (
    FINALIZATION_INSPECTION_ZONE,
    FINALIZATION_MISSING_FRAMES,
    FINALIZATION_VIDEO_END,
    VideoAnalysisError,
    VideoAnalyzer,
    _TrackState,
)

FRAME_WIDTH = 160
FRAME_HEIGHT = 120
FPS = 10.0
ZONE_MIN_PX = 0.35 * FRAME_WIDTH  # 56
ZONE_MAX_PX = 0.65 * FRAME_WIDTH  # 104


def make_settings(**overrides: Any) -> Settings:
    base = {
        "_env_file": None,
        "gemini_mock_mode": True,
        "gemini_api_key": None,
        "inspection_zone_x_min": 0.35,
        "inspection_zone_x_max": 0.65,
        "max_missing_frames": 3,
        "min_crop_width": 32,
        "min_crop_height": 32,
        "min_crop_sharpness": 15.0,
        "yolo_confidence": 0.35,
        "yolo_tracker": "bytetrack.yaml",
    }
    base.update(overrides)
    return Settings(**base)


class FakeTracker:
    def __init__(self, per_frame: dict[int, list[Detection]]) -> None:
        self.per_frame = per_frame
        self.reset_calls = 0
        self.track_calls = 0
        self.frame_shapes: list[tuple[int, ...]] = []

    def reset(self) -> None:
        self.reset_calls += 1
        self.track_calls = 0

    def track_frame(self, frame_bgr: np.ndarray) -> list[Detection]:
        self.frame_shapes.append(tuple(frame_bgr.shape))
        detections = list(self.per_frame.get(self.track_calls, []))
        self.track_calls += 1
        return detections


def bottle_detection(
    track_id: int,
    cx: float,
    *,
    confidence: float = 0.9,
    width: int = 32,
    height: int = 45,
    cy: float = 60.5,
) -> Detection:
    half_w = width / 2.0
    half_h = height / 2.0
    return Detection(
        track_id=track_id,
        bbox=(cx - half_w, cy - half_h, cx + half_w, cy + half_h),
        confidence=confidence,
    )


def checker_frame(width: int = FRAME_WIDTH, height: int = FRAME_HEIGHT, block: int = 8) -> np.ndarray:
    yy, xx = np.indices((height, width))
    checker = (((xx // block) + (yy // block)) % 2).astype(np.uint8)
    gray = np.where(checker > 0, 235, 25).astype(np.uint8)
    return np.repeat(gray[:, :, None], 3, axis=2)


def write_video(path: Path, frame_count: int, *, fps: float = FPS) -> Path:
    frame = checker_frame()
    height, width = frame.shape[:2]
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    assert writer.isOpened(), "test video writer could not be opened"
    for _ in range(frame_count):
        writer.write(frame)
    writer.release()
    return path


@pytest.fixture()
def sample_video(tmp_path: Path):
    def _make(frame_count: int, fps: float = FPS) -> Path:
        return write_video(tmp_path / f"input_{frame_count}.mp4", frame_count, fps=fps)

    return _make


def readable_frame_count(path: Path) -> int:
    capture = cv2.VideoCapture(str(path))
    assert capture.isOpened()
    count = 0
    while True:
        ok, _ = capture.read()
        if not ok:
            break
        count += 1
    capture.release()
    return count


# ---------------------------------------------------------------------------
# Finalization rules
# ---------------------------------------------------------------------------
def test_zone_pass_finalizes_track_once_with_best_crop_and_annotated_video(
    sample_video, tmp_path
):
    centers = [20, 32, 44, 56, 68, 80, 92, 104, 116]
    confidences = [0.70, 0.72, 0.75, 0.80, 0.85, 0.92, 0.88, 0.82, 0.78]
    per_frame: dict[int, list[Detection]] = {
        frame: [bottle_detection(7, cx, confidence=conf)]
        for frame, (cx, conf) in enumerate(zip(centers, confidences))
    }
    # Same track id re-emitted after finalization must be ignored.
    per_frame[10] = [bottle_detection(7, 80, confidence=0.99)]

    tracker = FakeTracker(per_frame)
    analyzer = VideoAnalyzer(make_settings(), tracker=tracker)
    crops_dir = tmp_path / "crops"
    annotated_path = tmp_path / "annotated.mp4"

    result = analyzer.analyze_video(
        sample_video(12),
        annotated_output_path=annotated_path,
        crop_output_dir=crops_dir,
    )

    assert tracker.reset_calls == 1
    assert tracker.track_calls == 12
    assert all(shape == (FRAME_HEIGHT, FRAME_WIDTH, 3) for shape in tracker.frame_shapes)

    assert result.processed_frames == 12
    assert result.total_frames == 12
    assert result.fps == pytest.approx(FPS)
    assert result.duration_seconds == pytest.approx(1.2)
    assert (result.width, result.height) == (FRAME_WIDTH, FRAME_HEIGHT)
    assert result.detections_total == 10  # includes the ignored post-finalization detection
    assert result.unique_tracks == 1
    assert result.finalization_counts == {
        FINALIZATION_INSPECTION_ZONE: 1,
        FINALIZATION_MISSING_FRAMES: 0,
        FINALIZATION_VIDEO_END: 0,
    }
    assert result.tracks_without_acceptable_crop == 0

    track = result.finalized_tracks[0]
    assert track.track_id == 7
    assert track.finalization_reason == FINALIZATION_INSPECTION_ZONE
    assert track.first_frame == 0
    assert track.last_frame == 8  # frame where it left the zone to the right
    assert track.frames_seen == 9
    assert track.candidates_evaluated == 9

    best = track.best_crop
    assert best is not None
    # Best crop must come from a frame inside the inspection zone.
    assert best.frame_number in {3, 4, 5, 6, 7}
    assert best.timestamp_seconds == pytest.approx(best.frame_number / FPS)
    assert best.confidence == pytest.approx(confidences[best.frame_number])
    assert best.width == 32 and best.height == 45
    assert best.bbox == (
        centers[best.frame_number] - 16,
        38,
        centers[best.frame_number] + 16,
        83,
    )
    assert best.quality.acceptable is True
    assert best.quality.sharpness >= 15.0
    assert best.quality.visibility == pytest.approx(1.0)
    assert best.quality.rejection_reasons == ()

    assert track.crop_path == (crops_dir / "track_0007.jpg").resolve()
    assert track.crop_path.is_file()
    saved = cv2.imread(str(track.crop_path))
    assert saved is not None and saved.shape == (45, 32, 3)
    assert [p.name for p in crops_dir.iterdir()] == ["track_0007.jpg"]

    # Annotated video is written and readable with the same dimensions/frames.
    assert result.annotated_video_path == annotated_path.resolve()
    assert annotated_path.stat().st_size > 0
    assert readable_frame_count(annotated_path) == 12
    capture = cv2.VideoCapture(str(annotated_path))
    assert capture.get(cv2.CAP_PROP_FRAME_WIDTH) == FRAME_WIDTH
    assert capture.get(cv2.CAP_PROP_FRAME_HEIGHT) == FRAME_HEIGHT
    assert capture.get(cv2.CAP_PROP_FPS) == pytest.approx(FPS)
    capture.release()

    # The final file is a browser-compatible H.264 / yuv420p MP4 with faststart.
    info = probe_video(annotated_path)
    assert info.codec == "h264"
    assert info.pix_fmt == "yuv420p"
    assert info.duration_seconds == pytest.approx(1.2, abs=0.1)
    assert info.is_browser_compatible is True
    data = annotated_path.read_bytes()
    assert 0 <= data.find(b"moov") < data.find(b"mdat")
    # The temporary OpenCV mp4v intermediate has been removed.
    assert not (tmp_path / "annotated.raw.mp4").exists()


def test_missing_ffmpeg_fails_instead_of_publishing_mp4v(sample_video, tmp_path, monkeypatch):
    annotated_path = tmp_path / "annotated.mp4"
    analyzer = VideoAnalyzer(make_settings(), tracker=FakeTracker({}))
    monkeypatch.setattr(video_analyzer_module, "find_ffmpeg", lambda *args, **kwargs: None)

    with pytest.raises(VideoAnalysisError) as excinfo:
        analyzer.analyze_video(sample_video(4), annotated_output_path=annotated_path)

    assert excinfo.value.code == "ffmpeg_unavailable"
    assert "FFmpeg" in excinfo.value.message
    # Neither the final file nor the intermediate mp4v file is left behind.
    assert not annotated_path.exists()
    assert not (tmp_path / "annotated.raw.mp4").exists()


def test_track_is_finalized_on_missing_frames_and_ignored_if_it_reappears(
    sample_video, tmp_path
):
    per_frame: dict[int, list[Detection]] = {
        0: [bottle_detection(2, 20, confidence=0.8), bottle_detection(3, 130, confidence=0.85)],
        1: [bottle_detection(2, 20, confidence=0.82), bottle_detection(3, 130, confidence=0.86)],
        6: [bottle_detection(2, 80, confidence=0.99)],  # reappears after finalization -> ignored
    }
    for frame in range(2, 8):
        per_frame.setdefault(frame, []).append(bottle_detection(3, 130, confidence=0.86))

    tracker = FakeTracker(per_frame)
    analyzer = VideoAnalyzer(make_settings(max_missing_frames=3), tracker=tracker)
    result = analyzer.analyze_video(sample_video(8), crop_output_dir=tmp_path / "crops")

    assert result.unique_tracks == 2
    assert [t.track_id for t in result.finalized_tracks] == [2, 3]
    tracks = {t.track_id: t for t in result.finalized_tracks}

    missing = tracks[2]
    assert missing.finalization_reason == FINALIZATION_MISSING_FRAMES
    assert missing.first_frame == 0
    assert missing.last_frame == 1
    assert missing.frames_seen == 2
    assert missing.candidates_evaluated == 2
    assert missing.best_crop is not None
    assert missing.crop_path is not None and missing.crop_path.is_file()

    active_to_end = tracks[3]
    assert active_to_end.finalization_reason == FINALIZATION_VIDEO_END
    assert active_to_end.frames_seen == 8
    assert active_to_end.last_frame == 7
    assert active_to_end.best_crop is not None

    assert result.finalization_counts == {
        FINALIZATION_INSPECTION_ZONE: 0,
        FINALIZATION_MISSING_FRAMES: 1,
        FINALIZATION_VIDEO_END: 1,
    }
    assert result.detections_total == 11  # 2 + 1 + 8


def test_track_missing_for_fewer_than_max_frames_is_not_finalized_early(sample_video):
    per_frame: dict[int, list[Detection]] = {
        0: [bottle_detection(1, 20)],
        2: [bottle_detection(1, 22)],
        3: [bottle_detection(1, 24)],
    }
    analyzer = VideoAnalyzer(make_settings(max_missing_frames=2), tracker=FakeTracker(per_frame))
    result = analyzer.analyze_video(sample_video(4))

    assert result.unique_tracks == 1
    track = result.finalized_tracks[0]
    # frame 1 gap = 1 missing frame (< 2) -> no finalization; video ends at frame 3.
    assert track.finalization_reason == FINALIZATION_VIDEO_END
    assert track.frames_seen == 3
    assert track.last_frame == 3


def test_crossing_the_whole_zone_in_one_step_finalizes_on_pass(sample_video):
    per_frame: dict[int, list[Detection]] = {
        0: [bottle_detection(4, 20)],
        1: [bottle_detection(4, 140)],
    }
    analyzer = VideoAnalyzer(make_settings(), tracker=FakeTracker(per_frame))
    result = analyzer.analyze_video(sample_video(4), crop_output_dir=None)

    assert result.unique_tracks == 1
    track = result.finalized_tracks[0]
    assert track.finalization_reason == FINALIZATION_INSPECTION_ZONE
    assert track.last_frame == 1
    assert track.frames_seen == 2
    assert track.best_crop is not None
    assert track.crop_path is None  # no crop directory was requested


def test_video_end_finalizes_stationary_tracks_inside_and_outside_zone(sample_video):
    per_frame = {
        frame: [bottle_detection(1, 80), bottle_detection(2, 20)]
        for frame in range(6)
    }
    analyzer = VideoAnalyzer(make_settings(max_missing_frames=3), tracker=FakeTracker(per_frame))
    result = analyzer.analyze_video(sample_video(6))

    assert [t.track_id for t in result.finalized_tracks] == [1, 2]
    assert all(t.finalization_reason == FINALIZATION_VIDEO_END for t in result.finalized_tracks)
    assert all(t.frames_seen == 6 for t in result.finalized_tracks)
    assert result.finalization_counts[FINALIZATION_VIDEO_END] == 2
    assert result.finalization_counts[FINALIZATION_INSPECTION_ZONE] == 0
    assert result.finalization_counts[FINALIZATION_MISSING_FRAMES] == 0


def test_zone_edges_are_inclusive_on_both_sides(sample_video):
    # cx == zone min and cx == zone max both count as inside the zone.
    per_frame = {
        0: [bottle_detection(5, ZONE_MIN_PX)],
        1: [bottle_detection(5, ZONE_MAX_PX)],
        2: [bottle_detection(5, ZONE_MAX_PX + 8)],
    }
    analyzer = VideoAnalyzer(make_settings(), tracker=FakeTracker(per_frame))
    result = analyzer.analyze_video(sample_video(5))

    track = result.finalized_tracks[0]
    assert track.finalization_reason == FINALIZATION_INSPECTION_ZONE
    assert track.last_frame == 2
    assert track.frames_seen == 3


def test_track_without_acceptable_crop_keeps_none_crop_and_no_file(sample_video, tmp_path):
    per_frame = {
        frame: [bottle_detection(9, 40, width=12, height=12)] for frame in range(3)
    }
    crops_dir = tmp_path / "crops"
    analyzer = VideoAnalyzer(
        make_settings(max_missing_frames=3, min_crop_width=32, min_crop_height=32),
        tracker=FakeTracker(per_frame),
    )
    result = analyzer.analyze_video(
        sample_video(6), crop_output_dir=crops_dir, annotated_output_path=tmp_path / "ann.mp4"
    )

    track = result.finalized_tracks[0]
    assert track.track_id == 9
    assert track.finalization_reason == FINALIZATION_MISSING_FRAMES
    assert track.last_frame == 2
    assert track.candidates_evaluated == 3
    assert track.best_crop is None
    assert track.crop_path is None
    assert result.tracks_without_acceptable_crop == 1
    assert list(crops_dir.iterdir()) == []
    assert readable_frame_count(tmp_path / "ann.mp4") == 6


def test_track_state_retains_only_the_best_candidates():
    state = _TrackState(track_id=1, first_frame=0, last_frame=0)

    def candidate(frame_number: int, score: float, acceptable: bool = True) -> CropCandidate:
        quality = CropQuality(
            sharpness=100.0,
            sharpness_score=0.5,
            area_ratio=0.05,
            area_score=0.5,
            visibility=1.0,
            edge_distance=0.9,
            detection_confidence=0.8,
            resolution_score=1.0,
            quality_score=score,
            acceptable=acceptable,
            rejection_reasons=() if acceptable else ("crop_too_blurry",),
            width=100,
            height=300,
        )
        return CropCandidate(
            track_id=1,
            frame_number=frame_number,
            timestamp_seconds=0.0,
            bbox=(0, 0, 100, 300),
            confidence=0.8,
            crop=np.zeros((300, 100, 3), dtype=np.uint8),
            quality=quality,
        )

    for frame_number in range(7):
        state.add_candidate(candidate(frame_number, 0.1 * (frame_number + 1)))
    state.add_candidate(candidate(99, 0.99, acceptable=False))

    assert len(state.candidates) == MAX_RETAINED_CANDIDATES == 5
    assert [c.quality.quality_score for c in state.candidates] == pytest.approx(
        [0.7, 0.6, 0.5, 0.4, 0.3]
    )
    assert [c.frame_number for c in state.candidates] == [6, 5, 4, 3, 2]
    assert state.best_quality_score == pytest.approx(0.7)


# ---------------------------------------------------------------------------
# Empty / optional outputs / progress
# ---------------------------------------------------------------------------
def test_video_without_detections_produces_zero_tracks_and_progress(
    sample_video, tmp_path
):
    calls: list[tuple[int, int | None]] = []
    tracker = FakeTracker({})
    analyzer = VideoAnalyzer(make_settings(), tracker=tracker)
    annotated_path = tmp_path / "annotated.mp4"
    crops_dir = tmp_path / "crops"

    result = analyzer.analyze_video(
        sample_video(4),
        annotated_output_path=annotated_path,
        crop_output_dir=crops_dir,
        progress_callback=lambda processed, total: calls.append((processed, total)),
    )

    assert result.unique_tracks == 0
    assert result.finalized_tracks == []
    assert result.detections_total == 0
    assert result.processed_frames == 4
    assert result.total_frames == 4
    assert result.duration_seconds == pytest.approx(0.4)
    assert result.finalization_counts == {
        FINALIZATION_INSPECTION_ZONE: 0,
        FINALIZATION_MISSING_FRAMES: 0,
        FINALIZATION_VIDEO_END: 0,
    }
    assert result.tracks_without_acceptable_crop == 0
    assert calls == [(1, 4), (2, 4), (3, 4), (4, 4)]
    assert tracker.track_calls == 4
    assert list(crops_dir.iterdir()) == []
    assert readable_frame_count(annotated_path) == 4


def test_annotated_video_and_crop_dir_are_optional(sample_video, tmp_path):
    per_frame = {frame: [bottle_detection(1, 80)] for frame in range(4)}
    analyzer = VideoAnalyzer(make_settings(), tracker=FakeTracker(per_frame))
    result = analyzer.analyze_video(sample_video(4), annotated_output_path=None, crop_output_dir=None)

    assert result.annotated_video_path is None
    track = result.finalized_tracks[0]
    assert track.finalization_reason == FINALIZATION_VIDEO_END
    assert track.best_crop is not None
    assert track.crop_path is None
    # Metrics remain available even when no crop file is written.
    assert track.best_crop.quality.acceptable is True
    assert track.best_crop.quality.width == 32
    assert result.to_dict()["finalized_tracks"][0]["best_crop"] is not None


def test_result_to_dict_is_json_serializable(sample_video):
    import json

    per_frame = {frame: [bottle_detection(1, 80)] for frame in range(3)}
    analyzer = VideoAnalyzer(make_settings(), tracker=FakeTracker(per_frame))
    result = analyzer.analyze_video(sample_video(3))
    data = result.to_dict()
    encoded = json.dumps(data)
    assert '"unique_tracks": 1' in encoded
    assert data["finalized_tracks"][0]["best_crop"]["quality"]["acceptable"] is True


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------
def test_missing_video_file_raises_video_not_found(tmp_path):
    tracker = FakeTracker({})
    analyzer = VideoAnalyzer(make_settings(), tracker=tracker)
    with pytest.raises(VideoAnalysisError) as excinfo:
        analyzer.analyze_video(tmp_path / "nope.mp4")
    assert excinfo.value.code == "video_not_found"
    assert tracker.reset_calls == 0


def test_unreadable_video_file_raises_video_unreadable(tmp_path):
    garbage = tmp_path / "garbage.mp4"
    garbage.write_text("this is not a video")
    analyzer = VideoAnalyzer(make_settings(), tracker=FakeTracker({}))
    with pytest.raises(VideoAnalysisError) as excinfo:
        analyzer.analyze_video(garbage)
    assert excinfo.value.code == "video_unreadable"


def test_relative_output_paths_are_resolved(sample_video, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    per_frame = {frame: [bottle_detection(1, 80)] for frame in range(2)}
    analyzer = VideoAnalyzer(make_settings(), tracker=FakeTracker(per_frame))
    result = analyzer.analyze_video(
        sample_video(2),
        annotated_output_path=Path("rel_out") / "ann.mp4",
        crop_output_dir=Path("rel_crops"),
    )
    assert result.annotated_video_path == (tmp_path / "rel_out" / "ann.mp4").resolve()
    assert result.finalized_tracks[0].crop_path == (
        tmp_path / "rel_crops" / "track_0001.jpg"
    ).resolve()
    assert result.finalized_tracks[0].crop_path.is_file()
    assert result.annotated_video_path.is_file()
