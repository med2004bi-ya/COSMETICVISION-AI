"""Integration test: real YOLOv8n + ByteTrack on the sample conveyor video.

Runs the complete Phase 3 CV pipeline (no Gemini calls) on
``backend/samples/sample_conveyor.mp4``. Skipped automatically if the weights
file or sample video is missing. Takes roughly 25 s on CPU.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import pytest

from app.config import BACKEND_DIR, Settings
from app.services.video_analyzer import (
    FINALIZATION_INSPECTION_ZONE,
    VideoAnalyzer,
)

WEIGHTS = BACKEND_DIR / "yolov8n.pt"
SAMPLE_VIDEO = BACKEND_DIR / "samples" / "sample_conveyor.mp4"

pytestmark = pytest.mark.skipif(
    not WEIGHTS.is_file() or not SAMPLE_VIDEO.is_file(),
    reason="requires backend/yolov8n.pt and backend/samples/sample_conveyor.mp4",
)


def test_sample_video_real_yolo_bytetrack_best_crop_and_annotation(tmp_path: Path):
    settings = Settings(
        _env_file=None,
        storage_dir=tmp_path,
        gemini_mock_mode=True,
        gemini_api_key=None,
        yolo_model_path=str(WEIGHTS),
        yolo_confidence=0.35,
        yolo_tracker="bytetrack.yaml",
        max_missing_frames=15,
        inspection_zone_x_min=0.35,
        inspection_zone_x_max=0.65,
        min_crop_width=64,
        min_crop_height=64,
        min_crop_sharpness=15.0,
    )
    crops_dir = tmp_path / "crops"
    annotated_path = tmp_path / "annotated.mp4"

    progress: list[tuple[int, int | None]] = []
    analyzer = VideoAnalyzer(settings)
    result = analyzer.analyze_video(
        SAMPLE_VIDEO,
        annotated_output_path=annotated_path,
        crop_output_dir=crops_dir,
        progress_callback=lambda processed, total: progress.append((processed, total)),
    )

    # Video metadata (960x540, 15 fps, 160 frames).
    assert result.processed_frames == 160
    assert result.total_frames == 160
    assert result.fps == pytest.approx(15.0)
    assert (result.width, result.height) == (960, 540)
    assert len(progress) == 160
    assert progress[0] == (1, 160) and progress[-1] == (160, 160)

    # Four bottles cross the inspection zone -> four unique finalized tracks.
    assert result.unique_tracks == 4
    assert len({track.track_id for track in result.finalized_tracks}) == 4
    assert result.finalization_counts[FINALIZATION_INSPECTION_ZONE] == 4
    assert result.tracks_without_acceptable_crop == 0
    assert result.detections_total > 100

    crop_files: list[Path] = []
    for track in result.finalized_tracks:
        assert track.finalization_reason == FINALIZATION_INSPECTION_ZONE
        assert track.best_crop is not None
        best = track.best_crop
        assert best.quality.acceptable is True
        assert best.quality.sharpness >= settings.min_crop_sharpness
        assert best.quality.visibility == pytest.approx(1.0)
        assert best.width >= settings.min_crop_width
        assert best.height >= settings.min_crop_height
        # 0-based frame index and timestamp, selected crop falls inside the video.
        assert 0 <= best.frame_number < 160
        assert best.timestamp_seconds == pytest.approx(best.frame_number / 15.0)
        assert track.crop_path is not None and track.crop_path.is_file()
        # Best crop was selected from a frame while/just after the bottle was in
        # the central zone, never at the blurred frame edges.
        assert 0.20 * result.width <= (best.bbox[0] + best.bbox[2]) / 2 <= 0.80 * result.width
        saved = cv2.imread(str(track.crop_path))
        assert saved is not None
        assert saved.shape[1] == best.width and saved.shape[0] == best.height
        crop_files.append(track.crop_path)

    assert len(crop_files) == 4
    assert sorted(p.name for p in crops_dir.iterdir()) == [
        "track_0001.jpg",
        "track_0003.jpg",
        "track_0004.jpg",
        "track_0005.jpg",
    ] or len(list(crops_dir.glob("track_*.jpg"))) == 4

    # Annotated video is readable and keeps dimensions, fps and frame count.
    assert result.annotated_video_path == annotated_path.resolve()
    assert annotated_path.stat().st_size > 10_000
    capture = cv2.VideoCapture(str(annotated_path))
    assert capture.isOpened()
    assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == 160
    assert capture.get(cv2.CAP_PROP_FRAME_WIDTH) == 960
    assert capture.get(cv2.CAP_PROP_FRAME_HEIGHT) == 540
    assert capture.get(cv2.CAP_PROP_FPS) == pytest.approx(15.0)
    decoded = 0
    while True:
        ok, _ = capture.read()
        if not ok:
            break
        decoded += 1
    capture.release()
    assert decoded == 160
