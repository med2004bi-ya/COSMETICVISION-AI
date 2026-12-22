"""Tests for the FFmpeg H.264 conversion helpers."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from app.services import video_transcoder
from app.services.video_transcoder import (
    FFmpegError,
    find_ffmpeg,
    probe_video,
    transcode_to_h264,
)

WIDTH = 160
HEIGHT = 120
FPS = 10.0
FRAMES = 12


def write_mp4v_video(path: Path, *, frames: int = FRAMES) -> Path:
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT)
    )
    assert writer.isOpened(), "test video writer could not be opened"
    for index in range(frames):
        frame = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
        cv2.putText(
            frame,
            str(index),
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.5,
            (255, 255, 255),
            3,
        )
        writer.write(frame)
    writer.release()
    return path


def read_frame_count(path: Path) -> int:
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


def assert_faststart(path: Path) -> None:
    data = path.read_bytes()
    moov = data.find(b"moov")
    mdat = data.find(b"mdat")
    assert moov != -1 and mdat != -1
    assert moov < mdat, "moov atom must precede mdat for +faststart"


def test_ffmpeg_is_available_in_the_test_environment():
    assert find_ffmpeg() is not None


def test_mp4v_source_is_not_browser_compatible(tmp_path: Path):
    source = write_mp4v_video(tmp_path / "source.mp4")
    info = probe_video(source)
    assert info.codec != "h264"
    assert info.is_browser_compatible is False
    assert info.size_bytes > 0


def test_transcode_to_h264_produces_valid_browser_video(tmp_path: Path):
    source = write_mp4v_video(tmp_path / "source.mp4")
    destination = tmp_path / "annotated.mp4"

    info = transcode_to_h264(source, destination)

    assert destination.is_file()
    assert destination.stat().st_size > 0
    assert info.codec == "h264"
    assert info.pix_fmt == "yuv420p"
    assert info.duration_seconds > 0
    assert info.size_bytes == destination.stat().st_size
    assert info.is_browser_compatible is True

    probed = probe_video(destination)
    assert probed.codec == "h264"
    assert probed.pix_fmt == "yuv420p"
    assert probed.duration_seconds == pytest.approx(FRAMES / FPS, abs=0.1)
    assert (probed.width, probed.height) == (WIDTH, HEIGHT)
    assert read_frame_count(destination) == FRAMES
    assert_faststart(destination)

    # The source is left untouched by the conversion helper.
    assert source.is_file()
    assert probe_video(source).codec != "h264"
    # No temporary file is left behind.
    assert not (tmp_path / "annotated.tmp.mp4").exists()


def test_transcode_supports_in_place_migration(tmp_path: Path):
    path = write_mp4v_video(tmp_path / "annotated.mp4")
    assert probe_video(path).codec != "h264"

    info = transcode_to_h264(path, path)

    assert info.codec == "h264"
    assert info.pix_fmt == "yuv420p"
    assert info.duration_seconds > 0
    assert probe_video(path).codec == "h264"
    assert read_frame_count(path) == FRAMES
    assert not (tmp_path / "annotated.tmp.mp4").exists()


def test_missing_ffmpeg_raises_typed_error(tmp_path: Path, monkeypatch):
    source = write_mp4v_video(tmp_path / "source.mp4")
    destination = tmp_path / "annotated.mp4"
    monkeypatch.setattr(video_transcoder, "find_ffmpeg", lambda *args, **kwargs: None)

    with pytest.raises(FFmpegError) as excinfo:
        transcode_to_h264(source, destination)

    assert excinfo.value.code == "ffmpeg_unavailable"
    assert not destination.exists()


def test_failed_conversion_does_not_publish_an_invalid_file(tmp_path: Path):
    source = tmp_path / "broken.mp4"
    source.write_bytes(b"this is not a video")
    destination = tmp_path / "annotated.mp4"

    with pytest.raises(FFmpegError) as excinfo:
        transcode_to_h264(source, destination)

    assert excinfo.value.code == "video_transcode_failed"
    assert not destination.exists()
    assert not (tmp_path / "annotated.tmp.mp4").exists()


def test_probe_rejects_missing_and_empty_files(tmp_path: Path):
    with pytest.raises(FFmpegError) as missing:
        probe_video(tmp_path / "missing.mp4")
    assert missing.value.code == "video_missing"

    empty = tmp_path / "empty.mp4"
    empty.write_bytes(b"")
    with pytest.raises(FFmpegError) as empty_error:
        probe_video(empty)
    assert empty_error.value.code == "video_missing"
