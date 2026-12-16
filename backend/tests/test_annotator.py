"""Unit tests for the OpenCV frame annotator."""

from __future__ import annotations

import cv2
import numpy as np

from app.services.annotator import OverlayTrack, annotate_frame


def make_frame(width: int = 320, height: int = 180) -> np.ndarray:
    return np.full((height, width, 3), 90, dtype=np.uint8)


def test_annotate_frame_returns_a_copy_and_leaves_input_untouched():
    frame = make_frame()
    original = frame.copy()
    output = annotate_frame(
        frame,
        zone_x_min_px=112.0,
        zone_x_max_px=208.0,
        tracks=[OverlayTrack(track_id=1, bbox=(50, 40, 110, 150), confidence=0.87, best_quality=0.75)],
        frame_number=4,
        total_frames=20,
        active_count=1,
        finalized_count=0,
    )
    assert output is not frame
    assert output.shape == frame.shape and output.dtype == np.uint8
    assert np.array_equal(frame, original)
    assert not np.array_equal(output, frame)


def test_zone_band_and_boundary_lines_are_drawn():
    frame = make_frame()
    output = annotate_frame(
        frame,
        zone_x_min_px=112.0,
        zone_x_max_px=208.0,
        tracks=[],
        frame_number=0,
        total_frames=10,
        active_count=0,
        finalized_count=0,
    )
    # Pixels inside the zone are tinted compared with pixels outside it.
    inside = output[100, 160]
    outside = output[100, 20]
    assert not np.array_equal(inside, frame[100, 160])
    assert np.array_equal(outside, frame[100, 20])
    # Boundary columns use the zone line colour (BGR 255, 210, 70).
    assert tuple(int(v) for v in output[120, 112]) == (255, 210, 70)
    assert tuple(int(v) for v in output[120, 208]) == (255, 210, 70)


def test_draws_active_finalized_and_unknown_quality_tracks():
    frame = make_frame()
    tracks = [
        OverlayTrack(track_id=3, bbox=(20, 30, 80, 150), confidence=0.91, best_quality=None),
        OverlayTrack(
            track_id=4, bbox=(150, 20, 230, 160), confidence=0.66, best_quality=0.845, finalized=True
        ),
    ]
    output = annotate_frame(
        frame,
        zone_x_min_px=112.0,
        zone_x_max_px=208.0,
        tracks=tracks,
        frame_number=3,
        total_frames=None,
        active_count=1,
        finalized_count=1,
    )
    assert output.shape == frame.shape
    # Active box colour (BGR 80, 230, 80) and finalized colour (BGR 255, 170, 60)
    # on box edges away from the labels/HUD.
    assert tuple(int(v) for v in output[100, 20]) == (80, 230, 80)
    assert tuple(int(v) for v in output[100, 230]) == (255, 170, 60)
    assert not np.array_equal(output, frame)


def test_boxes_and_labels_clipped_at_frame_borders_do_not_crash():
    frame = make_frame(width=64, height=48)
    tracks = [
        OverlayTrack(track_id=1, bbox=(-20, -10, 10, 20), confidence=0.5, best_quality=0.1),
        OverlayTrack(track_id=2, bbox=(54, 30, 100, 90), confidence=0.5, best_quality=0.9, finalized=True),
    ]
    output = annotate_frame(
        frame,
        zone_x_min_px=22.0,
        zone_x_max_px=42.0,
        tracks=tracks,
        frame_number=0,
        total_frames=1,
        active_count=2,
        finalized_count=1,
    )
    assert output.shape == (48, 64, 3)


def test_empty_zone_or_empty_tracks_are_safe():
    frame = make_frame(width=40, height=30)
    output = annotate_frame(
        frame,
        zone_x_min_px=20.0,
        zone_x_max_px=20.0,
        tracks=[],
        frame_number=0,
        total_frames=0,
        active_count=0,
        finalized_count=0,
    )
    assert output.shape == frame.shape
    assert isinstance(output, np.ndarray)
    assert output.dtype == np.uint8
    assert cv2.cvtColor(output, cv2.COLOR_BGR2GRAY).shape == (30, 40)
