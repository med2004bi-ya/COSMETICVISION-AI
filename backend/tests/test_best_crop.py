"""Unit tests for the best-crop quality scoring and selection."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from app.config import Settings
from app.services.best_crop import (
    WEIGHT_AREA,
    WEIGHT_DETECTION_CONFIDENCE,
    WEIGHT_EDGE_DISTANCE,
    WEIGHT_SHARPNESS,
    WEIGHT_VISIBILITY,
    BestCropSelector,
    CropCandidate,
    CropQuality,
)


def make_settings(**overrides) -> Settings:
    base = {
        "_env_file": None,
        "gemini_mock_mode": True,
        "gemini_api_key": None,
        "min_crop_width": 64,
        "min_crop_height": 64,
        "min_crop_sharpness": 15.0,
    }
    base.update(overrides)
    return Settings(**base)


def sharp_crop(width: int = 100, height: int = 300, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)


def centered_bbox(width: int = 100, height: int = 300, cx: float = 480.0, cy: float = 250.0):
    return (cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2)


def make_candidate(score: float, *, frame_number: int = 0, acceptable: bool = True) -> CropCandidate:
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
        timestamp_seconds=frame_number / 10.0,
        bbox=(10, 10, 110, 310),
        confidence=0.8,
        crop=np.zeros((300, 100, 3), dtype=np.uint8),
        quality=quality,
    )


def test_weights_sum_to_one():
    total = (
        WEIGHT_SHARPNESS
        + WEIGHT_AREA
        + WEIGHT_VISIBILITY
        + WEIGHT_EDGE_DISTANCE
        + WEIGHT_DETECTION_CONFIDENCE
    )
    assert total == pytest.approx(1.0)


def test_sharp_centered_crop_is_acceptable_and_scores_well():
    selector = BestCropSelector(make_settings())
    crop = sharp_crop()
    bbox = centered_bbox()
    quality = selector.assess(
        crop, bbox=bbox, frame_width=960, frame_height=540, detection_confidence=0.9
    )

    assert quality.acceptable is True
    assert quality.rejection_reasons == ()
    assert quality.width == 100 and quality.height == 300
    assert quality.sharpness > 15.0
    assert quality.sharpness_score == pytest.approx(min(1.0, quality.sharpness / 400.0))
    assert quality.visibility == pytest.approx(1.0)
    assert quality.area_ratio == pytest.approx(30000 / (960 * 540))
    assert quality.area_score == pytest.approx(min(1.0, quality.area_ratio / 0.08))
    assert quality.resolution_score == 1.0
    assert quality.acceptable, quality.rejection_reasons


def test_quality_score_equals_weighted_components():
    selector = BestCropSelector(make_settings())
    quality = selector.assess(
        sharp_crop(),
        bbox=centered_bbox(),
        frame_width=960,
        frame_height=540,
        detection_confidence=0.8,
    )
    expected = (
        WEIGHT_SHARPNESS * quality.sharpness_score
        + WEIGHT_AREA * quality.area_score
        + WEIGHT_VISIBILITY * quality.visibility
        + WEIGHT_EDGE_DISTANCE * quality.edge_distance
        + WEIGHT_DETECTION_CONFIDENCE * quality.detection_confidence
    )
    assert quality.quality_score == pytest.approx(expected, abs=1e-9)


def test_featureless_crop_fails_sharpness_gate():
    selector = BestCropSelector(make_settings())
    flat = np.full((300, 100, 3), 128, dtype=np.uint8)
    quality = selector.assess(
        flat, bbox=centered_bbox(), frame_width=960, frame_height=540, detection_confidence=0.9
    )
    assert quality.sharpness == pytest.approx(0.0)
    assert quality.acceptable is False
    assert "crop_too_blurry" in quality.rejection_reasons


def test_blurred_crop_scores_lower_than_sharp_crop():
    selector = BestCropSelector(make_settings())
    sharp = sharp_crop()
    blurred = cv2.GaussianBlur(sharp, (41, 41), 8.0)
    bbox = centered_bbox()

    sharp_quality = selector.assess(
        sharp, bbox=bbox, frame_width=960, frame_height=540, detection_confidence=0.9
    )
    blurred_quality = selector.assess(
        blurred, bbox=bbox, frame_width=960, frame_height=540, detection_confidence=0.9
    )
    assert blurred_quality.sharpness < sharp_quality.sharpness
    assert blurred_quality.quality_score < sharp_quality.quality_score
    assert blurred_quality.acceptable is False
    assert "crop_too_blurry" in blurred_quality.rejection_reasons


def test_min_resolution_gate_uses_width_and_height():
    selector = BestCropSelector(make_settings(min_crop_width=64, min_crop_height=100))
    crop = sharp_crop(width=63, height=120)
    quality = selector.assess(
        crop,
        bbox=(100, 100, 163, 220),
        frame_width=960,
        frame_height=540,
        detection_confidence=0.9,
    )
    assert quality.acceptable is False
    assert "crop_below_min_width" in quality.rejection_reasons
    assert "crop_below_min_height" not in quality.rejection_reasons
    assert quality.resolution_score == pytest.approx(63 / 64)

    tall = sharp_crop(width=80, height=80)
    quality_tall = selector.assess(
        tall,
        bbox=(100, 100, 180, 180),
        frame_width=960,
        frame_height=540,
        detection_confidence=0.9,
    )
    assert "crop_below_min_height" in quality_tall.rejection_reasons
    assert quality_tall.resolution_score == pytest.approx(80 / 100)


def test_min_sharpness_boundary_is_inclusive():
    flat = np.full((120, 80, 3), 90, dtype=np.uint8)
    bbox = (100, 100, 180, 220)
    strict = BestCropSelector(make_settings(min_crop_sharpness=0.001))
    lenient = BestCropSelector(make_settings(min_crop_sharpness=0.0))

    strict_quality = strict.assess(
        flat, bbox=bbox, frame_width=960, frame_height=540, detection_confidence=0.9
    )
    lenient_quality = lenient.assess(
        flat, bbox=bbox, frame_width=960, frame_height=540, detection_confidence=0.9
    )
    assert strict_quality.acceptable is False
    assert lenient_quality.acceptable is True  # sharpness 0.0 >= 0.0


def test_partially_visible_or_clipped_bottle_is_not_acceptable():
    selector = BestCropSelector(make_settings())
    crop = sharp_crop(width=100, height=200)
    bbox = (-40.0, 100.0, 100.0, 300.0)  # 40 px outside the left frame edge
    quality = selector.assess(
        crop, bbox=bbox, frame_width=640, frame_height=480, detection_confidence=0.9
    )
    assert quality.visibility == pytest.approx(100.0 / 140.0, abs=1e-6)
    assert quality.acceptable is False
    assert "insufficient_visibility" in quality.rejection_reasons


def test_edge_distance_prefers_centered_bbox():
    selector = BestCropSelector(make_settings())
    crop = sharp_crop(width=100, height=100)
    centered = selector.assess(
        crop, bbox=(270, 190, 370, 290), frame_width=640, frame_height=480, detection_confidence=0.9
    )
    near_edge = selector.assess(
        crop, bbox=(10, 190, 110, 290), frame_width=640, frame_height=480, detection_confidence=0.9
    )
    assert centered.edge_distance == pytest.approx(1.0)
    assert near_edge.edge_distance == pytest.approx(60.0 / 240.0)
    assert centered.quality_score > near_edge.quality_score


def test_area_score_saturates_at_reference():
    selector = BestCropSelector(make_settings(min_crop_width=16, min_crop_height=16))
    bbox = (0, 0, 600, 500)  # huge relative to frame, visibility ok if fully inside
    crop = sharp_crop(width=600, height=500)
    quality = selector.assess(
        crop, bbox=bbox, frame_width=640, frame_height=540, detection_confidence=0.9
    )
    assert quality.area_ratio == pytest.approx((600 * 500) / (640 * 540))
    assert quality.area_score == 1.0


def test_degenerate_bbox_or_empty_crop_is_rejected():
    selector = BestCropSelector(make_settings())
    empty = np.empty((0, 0, 3), dtype=np.uint8)
    quality = selector.assess(
        empty, bbox=(10.0, 10.0, 10.0, 50.0), frame_width=640, frame_height=480, detection_confidence=0.9
    )
    assert quality.acceptable is False
    assert "degenerate_bbox" in quality.rejection_reasons
    assert quality.width == 0 and quality.height == 0
    assert quality.sharpness == 0.0
    assert quality.quality_score >= 0.0

    # Non-mapping crop input must not crash.
    quality_none = selector.assess(
        None, bbox=(10.0, 10.0, 90.0, 90.0), frame_width=640, frame_height=480, detection_confidence=0.5
    )
    assert quality_none.acceptable is False
    assert "degenerate_bbox" in quality_none.rejection_reasons


def test_select_best_returns_highest_scoring_acceptable_candidate():
    candidates = [
        make_candidate(0.60, frame_number=1),
        make_candidate(0.95, frame_number=2),
        make_candidate(0.20, frame_number=3, acceptable=False),
        make_candidate(0.80, frame_number=4),
    ]
    best = BestCropSelector.select_best(candidates)
    assert best is not None
    assert best.frame_number == 2
    assert best.quality.quality_score == pytest.approx(0.95)


def test_select_best_breaks_ties_by_earliest_frame():
    candidates = [make_candidate(0.7, frame_number=5), make_candidate(0.7, frame_number=2)]
    best = BestCropSelector.select_best(candidates)
    assert best is not None and best.frame_number == 5  # first in list wins on exact ties


def test_select_best_returns_none_when_no_acceptable_candidate():
    assert BestCropSelector.select_best([]) is None
    rejected = [
        make_candidate(0.9, frame_number=0, acceptable=False),
        make_candidate(0.8, frame_number=1, acceptable=False),
    ]
    assert BestCropSelector.select_best(rejected) is None


def test_selector_uses_settings_thresholds():
    selector = BestCropSelector(
        make_settings(min_crop_width=120, min_crop_height=90, min_crop_sharpness=50.0)
    )
    assert selector.min_width == 120
    assert selector.min_height == 90
    assert selector.min_sharpness == 50.0


def test_selector_rejects_invalid_configuration():
    with pytest.raises(ValueError):
        BestCropSelector(make_settings(min_crop_width=0))
    with pytest.raises(ValueError):
        BestCropSelector(make_settings(min_crop_height=-1))
    with pytest.raises(ValueError):
        BestCropSelector(make_settings(min_crop_sharpness=-0.1))
    with pytest.raises(ValueError):
        BestCropSelector(make_settings(), sharpness_reference=0)
    with pytest.raises(ValueError):
        BestCropSelector(make_settings(), area_reference=0)


def test_quality_to_dict_is_json_friendly():
    selector = BestCropSelector(make_settings())
    quality = selector.assess(
        sharp_crop(), bbox=centered_bbox(), frame_width=960, frame_height=540, detection_confidence=0.9
    )
    data = quality.to_dict()
    assert data["acceptable"] is True
    assert isinstance(data["rejection_reasons"], list)
    assert data["width"] == 100 and data["height"] == 300
    assert set(data) >= {"sharpness", "area_ratio", "visibility", "edge_distance", "quality_score"}
