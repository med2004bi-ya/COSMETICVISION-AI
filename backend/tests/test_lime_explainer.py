"""Unit tests for the pure LIME explainer and shared evaluator.

All tests are offline: the Gemini evaluator uses a fake SDK client and the
LIME runner uses ``FakeLimeEvaluator``.
"""

from __future__ import annotations

import base64
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest

from app.config import Settings
from app.services import gemini_evaluator as evaluator_module
from app.services.gemini_decision import (
    CROP_CONTEXT_TEXT,
    IMAGE_RESOLUTION,
    GeminiNotConfiguredError,
    GeminiQuotaExceededError,
)
from app.services.gemini_evaluator import GeminiImageEvaluator, LIME_LIVE_REQUIRED_CODE
from app.services.lime_explainer import (
    LIME_CAVEATS,
    LimeParameters,
    MaskEvaluation,
    all_masked_image,
    build_fudged_image,
    build_perturbed_image,
    compute_contributions,
    encode_rgb_jpeg,
    explain_criteria,
    generate_lime_mask_matrix,
    mask_key,
    render_heatmap,
    render_overlay,
    render_segmentation,
    segment_image,
    summarize_perturbation_scores,
)
from app.services.questions import ALL_QUESTION_KEYS, build_inspection_questions
from tests.lime_fakes import FakeLimeEvaluator
from tests.test_gemini_decision import FakeAnswer, FakeClient, FakeResponse


def make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "storage_dir": str(tmp_path),
        "gemini_mock_mode": False,
        "gemini_api_key": "test-key-not-used",
        "gemini_request_delay": 0.0,
        "gemini_max_retries": 0,
        "lime_default_perturbations": 12,
        "lime_min_perturbations": 4,
        "lime_max_perturbations": 50,
        "lime_default_superpixels": 4,
        "lime_min_superpixels": 2,
        "lime_max_superpixels": 10,
        "lime_max_retries": 0,
    }
    values.update(overrides)
    return Settings(**values)


def textured_image(height: int = 120, width: int = 80) -> np.ndarray:
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:, :, 0] = np.linspace(20, 220, width, dtype=np.uint8)[None, :]
    image[:, :, 1] = np.linspace(200, 30, height, dtype=np.uint8)[:, None]
    image[: height // 3, : width // 2, 2] = 240
    image[-height // 4 :, -width // 3 :, 0] = 255
    return image


def fake_evaluation(probabilities: dict[str, float] | None = None) -> MaskEvaluation:
    values = {key: 0.2 for key in ALL_QUESTION_KEYS}
    if probabilities:
        values.update(probabilities)
    return MaskEvaluation(
        probabilities=values,
        latency_ms=10,
        attempts=1,
        usage={"total_tokens": 100},
    )


# ---------------------------------------------------------------------------
# Segmentation / masks / rendering
# ---------------------------------------------------------------------------
def test_segmentation_is_contiguous_relabelled_and_deterministic():
    image = textured_image()
    params = LimeParameters(
        num_perturbations=12,
        num_superpixels=4,
        seed=42,
        mask_mode="mean",
        weak_threshold=0.01,
        jpeg_quality=95,
    )
    first = segment_image(image, params)
    second = segment_image(image, params)
    assert np.array_equal(first, second)
    labels = np.unique(first)
    assert labels.tolist() == list(range(first.max() + 1))
    assert 2 <= len(labels) <= 4
    # Contiguity: every segment is a single 4-connected component.
    for label in labels:
        mask = (first == label).astype(np.uint8)
        count, _ = cv2.connectedComponents(mask, connectivity=4)
        assert count == 2, f"segment {label} is not contiguous"


def test_mask_sampling_is_deterministic_with_all_visible_first():
    first = generate_lime_mask_matrix(40, 6, 42)
    second = generate_lime_mask_matrix(40, 6, 42)
    assert np.array_equal(first, second)
    assert first.shape == (40, 6)
    assert first[0].tolist() == [1] * 6
    assert set(np.unique(first).tolist()).issubset({0, 1})
    different = generate_lime_mask_matrix(40, 6, 43)
    assert not np.array_equal(first[1:], different[1:])
    assert mask_key([1, 0, 1]) == "101"
    assert mask_key(np.array([0, 1, 0])) == "010"


def test_perturbed_images_hide_only_masked_superpixels():
    image = textured_image()
    params = LimeParameters(12, 4, 42, "mean", 0.01, 95)
    segments = segment_image(image, params)
    fudged = build_fudged_image(image, segments, "mean")
    for segment_id in np.unique(segments):
        mask = segments == segment_id
        expected = image[mask].mean(axis=0).astype(np.uint8)
        assert np.all(fudged[mask] == expected)
    visible = build_perturbed_image(
        image, fudged, segments, [1] * (int(segments.max()) + 1)
    )
    assert np.array_equal(visible, image)
    hidden = all_masked_image(image, segments, "mean")
    assert np.array_equal(hidden, fudged)
    # Black masking uses a fixed hide color.
    black = build_fudged_image(image, segments, "black")
    assert np.all(black == 0)
    gray = build_fudged_image(image, segments, "gray")
    assert np.all(gray == 128)


def test_rendering_and_contributions_preserve_shapes_and_signs():
    image = textured_image()
    params = LimeParameters(12, 4, 42, "mean", 0.05, 95)
    segments = segment_image(image, params)
    weights = {0: 0.20, 1: -0.15, 2: 0.01, 3: 0.0}
    contributions = compute_contributions(weights, segments, 0.05)
    assert len(contributions) == int(segments.max()) + 1
    assert [item["rank"] for item in contributions] == list(
        range(1, len(contributions) + 1)
    )
    by_id = {item["superpixel_id"]: item for item in contributions}
    assert by_id[0]["direction"] == "positive"
    assert by_id[1]["direction"] == "negative"
    assert by_id[2]["direction"] == "weak"
    assert by_id[3]["direction"] == "weak"
    assert by_id[0]["contribution_points"] == pytest.approx(20.0)
    assert contributions[0]["superpixel_id"] == 0  # strongest absolute weight
    total_area = sum(item["area_pixels"] for item in contributions)
    assert total_area == image.shape[0] * image.shape[1]

    segmentation = render_segmentation(image, segments)
    heatmap = render_heatmap(contributions, segments)
    overlay = render_overlay(image, contributions, segments)
    assert segmentation.shape == image.shape
    assert heatmap.shape == image.shape
    assert overlay.shape == image.shape
    assert segmentation.dtype == np.uint8
    # Weak superpixels are left untouched in the overlay.
    weak_mask = segments == 2
    assert np.array_equal(overlay[weak_mask], image[weak_mask])


def test_summarize_perturbation_scores_reports_sensitivity():
    evaluations = {
        "111": fake_evaluation({"scratches_cracks": 0.50}),
        "000": fake_evaluation({"scratches_cracks": 0.20}),
        "100": fake_evaluation({"scratches_cracks": 0.45}),
        "011": fake_evaluation({"scratches_cracks": 0.30}),
    }
    summary = summarize_perturbation_scores(
        evaluations,
        criterion="scratches_cracks",
        reference_key="111",
        all_masked_key="000",
    )
    assert summary["unique_masks_evaluated"] == 4
    assert summary["reference_score_points"] == pytest.approx(50.0)
    assert summary["all_masked_score_points"] == pytest.approx(20.0)
    assert summary["all_masked_delta_points"] == pytest.approx(-30.0)
    assert summary["min_score_points"] == pytest.approx(20.0)
    assert summary["max_score_points"] == pytest.approx(50.0)
    assert summary["changed_count"] == 3
    assert summary["changed_threshold_points"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# LIME fitting
# ---------------------------------------------------------------------------
def test_explain_criteria_uses_one_shared_neighborhood_for_all_criteria():
    image = textured_image()
    params = LimeParameters(
        num_perturbations=20,
        num_superpixels=4,
        seed=42,
        mask_mode="mean",
        weak_threshold=0.01,
        jpeg_quality=95,
    )
    segments = segment_image(image, params)
    num_features = int(segments.max()) + 1
    calls: list[str] = []

    def evaluate_mask(key: str, perturbed: np.ndarray) -> MaskEvaluation:
        assert perturbed.shape == image.shape
        calls.append(key)
        # Deterministic score function with distinct weights per criterion.
        bits = [int(bit) for bit in key]
        scratches = 0.05 + 0.08 * sum(bit * (i + 1) for i, bit in enumerate(bits))
        stains = 0.90 - 0.08 * sum(bit * (i + 1) for i, bit in enumerate(bits))
        return fake_evaluation(
            {
                "scratches_cracks": scratches,
                "stains": stains,
            }
        )

    results = explain_criteria(
        image_rgb=image,
        segments=segments,
        parameters=params,
        criteria=("scratches_cracks", "stains"),
        initial_evaluations={},
        evaluate_mask=evaluate_mask,
    )
    assert set(results) == {"scratches_cracks", "stains"}
    # Same unique masks shared by both criteria: no second evaluation pass.
    assert len(calls) == len(set(calls))
    expected_keys = {mask_key(row) for row in generate_lime_mask_matrix(20, num_features, 42)}
    assert set(calls) == expected_keys
    scratches = results["scratches_cracks"]
    stains = results["stains"]
    assert scratches.r2 > 0.8
    assert stains.r2 > 0.8
    assert 0.7 <= scratches.local_pred_probability <= 0.9
    # Positive weights for scratches, negative weights for stains.
    assert any(item["direction"] == "positive" for item in scratches.contributions)
    assert any(item["direction"] == "negative" for item in stains.contributions)
    assert scratches.top_regions[0]["rank"] == 1
    assert len(scratches.top_regions) <= 3
    assert all(isinstance(c, str) and c for c in LIME_CAVEATS)


# ---------------------------------------------------------------------------
# Gemini evaluator
# ---------------------------------------------------------------------------
def test_gemini_evaluator_refuses_mock_and_unconfigured_modes(tmp_path):
    for settings in (
        make_settings(tmp_path, gemini_mock_mode=True),
        make_settings(tmp_path, gemini_api_key=None),
    ):
        evaluator = GeminiImageEvaluator(settings, client=FakeClient([]))
        available, reason = evaluator.availability()
        assert available is False
        assert reason == LIME_LIVE_REQUIRED_CODE
        with pytest.raises(GeminiNotConfiguredError) as excinfo:
            evaluator.evaluate_image_bytes(b"fake-image-bytes")
        assert excinfo.value.code == LIME_LIVE_REQUIRED_CODE


def test_gemini_evaluator_reuses_exact_normal_prompt_and_model(tmp_path):
    settings = make_settings(tmp_path)
    answers = {
        key: FakeAnswer(type="noul", noul=0.42, confidence=0.8)
        for key in ALL_QUESTION_KEYS
    }
    client = FakeClient([FakeResponse(answers)])
    evaluator = GeminiImageEvaluator(settings, client=client, sleep=lambda _: None)
    image_bytes = encode_rgb_jpeg(textured_image(), 95)
    result = evaluator.evaluate_image_bytes(image_bytes, "image/jpeg", label="test")
    assert result.is_mock is False
    assert result.mode == "live"
    assert result.model == settings.gemini_model
    assert result.scores["scratches_cracks"].probability == 0.42
    assert len(client.decisions.calls) == 1
    request = client.decisions.calls[0]
    assert request["model"] == settings.gemini_model
    assert request["input"][0] == {"type": "text", "text": CROP_CONTEXT_TEXT}
    image_part = request["input"][1]
    assert image_part["type"] == "image"
    assert image_part["mime_type"] == "image/jpeg"
    assert image_part["resolution"] == IMAGE_RESOLUTION
    assert base64.b64decode(image_part["data"]) == image_bytes
    assert request["questions"] == build_inspection_questions()
    assert len(request["questions"]) == len(ALL_QUESTION_KEYS)


def test_gemini_evaluator_surfaces_quota_error_without_simulating(tmp_path):
    settings = make_settings(tmp_path, lime_max_retries=0)
    error = GeminiQuotaExceededError("quota exceeded", status_code=429)
    error.retry_after_seconds = None

    class FailingDecisions:
        def create(self, **kwargs: Any) -> Any:
            raise error

    client = SimpleNamespace(decisions=FailingDecisions())
    evaluator = GeminiImageEvaluator(settings, client=client, sleep=lambda _: None)
    with pytest.raises(GeminiQuotaExceededError):
        evaluator.evaluate_image_bytes(encode_rgb_jpeg(textured_image(), 95))
