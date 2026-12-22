"""Offline tests for LIME stability metrics."""

from __future__ import annotations

from app.services.lime_evaluation import (
    compute_stability_metrics,
    spearman_rank_correlation,
)


def _run(seed, contributions, reference_probability=0.42):
    return {
        "seed": seed,
        "reference_probability": reference_probability,
        "contributions": [
            {
                "superpixel_id": index,
                "contribution": value,
                "direction": "positive" if value > 0.01 else "negative" if value < -0.01 else "weak",
            }
            for index, value in enumerate(contributions)
        ],
    }


def test_spearman_handles_identical_inverse_ties_and_constant_vectors():
    assert spearman_rank_correlation([1, 2, 3], [10, 20, 30]) == 1.0
    assert spearman_rank_correlation([1, 2, 3], [30, 20, 10]) == -1.0
    assert spearman_rank_correlation([1, 1, 2], [1, 2, 3]) == 0.8660254037844387
    assert spearman_rank_correlation([1, 1, 1], [1, 2, 3]) is None
    assert spearman_rank_correlation([1], [1]) is None
    assert spearman_rank_correlation([1, 2], [1, 2, 3]) is None


def test_stability_metrics_compare_repeated_runs_without_inventing_values():
    runs = [
        _run(42, [0.20, -0.10, 0.02], reference_probability=0.42),
        _run(43, [0.18, -0.12, 0.03], reference_probability=0.44),
        _run(44, [0.19, -0.09, 0.02], reference_probability=0.40),
    ]
    metrics = compute_stability_metrics(runs)
    assert metrics["runs"] == 3
    assert metrics["seeds"] == [42, 43, 44]
    assert metrics["score_std_points"] > 0
    assert metrics["mean_abs_contribution_delta_points"] > 0
    assert metrics["max_abs_contribution_delta_points"] >= metrics["mean_abs_contribution_delta_points"]
    assert -1.0 <= metrics["mean_rank_correlation"] <= 1.0
    assert metrics["sign_agreement_rate"] == 1.0
    assert metrics["top_region_match_rate"] == 1.0
    assert metrics["stable_top_region"] is True


def test_stability_metrics_single_run_and_empty_input_keep_unknowns_null():
    single = compute_stability_metrics(
        [_run(42, [0.20, -0.10], reference_probability=0.42)]
    )
    assert single["runs"] == 1
    assert single["score_std_points"] == 0.0
    assert single["mean_abs_contribution_delta_points"] is None
    assert single["max_abs_contribution_delta_points"] is None
    assert single["mean_rank_correlation"] is None
    assert single["sign_agreement_rate"] is None
    assert single["top_region_match_rate"] is None
    assert single["stable_top_region"] is None

    empty = compute_stability_metrics([])
    assert empty["runs"] == 0
    assert empty["seeds"] == []
    assert empty["score_std_points"] is None
    assert empty["stable_top_region"] is None


def test_stability_metrics_accept_summary_scores_and_detect_unstable_top_region():
    runs = [
        {
            "seed": 1,
            "perturbation_summary": {"reference_probability": 0.40},
            "contributions": [
                {"superpixel_id": 0, "contribution": 0.30, "direction": "positive"},
                {"superpixel_id": 1, "contribution": -0.10, "direction": "negative"},
            ],
        },
        {
            "seed": 2,
            "perturbation_summary": {"reference_score_points": 44.0},
            "contributions": [
                {"superpixel_id": 0, "contribution": 0.05, "direction": "positive"},
                {"superpixel_id": 1, "contribution": -0.25, "direction": "negative"},
            ],
        },
    ]
    metrics = compute_stability_metrics(runs)
    assert metrics["top_region_match_rate"] == 0.0
    assert metrics["stable_top_region"] is False
    assert metrics["mean_abs_contribution_delta_points"] == 20.0
    assert metrics["max_abs_contribution_delta_points"] == 25.0
    assert metrics["sign_agreement_rate"] == 1.0
    assert metrics["mean_rank_correlation"] == -1.0
    assert metrics["score_std_points"] == 2.0
