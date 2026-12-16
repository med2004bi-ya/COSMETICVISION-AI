"""Unit tests for the decision engine (thresholds and verdict logic)."""

from __future__ import annotations

import pytest

from app.config import Settings
from app.services.decision_engine import (
    DecisionOutcome,
    DecisionThresholds,
    evaluate_decision,
    verifier_outcome,
)
from app.services.questions import (
    ALL_QUESTION_KEYS,
    CLARITY_QUESTION_KEY,
    DEFECT_QUESTION_KEYS,
    QUESTION_LABELS,
)

DEFAULT_THRESHOLDS = DecisionThresholds(defect_non_conforme=0.75, defect_verifier=0.35, clarity_insufficient=0.50)


def make_scores(defect_probability: float = 0.05, clarity_probability: float = 0.05, **overrides: float) -> dict:
    probabilities = {key: defect_probability for key in DEFECT_QUESTION_KEYS}
    probabilities[CLARITY_QUESTION_KEY] = clarity_probability
    probabilities.update(overrides)
    return {
        key: {"probability": value, "confidence": round(max(value, 1 - value), 4)}
        for key, value in probabilities.items()
    }


def test_clean_bottle_is_conforme():
    outcome = evaluate_decision(make_scores(0.05, 0.04), DEFAULT_THRESHOLDS)
    assert outcome.verdict == "CONFORME"
    assert outcome.severity == "NONE"
    assert outcome.detected_defects == ()
    assert outcome.is_conforming is True
    assert outcome.max_defect_probability == pytest.approx(0.05)
    assert outcome.clarity_probability == pytest.approx(0.04)
    assert any(reason.startswith("all_defects_below_threshold") for reason in outcome.reasons)


def test_all_defects_just_below_verifier_threshold_is_conforme():
    outcome = evaluate_decision(make_scores(0.349, 0.499), DEFAULT_THRESHOLDS)
    assert outcome.verdict == "CONFORME"
    assert outcome.severity == "NONE"
    assert outcome.detected_defects == ()


def test_defect_at_non_conforme_threshold_is_non_conforme():
    outcome = evaluate_decision(make_scores(0.05, 0.05, scratches_cracks=0.75), DEFAULT_THRESHOLDS)
    assert outcome.verdict == "NON_CONFORME"
    assert outcome.severity == "HIGH"
    assert outcome.detected_defects == ("scratches_cracks",)
    assert any("scratches_cracks" in r and "defect_above_non_conforme" in r for r in outcome.reasons)


def test_multiple_simultaneous_defects_are_all_reported():
    outcome = evaluate_decision(
        make_scores(0.05, 0.05, scratches_cracks=0.92, stains=0.50, leakage=0.36, cap_closure=0.77),
        DEFAULT_THRESHOLDS,
    )
    assert outcome.verdict == "NON_CONFORME"
    assert outcome.severity == "HIGH"
    # All defects above the verification threshold, strongest first.
    assert outcome.detected_defects == ("scratches_cracks", "cap_closure", "stains", "leakage")
    assert any("additional_defect_above_verifier: stains" in r for r in outcome.reasons)
    assert any("additional_defect_above_verifier: leakage" in r for r in outcome.reasons)


def test_defect_at_verifier_threshold_is_a_verifier():
    outcome = evaluate_decision(make_scores(0.05, 0.05, deformation=0.35), DEFAULT_THRESHOLDS)
    assert outcome.verdict == "A_VERIFIER"
    assert outcome.severity == "MEDIUM"
    assert outcome.detected_defects == ("deformation",)
    assert any("defect_requires_verification: deformation" in r for r in outcome.reasons)


def test_defect_in_middle_range_is_a_verifier():
    outcome = evaluate_decision(make_scores(0.05, 0.05, label_damage=0.60), DEFAULT_THRESHOLDS)
    assert outcome.verdict == "A_VERIFIER"
    assert outcome.severity == "MEDIUM"
    assert outcome.detected_defects == ("label_damage",)


def test_insufficient_clarity_is_a_verifier_even_with_clean_defects():
    outcome = evaluate_decision(make_scores(0.02, 0.50), DEFAULT_THRESHOLDS)
    assert outcome.verdict == "A_VERIFIER"
    assert outcome.severity == "LOW"
    assert outcome.detected_defects == ()
    assert any(reason.startswith("clarity_insufficient") for reason in outcome.reasons)


def test_clarity_gate_takes_precedence_over_high_defect_score():
    outcome = evaluate_decision(make_scores(0.05, 0.83, cap_closure=0.90), DEFAULT_THRESHOLDS)
    assert outcome.verdict == "A_VERIFIER"
    assert outcome.severity == "MEDIUM"
    # Defect signal is recorded for the human reviewer but not confirmed.
    assert outcome.detected_defects == ("cap_closure",)
    assert any("clarity_insufficient" in r for r in outcome.reasons)
    assert any("defect_signal_not_confirmed_due_to_clarity: cap_closure" in r for r in outcome.reasons)


def test_missing_defect_answer_is_a_verifier_never_conforme():
    scores = make_scores(0.01, 0.01)
    del scores["leakage"]
    outcome = evaluate_decision(scores, DEFAULT_THRESHOLDS)
    assert outcome.verdict == "A_VERIFIER"
    assert outcome.severity == "LOW"
    assert any("missing_answers: leakage" in r for r in outcome.reasons)


def test_missing_clarity_answer_is_a_verifier():
    scores = make_scores(0.01, 0.01)
    del scores[CLARITY_QUESTION_KEY]
    outcome = evaluate_decision(scores, DEFAULT_THRESHOLDS)
    assert outcome.verdict == "A_VERIFIER"
    assert any("missing_answers" in r and CLARITY_QUESTION_KEY in r for r in outcome.reasons)


def test_missing_answers_keep_valid_flagged_defects_for_review():
    scores = make_scores(0.05, 0.05, scratches_cracks=0.80)
    del scores["leakage"]
    outcome = evaluate_decision(scores, DEFAULT_THRESHOLDS)
    assert outcome.verdict == "A_VERIFIER"
    assert outcome.detected_defects == ("scratches_cracks",)


@pytest.mark.parametrize(
    "bad_value",
    [
        {"probability": None, "confidence": 0.5},
        {"probability": float("nan"), "confidence": 0.5},
        {"probability": float("inf"), "confidence": 0.5},
        {"probability": 1.2, "confidence": 0.5},
        {"probability": -0.01, "confidence": 0.5},
        {"probability": "0.10", "confidence": 0.9},
        {"probability": True, "confidence": 0.9},
        {"confidence": 0.9},
        "0.1",
        None,
    ],
)
def test_invalid_score_value_is_a_verifier(bad_value):
    scores = make_scores(0.02, 0.02)
    scores["stains"] = bad_value
    outcome = evaluate_decision(scores, DEFAULT_THRESHOLDS)
    assert outcome.verdict == "A_VERIFIER"
    assert outcome.severity == "LOW"
    assert any("invalid_scores: stains" in r for r in outcome.reasons)


@pytest.mark.parametrize("payload", [None, [], "scores", 42])
def test_non_mapping_payload_is_a_verifier(payload):
    outcome = evaluate_decision(payload, DEFAULT_THRESHOLDS)
    assert outcome.verdict == "A_VERIFIER"
    assert outcome.severity == "LOW"
    assert outcome.reasons == ("invalid_scores: score payload is not a mapping",)


def test_empty_scores_is_a_verifier():
    outcome = evaluate_decision({}, DEFAULT_THRESHOLDS)
    assert outcome.verdict == "A_VERIFIER"
    assert any("missing_answers" in r for r in outcome.reasons)


def test_thresholds_are_configurable():
    strict = DecisionThresholds(defect_non_conforme=0.90, defect_verifier=0.50, clarity_insufficient=0.70)

    assert evaluate_decision(make_scores(0.05, 0.05, scratches_cracks=0.80), strict).verdict == "A_VERIFIER"
    assert evaluate_decision(make_scores(0.05, 0.05, scratches_cracks=0.80), strict).severity == "MEDIUM"
    assert evaluate_decision(make_scores(0.05, 0.05, scratches_cracks=0.90), strict).verdict == "NON_CONFORME"
    assert evaluate_decision(make_scores(0.05, 0.05, scratches_cracks=0.49), strict).verdict == "CONFORME"
    clarity = evaluate_decision(make_scores(0.02, 0.65), strict)
    assert clarity.verdict == "CONFORME"  # 0.65 < 0.70 clarity threshold
    assert evaluate_decision(make_scores(0.02, 0.70), strict).verdict == "A_VERIFIER"


def test_threshold_validation():
    with pytest.raises(ValueError):
        DecisionThresholds(defect_non_conforme=0.5, defect_verifier=0.6)
    with pytest.raises(ValueError):
        DecisionThresholds(defect_non_conforme=1.5)
    with pytest.raises(ValueError):
        DecisionThresholds(clarity_insufficient=-0.1)
    with pytest.raises(ValueError):
        DecisionThresholds(clarity_insufficient=float("nan"))


def test_thresholds_from_settings():
    settings = Settings(
        _env_file=None,
        defect_non_conforme_threshold=0.8,
        defect_verifier_threshold=0.4,
        clarity_insufficient_threshold=0.6,
    )
    thresholds = DecisionThresholds.from_settings(settings)
    assert thresholds.defect_non_conforme == 0.8
    assert thresholds.defect_verifier == 0.4
    assert thresholds.clarity_insufficient == 0.6


def test_default_thresholds_match_specification():
    thresholds = DecisionThresholds()
    assert thresholds.defect_non_conforme == 0.75
    assert thresholds.defect_verifier == 0.35
    assert thresholds.clarity_insufficient == 0.50


def test_verifier_outcome_helper_for_missing_crop_or_api_failure():
    outcome = verifier_outcome("no_acceptable_crop: sharpness too low")
    assert outcome.verdict == "A_VERIFIER"
    assert outcome.severity == "LOW"
    assert outcome.detected_defects == ()
    assert outcome.reasons == ("no_acceptable_crop: sharpness too low",)
    assert outcome.is_conforming is False


def test_outcome_summary_is_json_friendly():
    outcome = evaluate_decision(make_scores(0.05, 0.05, stains=0.8), DEFAULT_THRESHOLDS)
    summary = outcome.to_summary_dict()
    assert summary["verdict"] == "NON_CONFORME"
    assert summary["severity"] == "HIGH"
    assert summary["detected_defects"] == ["stains"]
    assert isinstance(summary["reasons"], list)


def test_every_question_key_has_a_label():
    assert set(ALL_QUESTION_KEYS) == set(QUESTION_LABELS)
    assert isinstance(DEFAULT_THRESHOLDS, DecisionThresholds)
    outcome = verifier_outcome("x")
    assert isinstance(outcome, DecisionOutcome)
    assert outcome.verdict == "A_VERIFIER"
