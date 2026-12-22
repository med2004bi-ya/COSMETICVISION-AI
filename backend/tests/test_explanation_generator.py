"""Unit tests for deterministic French XAI explanation generation."""

from __future__ import annotations

from app.services.decision_engine import DecisionThresholds, evaluate_decision
from app.services.explanation_generator import (
    build_criteria_results,
    build_decision_reasons,
    generate_explanation,
    thresholds_to_snapshot,
)
from app.services.questions import ALL_QUESTION_KEYS, CLARITY_QUESTION_KEY

THRESHOLDS = DecisionThresholds(
    defect_non_conforme=0.75,
    defect_verifier=0.35,
    clarity_insufficient=0.50,
)


def _scores(**overrides: float) -> dict[str, dict[str, float]]:
    values = {key: 0.05 for key in ALL_QUESTION_KEYS}
    values.update(overrides)
    return {
        key: {"probability": value, "confidence": round(max(value, 1.0 - value), 4)}
        for key, value in values.items()
    }


def _build(scores, *, verdict=None, detected=None, fallback_reason=None, error_code=None):
    outcome = (
        evaluate_decision(scores, THRESHOLDS)
        if verdict is None
        else None
    )
    final_verdict = verdict if verdict is not None else outcome.verdict
    final_detected = detected if detected is not None else (outcome.detected_defects if outcome else ())
    raw_reasons = list(outcome.reasons) if outcome is not None else []
    if fallback_reason:
        raw_reasons = [fallback_reason]
    elif error_code:
        raw_reasons = [f"gemini_error:{error_code}"]
    criteria = build_criteria_results(
        scores,
        verdict=final_verdict,
        detected_defects=final_detected,
        thresholds=THRESHOLDS,
        fallback_reason=fallback_reason,
        gemini_error_code=error_code,
    )
    reasons = build_decision_reasons(raw_reasons)
    return criteria, reasons, final_verdict, final_detected, outcome


def _criterion(criteria, key):
    return next(item for item in criteria if item["key"] == key)


def test_conforming_product_explains_all_criteria_without_inventing_confidence():
    criteria, reasons, verdict, detected, outcome = _build(_scores())
    assert verdict == "CONFORME"
    assert len(criteria) == 7
    for key in ALL_QUESTION_KEYS:
        item = _criterion(criteria, key)
        assert item["available"] is True
        assert item["probability"] == 0.05
        assert item["confidence"] is not None
        if key == CLARITY_QUESTION_KEY:
            assert item["result"] == "qualite_acceptable"
        else:
            assert item["result"] == "conforme"
    assert [reason["code"] for reason in reasons] == [
        "all_defects_below_threshold",
        "clarity_acceptable",
    ]

    text = generate_explanation(
        verdict=verdict,
        severity=outcome.severity,
        criteria=criteria,
        decision_reasons=reasons,
        is_mock=False,
        decision_source="gemini",
    )
    assert "Verdict CONFORME" in text
    assert "Critères conformes" in text
    assert "Rayures et fissures" in text
    assert "Qualité et visibilité de l'image" in text
    assert "preuve causale" in text
    assert "raisonnement interne de Gemini" in text
    assert "pas des probabilités calibrées" in text
    assert "localise le flacon, pas le défaut" in text


def test_non_conforming_product_lists_confirmed_defect_and_others_below_threshold():
    scores = _scores(scratches_cracks=0.90)
    criteria, reasons, verdict, detected, outcome = _build(scores)
    assert verdict == "NON_CONFORME"
    assert detected == ("scratches_cracks",)
    scratches = _criterion(criteria, "scratches_cracks")
    assert scratches["result"] == "defaut_confirme"
    assert scratches["flagged"] is True
    assert scratches["probability"] == 0.90
    assert _criterion(criteria, "deformation")["result"] == "sous_le_seuil"
    assert _criterion(criteria, CLARITY_QUESTION_KEY)["result"] == "qualite_acceptable"

    assert reasons[0]["code"] == "defect_above_non_conforme"
    assert reasons[0]["criterion"] == "scratches_cracks"
    assert reasons[0]["probability"] == 0.90
    assert reasons[0]["threshold"] == 0.75
    assert "Rayures et fissures" in reasons[0]["text_fr"]

    text = generate_explanation(
        verdict=verdict,
        severity=outcome.severity,
        criteria=criteria,
        decision_reasons=reasons,
        is_mock=False,
        decision_source="gemini",
    )
    assert "Verdict NON_CONFORME" in text
    assert "Défauts retenus : Rayures et fissures" in text
    assert "0,900" in text
    assert "Critères sous le seuil de vérification" in text
    assert "preuve causale" in text


def test_clarity_gate_never_presents_defect_signal_as_confirmed():
    scores = _scores(image_clarity_insufficient=0.90, scratches_cracks=0.80)
    criteria, reasons, verdict, detected, outcome = _build(scores)
    assert verdict == "A_VERIFIER"
    clarity = _criterion(criteria, CLARITY_QUESTION_KEY)
    assert clarity["result"] == "qualite_insuffisante"
    scratches = _criterion(criteria, "scratches_cracks")
    assert scratches["result"] == "signal_non_confirme"
    assert scratches["flagged"] is True
    assert "qualité d'image insuffisante" in scratches["note"]

    codes = [reason["code"] for reason in reasons]
    assert "clarity_insufficient" in codes
    assert "defect_signal_not_confirmed_due_to_clarity" in codes
    clarity_reason = next(item for item in reasons if item["code"] == "clarity_insufficient")
    assert clarity_reason["criterion"] == CLARITY_QUESTION_KEY
    assert clarity_reason["probability"] == 0.90
    assert clarity_reason["threshold"] == 0.50

    text = generate_explanation(
        verdict=verdict,
        severity=outcome.severity,
        criteria=criteria,
        decision_reasons=reasons,
        is_mock=False,
        decision_source="gemini",
    )
    assert "qualité d'image est jugée insuffisante" in text
    assert "Défauts retenus" not in text
    assert "Signal non confirmé" in text or "signal n'est pas confirmé" in text


def test_suspicious_defect_requires_human_verification():
    criteria, reasons, verdict, detected, outcome = _build(_scores(stains=0.47))
    assert verdict == "A_VERIFIER"
    stains = _criterion(criteria, "stains")
    assert stains["result"] == "defaut_a_verifier"
    assert stains["flagged"] is True
    assert reasons[0]["code"] == "defect_requires_verification"
    assert reasons[0]["criterion"] == "stains"
    assert reasons[0]["threshold"] == 0.35

    text = generate_explanation(
        verdict=verdict,
        severity=outcome.severity,
        criteria=criteria,
        decision_reasons=reasons,
        is_mock=False,
        decision_source="gemini",
    )
    assert "Critères nécessitant une vérification" in text
    assert "Taches" in text


def test_missing_and_invalid_scores_are_marked_not_evaluated_without_invention():
    scores = _scores()
    del scores["deformation"]
    scores["stains"] = {"probability": "not-a-number", "confidence": 0.9}
    criteria, reasons, verdict, detected, outcome = _build(scores)
    assert verdict == "A_VERIFIER"
    deformation = _criterion(criteria, "deformation")
    assert deformation["result"] == "non_evalue"
    assert deformation["available"] is False
    assert deformation["probability"] is None
    assert deformation["confidence"] is None
    stains = _criterion(criteria, "stains")
    assert stains["result"] == "non_evalue"
    assert stains["probability"] is None

    codes = [reason["code"] for reason in reasons]
    assert codes == ["missing_answers", "invalid_scores"]
    missing = reasons[0]
    assert missing["keys"] == ["deformation"]
    assert "Déformation" in missing["text_fr"]
    invalid = reasons[1]
    assert invalid["keys"] == ["stains"]
    assert "Taches" in invalid["text_fr"]

    # A valid defect below threshold is not called "conforme" when the overall
    # decision is blocked by missing/invalid answers.
    assert _criterion(criteria, "scratches_cracks")["result"] == "sous_le_seuil"

    text = generate_explanation(
        verdict=verdict,
        severity=outcome.severity,
        criteria=criteria,
        decision_reasons=reasons,
        is_mock=False,
        decision_source="gemini",
    )
    assert "Critères non évalués" in text
    assert "Déformation" in text
    assert "Taches" in text
    assert "Défauts retenus" not in text


def test_missing_confidence_is_not_invented():
    scores = _scores()
    scores["leakage"] = {"probability": 0.05}
    criteria, _reasons, _verdict, _detected, outcome = _build(
        scores, verdict="A_VERIFIER", detected=()
    )
    leakage = _criterion(criteria, "leakage")
    assert leakage["available"] is True
    assert leakage["probability"] == 0.05
    assert leakage["confidence"] is None
    assert "absent ou invalide" in leakage["uncertainty_note"]

    text = generate_explanation(
        verdict="A_VERIFIER",
        severity=outcome.severity if outcome else "LOW",
        criteria=criteria,
        decision_reasons=[],
        is_mock=False,
        decision_source="gemini",
    )
    assert "ne sont pas des probabilités calibrées" in text


def test_fallback_without_crop_explains_absence_of_decision_without_inventing_defects():
    criteria, reasons, _verdict, _detected, _outcome = _build(
        {}, verdict="A_VERIFIER", detected=(), fallback_reason="no_acceptable_crop"
    )
    assert all(item["result"] == "non_evalue" for item in criteria)
    assert all(item["probability"] is None for item in criteria)
    assert reasons[0]["code"] == "no_acceptable_crop"
    text = generate_explanation(
        verdict="A_VERIFIER",
        severity="LOW",
        criteria=criteria,
        decision_reasons=reasons,
        is_mock=False,
        decision_source="fallback",
    )
    assert "Aucune décision automatisée fiable" in text
    assert "Aucun crop acceptable" in text
    assert "Aucun défaut n'est déduit" in text
    assert "Défauts retenus" not in text


def test_gemini_error_reason_is_structured_and_not_raw_path_or_key():
    criteria, reasons, _verdict, _detected, _outcome = _build(
        {}, verdict="A_VERIFIER", detected=(), error_code="quota_exceeded"
    )
    assert all(item["result"] == "non_evalue" for item in criteria)
    assert "indisponible (code : quota_exceeded)" in criteria[0]["uncertainty_note"]
    assert reasons[0]["code"] == "gemini_error"
    assert "quota_exceeded" in reasons[0]["text_fr"]
    text = generate_explanation(
        verdict="A_VERIFIER",
        severity="LOW",
        criteria=criteria,
        decision_reasons=reasons,
        is_mock=False,
        decision_source="fallback",
    )
    assert "quota_exceeded" in text
    assert "A_VERIFIER" in text


def test_mock_result_is_explicitly_labelled_simulated():
    criteria, reasons, verdict, _detected, outcome = _build(_scores(scratches_cracks=0.88))
    text = generate_explanation(
        verdict=verdict,
        severity=outcome.severity,
        criteria=criteria,
        decision_reasons=reasons,
        is_mock=True,
        decision_source="simulated",
    )
    assert "SIMULÉ" in text
    assert "aucune prédiction réelle de l'IA" in text


def test_custom_threshold_snapshot_and_comparisons_use_decision_values():
    custom = DecisionThresholds(
        defect_non_conforme=0.60, defect_verifier=0.20, clarity_insufficient=0.40
    )
    snapshot = thresholds_to_snapshot(custom)
    assert snapshot["defect_non_conforme"] == 0.60
    assert snapshot["defect_verifier"] == 0.20
    assert snapshot["clarity_insufficient"] == 0.40
    assert snapshot["calibrated"] is False
    assert snapshot["source"] == "snapshot_at_decision_time"

    scores = _scores(stains=0.65)
    outcome = evaluate_decision(scores, custom)
    assert outcome.verdict == "NON_CONFORME"
    criteria = build_criteria_results(
        scores,
        verdict=outcome.verdict,
        detected_defects=outcome.detected_defects,
        thresholds=custom,
    )
    stains = _criterion(criteria, "stains")
    assert stains["result"] == "defaut_confirme"
    assert "0,60" in stains["threshold_comparison"]
    reasons = build_decision_reasons(outcome.reasons)
    assert reasons[0]["threshold"] == 0.60


def test_unclassified_reason_is_kept_verbatim_without_fabrication():
    reasons = build_decision_reasons(["some_future_rule: raw detail"])
    assert len(reasons) == 1
    assert reasons[0]["code"] == "some_future_rule"
    assert reasons[0]["text_fr"] == "Raison enregistrée : some_future_rule: raw detail."
