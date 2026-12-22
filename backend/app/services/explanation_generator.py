"""Deterministic French textual explainability for the XAI module.

Nothing in this module calls an LLM: every sentence is derived from the
structured inspection results (verdict, per-criterion scores, thresholds and
decision-engine reasons). The generated text is therefore a restitution of
structured evidence, never Gemini internal reasoning or a causal proof.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

from .decision_engine import DecisionThresholds
from .questions import (
    ALL_QUESTION_KEYS,
    CLARITY_QUESTION_KEY,
    DEFECT_QUESTION_KEYS,
)

SCHEMA_VERSION = "1.0"

CRITERION_LABELS_FR: dict[str, str] = {
    "scratches_cracks": "Rayures et fissures",
    "deformation": "Déformation",
    "cap_closure": "Bouchon et fermeture",
    "label_damage": "État et position de l'étiquette",
    "stains": "Taches",
    "leakage": "Fuite visible",
    "image_clarity_insufficient": "Qualité et visibilité de l'image",
}

CRITERION_KIND: dict[str, str] = {
    **{key: "defect" for key in DEFECT_QUESTION_KEYS},
    CLARITY_QUESTION_KEY: "image_quality",
}

RESULT_LABELS_FR: dict[str, str] = {
    "defaut_confirme": "Défaut confirmé",
    "defaut_a_verifier": "Défaut à vérifier",
    "signal_non_confirme": "Signal non confirmé",
    "sous_le_seuil": "Sous le seuil de vérification",
    "conforme": "Conforme",
    "qualite_insuffisante": "Qualité d'image insuffisante",
    "qualite_acceptable": "Qualité d'image acceptable",
    "non_evalue": "Non évalué",
}

VERDICT_LABELS_FR: dict[str, str] = {
    "CONFORME": "CONFORME",
    "NON_CONFORME": "NON_CONFORME",
    "A_VERIFIER": "A_VERIFIER",
}

SEVERITY_LABELS_FR: dict[str, str] = {
    "NONE": "aucune",
    "LOW": "faible",
    "MEDIUM": "moyenne",
    "HIGH": "élevée",
}

SCORE_INTERPRETATION = (
    "P(vrai) et indice de confiance déclarés par l'API ; ce ne sont pas des "
    "probabilités calibrées."
)

_RATIO_LABELS = (
    "Cette justification est générée automatiquement à partir des résultats "
    "structurés et des règles de décision. Elle ne constitue ni une preuve "
    "causale ni le raisonnement interne de Gemini. Les scores P(vrai) et "
    "indices de confiance ne sont pas des probabilités calibrées. Aucune "
    "localisation précise du défaut n'est disponible : la boîte YOLO localise "
    "le flacon, pas le défaut."
)

_P_OPERATOR_RE = re.compile(
    r"P=([0-9]*\.?[0-9]+)\s*(>=|<)\s*([0-9]*\.?[0-9]+)"
)
_MAX_OPERATOR_RE = re.compile(
    r"max=([0-9]*\.?[0-9]+)\s*(>=|<)\s*([0-9]*\.?[0-9]+)"
)


def _valid_unit_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and 0.0 <= float(value) <= 1.0
    )


def _fr(value: float, digits: int = 2) -> str:
    return f"{float(value):.{digits}f}".replace(".", ",")


def criterion_label(key: str) -> str:
    """French label for a stable question key (falls back to the key)."""
    return CRITERION_LABELS_FR.get(key, key)


def thresholds_to_snapshot(thresholds: DecisionThresholds) -> dict[str, Any]:
    """JSON-safe snapshot of the thresholds used for one decision."""
    return {
        "defect_non_conforme": float(thresholds.defect_non_conforme),
        "defect_verifier": float(thresholds.defect_verifier),
        "clarity_insufficient": float(thresholds.clarity_insufficient),
        "source": "snapshot_at_decision_time",
        "calibrated": False,
    }


def _score_entry(scores: Any, key: str) -> tuple[float | None, float | None]:
    """Return validated ``(probability, confidence)`` or ``None`` when invalid."""
    if not isinstance(scores, Mapping):
        return None, None
    entry = scores.get(key)
    if not isinstance(entry, Mapping):
        return None, None
    probability = entry.get("probability")
    if not _valid_unit_number(probability):
        return None, None
    confidence = entry.get("confidence")
    if not _valid_unit_number(confidence):
        confidence = None
    return float(probability), (float(confidence) if confidence is not None else None)


def build_criteria_results(
    defect_scores: Any,
    *,
    verdict: str,
    detected_defects: Sequence[str],
    thresholds: DecisionThresholds,
    fallback_reason: str | None = None,
    gemini_error_code: str | None = None,
) -> list[dict[str, Any]]:
    """Build the structured result of each of the 7 criteria.

    No score is invented: missing or invalid entries become ``non_evalue`` and
    confidence is only included when it is genuinely present and valid.
    """
    detected = {str(item) for item in (detected_defects or [])}
    clarity_probability, clarity_confidence = _score_entry(
        defect_scores, CLARITY_QUESTION_KEY
    )
    clarity_gate = (
        clarity_probability is not None
        and clarity_probability >= thresholds.clarity_insufficient
    )

    results: list[dict[str, Any]] = []
    for key in ALL_QUESTION_KEYS:
        kind = CRITERION_KIND[key]
        probability, confidence = _score_entry(defect_scores, key)
        label = criterion_label(key)
        item: dict[str, Any] = {
            "key": key,
            "label": label,
            "kind": kind,
            "available": probability is not None,
            "probability": probability,
            "confidence": confidence,
            "flagged": key in detected if kind == "defect" else clarity_gate,
        }

        if kind == "defect":
            item["thresholds"] = {
                "defect_verifier": float(thresholds.defect_verifier),
                "defect_non_conforme": float(thresholds.defect_non_conforme),
            }
        else:
            item["thresholds"] = {
                "clarity_insufficient": float(thresholds.clarity_insufficient),
            }

        if probability is None:
            if fallback_reason == "no_acceptable_crop":
                note = "Aucun crop acceptable sélectionné : critère non évalué."
            elif fallback_reason == "crop_file_missing":
                note = "Fichier du crop sélectionné introuvable : critère non évalué."
            elif gemini_error_code:
                note = (
                    f"Analyse Gemini indisponible (code : {gemini_error_code}) : "
                    "critère non évalué."
                )
            else:
                note = "Score absent ou invalide : critère non évalué."
            item.update(
                {
                    "result": "non_evalue",
                    "result_label": RESULT_LABELS_FR["non_evalue"],
                    "threshold_comparison": None,
                    "uncertainty_note": note,
                    "note": note,
                }
            )
            results.append(item)
            continue

        if confidence is not None:
            uncertainty_note = (
                "Indice de confiance API renseigné mais non calibré ; aucune "
                "intervalle de confiance n'est fourni."
            )
        else:
            uncertainty_note = (
                "Indice de confiance API absent ou invalide ; la probabilité "
                "P(vrai) reste non calibrée."
            )

        if kind == "image_quality":
            if probability >= thresholds.clarity_insufficient:
                result = "qualite_insuffisante"
                comparison = (
                    f"P(vrai) = {_fr(probability, 3)} ≥ "
                    f"{_fr(thresholds.clarity_insufficient)} (seuil de qualité insuffisante)"
                )
                note = (
                    "Qualité d'image jugée insuffisante : aucun verdict de "
                    "conformité n'est prononcé."
                )
            else:
                result = "qualite_acceptable"
                comparison = (
                    f"P(vrai) = {_fr(probability, 3)} < "
                    f"{_fr(thresholds.clarity_insufficient)} (seuil de qualité insuffisante)"
                )
                note = "Qualité d'image jugée acceptable selon le score du modèle."
        else:
            if probability >= thresholds.defect_non_conforme:
                comparison = (
                    f"P(vrai) = {_fr(probability, 3)} ≥ "
                    f"{_fr(thresholds.defect_non_conforme)} (seuil de non-conformité)"
                )
                if verdict == "NON_CONFORME" and not clarity_gate:
                    result = "defaut_confirme"
                    note = (
                        "Au-dessus du seuil de non-conformité : défaut retenu "
                        "dans le verdict."
                    )
                else:
                    result = "signal_non_confirme"
                    if clarity_gate:
                        note = (
                            "Seuil dépassé mais qualité d'image insuffisante : "
                            "signal non confirmé."
                        )
                    else:
                        note = (
                            "Seuil dépassé mais décision globale non confirmée "
                            "(réponses incomplètes ou invalides)."
                        )
            elif probability >= thresholds.defect_verifier:
                comparison = (
                    f"P(vrai) = {_fr(probability, 3)} ≥ "
                    f"{_fr(thresholds.defect_verifier)} (seuil de vérification)"
                )
                if clarity_gate:
                    result = "signal_non_confirme"
                    note = (
                        "Seuil de vérification dépassé mais qualité d'image "
                        "insuffisante : signal non confirmé."
                    )
                else:
                    result = "defaut_a_verifier"
                    note = (
                        "Au-dessus du seuil de vérification : contrôle humain "
                        "requis."
                    )
            else:
                comparison = (
                    f"P(vrai) = {_fr(probability, 3)} < "
                    f"{_fr(thresholds.defect_verifier)} (seuil de vérification)"
                )
                if verdict == "CONFORME" and not clarity_gate:
                    result = "conforme"
                    note = (
                        "Sous le seuil de vérification : aucun signal de défaut "
                        "retenu pour ce critère."
                    )
                else:
                    result = "sous_le_seuil"
                    if clarity_gate:
                        note = (
                            "Sous le seuil de vérification, mais qualité d'image "
                            "insuffisante : critère non concluant."
                        )
                    else:
                        note = (
                            "Sous le seuil de vérification, mais la décision "
                            "globale reste non confirmée pour un autre motif."
                        )

        item.update(
            {
                "result": result,
                "result_label": RESULT_LABELS_FR[result],
                "threshold_comparison": comparison,
                "score_interpretation": SCORE_INTERPRETATION,
                "uncertainty_note": uncertainty_note,
                "note": note,
            }
        )
        results.append(item)

    return results


def _parse_keys(rest: str) -> list[str]:
    return [part.strip() for part in rest.split(",") if part.strip()]


def _reason_text(
    code: str,
    *,
    rest: str,
    criterion: str | None,
    keys: list[str],
    probability: float | None,
    threshold: float | None,
    maximum: float | None,
    raw: str,
) -> str:
    label = criterion_label(criterion) if criterion else ""
    if code == "missing_answers":
        return "Réponses manquantes pour : " + ", ".join(criterion_label(k) for k in keys) + "."
    if code == "invalid_scores":
        return "Scores invalides pour : " + ", ".join(criterion_label(k) for k in keys) + "."
    if code == "clarity_insufficient" and probability is not None and threshold is not None:
        return (
            f"Qualité d'image insuffisante : P(image peu claire) = "
            f"{_fr(probability, 3)} ≥ {_fr(threshold)} ; aucun verdict de "
            "conformité n'est prononcé."
        )
    if (
        code == "defect_signal_not_confirmed_due_to_clarity"
        and probability is not None
        and threshold is not None
    ):
        return (
            f"Signal de défaut non confirmé en raison de la qualité d'image : "
            f"{label} (P(vrai) = {_fr(probability, 3)} ≥ {_fr(threshold)})."
        )
    if code == "defect_above_non_conforme" and probability is not None and threshold is not None:
        return (
            f"Défaut au-dessus du seuil de non-conformité : {label} "
            f"(P(vrai) = {_fr(probability, 3)} ≥ {_fr(threshold)})."
        )
    if code == "additional_defect_above_verifier" and probability is not None and threshold is not None:
        return (
            f"Défaut supplémentaire au-dessus du seuil de vérification : {label} "
            f"(P(vrai) = {_fr(probability, 3)} ≥ {_fr(threshold)})."
        )
    if code == "defect_requires_verification" and probability is not None and threshold is not None:
        return (
            f"Défaut nécessitant une vérification humaine : {label} "
            f"(P(vrai) = {_fr(probability, 3)} ≥ {_fr(threshold)})."
        )
    if code == "all_defects_below_threshold" and maximum is not None and threshold is not None:
        return (
            f"Tous les défauts sont sous le seuil de vérification : maximum = "
            f"{_fr(maximum, 3)} < {_fr(threshold)}."
        )
    if code == "clarity_acceptable" and probability is not None and threshold is not None:
        return (
            f"Qualité d'image acceptable selon le modèle : P(image peu claire) = "
            f"{_fr(probability, 3)} < {_fr(threshold)}."
        )
    if code == "no_acceptable_crop":
        return (
            "Aucun crop acceptable n'a été sélectionné : aucune décision n'a été "
            "calculée et le produit est classé A_VERIFIER."
        )
    if code == "crop_file_missing":
        return (
            "Le fichier du crop sélectionné est introuvable : aucune décision n'a "
            "été calculée et le produit est classé A_VERIFIER."
        )
    if code == "gemini_error":
        return (
            f"L'analyse Gemini a échoué (code : {rest or 'inconnu'}) : décision "
            "de repli A_VERIFIER."
        )
    return f"Raison enregistrée : {raw}."


def build_decision_reasons(raw_reasons: Any) -> list[dict[str, Any]]:
    """Parse decision-engine reason strings into structured French entries."""
    if isinstance(raw_reasons, str):
        items: Sequence[Any] = [raw_reasons]
    elif isinstance(raw_reasons, Sequence):
        items = raw_reasons
    else:
        items = []

    parsed: list[dict[str, Any]] = []
    for raw_value in items:
        raw = str(raw_value).strip()
        if not raw:
            continue

        code: str
        rest: str
        if raw.startswith("gemini_error:"):
            code = "gemini_error"
            rest = raw.split(":", 1)[1].strip()
        elif ":" in raw:
            code, rest = (part.strip() for part in raw.split(":", 1))
        else:
            code, rest = raw, ""

        criterion: str | None = None
        keys: list[str] = []
        probability: float | None = None
        threshold: float | None = None
        maximum: float | None = None

        if code in {"missing_answers", "invalid_scores"}:
            keys = _parse_keys(rest)
        elif code in {
            "clarity_insufficient",
            "defect_signal_not_confirmed_due_to_clarity",
            "defect_above_non_conforme",
            "additional_defect_above_verifier",
            "defect_requires_verification",
            "clarity_acceptable",
        }:
            if code in {"clarity_insufficient", "clarity_acceptable"}:
                criterion = CLARITY_QUESTION_KEY
            else:
                first_token = rest.split(" ", 1)[0].strip() if rest else ""
                criterion = first_token or None
            match = _P_OPERATOR_RE.search(rest)
            if match:
                probability = float(match.group(1))
                threshold = float(match.group(3))
            elif code == "clarity_acceptable":
                # The engine formats clarity_acceptable as P(clarity insufficient)=0.05 < 0.50.
                alt = re.search(
                    r"P\(clarity insufficient\)=([0-9]*\.?[0-9]+)\s*(>=|<)\s*([0-9]*\.?[0-9]+)",
                    rest,
                )
                if alt:
                    probability = float(alt.group(1))
                    threshold = float(alt.group(3))
        elif code == "all_defects_below_threshold":
            match = _MAX_OPERATOR_RE.search(rest)
            if match:
                maximum = float(match.group(1))
                threshold = float(match.group(3))

        entry: dict[str, Any] = {
            "code": code,
            "criterion": criterion,
            "keys": keys,
            "probability": probability,
            "maximum": maximum,
            "threshold": threshold,
            "raw": raw,
        }
        entry["text_fr"] = _reason_text(
            code,
            rest=rest,
            criterion=criterion,
            keys=keys,
            probability=probability,
            threshold=threshold,
            maximum=maximum,
            raw=raw,
        )
        parsed.append(entry)
    return parsed


def _join_labels(items: Sequence[Mapping[str, Any]]) -> str:
    return ", ".join(str(item["label"]) for item in items)


def generate_explanation(
    *,
    verdict: str,
    severity: str,
    criteria: Sequence[Mapping[str, Any]],
    decision_reasons: Sequence[Mapping[str, Any]],
    is_mock: bool,
    decision_source: str,
) -> str:
    """Generate a deterministic French explanation from structured results."""
    verdict_label = VERDICT_LABELS_FR.get(verdict, verdict)
    severity_label = SEVERITY_LABELS_FR.get(severity, severity)

    header = f"Verdict {verdict_label} (sévérité {severity_label})."
    if is_mock:
        header = (
            f"Résultat SIMULÉ (mode mock, aucune prédiction réelle de l'IA) : "
            f"verdict {verdict_label} (sévérité {severity_label})."
        )

    sentences: list[str] = [header]
    criteria_by_key = {str(item.get("key")): item for item in criteria}
    defect_criteria = [
        criteria_by_key[key] for key in DEFECT_QUESTION_KEYS if key in criteria_by_key
    ]
    clarity = criteria_by_key.get(CLARITY_QUESTION_KEY)

    if decision_source == "fallback":
        sentences.append(
            "Aucune décision automatisée fiable n'a pu être produite ; le "
            "produit est classé A_VERIFIER et nécessite une vérification humaine. "
            "Aucun défaut n'est déduit en l'absence de résultat exploitable."
        )
        fallback_texts = [str(reason.get("text_fr", "")) for reason in decision_reasons]
        fallback_texts = [text for text in fallback_texts if text]
        if fallback_texts:
            sentences.append("Motif : " + " ".join(fallback_texts))
    else:
        if clarity is not None and clarity.get("result") == "qualite_insuffisante":
            sentences.append(
                "La qualité d'image est jugée insuffisante par le modèle : aucun "
                "verdict de conformité n'est prononcé et les défauts ne sont pas "
                "confirmés."
            )

        confirmed = [item for item in defect_criteria if item.get("result") == "defaut_confirme"]
        if confirmed:
            details = [
                f"{item['label']} (P(vrai) = {_fr(float(item['probability']), 3)})"
                for item in confirmed
                if item.get("probability") is not None
            ]
            sentences.append("Défauts retenus : " + ", ".join(details) + ".")

        to_verify = [
            item
            for item in defect_criteria
            if item.get("result") in {"defaut_a_verifier", "signal_non_confirme"}
        ]
        if to_verify:
            sentences.append(
                "Critères nécessitant une vérification ou dont le signal n'est pas "
                "confirmé : "
                + _join_labels(to_verify)
                + "."
            )

        unevaluated = [item for item in criteria if item.get("result") == "non_evalue"]
        if unevaluated:
            sentences.append("Critères non évalués : " + _join_labels(unevaluated) + ".")

        if verdict == "CONFORME":
            favorable = [
                item
                for item in criteria
                if item.get("result") in {"conforme", "qualite_acceptable"}
            ]
            if favorable:
                sentences.append("Critères conformes : " + _join_labels(favorable) + ".")
        else:
            below = [item for item in defect_criteria if item.get("result") == "sous_le_seuil"]
            if below:
                sentences.append(
                    "Critères sous le seuil de vérification (sans signal de défaut "
                    "retenu) : "
                    + _join_labels(below)
                    + "."
                )
            if clarity is not None and clarity.get("result") == "qualite_acceptable":
                sentences.append(
                    "Qualité d'image jugée acceptable selon le score du modèle."
                )

        reason_texts = [
            str(reason.get("text_fr", "")).strip()
            for reason in decision_reasons
            if str(reason.get("text_fr", "")).strip()
        ]
        if reason_texts:
            sentences.append("Éléments de décision : " + " ".join(reason_texts))

    sentences.append(_RATIO_LABELS)
    return "\n\n".join(sentences)
