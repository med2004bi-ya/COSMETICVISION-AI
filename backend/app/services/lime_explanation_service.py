"""Deterministic plain-language explanations built from persisted LIME results.

This service never calls Gemini, never changes LIME weights or renders images.
It only reformulates already-computed values into short French sentences and
structured quality indicators. All thresholds are indicative project settings,
not universal scientific standards.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

_DIRECTIONS = {"positive", "negative", "weak"}
_SUBJECT_BY_CRITERION = {"image_clarity_insufficient": "de l’image"}


@dataclass(frozen=True)
class ExplanationThresholds:
    """Indicative readability thresholds for the plain-language layer."""

    r2_low: float = 0.50
    r2_good: float = 0.75
    min_perturbations: int = 20
    recommended_perturbations: int = 40
    min_superpixels: int = 4
    recommended_superpixels_min: int = 8
    recommended_superpixels_max: int = 12

    @classmethod
    def from_settings(cls, settings: Any) -> "ExplanationThresholds":
        return cls(
            r2_low=float(getattr(settings, "lime_r2_low_threshold", 0.50)),
            r2_good=float(getattr(settings, "lime_r2_good_threshold", 0.75)),
            min_perturbations=int(getattr(settings, "lime_min_perturbations", 20)),
            recommended_perturbations=int(
                getattr(settings, "lime_default_perturbations", 40)
            ),
            min_superpixels=int(getattr(settings, "lime_min_superpixels", 4)),
            recommended_superpixels_min=int(
                getattr(settings, "lime_recommended_min_superpixels", 8)
            ),
            recommended_superpixels_max=int(
                getattr(settings, "lime_recommended_max_superpixels", 12)
            ),
        )

    def to_dict(self) -> dict[str, float | int]:
        return {
            "r2_low": self.r2_low,
            "r2_good": self.r2_good,
            "min_perturbations": self.min_perturbations,
            "recommended_perturbations": self.recommended_perturbations,
            "min_superpixels": self.min_superpixels,
            "recommended_superpixels_min": self.recommended_superpixels_min,
            "recommended_superpixels_max": self.recommended_superpixels_max,
        }


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _format_decimal(value: float, digits: int = 1) -> str:
    rounded = 0.0 if abs(value) < 0.5 * (10 ** -digits) else value
    return f"{rounded:.{digits}f}".replace(".", ",")


def format_points(value: float) -> str:
    return f"{_format_decimal(value)} pts"


def format_signed_points(value: float) -> str:
    if value > 0:
        return f"+{_format_decimal(value)} pts"
    if value < 0:
        return f"−{_format_decimal(abs(value))} pts"
    return f"{_format_decimal(0.0)} pts"


def format_r2(value: float) -> str:
    return _format_decimal(value, 3)


def _subject_for(criterion: str) -> str:
    return _SUBJECT_BY_CRITERION.get(criterion, "du flacon")


def _position_label(
    centroid_x: Any,
    centroid_y: Any,
    image_width: int | None,
    image_height: int | None,
    subject: str,
) -> tuple[str, bool]:
    x = _finite_number(centroid_x)
    y = _finite_number(centroid_y)
    width = _finite_number(image_width)
    height = _finite_number(image_height)
    if x is None or y is None or width is None or height is None:
        return "position non disponible", False
    if width <= 0 or height <= 0:
        return "position non disponible", False
    if not (0.0 <= x <= width and 0.0 <= y <= height):
        return "position non disponible", False

    if x < width / 3.0:
        column = "gauche"
    elif x > (2.0 * width) / 3.0:
        column = "droite"
    else:
        column = "centre"
    if y < height / 3.0:
        row = "supérieure"
    elif y > (2.0 * height) / 3.0:
        row = "inférieure"
    else:
        row = "centrale"

    if column == "centre" and row == "centrale":
        base = "centre"
    elif row == "centrale":
        base = f"partie {column}"
    elif column == "centre":
        base = f"partie {row}"
    else:
        base = f"partie {row} {column}"
    return f"{base} {subject}", True


def _normalise_contributions(
    raw: Any,
    weak_points: float,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        return items
    for entry in raw:
        if not isinstance(entry, Mapping):
            continue
        superpixel_id = _finite_number(entry.get("superpixel_id"))
        if superpixel_id is None:
            continue
        contribution = _finite_number(entry.get("contribution"))
        points = _finite_number(entry.get("contribution_points"))
        if points is None and contribution is not None:
            points = contribution * 100.0
        if points is None:
            continue
        direction = entry.get("direction")
        if direction not in _DIRECTIONS:
            if abs(points) < weak_points:
                direction = "weak"
            elif points > 0:
                direction = "positive"
            else:
                direction = "negative"
        rank = _finite_number(entry.get("rank"))
        items.append(
            {
                "superpixel_id": int(superpixel_id),
                "rank": int(rank) if rank is not None else len(items) + 1,
                "contribution_points": round(float(points), 4),
                "direction": str(direction),
                "centroid_x": entry.get("centroid_x"),
                "centroid_y": entry.get("centroid_y"),
            }
        )
    items.sort(key=lambda item: (item["rank"], -abs(item["contribution_points"])))
    return items


def _simple_effect(direction: str) -> str:
    if direction == "positive":
        return "augmente le score"
    if direction == "negative":
        return "diminue le score"
    return "influence faible"


def _enrich_regions(
    raw_regions: Any,
    fallback: list[dict[str, Any]],
    *,
    image_width: int | None,
    image_height: int | None,
    subject: str,
    limit: int = 3,
) -> list[dict[str, Any]]:
    normalised = _normalise_contributions(raw_regions, 0.0)
    source = normalised if normalised else fallback
    enriched: list[dict[str, Any]] = []
    for item in source[: max(1, limit)]:
        position_label, available = _position_label(
            item.get("centroid_x"),
            item.get("centroid_y"),
            image_width,
            image_height,
            subject,
        )
        enriched.append(
            {
                "superpixel_id": int(item["superpixel_id"]),
                "rank": int(item["rank"]),
                "contribution_points": float(item["contribution_points"]),
                "direction": str(item["direction"]),
                "simple_effect": _simple_effect(str(item["direction"])),
                "position_label": position_label,
                "position_available": available,
            }
        )
    return enriched


def _build_fidelity(
    r2: float | None,
    thresholds: ExplanationThresholds,
) -> dict[str, Any]:
    caution = (
        "Le R² n’est ni une probabilité de confiance ni une garantie de correction."
    )
    low_text = _format_decimal(thresholds.r2_low, 2)
    good_text = _format_decimal(thresholds.r2_good, 2)
    if r2 is None:
        return {
            "level": "unavailable",
            "label": "Fidélité locale non disponible",
            "description": (
                "Le R² local n’est pas disponible : la qualité de l’ajustement du "
                "modèle local ne peut pas être évaluée. " + caution
            ),
            "r2": None,
            "is_warning": True,
        }
    r2_text = format_r2(r2)
    if r2 < thresholds.r2_low:
        return {
            "level": "low",
            "label": "Fidélité locale faible",
            "description": (
                f"R² local = {r2_text} (repère indicatif : moins de {low_text}). "
                "Le modèle local LIME reproduit imparfaitement les scores Gemini sur "
                "les images perturbées utilisées ; l’explication doit être interprétée "
                "avec prudence. " + caution
            ),
            "r2": r2,
            "is_warning": True,
        }
    if r2 < thresholds.r2_good:
        return {
            "level": "moderate",
            "label": "Fidélité locale modérée",
            "description": (
                f"R² local = {r2_text} (repère indicatif : entre {low_text} et "
                f"{good_text}). Le modèle local LIME reproduit partiellement les scores "
                "Gemini sur les images perturbées utilisées. " + caution
            ),
            "r2": r2,
            "is_warning": False,
        }
    return {
        "level": "good",
        "label": "Bonne fidélité locale",
        "description": (
            f"R² local = {r2_text} (repère indicatif : {good_text} ou plus). Le modèle "
            "local LIME reproduit correctement les scores Gemini sur les images "
            "perturbées utilisées, sans garantir leur comportement hors de ce "
            "voisinage. " + caution
        ),
        "r2": r2,
        "is_warning": False,
    }


def _build_warnings(
    *,
    fidelity: Mapping[str, Any],
    thresholds: ExplanationThresholds,
    perturbations: int | None,
    actual_superpixels: int | None,
    stored_score_points: float | None,
    stability: Mapping[str, Any] | None,
) -> list[dict[str, str]]:
    warnings: list[dict[str, str]] = []

    if fidelity["level"] == "low":
        warnings.append(
            {
                "code": "low_local_fidelity",
                "severity": "warning",
                "message": (
                    "La fidélité locale est faible : l’explication peut être peu "
                    "représentative des scores Gemini sur le voisinage testé."
                ),
            }
        )
    elif fidelity["level"] == "unavailable":
        warnings.append(
            {
                "code": "local_fidelity_unavailable",
                "severity": "warning",
                "message": (
                    "La fidélité locale n’est pas disponible : la portée de "
                    "l’explication est limitée."
                ),
            }
        )

    if perturbations is not None:
        if perturbations < thresholds.min_perturbations:
            warnings.append(
                {
                    "code": "insufficient_perturbations",
                    "severity": "warning",
                    "message": (
                        f"Le nombre de perturbations ({perturbations}) est inférieur "
                        f"au minimum technique de {thresholds.min_perturbations} : "
                        "l’interprétation peut être instable."
                    ),
                }
            )
        elif perturbations < thresholds.recommended_perturbations:
            warnings.append(
                {
                    "code": "below_recommended_perturbations",
                    "severity": "info",
                    "message": (
                        f"Le nombre de perturbations ({perturbations}) est inférieur "
                        f"à la valeur recommandée ({thresholds.recommended_perturbations}), "
                        f"mais reste au-dessus du minimum technique "
                        f"({thresholds.min_perturbations})."
                    ),
                }
            )

    if actual_superpixels is not None:
        if actual_superpixels < thresholds.min_superpixels:
            warnings.append(
                {
                    "code": "insufficient_superpixels",
                    "severity": "warning",
                    "message": (
                        f"Le nombre de superpixels ({actual_superpixels}) est inférieur "
                        f"au minimum technique de {thresholds.min_superpixels} : le "
                        "découpage est trop grossier pour une explication fiable."
                    ),
                }
            )
        elif actual_superpixels < thresholds.recommended_superpixels_min:
            warnings.append(
                {
                    "code": "coarse_superpixels",
                    "severity": "warning",
                    "message": (
                        f"Le nombre de superpixels ({actual_superpixels}) est inférieur "
                        f"à la valeur recommandée ({thresholds.recommended_superpixels_min} "
                        f"à {thresholds.recommended_superpixels_max}) : le découpage est "
                        "grossier."
                    ),
                }
            )
        elif actual_superpixels > thresholds.recommended_superpixels_max:
            warnings.append(
                {
                    "code": "many_superpixels",
                    "severity": "info",
                    "message": (
                        f"Le nombre de superpixels ({actual_superpixels}) dépasse la "
                        f"plage recommandée ({thresholds.recommended_superpixels_min} à "
                        f"{thresholds.recommended_superpixels_max}) ; l’explication peut "
                        "être plus difficile à interpréter."
                    ),
                }
            )

    if stored_score_points is None:
        warnings.append(
            {
                "code": "stored_score_unavailable",
                "severity": "info",
                "message": (
                    "Le score Gemini original n’est pas disponible ; le score recalculé "
                    "sur l’image non perturbée est utilisé comme référence."
                ),
            }
        )

    if not stability:
        warnings.append(
            {
                "code": "stability_not_measured",
                "severity": "info",
                "message": (
                    "Aucune mesure de stabilité multi-exécutions n’est disponible ; la "
                    "reproductibilité de l’explication n’est pas estimée."
                ),
            }
        )
    return warnings


def build_lime_plain_language(
    *,
    criterion: str,
    criterion_label: str,
    stored_score_points: float | None,
    reference_score_points: float | None,
    local_model_r2: float | None,
    contributions: Any,
    top_regions: Any = None,
    parameters: Mapping[str, Any] | None = None,
    perturbation_summary: Mapping[str, Any] | None = None,
    image_width: int | None = None,
    image_height: int | None = None,
    stability: Mapping[str, Any] | None = None,
    thresholds: ExplanationThresholds | None = None,
) -> dict[str, Any]:
    """Build the structured plain-language explanation for one criterion."""
    limits = thresholds or ExplanationThresholds()
    params = parameters if isinstance(parameters, Mapping) else {}
    summary = perturbation_summary if isinstance(perturbation_summary, Mapping) else {}

    weak_threshold = _finite_number(params.get("weak_threshold"))
    if weak_threshold is None:
        weak_threshold = 0.01
    weak_points = weak_threshold * 100.0

    stored = _finite_number(stored_score_points)
    reference = _finite_number(reference_score_points)
    r2 = _finite_number(local_model_r2)
    subject = _subject_for(criterion)

    normalised = _normalise_contributions(contributions, weak_points)
    analysis_items = normalised
    if not analysis_items:
        analysis_items = _normalise_contributions(top_regions, weak_points)

    positive = [
        item
        for item in analysis_items
        if item["direction"] == "positive" and item["contribution_points"] > 0
    ]
    negative = [
        item
        for item in analysis_items
        if item["direction"] == "negative" and item["contribution_points"] < 0
    ]
    strongest_positive = (
        max(positive, key=lambda item: item["contribution_points"]) if positive else None
    )
    strongest_negative = (
        min(negative, key=lambda item: item["contribution_points"]) if negative else None
    )

    label = criterion_label.strip() or criterion
    if not analysis_items:
        summary_text = (
            f"Aucune contribution LIME exploitable n’est disponible pour le critère "
            f"« {label} » : l’interprétation est limitée."
        )
    elif strongest_positive is None and strongest_negative is None:
        summary_text = (
            f"Pour le critère « {label} », aucune région ne dépasse le seuil de "
            f"contribution faible ({format_points(weak_points)}) : le score n’est pas "
            "associé à une zone nettement influente dans le voisinage testé."
        )
    elif strongest_positive is not None and strongest_negative is not None:
        summary_text = (
            f"L’analyse montre que, pour le critère « {label} », la région "
            f"{strongest_positive['superpixel_id']} présente la contribution positive "
            f"la plus importante "
            f"({format_signed_points(strongest_positive['contribution_points'])}) et la "
            f"région {strongest_negative['superpixel_id']} la contribution négative la "
            f"plus importante "
            f"({format_signed_points(strongest_negative['contribution_points'])})."
        )
    elif strongest_positive is not None:
        summary_text = (
            f"L’analyse montre que, pour le critère « {label} », la région "
            f"{strongest_positive['superpixel_id']} présente la contribution positive "
            f"la plus importante "
            f"({format_signed_points(strongest_positive['contribution_points'])}) ; "
            "aucune région ne dépasse le seuil de contribution négative."
        )
    else:
        assert strongest_negative is not None
        summary_text = (
            f"L’analyse montre que, pour le critère « {label} », la région "
            f"{strongest_negative['superpixel_id']} présente la contribution négative "
            f"la plus importante "
            f"({format_signed_points(strongest_negative['contribution_points'])}) ; "
            "aucune région ne dépasse le seuil de contribution positive."
        )

    fidelity = _build_fidelity(r2, limits)

    interpretation_parts: list[str] = []
    if stored is not None and reference is not None:
        interpretation_parts.append(
            f"Le score Gemini original est de {format_points(stored)} et le score "
            f"recalculé sur l’image non perturbée est de {format_points(reference)}."
        )
    elif stored is not None:
        interpretation_parts.append(
            f"Le score Gemini original est de {format_points(stored)}."
        )
    elif reference is not None:
        interpretation_parts.append(
            f"Le score recalculé sur l’image non perturbée est de "
            f"{format_points(reference)}."
        )
    else:
        interpretation_parts.append("Aucun score exploitable n’est disponible.")

    if not analysis_items:
        interpretation_parts.append(
            f"Aucune contribution exploitable n’est disponible pour le critère "
            f"« {label} » : l’interprétation est limitée."
        )
    elif strongest_positive is None and strongest_negative is None:
        interpretation_parts.append(
            f"Aucune région ne dépasse le seuil de contribution faible "
            f"({format_points(weak_points)}) : l’explication ne met pas en évidence "
            "de zone nettement influente dans le voisinage testé."
        )
    else:
        if strongest_positive is not None:
            position, _available = _position_label(
                strongest_positive.get("centroid_x"),
                strongest_positive.get("centroid_y"),
                image_width,
                image_height,
                subject,
            )
            interpretation_parts.append(
                f"La région {strongest_positive['superpixel_id']} ({position}) contribue "
                "à augmenter le score "
                f"({format_signed_points(strongest_positive['contribution_points'])}) : "
                "son masquage le fait localement baisser."
            )
        if strongest_negative is not None:
            position, _available = _position_label(
                strongest_negative.get("centroid_x"),
                strongest_negative.get("centroid_y"),
                image_width,
                image_height,
                subject,
            )
            interpretation_parts.append(
                f"La région {strongest_negative['superpixel_id']} ({position}) contribue "
                "à diminuer le score "
                f"({format_signed_points(strongest_negative['contribution_points'])}) : "
                "son masquage le fait localement augmenter."
            )
        if len(analysis_items) < 2:
            interpretation_parts.append(
                "Le nombre de régions exploitables est limité, ce qui restreint "
                "l’interprétation."
            )

    if fidelity["level"] == "low":
        interpretation_parts.append(
            "La fidélité locale est faible, ce qui limite la portée de cette "
            "interprétation."
        )
    elif fidelity["level"] == "unavailable":
        interpretation_parts.append(
            "La fidélité locale n’est pas disponible, ce qui limite la portée de cette "
            "interprétation."
        )

    interpretation_parts.append(
        "Ces résultats décrivent une sensibilité locale aux perturbations de "
        "superpixels ; ils ne localisent pas un défaut avec certitude et ne "
        "constituent pas une preuve causale."
    )
    interpretation_text = " ".join(interpretation_parts)

    enriched_top = _enrich_regions(
        top_regions,
        normalised,
        image_width=image_width,
        image_height=image_height,
        subject=subject,
    )

    requested_perturbations = _finite_number(summary.get("requested_perturbations"))
    if requested_perturbations is None:
        requested_perturbations = _finite_number(params.get("num_perturbations"))
    actual_superpixels = _finite_number(summary.get("actual_superpixels"))
    if actual_superpixels is None:
        actual_superpixels = _finite_number(params.get("num_superpixels"))
    if actual_superpixels is None and normalised:
        actual_superpixels = float(len(normalised))

    warnings = _build_warnings(
        fidelity=fidelity,
        thresholds=limits,
        perturbations=(
            int(requested_perturbations) if requested_perturbations is not None else None
        ),
        actual_superpixels=(
            int(actual_superpixels) if actual_superpixels is not None else None
        ),
        stored_score_points=stored,
        stability=stability if isinstance(stability, Mapping) else None,
    )

    limitations = [
        "Les régions mises en évidence décrivent une sensibilité locale aux "
        "perturbations de superpixels, pas une localisation certaine d’un défaut ni "
        "une preuve causale.",
        "Le R² local mesure l’ajustement du modèle local aux images perturbées ; ce "
        "n’est ni une probabilité de confiance ni une garantie de correction.",
        "Les scores P(vrai) Gemini sont des valeurs brutes non calibrées, affichées en "
        "points (P(vrai) × 100).",
        "Les seuils de fidélité, de perturbations et de superpixels sont des repères "
        "propres au projet, pas des standards scientifiques universels.",
    ]

    return {
        "summary": summary_text,
        "interpretation": interpretation_text,
        "top_regions": enriched_top,
        "fidelity": fidelity,
        "warnings": warnings,
        "limitations": limitations,
        "thresholds": limits.to_dict(),
    }
