"""Tests for the deterministic plain-language LIME explanation layer.

These tests are fully offline: the narration service only reformulates
persisted values and never imports or calls Gemini.
"""

from __future__ import annotations

import ast
import inspect
from typing import Any

import pytest

from app.services import lime_explanation_service as narrative
from app.services.lime_explanation_service import (
    ExplanationThresholds,
    build_lime_plain_language,
)

CRITERIA = [
    ("scratches_cracks", "Rayures et fissures"),
    ("deformation", "Déformation du flacon"),
    ("cap_closure", "État du bouchon et fermeture"),
    ("label_damage", "État et position de l'étiquette"),
    ("stains", "Taches et salissures"),
    ("leakage", "Fuite visible"),
    ("image_clarity_insufficient", "Qualité et visibilité de l'image"),
]


def contribution(
    superpixel_id: int,
    rank: int,
    points: float,
    direction: str,
    *,
    centroid_x: Any = 10.0,
    centroid_y: Any = 20.0,
) -> dict[str, Any]:
    return {
        "superpixel_id": superpixel_id,
        "rank": rank,
        "area_pixels": 100,
        "area_ratio": 0.1,
        "centroid_x": centroid_x,
        "centroid_y": centroid_y,
        "bbox": {"x1": 0, "y1": 0, "x2": 20, "y2": 30},
        "contribution": points / 100.0,
        "contribution_points": points,
        "direction": direction,
    }


def build(
    *,
    criterion: str = "scratches_cracks",
    label: str = "Rayures et fissures",
    r2: float | None = 0.81,
    contributions: Any = None,
    top_regions: Any = None,
    parameters: dict[str, Any] | None = None,
    summary: dict[str, Any] | None = None,
    thresholds: ExplanationThresholds | None = None,
    stability: dict[str, Any] | None = None,
    image_width: int | None = 80,
    image_height: int | None = 140,
) -> dict[str, Any]:
    if contributions is None:
        contributions = [
            contribution(0, 1, 18.0, "positive"),
            contribution(1, 2, -9.5, "negative", centroid_x=70.0, centroid_y=120.0),
            contribution(2, 3, 0.4, "weak", centroid_x=40.0, centroid_y=70.0),
        ]
    if top_regions is None:
        top_regions = contributions[:2]
    if parameters is None:
        parameters = {
            "num_perturbations": 40,
            "num_superpixels": 10,
            "weak_threshold": 0.01,
        }
    if summary is None:
        summary = {
            "requested_perturbations": 40,
            "requested_superpixels": 10,
            "actual_superpixels": 3,
        }
    return build_lime_plain_language(
        criterion=criterion,
        criterion_label=label,
        stored_score_points=42.0,
        reference_score_points=42.0,
        local_model_r2=r2,
        contributions=contributions,
        top_regions=top_regions,
        parameters=parameters,
        perturbation_summary=summary,
        image_width=image_width,
        image_height=image_height,
        stability=stability,
        thresholds=thresholds,
    )


def warning_codes(result: dict[str, Any]) -> set[str]:
    return {item["code"] for item in result["warnings"]}


@pytest.mark.parametrize(("criterion", "label"), CRITERIA)
def test_plain_language_covers_all_seven_criteria_deterministically(
    criterion: str, label: str
) -> None:
    thresholds = ExplanationThresholds(
        min_superpixels=2,
        recommended_superpixels_min=2,
    )
    first = build(criterion=criterion, label=label, thresholds=thresholds)
    second = build(criterion=criterion, label=label, thresholds=thresholds)
    assert first == second

    assert label in first["summary"]
    assert "région 0" in first["summary"]
    assert "région 1" in first["summary"]
    assert "18,0 pts" in first["summary"]
    assert "−9,5 pts" in first["summary"]
    assert first["fidelity"]["level"] == "good"
    assert first["fidelity"]["label"] == "Bonne fidélité locale"
    assert first["fidelity"]["r2"] == pytest.approx(0.81)
    assert first["thresholds"] == thresholds.to_dict()

    expected_subject = "de l’image" if criterion == "image_clarity_insufficient" else "du flacon"
    assert first["top_regions"][0]["position_label"] == (
        f"partie supérieure gauche {expected_subject}"
    )
    assert first["top_regions"][0]["position_available"] is True
    assert first["top_regions"][0]["simple_effect"] == "augmente le score"
    assert first["top_regions"][1]["simple_effect"] == "diminue le score"

    # The narration describes local sensitivity, never a certain defect or a proof.
    assert "preuve causale" in first["interpretation"]
    assert "pas une preuve causale" in first["interpretation"]
    assert any("localisation certaine" in item for item in first["limitations"])
    assert any("probabilité de confiance" in item for item in first["limitations"])
    assert any("repères" in item for item in first["limitations"])
    assert all(warning["severity"] == "info" for warning in first["warnings"])


@pytest.mark.parametrize(
    ("r2", "level", "label", "warning_code"),
    [
        (0.0, "low", "Fidélité locale faible", "low_local_fidelity"),
        (0.499, "low", "Fidélité locale faible", "low_local_fidelity"),
        (0.50, "moderate", "Fidélité locale modérée", None),
        (0.749, "moderate", "Fidélité locale modérée", None),
        (0.75, "good", "Bonne fidélité locale", None),
        (1.0, "good", "Bonne fidélité locale", None),
    ],
)
def test_r2_thresholds_are_indicative_project_heuristics(
    r2: float,
    level: str,
    label: str,
    warning_code: str | None,
) -> None:
    result = build(r2=r2, thresholds=ExplanationThresholds())
    assert result["fidelity"]["level"] == level
    assert result["fidelity"]["label"] == label
    assert result["fidelity"]["is_warning"] is (level == "low")
    assert "R² local" in result["fidelity"]["description"]
    assert "ni une probabilité de confiance ni une garantie de correction" in (
        result["fidelity"]["description"]
    )
    codes = warning_codes(result)
    if warning_code is not None:
        assert warning_code in codes
    else:
        assert "low_local_fidelity" not in codes


def test_missing_r2_is_reported_as_unavailable_not_as_a_good_score() -> None:
    result = build(r2=None)
    assert result["fidelity"]["level"] == "unavailable"
    assert result["fidelity"]["label"] == "Fidélité locale non disponible"
    assert result["fidelity"]["r2"] is None
    assert result["fidelity"]["is_warning"] is True
    assert "local_fidelity_unavailable" in warning_codes(result)
    assert "fidélité locale est faible" not in result["summary"]


@pytest.mark.parametrize(
    ("perturbations", "expected_code", "expected_severity"),
    [
        (19, "insufficient_perturbations", "warning"),
        (20, "below_recommended_perturbations", "info"),
        (39, "below_recommended_perturbations", "info"),
        (40, None, None),
    ],
)
def test_perturbation_threshold_warnings(
    perturbations: int,
    expected_code: str | None,
    expected_severity: str | None,
) -> None:
    result = build(
        summary={
            "requested_perturbations": perturbations,
            "actual_superpixels": 10,
        },
        parameters={"num_perturbations": perturbations, "num_superpixels": 10},
        thresholds=ExplanationThresholds(),
    )
    by_code = {warning["code"]: warning for warning in result["warnings"]}
    if expected_code is None:
        assert "insufficient_perturbations" not in by_code
        assert "below_recommended_perturbations" not in by_code
    else:
        assert expected_code in by_code
        assert by_code[expected_code]["severity"] == expected_severity
        assert str(perturbations) in by_code[expected_code]["message"]
    assert result["thresholds"]["min_perturbations"] == 20
    assert result["thresholds"]["recommended_perturbations"] == 40


@pytest.mark.parametrize(
    ("superpixels", "expected_code", "expected_severity"),
    [
        (3, "insufficient_superpixels", "warning"),
        (4, "coarse_superpixels", "warning"),
        (7, "coarse_superpixels", "warning"),
        (8, None, None),
        (12, None, None),
        (13, "many_superpixels", "info"),
    ],
)
def test_superpixel_threshold_warnings(
    superpixels: int,
    expected_code: str | None,
    expected_severity: str | None,
) -> None:
    result = build(
        summary={
            "requested_perturbations": 40,
            "requested_superpixels": superpixels,
            "actual_superpixels": superpixels,
        },
        parameters={"num_perturbations": 40, "num_superpixels": superpixels},
        thresholds=ExplanationThresholds(),
    )
    by_code = {warning["code"]: warning for warning in result["warnings"]}
    for code in (
        "insufficient_superpixels",
        "coarse_superpixels",
        "many_superpixels",
    ):
        if code == expected_code:
            assert code in by_code
            assert by_code[code]["severity"] == expected_severity
            assert str(superpixels) in by_code[code]["message"]
        else:
            assert code not in by_code
    assert result["thresholds"]["min_superpixels"] == 4
    assert result["thresholds"]["recommended_superpixels_min"] == 8
    assert result["thresholds"]["recommended_superpixels_max"] == 12


def test_all_weak_contributions_do_not_invent_an_influence() -> None:
    contributions = [
        contribution(0, 1, 0.3, "weak"),
        contribution(1, 2, -0.4, "weak"),
        contribution(2, 3, 0.0, "weak"),
    ]
    result = build(
        contributions=contributions,
        top_regions=contributions,
        summary={"requested_perturbations": 40, "actual_superpixels": 3},
        thresholds=ExplanationThresholds(min_superpixels=2, recommended_superpixels_min=2),
    )
    assert "aucune région ne dépasse le seuil de contribution faible" in result["summary"]
    assert "1,0 pts" in result["summary"]
    assert "ne met pas en évidence de zone nettement influente" in result["interpretation"]
    assert "augmente le score" not in result["summary"]
    assert "diminue le score" not in result["summary"]
    assert [region["simple_effect"] for region in result["top_regions"]] == [
        "influence faible",
        "influence faible",
        "influence faible",
    ]
    assert all(region["direction"] == "weak" for region in result["top_regions"])


def test_missing_coordinates_and_empty_contributions_are_not_fabricated() -> None:
    missing_coords = contribution(4, 1, 12.0, "positive", centroid_x=None, centroid_y=None)
    out_of_bounds = contribution(5, 2, -3.0, "negative", centroid_x=999.0, centroid_y=2.0)
    result = build(
        contributions=[missing_coords, out_of_bounds],
        top_regions=[missing_coords, out_of_bounds],
        summary={"requested_perturbations": 40, "actual_superpixels": 2},
        thresholds=ExplanationThresholds(min_superpixels=2, recommended_superpixels_min=2),
    )
    assert [region["position_available"] for region in result["top_regions"]] == [False, False]
    assert all(
        region["position_label"] == "position non disponible"
        for region in result["top_regions"]
    )
    assert "région 4" in result["summary"]
    assert "12,0 pts" in result["summary"]

    empty = build(
        contributions=[],
        top_regions=[],
        summary={"requested_perturbations": 40, "actual_superpixels": 0},
        thresholds=ExplanationThresholds(min_superpixels=2, recommended_superpixels_min=2),
    )
    assert "Aucune contribution LIME exploitable" in empty["summary"]
    assert "Aucune contribution exploitable" in empty["interpretation"]
    assert empty["top_regions"] == []
    assert empty["limitations"]
    assert "région" not in empty["summary"].lower()


def test_top_regions_are_used_when_contributions_are_missing_or_malformed() -> None:
    top = [contribution(7, 1, 25.0, "positive", centroid_x=70.0, centroid_y=120.0)]
    result = build(
        contributions="not-a-list",
        top_regions=top,
        summary={"requested_perturbations": 40, "actual_superpixels": 1},
        thresholds=ExplanationThresholds(min_superpixels=2, recommended_superpixels_min=2),
    )
    assert "région 7" in result["summary"]
    assert "25,0 pts" in result["summary"]
    assert result["top_regions"][0]["superpixel_id"] == 7
    assert result["top_regions"][0]["position_label"] == "partie inférieure droite du flacon"


def test_narration_service_has_no_gemini_or_network_imports() -> None:
    source = inspect.getsource(narrative)
    tree = ast.parse(source)
    imported_modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.append(node.module)
    lowered = [name.lower() for name in imported_modules]
    for forbidden in ("gemini", "google", "requests", "httpx", "urllib", "socket"):
        assert all(forbidden not in name for name in lowered)
    assert "GeminiImageEvaluator" not in source
