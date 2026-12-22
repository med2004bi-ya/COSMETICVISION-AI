"""API tests for on-demand LIME endpoints (offline fake evaluator)."""

from __future__ import annotations

import threading
import time
from typing import Any

import pytest

from app.database import SessionLocal
from app.dependencies import get_app_settings, get_lime_job_manager_dependency
from app.main import app
from app.models import LimeExplanation
from app.services.gemini_decision import GeminiQuotaExceededError
from app.services.lime_service import LimeJobManager
from app.services.questions import ALL_QUESTION_KEYS
from tests.api_test_support import clear_dependency_overrides, reset_all
from tests.lime_fakes import FakeLimeEvaluator
from tests.lime_test_support import make_live_settings, seed_product


@pytest.fixture(autouse=True)
def isolated_state():
    reset_all()
    yield
    clear_dependency_overrides()
    reset_all()


def install_lime(evaluator: Any, *, inline: bool = True, **settings_overrides: Any):
    settings = make_live_settings(**settings_overrides)
    manager = LimeJobManager(
        settings=settings,
        evaluator_factory=lambda: evaluator,
        inline=inline,
    )
    app.dependency_overrides[get_app_settings] = lambda: settings
    app.dependency_overrides[get_lime_job_manager_dependency] = lambda: manager
    return settings, manager


def _wait_for(predicate, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError("Timed out waiting for LIME API job state")


def test_lime_status_job_artifacts_and_cache(client):
    settings = make_live_settings()
    bid, _pid, tid = seed_product(settings)
    fake = FakeLimeEvaluator()
    install_lime(fake)
    base = f"/api/inspections/{bid}/products/{tid}/lime"

    status = client.get(base)
    assert status.status_code == 200
    body = status.json()
    assert body["batch_id"] == bid
    assert body["track_id"] == tid
    assert body["available"] is True
    assert body["reason"] is None
    assert body["gemini_mode"] == "live"
    assert body["gemini_model"] == settings.gemini_model
    assert body["supported_criteria"] == list(ALL_QUESTION_KEYS)
    assert body["ui_criteria"] == list(ALL_QUESTION_KEYS)
    assert "image_clarity_insufficient" in body["supported_criteria"]
    assert body["defaults"]["default_perturbations"] == 12
    assert body["defaults"]["default_superpixels"] == 4
    assert body["defaults"]["default_seed"] == 42
    assert body["defaults"]["mask_mode"] == "mean"
    assert body["active_job"] is None
    assert body["explanations"] == []
    assert body["stored_scores"]["scratches_cracks"] == 0.42
    assert body["stored_scores"]["image_clarity_insufficient"] == 0.42

    # Validation: unknown criteria and bad params rejected.
    bad_criterion = client.post(
        base + "/jobs", json={"criterion": "unknown_criterion"}
    )
    assert bad_criterion.status_code == 422
    assert bad_criterion.json()["error"]["code"] == "unsupported_criterion"
    bad_params = client.post(
        base + "/jobs",
        json={"criterion": "scratches_cracks", "num_perturbations": 2},
    )
    assert bad_params.status_code == 422
    assert bad_params.json()["error"]["code"] == "invalid_lime_parameters"
    extra_field = client.post(
        base + "/jobs", json={"criterion": "scratches_cracks", "unexpected": 1}
    )
    assert extra_field.status_code == 422

    started = client.post(
        base + "/jobs",
        json={
            "criterion": "scratches_cracks",
            "num_perturbations": 12,
            "num_superpixels": 4,
            "seed": 42,
        },
    )
    assert started.status_code == 202
    payload = started.json()
    assert payload["cached"] is False
    assert payload["job_id"] is not None
    job = payload["job"]
    assert job["status"] == "completed"
    assert job["progress_percent"] == 100.0
    assert job["error"] is None
    explanation = payload["explanation"]
    assert explanation is not None
    assert explanation["criterion"] == "scratches_cracks"
    assert explanation["criterion_label"] == "Rayures et fissures"
    assert explanation["stored_score_points"] == pytest.approx(42.0)
    assert explanation["reference_score_points"] == pytest.approx(
        explanation["reference_probability"] * 100.0, abs=1e-3
    )
    assert explanation["local_model_r2"] == pytest.approx(job["explanation"]["local_model_r2"])
    assert explanation["model_information"]["is_mock"] is False
    assert explanation["model_information"]["simulated"] is False
    assert explanation["model_information"]["gemini_mode"] == "live"
    assert explanation["model_information"]["prompt_reused"] is True
    assert explanation["model_information"]["scores_calibrated"] is False
    assert explanation["model_information"]["questions_count"] == 7
    assert explanation["guardrails"]["scores_calibrated"] is False
    assert explanation["guardrails"]["is_causal_proof"] is False
    assert explanation["guardrails"]["defect_localization_available"] is False
    assert explanation["guardrails"]["influential_regions_are_certain_localization"] is False
    assert explanation["guardrails"]["perturbation_analysis"] == "local_occlusion_sensitivity"
    assert explanation["perturbation_summary"]["actual_superpixels"] >= 2
    assert explanation["perturbation_summary"]["api_calls_successful"] == len(fake.calls)
    assert explanation["perturbation_summary"]["cache_hits"] == 0
    assert explanation["perturbation_summary"]["unique_masks_evaluated"] == len(fake.calls)
    assert explanation["perturbation_summary"]["requested_perturbations"] == 12
    assert explanation["perturbation_summary"]["requested_superpixels"] == 4
    assert explanation["perturbation_summary"]["api_calls_successful"] <= 14
    assert explanation["parameters"]["num_perturbations"] == 12
    assert explanation["parameters"]["num_superpixels"] == 4
    assert explanation["parameters"]["seed"] == 42
    assert explanation["parameters"]["mask_mode"] == "mean"
    assert explanation["parameters"]["jpeg_quality"] == 95
    assert len(explanation["contributions"]) == explanation["perturbation_summary"]["actual_superpixels"]
    assert len(explanation["top_regions"]) <= 3
    assert any("localisation certaine" in caveat for caveat in explanation["caveats"])
    assert any("calibr" in caveat for caveat in explanation["caveats"])
    assert explanation["stability"] is None
    assert explanation["schema_version"] == "1.0"
    assert explanation["created_at"]

    # Four artifact URLs are served as inline PNGs and never expose disk paths.
    for kind in ("original", "segmentation", "heatmap", "overlay"):
        image_meta = explanation["images"][kind]
        assert image_meta["kind"] == kind
        assert image_meta["available"] is True
        assert image_meta["image_url"].startswith(base + f"/explanations/scratches_cracks/images/")
        assert image_meta["width"] == 80
        assert image_meta["height"] == 140
        image_response = client.get(image_meta["image_url"])
        assert image_response.status_code == 200
        assert image_response.headers["content-type"] == "image/png"
        assert image_response.headers["x-content-type-options"] == "nosniff"
        assert image_response.content.startswith(b"\x89PNG")
    assert str(settings.storage_path) not in started.text
    assert str(settings.lime_dir) not in started.text

    # Cached explanation endpoint and job polling endpoint.
    fetched = client.get(base + "/explanations/scratches_cracks")
    assert fetched.status_code == 200
    assert fetched.json()["id"] == explanation["id"]
    job_response = client.get(base + f"/jobs/{payload['job_id']}")
    assert job_response.status_code == 200
    assert job_response.json()["status"] == "completed"
    assert job_response.json()["explanation"]["id"] == explanation["id"]

    # Status lists the persisted explanation summary.
    status_after = client.get(base).json()
    assert len(status_after["explanations"]) == 1
    summary = status_after["explanations"][0]
    assert summary["id"] == explanation["id"]
    assert summary["criterion"] == "scratches_cracks"
    assert summary["stored_score_points"] == pytest.approx(42.0)
    assert summary["api_calls_successful"] == len(fake.calls)
    assert summary["duration_ms"] == explanation["perturbation_summary"]["duration_ms"]

    # Second request with identical parameters returns the persisted result
    # (HTTP 200, cached=true) without any new Gemini call.
    calls_before = len(fake.calls)
    again = client.post(
        base + "/jobs",
        json={
            "criterion": "scratches_cracks",
            "num_perturbations": 12,
            "num_superpixels": 4,
            "seed": 42,
        },
    )
    assert again.status_code == 200
    again_body = again.json()
    assert again_body["cached"] is True
    assert again_body["explanation"]["id"] == explanation["id"]
    assert again_body["job_id"] is None
    assert len(fake.calls) == calls_before

    # Unknown image kind is rejected by FastAPI validation; unknown criterion 404.
    assert client.get(base + "/explanations/scratches_cracks/images/unknown").status_code == 422
    assert client.get(base + "/explanations/stains").status_code == 404
    assert client.get(base + "/explanations/stains/images/original").status_code == 404

    # Another criterion reuses the shared neighborhood: no new Gemini call.
    calls_before_other = len(fake.calls)
    deformation = client.post(
        base + "/jobs",
        json={
            "criterion": "deformation",
            "num_perturbations": 12,
            "num_superpixels": 4,
            "seed": 42,
        },
    )
    assert deformation.status_code == 202
    deformation_body = deformation.json()
    assert deformation_body["cached"] is False
    assert deformation_body["job"]["status"] == "completed"
    deformation_explanation = deformation_body["explanation"]
    assert deformation_explanation is not None
    assert deformation_explanation["criterion"] == "deformation"
    assert deformation_explanation["criterion_label"] == "Déformation du flacon"
    assert deformation_explanation["perturbation_summary"]["api_calls_successful"] == 0
    assert deformation_explanation["perturbation_summary"]["cache_hits"] >= 1
    assert len(fake.calls) == calls_before_other
    assert deformation_explanation["images"]["heatmap"]["image_url"].startswith(
        base + "/explanations/deformation/images/"
    )
    deformation_heatmap = client.get(deformation_explanation["images"]["heatmap"]["image_url"])
    assert deformation_heatmap.status_code == 200
    assert deformation_heatmap.content.startswith(b"\x89PNG")
    assert deformation_heatmap.content != client.get(
        explanation["images"]["heatmap"]["image_url"]
    ).content

    # Quality criterion is accepted as a LIME target.
    clarity = client.post(
        base + "/jobs",
        json={
            "criterion": "image_clarity_insufficient",
            "num_perturbations": 12,
            "num_superpixels": 4,
            "seed": 42,
        },
    )
    assert clarity.status_code == 202
    clarity_explanation = clarity.json()["explanation"]
    assert clarity_explanation is not None
    assert clarity_explanation["criterion"] == "image_clarity_insufficient"
    assert clarity_explanation["criterion_label"] == "Qualité et visibilité de l'image"
    assert clarity_explanation["perturbation_summary"]["api_calls_successful"] == 0
    assert len(fake.calls) == calls_before_other

    # Accepted aliases are normalised to canonical stored keys.
    alias = client.post(
        base + "/jobs",
        json={
            "criterion": "visible_leakage",
            "num_perturbations": 12,
            "num_superpixels": 4,
            "seed": 42,
        },
    )
    assert alias.status_code == 202
    alias_explanation = alias.json()["explanation"]
    assert alias_explanation is not None
    assert alias_explanation["criterion"] == "leakage"
    assert alias_explanation["criterion_label"] == "Fuite visible"
    assert alias_explanation["perturbation_summary"]["api_calls_successful"] == 0
    assert len(fake.calls) == calls_before_other
    assert client.get(base + "/explanations/leakage").status_code == 200
    assert client.get(base + "/explanations/visible_leakage").status_code == 200
    assert client.get(base + "/explanations/label_damage_position").status_code == 404

    status_after_all = client.get(base).json()
    assert len(status_after_all["explanations"]) == 4
    assert {item["criterion"] for item in status_after_all["explanations"]} == {
        "scratches_cracks",
        "deformation",
        "image_clarity_insufficient",
        "leakage",
    }
    deformation_summary = next(
        item
        for item in status_after_all["explanations"]
        if item["criterion"] == "deformation"
    )
    assert deformation_summary["heatmap_url"] == (
        base + "/explanations/deformation/images/heatmap"
    )
    assert deformation_summary["top_region_superpixel_id"] is not None
    assert deformation_summary["top_region_direction"] in {"positive", "negative", "weak"}
    assert deformation_summary["is_live"] is True


def test_lime_api_refuses_criterion_without_stored_score(client):
    settings = make_live_settings()
    scores = {
        key: {"probability": 0.42, "confidence": 0.8}
        for key in ALL_QUESTION_KEYS
        if key != "stains"
    }
    bid, _pid, tid = seed_product(settings, scores=scores)
    fake = FakeLimeEvaluator()
    install_lime(fake)
    base = f"/api/inspections/{bid}/products/{tid}/lime"

    status = client.get(base).json()
    assert status["available"] is True
    assert "stains" not in status["stored_scores"]
    refused = client.post(base + "/jobs", json={"criterion": "stains"})
    assert refused.status_code == 409
    assert refused.json()["error"]["code"] == "lime_score_unavailable"
    assert fake.calls == []


def test_lime_api_refuses_mock_simulated_fallback_and_missing_crop(client):
    # Mock mode: status unavailable and job refused with explicit code.
    mock_settings = make_live_settings(gemini_mock_mode=True)
    bid, _pid, tid = seed_product(mock_settings)
    install_lime(FakeLimeEvaluator(), gemini_mock_mode=True)
    base = f"/api/inspections/{bid}/products/{tid}/lime"
    status = client.get(base)
    assert status.status_code == 200
    body = status.json()
    assert body["available"] is False
    assert body["reason"] == "lime_requires_live_gemini"
    assert body["gemini_mode"] == "mock"
    refused = client.post(base + "/jobs", json={"criterion": "scratches_cracks"})
    assert refused.status_code == 409
    assert refused.json()["error"]["code"] == "lime_requires_live_gemini"
    assert client.get(base + "/explanations/scratches_cracks").status_code == 404
    assert client.get(base + "/explanations/scratches_cracks/images/original").status_code == 404

    # Simulated product in live mode.
    settings = make_live_settings()
    bid_sim, _pid_sim, tid_sim = seed_product(settings, is_mock=True)
    install_lime(FakeLimeEvaluator())
    base_sim = f"/api/inspections/{bid_sim}/products/{tid_sim}/lime"
    status_sim = client.get(base_sim).json()
    assert status_sim["available"] is False
    assert status_sim["reason"] == "lime_unavailable_simulated_product"
    refused_sim = client.post(base_sim + "/jobs", json={"criterion": "scratches_cracks"})
    assert refused_sim.status_code == 409
    assert refused_sim.json()["error"]["code"] == "lime_unavailable_simulated_product"

    # Fallback product (no real Gemini score).
    bid_fb, _pid_fb, tid_fb = seed_product(settings, gemini_response={"skipped": True})
    base_fb = f"/api/inspections/{bid_fb}/products/{tid_fb}/lime"
    status_fb = client.get(base_fb).json()
    assert status_fb["available"] is False
    assert status_fb["reason"] == "lime_unavailable_fallback"
    refused_fb = client.post(base_fb + "/jobs", json={"criterion": "scratches_cracks"})
    assert refused_fb.status_code == 409
    assert refused_fb.json()["error"]["code"] == "lime_unavailable_fallback"

    # Missing crop file.
    bid_crop, _pid_crop, tid_crop = seed_product(settings, with_crop=False)
    base_crop = f"/api/inspections/{bid_crop}/products/{tid_crop}/lime"
    status_crop = client.get(base_crop).json()
    assert status_crop["available"] is False
    assert status_crop["reason"] == "crop_unavailable"
    refused_crop = client.post(base_crop + "/jobs", json={"criterion": "scratches_cracks"})
    assert refused_crop.status_code == 409
    assert refused_crop.json()["error"]["code"] == "crop_unavailable"

    # Unknown batch/product.
    assert client.get("/api/inspections/9999/products/1/lime").status_code == 404
    assert client.get(f"/api/inspections/{bid_sim}/products/999/lime").status_code == 404
    assert client.post("/api/inspections/9999/products/1/lime/jobs", json={}).status_code == 404


def test_lime_api_quota_failure_exposes_sanitised_job_error(client):
    settings = make_live_settings()
    bid, _pid, tid = seed_product(settings)
    error = GeminiQuotaExceededError("quota exceeded (HTTP 429)", status_code=429)
    error.retry_after_seconds = None
    fake = FakeLimeEvaluator(error=error, raise_on_call=2)
    install_lime(fake)
    base = f"/api/inspections/{bid}/products/{tid}/lime"
    started = client.post(
        base + "/jobs",
        json={"criterion": "scratches_cracks", "num_perturbations": 12, "num_superpixels": 4},
    )
    assert started.status_code == 202
    payload = started.json()
    assert payload["job"]["status"] == "failed"
    assert payload["job"]["error"]["code"] == "quota_exceeded"
    assert "429" in payload["job"]["error"]["message"]
    assert payload["explanation"] is None
    assert payload["job"]["explanation_id"] is None
    # No partial explanation is exposed as complete.
    assert client.get(base + "/explanations/scratches_cracks").status_code == 404
    status = client.get(base).json()
    assert status["explanations"] == []
    with SessionLocal() as db:
        assert db.query(LimeExplanation).count() == 0
    # The first successful evaluation was kept in the partial cache.
    assert len(list((settings.lime_dir / "cache").glob("*.json"))) == 1


def test_lime_api_cancel_endpoint_and_resume(client):
    settings = make_live_settings()
    bid, _pid, tid = seed_product(settings)
    entered = threading.Event()
    release = threading.Event()

    class BlockingEvaluator(FakeLimeEvaluator):
        def evaluate_image_bytes(
            self,
            image_bytes: bytes,
            mime_type: str = "image/jpeg",
            *,
            label: str = "lime",
            max_retries: int | None = None,
        ) -> Any:
            entered.set()
            release.wait(timeout=5)
            return super().evaluate_image_bytes(
                image_bytes, mime_type, label=label, max_retries=max_retries
            )

    current = {"evaluator": BlockingEvaluator()}
    manager = LimeJobManager(
        settings=settings,
        evaluator_factory=lambda: current["evaluator"],
        inline=False,
    )
    app.dependency_overrides[get_app_settings] = lambda: settings
    app.dependency_overrides[get_lime_job_manager_dependency] = lambda: manager
    base = f"/api/inspections/{bid}/products/{tid}/lime"
    try:
        started = client.post(
            base + "/jobs",
            json={"criterion": "scratches_cracks", "num_perturbations": 12, "num_superpixels": 4},
        )
        assert started.status_code == 202
        job_id = started.json()["job_id"]
        assert entered.wait(timeout=5)

        # Conflict while active.
        conflict = client.post(
            base + "/jobs",
            json={"criterion": "stains", "num_perturbations": 12, "num_superpixels": 4},
        )
        assert conflict.status_code == 409
        assert conflict.json()["error"]["code"] == "lime_job_conflict"

        cancel = client.post(base + f"/jobs/{job_id}/cancel")
        assert cancel.status_code == 200
        release.set()
        _wait_for(
            lambda: client.get(base + f"/jobs/{job_id}").json()["status"] == "cancelled"
        )
        cancelled = client.get(base + f"/jobs/{job_id}").json()
        assert cancelled["error"]["code"] == "cancelled"
        assert cancelled["explanation"] is None
        assert client.get(base + "/explanations/scratches_cracks").status_code == 404

        # Resume with a fast evaluator; cached control evaluation is reused.
        resume_evaluator = FakeLimeEvaluator()
        current["evaluator"] = resume_evaluator
        resumed = client.post(
            base + "/jobs",
            json={"criterion": "scratches_cracks", "num_perturbations": 12, "num_superpixels": 4},
        )
        assert resumed.status_code == 202
        resumed_id = resumed.json()["job_id"]
        _wait_for(
            lambda: client.get(base + f"/jobs/{resumed_id}").json()["status"] == "completed"
        )
        completed = client.get(base + f"/jobs/{resumed_id}").json()
        assert completed["error"] is None
        assert completed["explanation"] is not None
        assert completed["explanation"]["perturbation_summary"]["cache_hits"] == 1
        assert completed["explanation"]["perturbation_summary"]["api_calls_successful"] == len(
            resume_evaluator.calls
        )
    finally:
        release.set()
        manager.shutdown(wait=False)


def test_lime_api_plain_language_all_criteria_preserves_existing_data(client):
    settings = make_live_settings()
    bid, _pid, tid = seed_product(settings)
    fake = FakeLimeEvaluator()
    install_lime(fake)
    base = f"/api/inspections/{bid}/products/{tid}/lime"

    existing_keys = {
        "id",
        "batch_id",
        "product_id",
        "track_id",
        "criterion",
        "criterion_label",
        "stored_probability",
        "stored_score_points",
        "reference_probability",
        "reference_score_points",
        "local_pred_probability",
        "local_pred_score_points",
        "intercept_probability",
        "intercept_score_points",
        "local_model_r2",
        "contributions",
        "top_regions",
        "perturbation_summary",
        "parameters",
        "model_information",
        "images",
        "stability",
        "caveats",
        "guardrails",
        "schema_version",
        "created_at",
    }
    explanations: dict[str, dict[str, Any]] = {}
    for criterion in ALL_QUESTION_KEYS:
        response = client.post(
            base + "/jobs",
            json={
                "criterion": criterion,
                "num_perturbations": 12,
                "num_superpixels": 4,
                "seed": 42,
            },
        )
        assert response.status_code in {200, 202}
        explanation = response.json()["explanation"]
        assert explanation is not None
        assert existing_keys.issubset(explanation)
        explanations[criterion] = explanation

        plain = explanation["plain_language"]
        assert plain is not None
        assert explanation["criterion_label"] in plain["summary"]
        assert plain["interpretation"]
        assert plain["fidelity"]["level"] in {"low", "moderate", "good", "unavailable"}
        assert len(plain["top_regions"]) <= 3
        assert [region["superpixel_id"] for region in plain["top_regions"]] == [
            region["superpixel_id"] for region in explanation["top_regions"]
        ]
        assert plain["thresholds"] == {
            "r2_low": 0.5,
            "r2_good": 0.75,
            "min_perturbations": 4,
            "recommended_perturbations": 12,
            "min_superpixels": 2,
            "recommended_superpixels_min": 8,
            "recommended_superpixels_max": 12,
        }
        assert "preuve causale" in plain["interpretation"]
        assert any("localisation certaine" in item for item in plain["limitations"])
        # 4 real superpixels is below the project-recommended 8-12 range.
        assert any(
            warning["code"] == "coarse_superpixels" for warning in plain["warnings"]
        )

    calls_after_generation = len(fake.calls)
    for criterion in ALL_QUESTION_KEYS:
        fetched = client.get(base + f"/explanations/{criterion}")
        assert fetched.status_code == 200
        body = fetched.json()
        assert existing_keys.issubset(body)
        assert body["plain_language"] == explanations[criterion]["plain_language"]
        # Every persisted contribution/score remains available alongside the narrative.
        assert body["contributions"] == explanations[criterion]["contributions"]
        assert body["top_regions"] == explanations[criterion]["top_regions"]
        assert body["perturbation_summary"] == explanations[criterion]["perturbation_summary"]
        assert body["parameters"] == explanations[criterion]["parameters"]
        assert body["model_information"] == explanations[criterion]["model_information"]
        assert body["images"] == explanations[criterion]["images"]
        assert body["caveats"] == explanations[criterion]["caveats"]
        assert body["guardrails"] == explanations[criterion]["guardrails"]
    # Reading the plain-language explanation never triggers a Gemini call.
    assert len(fake.calls) == calls_after_generation
