"""Offline tests for LIME orchestration, caching, cancellation and jobs."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from typing import Any

import pytest

from app.database import SessionLocal
from app.models import LimeExplanation, ProductInspection
from app.services.gemini_decision import GeminiQuotaExceededError
from app.services.lime_explainer import LimeCancelledError
from app.services.lime_service import (
    LimeJobConflictError,
    LimeJobManager,
    _cache_path,
    build_lime_cache_key,
    check_lime_availability,
    run_lime_for_product,
)
from app.services.questions import ALL_QUESTION_KEYS
from tests.api_test_support import reset_all
from tests.lime_fakes import FakeLimeEvaluator
from tests.lime_test_support import default_params, make_live_settings, seed_product


@pytest.fixture(autouse=True)
def isolated_state():
    reset_all()
    yield
    reset_all()


def _wait_for(predicate, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError("Timed out waiting for LIME job state")


# ---------------------------------------------------------------------------
# Availability
# ---------------------------------------------------------------------------
def test_availability_refuses_mock_simulated_fallback_and_missing_crop():
    settings = make_live_settings()
    bid, pid, tid = seed_product(settings)
    with SessionLocal() as db:
        product = db.get(ProductInspection, pid)
        assert check_lime_availability(product, settings, criterion="scratches_cracks")[0] is True

        # Mock/unconfigured Gemini is refused at settings level.
        mock_settings = make_live_settings(gemini_mock_mode=True)
        available, reason, _message = check_lime_availability(product, mock_settings)
        assert available is False
        assert reason == "lime_requires_live_gemini"

        # Simulated product is refused even in live mode.
        product.is_mock = True
        db.commit()
        available, reason, _ = check_lime_availability(product, settings)
        assert available is False
        assert reason == "lime_unavailable_simulated_product"
        product.is_mock = False
        db.commit()

        # Fallback product (skipped/error response) is refused.
        product.gemini_response = {"skipped": True}
        db.commit()
        available, reason, _ = check_lime_availability(product, settings)
        assert available is False
        assert reason == "lime_unavailable_fallback"
        product.gemini_response = {
            "simulated": False,
            "mode": "live",
            "answers": {key: {"noul": 0.4, "confidence": 0.8} for key in ALL_QUESTION_KEYS},
        }
        db.commit()

        # Missing stored score for the criterion is refused.
        product.defect_scores = {
            key: {"probability": 0.4, "confidence": 0.8}
            for key in ALL_QUESTION_KEYS
            if key != "scratches_cracks"
        }
        db.commit()
        available, reason, _ = check_lime_availability(
            product, settings, criterion="scratches_cracks"
        )
        assert available is False
        assert reason == "lime_score_unavailable"

        # Image quality is now a LIME target as well; aliases normalise to canonical keys.
        available, reason, _ = check_lime_availability(
            product, settings, criterion="image_clarity_insufficient"
        )
        assert available is True
        assert reason is None
        available, reason, _ = check_lime_availability(
            product, settings, criterion="visible_leakage"
        )
        assert available is True
        assert reason is None
        available, reason, _ = check_lime_availability(
            product, settings, criterion="unknown_criterion"
        )
        assert available is False
        assert reason == "unsupported_criterion"

        # Missing crop is refused.
        product.defect_scores = {
            key: {"probability": 0.4, "confidence": 0.8} for key in ALL_QUESTION_KEYS
        }
        db.commit()
        crop = settings.crops_dir / f"batch_{bid:04d}" / f"track_{tid:04d}.jpg"
        crop.unlink()
        available, reason, _ = check_lime_availability(
            product, settings, criterion="scratches_cracks"
        )
        assert available is False
        assert reason == "crop_unavailable"


# ---------------------------------------------------------------------------
# Runner / cache / sharing
# ---------------------------------------------------------------------------
def test_run_persists_explanation_artifacts_and_metrics():
    settings = make_live_settings()
    bid, pid, tid = seed_product(settings)
    params = default_params()
    evaluator = FakeLimeEvaluator()

    with SessionLocal() as db:
        product = db.get(ProductInspection, pid)
        outcome = run_lime_for_product(
            db,
            product,
            settings=settings,
            parameters=params,
            criterion="scratches_cracks",
            evaluator=evaluator,
        )
        row = outcome.row
        summary = row.perturbation_summary
        assert row.id is not None
        assert row.criterion == "scratches_cracks"
        assert row.original_probability == pytest.approx(0.42)
        assert 0.0 <= row.reference_probability <= 1.0
        assert row.model_information["is_mock"] is False
        assert row.model_information["simulated"] is False
        assert row.model_information["gemini_mode"] == "live"
        assert row.model_information["prompt_reused"] is True
        assert row.model_information["questions_count"] == 7
        assert row.model_information["score_target"] == "noul_probability"
        assert row.model_information["scores_calibrated"] is False
        assert row.schema_version == "1.0"
        assert any("localisation certaine" in caveat for caveat in row.caveats)

        actual_superpixels = summary["actual_superpixels"]
        assert actual_superpixels >= 2
        assert len(row.contributions) == actual_superpixels
        assert all(item["direction"] in {"positive", "negative", "weak"} for item in row.contributions)
        assert len(row.top_regions) <= 3

        # One original control + one fully masked control + unique masks.
        used = outcome.used_keys
        assert len(evaluator.calls) == len(used)
        assert len(used) <= params.num_perturbations + 2
        assert summary["unique_masks_evaluated"] == len(used)
        assert summary["api_calls_successful"] == len(used)
        assert summary["api_calls_attempted"] == len(used)
        assert summary["cache_hits"] == 0
        assert summary["retries"] == 0
        assert summary["tokens"]["total_tokens"] == 120 * len(used)
        assert summary["duration_ms"] >= 0
        assert summary["all_masked_probability"] is not None
        assert summary["reference_probability"] is not None
        assert summary["score_delta_vs_stored_points"] is not None

        # Persisted PNG artifacts are real files under storage/lime only.
        for kind in ("original", "segmentation", "heatmap", "overlay"):
            artifact = row.artifacts[kind]
            path = settings.storage_path / artifact["path"]
            assert path.is_file()
            assert path.stat().st_size > 0
            assert path.read_bytes().startswith(b"\x89PNG")
            assert path.resolve().is_relative_to(settings.lime_dir.resolve())
            assert artifact["width"] == 80
            assert artifact["height"] == 140

        # Cache file is written with the exact neighborhood evaluations.
        cache_key = build_lime_cache_key(
            settings=settings,
            crop_sha256=hashlib.sha256(
                (settings.crops_dir / f"batch_{bid:04d}" / f"track_{tid:04d}.jpg").read_bytes()
            ).hexdigest(),
            parameters=params,
        )
        cache_file = _cache_path(settings, cache_key)
        assert cache_file.is_file()
        payload = json.loads(cache_file.read_text(encoding="utf-8"))
        assert set(payload["evaluations"]) == used
        for evaluation in payload["evaluations"].values():
            assert set(ALL_QUESTION_KEYS).issubset(evaluation["probabilities"])

        # Re-running the same criterion hits the cache (no evaluator call).
        evaluator_again = FakeLimeEvaluator()
        outcome_again = run_lime_for_product(
            db,
            product,
            settings=settings,
            parameters=params,
            criterion="scratches_cracks",
            evaluator=evaluator_again,
        )
        assert evaluator_again.calls == []
        assert outcome_again.api_calls_successful == 0
        assert outcome_again.cache_hits == len(used)
        assert db.query(LimeExplanation).count() == 1

        # Another criterion shares the same neighborhood: zero new Gemini calls.
        evaluator_other = FakeLimeEvaluator()
        outcome_other = run_lime_for_product(
            db,
            product,
            settings=settings,
            parameters=params,
            criterion="stains",
            evaluator=evaluator_other,
        )
        assert evaluator_other.calls == []
        assert outcome_other.api_calls_successful == 0
        assert outcome_other.cache_hits == len(used)
        assert outcome_other.row.criterion == "stains"
        assert db.query(LimeExplanation).count() == 2


def test_all_seven_criteria_get_independent_explanations_from_one_shared_neighborhood():
    settings = make_live_settings()
    bid, pid, tid = seed_product(settings)
    params = default_params()
    first_evaluator = FakeLimeEvaluator()
    expected_labels = {
        "scratches_cracks": "Rayures et fissures",
        "deformation": "Déformation du flacon",
        "cap_closure": "État du bouchon et fermeture",
        "label_damage": "État et position de l'étiquette",
        "stains": "Taches et salissures",
        "leakage": "Fuite visible",
        "image_clarity_insufficient": "Qualité et visibilité de l'image",
    }
    criteria = list(ALL_QUESTION_KEYS)
    assert len(criteria) == 7

    with SessionLocal() as db:
        product = db.get(ProductInspection, pid)
        first_outcome = run_lime_for_product(
            db,
            product,
            settings=settings,
            parameters=params,
            criterion="scratches_cracks",
            evaluator=first_evaluator,
        )
        first_calls = len(first_evaluator.calls)
        used_keys = first_outcome.used_keys
        assert first_calls == len(used_keys)

        outcomes = {"scratches_cracks": first_outcome}
        for criterion in criteria:
            if criterion == "scratches_cracks":
                continue
            evaluator = FakeLimeEvaluator()
            outcome = run_lime_for_product(
                db,
                product,
                settings=settings,
                parameters=params,
                criterion=criterion,
                evaluator=evaluator,
            )
            assert evaluator.calls == []
            assert outcome.api_calls_successful == 0
            assert outcome.cache_hits == len(used_keys)
            assert outcome.row.criterion == criterion
            outcomes[criterion] = outcome

        rows = db.query(LimeExplanation).order_by(LimeExplanation.id).all()
        assert len(rows) == 7
        assert {row.criterion for row in rows} == set(criteria)
        assert len(first_evaluator.calls) == first_calls

        contribution_signatures: set[str] = set()
        heatmap_bytes: dict[str, bytes] = {}
        for criterion in criteria:
            row = outcomes[criterion].row
            assert row.model_information["criterion_label"] == expected_labels[criterion]
            assert row.model_information["criteria_available"] == criteria
            assert len(row.contributions) >= 2
            assert all(
                isinstance(item["contribution"], (int, float))
                and item["contribution"] == item["contribution"]
                for item in row.contributions
            )
            assert row.artifacts["heatmap"]["path"].startswith(
                f"lime/batch_{bid:04d}/track_{tid:04d}/{criterion}/"
            )
            assert row.artifacts["overlay"]["path"].startswith(
                f"lime/batch_{bid:04d}/track_{tid:04d}/{criterion}/"
            )
            contribution_signatures.add(
                json.dumps(
                    [
                        (item["superpixel_id"], item["contribution"])
                        for item in row.contributions
                    ],
                    sort_keys=True,
                )
            )
            heatmap_bytes[criterion] = (
                settings.storage_path / row.artifacts["heatmap"]["path"]
            ).read_bytes()

        # Each criterion has its own local regression and its own rendered map.
        assert len(contribution_signatures) >= 2
        assert heatmap_bytes["scratches_cracks"] != heatmap_bytes["deformation"]

        # Alias requests reuse the canonical persisted row without new Gemini calls.
        alias_evaluator = FakeLimeEvaluator()
        alias_outcome = run_lime_for_product(
            db,
            product,
            settings=settings,
            parameters=params,
            criterion="visible_leakage",
            evaluator=alias_evaluator,
        )
        assert alias_evaluator.calls == []
        assert alias_outcome.row.criterion == "leakage"
        assert alias_outcome.row.id == outcomes["leakage"].row.id
        assert db.query(LimeExplanation).count() == 7


def test_cancellation_keeps_partial_cache_and_resume_skips_completed_calls():
    settings = make_live_settings()
    _bid, pid, _tid = seed_product(settings)
    params = default_params()

    state = {"cancelled": False}

    def cancel_after_second_call(call_number: int, _bytes: bytes, _label: str) -> None:
        if call_number == 2:
            state["cancelled"] = True

    first = FakeLimeEvaluator(on_call=cancel_after_second_call)
    with SessionLocal() as db:
        product = db.get(ProductInspection, pid)
        with pytest.raises(LimeCancelledError):
            run_lime_for_product(
                db,
                product,
                settings=settings,
                parameters=params,
                criterion="scratches_cracks",
                evaluator=first,
                is_cancelled=lambda: state["cancelled"],
            )
        assert len(first.calls) == 2
        assert db.query(LimeExplanation).count() == 0

        resume = FakeLimeEvaluator()
        outcome = run_lime_for_product(
            db,
            product,
            settings=settings,
            parameters=params,
            criterion="scratches_cracks",
            evaluator=resume,
            is_cancelled=lambda: False,
        )
        assert len(resume.calls) == len(outcome.used_keys) - 2
        assert outcome.cache_hits == 2
        assert outcome.api_calls_successful == len(outcome.used_keys) - 2
        assert outcome.row.perturbation_summary["cache_hits"] == 2
        assert outcome.row.perturbation_summary["api_calls_successful"] == len(outcome.used_keys) - 2
        assert db.query(LimeExplanation).count() == 1


def test_quota_error_propagates_without_fabricating_a_result():
    settings = make_live_settings()
    _bid, pid, _tid = seed_product(settings)
    params = default_params()
    error = GeminiQuotaExceededError("quota exceeded (HTTP 429)", status_code=429)
    error.retry_after_seconds = None
    evaluator = FakeLimeEvaluator(error=error, raise_on_call=2)

    with SessionLocal() as db:
        product = db.get(ProductInspection, pid)
        with pytest.raises(GeminiQuotaExceededError):
            run_lime_for_product(
                db,
                product,
                settings=settings,
                parameters=params,
                criterion="scratches_cracks",
                evaluator=evaluator,
            )
        # The first successful control evaluation remains cached for a retry.
        cache_files = list((settings.lime_dir / "cache").glob("*.json"))
        assert len(cache_files) == 1
        payload = json.loads(cache_files[0].read_text(encoding="utf-8"))
        assert len(payload["evaluations"]) == 1
        assert db.query(LimeExplanation).count() == 0


# ---------------------------------------------------------------------------
# Job manager
# ---------------------------------------------------------------------------
def test_job_manager_cancel_conflict_and_resume_with_partial_cache():
    settings = make_live_settings()
    _bid, pid, tid = seed_product(settings)
    params = default_params()

    entered = threading.Event()
    release = threading.Event()

    class BlockingEvaluator(FakeLimeEvaluator):
        def evaluate_image_bytes(self, image_bytes: bytes, mime_type: str = "image/jpeg", *, label: str = "lime", max_retries: int | None = None) -> Any:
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
    try:
        job, created = manager.start_job(
            product_id=pid,
            batch_id=_bid,
            track_id=tid,
            criterion="scratches_cracks",
            parameters=params,
        )
        assert created is True
        assert entered.wait(timeout=5)

        # Another job cannot start while one is active.
        with pytest.raises(LimeJobConflictError):
            manager.start_job(
                product_id=pid,
                batch_id=_bid,
                track_id=tid,
                criterion="stains",
                parameters=params,
            )

        cancelled = manager.cancel_job(job.job_id)
        assert cancelled.cancel_event.is_set()
        release.set()
        _wait_for(lambda: manager.get_job(job.job_id).status == "cancelled")
        _wait_for(lambda: manager.get_active_job() is None)
        job_after = manager.get_job(job.job_id)
        assert job_after.error_code == "cancelled"
        assert job_after.explanation_id is None

        # First in-flight evaluation was persisted before cancellation.
        cache_files = list((settings.lime_dir / "cache").glob("*.json"))
        assert len(cache_files) == 1
        payload = json.loads(cache_files[0].read_text(encoding="utf-8"))
        assert len(payload["evaluations"]) == 1

        # Resume: only the missing masks are sent to Gemini.
        resume_evaluator = FakeLimeEvaluator()
        current["evaluator"] = resume_evaluator
        resumed, created_again = manager.start_job(
            product_id=pid,
            batch_id=_bid,
            track_id=tid,
            criterion="scratches_cracks",
            parameters=params,
        )
        assert created_again is True
        _wait_for(lambda: manager.get_job(resumed.job_id).status == "completed")
        finished = manager.get_job(resumed.job_id)
        assert finished.explanation_id is not None
        assert finished.error_code is None
        assert len(resume_evaluator.calls) >= 1
        # 1 cached control + missing evaluations == complete neighborhood.
        assert len(resume_evaluator.calls) <= params.num_perturbations + 1
        with SessionLocal() as db:
            row = db.get(LimeExplanation, finished.explanation_id)
            assert row is not None
            assert row.perturbation_summary["cache_hits"] == 1
            assert row.perturbation_summary["api_calls_successful"] == len(resume_evaluator.calls)
    finally:
        release.set()
        manager.shutdown(wait=False)


def test_job_manager_records_quota_failure_without_explanation():
    settings = make_live_settings()
    bid, pid, tid = seed_product(settings)
    params = default_params()
    error = GeminiQuotaExceededError("quota exceeded (HTTP 429)", status_code=429)
    error.retry_after_seconds = None
    evaluator = FakeLimeEvaluator(error=error, raise_on_call=2)
    manager = LimeJobManager(
        settings=settings,
        evaluator_factory=lambda: evaluator,
        inline=True,
    )
    job, _created = manager.start_job(
        product_id=pid,
        batch_id=bid,
        track_id=tid,
        criterion="scratches_cracks",
        parameters=params,
    )
    assert job.status == "failed"
    assert job.error_code == "quota_exceeded"
    assert "429" in (job.error_message or "")
    assert job.explanation_id is None
    with SessionLocal() as db:
        assert db.query(LimeExplanation).count() == 0
