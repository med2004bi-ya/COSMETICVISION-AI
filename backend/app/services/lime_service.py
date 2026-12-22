"""On-demand LIME orchestration, cache, background jobs and persistence.

LIME is intentionally separate from the normal inspection pipeline: nothing in
``InspectionPipeline`` or ``XaiService`` calls this module. A job is created
only by an explicit user request, uses live Gemini only, and persists both the
neighborhood evaluation cache (to resume / avoid recomputation) and the final
explanation + PNG artifacts.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
import hashlib
import json
import logging
import threading
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

from sqlalchemy.orm import Session

from ..config import Settings, get_settings
from ..database import SessionLocal
from ..models import LimeExplanation, ProductInspection, utcnow
from .gemini_decision import (
    CROP_CONTEXT_TEXT,
    IMAGE_RESOLUTION,
    GeminiDecisionError,
    GeminiInspectionResult,
)
from .gemini_evaluator import GeminiImageEvaluator, LIME_LIVE_REQUIRED_CODE
from .lime_explainer import (
    LIME_CAVEATS,
    LIME_SCHEMA_VERSION,
    CriterionLimeResult,
    LimeCancelledError,
    LimeComputationError,
    LimeParameters,
    MaskEvaluation,
    all_masked_image,
    all_masked_key,
    all_visible_key,
    build_fudged_image,
    compute_contributions,
    decode_rgb_image,
    encode_rgb_jpeg,
    explain_criteria,
    render_heatmap,
    render_overlay,
    render_segmentation,
    segment_image,
    summarize_perturbation_scores,
    write_png,
)
from .questions import (
    ALL_QUESTION_KEYS,
    CRITERION_LABELS_FR,
    build_inspection_questions,
    criterion_label_fr,
    normalize_criterion_key,
)
from .xai_service import resolve_evidence_file

logger = logging.getLogger(__name__)

# All seven inspection criteria (six defects + the image-quality criterion) can
# be explained on demand. Canonical keys remain unchanged for compatibility.
LIME_CRITERIA: tuple[str, ...] = ALL_QUESTION_KEYS
LIME_CRITERION_LABELS_FR: dict[str, str] = dict(CRITERION_LABELS_FR)

_CACHE_LOCK = threading.Lock()
_CACHE_SCHEMA_VERSION = "1"


class LimeUnavailableError(Exception):
    """Raised when LIME cannot be run for a product/criterion."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class LimeJobConflictError(Exception):
    def __init__(self, message: str, *, active_job_id: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.active_job_id = active_job_id


class LimeJobNotFoundError(Exception):
    pass


# ---------------------------------------------------------------------------
# Availability / validation helpers
# ---------------------------------------------------------------------------
def _product_raw(product: ProductInspection) -> dict[str, Any]:
    raw = product.gemini_response
    return dict(raw) if isinstance(raw, Mapping) else {}


def product_is_simulated(product: ProductInspection) -> bool:
    raw = _product_raw(product)
    return (
        bool(product.is_mock)
        or raw.get("simulated") is True
        or raw.get("mock") is True
        or raw.get("mode") == "mock"
    )


def product_is_fallback(product: ProductInspection) -> bool:
    raw = _product_raw(product)
    if not raw:
        return True
    return bool(raw.get("skipped")) or isinstance(raw.get("error"), Mapping)


def stored_criterion_probability(product: ProductInspection, criterion: str) -> float | None:
    scores = product.defect_scores if isinstance(product.defect_scores, Mapping) else {}
    entry = scores.get(criterion)
    if not isinstance(entry, Mapping):
        return None
    value = entry.get("probability")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if number < 0.0 or number > 1.0 or number != number:
        return None
    return number


def check_lime_availability(
    product: ProductInspection,
    settings: Settings,
    *,
    criterion: str | None = None,
) -> tuple[bool, str | None, str | None]:
    """Return ``(available, reason_code, message)`` for this product."""
    if settings.gemini_effective_mode != "live":
        return (
            False,
            LIME_LIVE_REQUIRED_CODE,
            "L'explication LIME nécessite un score Gemini réel : le mode mock ou non configuré est refusé.",
        )
    if product_is_simulated(product):
        return (
            False,
            "lime_unavailable_simulated_product",
            "Ce produit provient d'une inspection simulée (mock) : ses scores ne sont pas de vrais scores Gemini.",
        )
    if product_is_fallback(product):
        return (
            False,
            "lime_unavailable_fallback",
            "Ce produit est en repli sécurisé sans score Gemini exploitable : LIME ne peut pas être calculé.",
        )
    canonical_criterion = (
        normalize_criterion_key(criterion) if criterion is not None else None
    )
    if canonical_criterion is not None:
        if canonical_criterion not in LIME_CRITERIA:
            return (
                False,
                "unsupported_criterion",
                f"Le critère '{criterion}' n'est pas un critère supporté par LIME.",
            )
        if stored_criterion_probability(product, canonical_criterion) is None:
            return (
                False,
                "lime_score_unavailable",
                f"Aucun score Gemini exploitable n'est enregistré pour le critère '{canonical_criterion}'.",
            )
    else:
        if not any(stored_criterion_probability(product, c) is not None for c in LIME_CRITERIA):
            return (
                False,
                "lime_score_unavailable",
                "Aucun score Gemini exploitable n'est enregistré pour ce produit.",
            )
    crop_path, reason = resolve_evidence_file(
        settings,
        kind="crop",
        stored_path=product.crop_path,
        batch_id=int(product.batch_id),
        track_id=int(product.track_id),
    )
    if crop_path is None:
        return (
            False,
            "crop_unavailable",
            f"Le crop du flacon n'est pas disponible ({reason or 'file_missing'}).",
        )
    return True, None, None


# ---------------------------------------------------------------------------
# Cache helpers
# ---------------------------------------------------------------------------
def _prompt_hash() -> str:
    payload = {
        "context": CROP_CONTEXT_TEXT,
        "questions": build_inspection_questions(),
        "resolution": IMAGE_RESOLUTION,
    }
    # Model/api_version are also in the cache key; this digest isolates the
    # exact shared wording so any prompt change invalidates the cache.
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def build_lime_cache_key(
    *,
    settings: Settings,
    crop_sha256: str,
    parameters: LimeParameters,
) -> str:
    payload = {
        "schema": _CACHE_SCHEMA_VERSION,
        "lime_schema": LIME_SCHEMA_VERSION,
        "crop_sha256": crop_sha256,
        "model": settings.gemini_model,
        "api_version": settings.gemini_api_version,
        "prompt_hash": _prompt_hash(),
        "parameters": parameters.to_dict(),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def _cache_path(settings: Settings, cache_key: str) -> Path:
    return settings.lime_dir / "cache" / f"{cache_key}.json"


def _load_cache(settings: Settings, cache_key: str) -> dict[str, MaskEvaluation]:
    path = _cache_path(settings, cache_key)
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        logger.warning("Ignoring unreadable LIME cache file %s", path.name)
        return {}
    if not isinstance(payload, Mapping) or payload.get("cache_key") != cache_key:
        return {}
    raw_evaluations = payload.get("evaluations")
    if not isinstance(raw_evaluations, Mapping):
        return {}
    evaluations: dict[str, MaskEvaluation] = {}
    for key, raw in raw_evaluations.items():
        if not isinstance(key, str) or not isinstance(raw, Mapping):
            continue
        try:
            evaluation = MaskEvaluation.from_cache_dict(raw)
        except (TypeError, ValueError):
            continue
        if not set(ALL_QUESTION_KEYS).issubset(evaluation.probabilities):
            continue
        evaluations[key] = evaluation
    return evaluations


def _save_cache(
    settings: Settings,
    cache_key: str,
    parameters: LimeParameters,
    evaluations: Mapping[str, MaskEvaluation],
) -> None:
    path = _cache_path(settings, cache_key)
    payload = {
        "cache_version": _CACHE_SCHEMA_VERSION,
        "lime_schema": LIME_SCHEMA_VERSION,
        "cache_key": cache_key,
        "parameters": parameters.to_dict(),
        "evaluations": {key: ev.to_cache_dict() for key, ev in evaluations.items()},
    }
    with _CACHE_LOCK:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_name(f"{path.name}.tmp")
            temp.write_text(
                json.dumps(payload, ensure_ascii=False, sort_keys=True),
                encoding="utf-8",
            )
            temp.replace(path)
        except OSError:
            logger.warning("Could not persist LIME cache file %s", path.name)


def _to_mask_evaluation(result: Any) -> MaskEvaluation:
    if isinstance(result, MaskEvaluation):
        return result
    scores = getattr(result, "scores", None)
    if not isinstance(scores, Mapping):
        raise LimeComputationError("Gemini evaluator returned an invalid result.")
    probabilities: dict[str, float] = {}
    for key in ALL_QUESTION_KEYS:
        score = scores.get(key)
        if score is None:
            raise LimeComputationError(
                f"Gemini evaluator response is missing the score for '{key}'."
            )
        probability = getattr(score, "probability", None)
        if probability is None and isinstance(score, Mapping):
            probability = score.get("probability")
        if isinstance(probability, bool) or not isinstance(probability, (int, float)):
            raise LimeComputationError(
                f"Gemini evaluator returned an invalid probability for '{key}'."
            )
        number = float(probability)
        if number < 0.0 or number > 1.0 or number != number:
            raise LimeComputationError(
                f"Gemini evaluator returned an out-of-range probability for '{key}'."
            )
        probabilities[key] = number
    usage = getattr(result, "usage", None)
    return MaskEvaluation(
        probabilities=probabilities,
        latency_ms=max(0, int(getattr(result, "latency_ms", 0) or 0)),
        attempts=max(1, int(getattr(result, "attempts", 1) or 1)),
        usage=dict(usage) if isinstance(usage, Mapping) else None,
    )


def _crop_mime_type(crop_path: Path) -> str:
    suffix = crop_path.suffix.lower()
    if suffix in {".jpg", ".jpeg"}:
        return "image/jpeg"
    if suffix == ".png":
        return "image/png"
    if suffix == ".webp":
        return "image/webp"
    return "image/jpeg"


def _sum_usage(usages: list[dict[str, Any] | None]) -> dict[str, int]:
    totals: dict[str, int] = {}
    for usage in usages:
        if not isinstance(usage, Mapping):
            continue
        for key in ("total_input_tokens", "total_output_tokens", "total_tokens"):
            value = usage.get(key)
            if isinstance(value, int) and not isinstance(value, bool):
                totals[key] = totals.get(key, 0) + value
    return totals


def _lime_version() -> str | None:
    try:
        from importlib.metadata import version

        return version("lime")
    except Exception:  # noqa: BLE001 - metadata is optional
        return None


def _skimage_version() -> str | None:
    try:
        import skimage

        return str(skimage.__version__)
    except Exception:  # noqa: BLE001 - metadata is optional
        return None


# ---------------------------------------------------------------------------
# Core synchronous runner
# ---------------------------------------------------------------------------
@dataclass
class LimeRunOutcome:
    row: LimeExplanation
    used_keys: set[str]
    api_calls_successful: int
    api_calls_attempted: int
    cache_hits: int
    duration_ms: int


def run_lime_for_product(
    db: Session,
    product: ProductInspection,
    *,
    settings: Settings,
    parameters: LimeParameters,
    criterion: str,
    evaluator: Any,
    is_cancelled: Callable[[], bool] | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> LimeRunOutcome:
    """Run one LIME explanation synchronously (called by the job worker/tests)."""
    started_at = time.monotonic()
    cancel_check = is_cancelled or (lambda: False)
    criterion = normalize_criterion_key(criterion)

    available, reason, message = check_lime_availability(
        product, settings, criterion=criterion
    )
    if not available:
        raise LimeUnavailableError(reason or "lime_unavailable", message or "LIME indisponible.")

    crop_path, resolve_reason = resolve_evidence_file(
        settings,
        kind="crop",
        stored_path=product.crop_path,
        batch_id=int(product.batch_id),
        track_id=int(product.track_id),
    )
    if crop_path is None:
        raise LimeUnavailableError(
            "crop_unavailable",
            f"Le crop du flacon n'est pas disponible ({resolve_reason or 'file_missing'}).",
        )
    try:
        crop_bytes = crop_path.read_bytes()
    except OSError as exc:
        raise LimeUnavailableError("crop_unavailable", "Le crop du flacon n'est pas lisible.") from exc
    if not crop_bytes:
        raise LimeUnavailableError("crop_unavailable", "Le crop du flacon est vide.")
    crop_sha256 = hashlib.sha256(crop_bytes).hexdigest()
    image_rgb = decode_rgb_image(crop_bytes)
    segments = segment_image(image_rgb, parameters)
    actual_superpixels = int(segments.max()) + 1

    cache_key = build_lime_cache_key(
        settings=settings, crop_sha256=crop_sha256, parameters=parameters
    )
    cache = _load_cache(settings, cache_key)
    initial_cache_keys = set(cache)
    new_keys: set[str] = set()
    used_keys: set[str] = set()
    api_calls_attempted = 0

    visible_key = all_visible_key(actual_superpixels)
    masked_key = all_masked_key(actual_superpixels)
    used_keys.update({visible_key, masked_key})

    def persist() -> None:
        _save_cache(settings, cache_key, parameters, cache)

    def evaluate_control(key: str, image_bytes: bytes, label: str) -> None:
        nonlocal api_calls_attempted
        if key in cache:
            return
        if cancel_check():
            raise LimeCancelledError("LIME job was cancelled.")
        result = evaluator.evaluate_image_bytes(
            image_bytes,
            _crop_mime_type(crop_path) if key == visible_key else "image/jpeg",
            label=label,
            max_retries=settings.lime_max_retries,
        )
        evaluation = _to_mask_evaluation(result)
        cache[key] = evaluation
        new_keys.add(key)
        api_calls_attempted += int(evaluation.attempts)
        persist()
        if cancel_check():
            raise LimeCancelledError("LIME job was cancelled.")

    # Control 1: exact original crop bytes (same input as normal inspection).
    evaluate_control(visible_key, crop_bytes, f"{criterion}:original")

    # Control 2: fully masked crop (measures masking / out-of-distribution effect).
    masked_rgb = all_masked_image(image_rgb, segments, parameters.mask_mode)
    masked_bytes = encode_rgb_jpeg(masked_rgb, parameters.jpeg_quality)
    evaluate_control(masked_key, masked_bytes, f"{criterion}:all_masked")

    if cancel_check():
        raise LimeCancelledError("LIME job was cancelled.")

    # Precompute the exact mask keys sampled by this LIME seed (plus controls).
    from .lime_explainer import generate_lime_mask_matrix, mask_key

    mask_matrix = generate_lime_mask_matrix(
        parameters.num_perturbations, actual_superpixels, parameters.seed
    )
    used_keys.update(mask_key(row) for row in mask_matrix)
    initial_evaluations = {
        key: cache[key] for key in used_keys if key in cache
    }

    def evaluate_mask(key: str, perturbed_rgb: np.ndarray) -> MaskEvaluation:
        nonlocal api_calls_attempted
        if key in cache:
            return cache[key]
        if cancel_check():
            raise LimeCancelledError("LIME job was cancelled.")
        encoded = encode_rgb_jpeg(perturbed_rgb, parameters.jpeg_quality)
        result = evaluator.evaluate_image_bytes(
            encoded,
            "image/jpeg",
            label=f"{criterion}:{key[:16]}",
            max_retries=settings.lime_max_retries,
        )
        evaluation = _to_mask_evaluation(result)
        cache[key] = evaluation
        new_keys.add(key)
        api_calls_attempted += int(evaluation.attempts)
        persist()
        return evaluation

    results = explain_criteria(
        image_rgb=image_rgb,
        segments=segments,
        parameters=parameters,
        criteria=(criterion,),
        initial_evaluations=initial_evaluations,
        evaluate_mask=evaluate_mask,
        is_cancelled=cancel_check,
        progress=progress,
    )
    criterion_result = results[criterion]

    used_evaluations = {key: cache[key] for key in used_keys if key in cache}
    new_keys_used = used_keys - initial_cache_keys
    api_calls_successful = len(new_keys_used)
    cache_hits = len(used_keys & initial_cache_keys)
    retries = max(0, api_calls_attempted - api_calls_successful)
    tokens = _sum_usage([cache[key].usage for key in new_keys_used if key in cache])
    latencies = [int(cache[key].latency_ms) for key in new_keys_used if key in cache]
    duration_ms = max(0, int(round((time.monotonic() - started_at) * 1000)))

    perturbation_summary = summarize_perturbation_scores(
        used_evaluations,
        criterion=criterion,
        reference_key=visible_key,
        all_masked_key=masked_key,
        changed_threshold_probability=0.01,
    )
    perturbation_summary.update(
        {
            "requested_perturbations": int(parameters.num_perturbations),
            "requested_superpixels": int(parameters.num_superpixels),
            "actual_superpixels": actual_superpixels,
            "unique_masks_evaluated": len(used_evaluations),
            "api_calls_successful": api_calls_successful,
            "api_calls_attempted": api_calls_attempted,
            "retries": retries,
            "cache_hits": cache_hits,
            "tokens": tokens or None,
            "duration_ms": duration_ms,
            "api_latency_ms_avg": (
                round(sum(latencies) / len(latencies), 2) if latencies else None
            ),
            "api_latency_ms_max": max(latencies) if latencies else None,
            "score_delta_vs_stored_points": None,
        }
    )

    stored_probability = stored_criterion_probability(product, criterion)
    reference_probability = float(
        cache[visible_key].probabilities[criterion]
    )
    if stored_probability is not None:
        perturbation_summary["score_delta_vs_stored_points"] = round(
            (reference_probability - stored_probability) * 100.0, 4
        )

    # Artifacts (PNG) under storage/lime/batch_XXXX/track_YYYY/<criterion>/<cache_key>/
    artifact_dir = (
        settings.lime_dir
        / f"batch_{int(product.batch_id):04d}"
        / f"track_{int(product.track_id):04d}"
        / criterion
        / cache_key
    )
    artifacts_to_write = {
        "original": image_rgb,
        "segmentation": render_segmentation(image_rgb, segments),
        "heatmap": render_heatmap(criterion_result.contributions, segments),
        "overlay": render_overlay(image_rgb, criterion_result.contributions, segments),
    }
    artifacts: dict[str, dict[str, Any]] = {}
    height, width = image_rgb.shape[:2]
    for kind, rgb in artifacts_to_write.items():
        path = artifact_dir / f"{kind}.png"
        if not write_png(path, rgb):
            raise LimeComputationError(
                f"Could not write LIME artifact '{kind}'."
            )
        artifacts[kind] = {
            "path": path.resolve().relative_to(settings.storage_path.resolve()).as_posix(),
            "width": int(width),
            "height": int(height),
        }

    model_information = {
        "gemini_model": settings.gemini_model,
        "gemini_api_version": settings.gemini_api_version,
        "gemini_mode": settings.gemini_effective_mode,
        "is_mock": False,
        "simulated": False,
        "prompt_reused": True,
        "shared_context_reused": True,
        "questions_count": len(ALL_QUESTION_KEYS),
        "image_resolution": IMAGE_RESOLUTION,
        "score_target": "noul_probability",
        "score_display": "probability_times_100",
        "scores_calibrated": False,
        "lime_version": _lime_version(),
        "skimage_version": _skimage_version(),
        "segmentation": "slic",
        "mask_mode": parameters.mask_mode,
        "image_encoding": "jpeg",
        "jpeg_quality": int(parameters.jpeg_quality),
        "actual_superpixels": actual_superpixels,
        "criterion_label": criterion_label_fr(criterion),
        "criteria_available": list(LIME_CRITERIA),
    }

    # Reuse an existing row with the exact same key if one exists (e.g. a
    # concurrent request finished first).
    row = (
        db.query(LimeExplanation)
        .filter(
            LimeExplanation.product_id == int(product.id),
            LimeExplanation.criterion == criterion,
            LimeExplanation.cache_key == cache_key,
        )
        .one_or_none()
    )
    if row is None:
        row = LimeExplanation(
            product_id=int(product.id),
            criterion=criterion,
            cache_key=cache_key,
            parameters=parameters.to_dict(),
            original_probability=stored_probability,
            reference_probability=reference_probability,
            local_pred_probability=float(criterion_result.local_pred_probability),
            intercept_probability=float(criterion_result.intercept_probability),
            local_model_r2=float(criterion_result.r2),
            contributions=criterion_result.contributions,
            top_regions=criterion_result.top_regions,
            perturbation_summary=perturbation_summary,
            model_information=model_information,
            stability=None,
            artifacts=artifacts,
            caveats=list(LIME_CAVEATS),
            schema_version=LIME_SCHEMA_VERSION,
            created_at=utcnow(),
        )
        db.add(row)
        db.commit()
        db.refresh(row)
    return LimeRunOutcome(
        row=row,
        used_keys=used_keys,
        api_calls_successful=api_calls_successful,
        api_calls_attempted=api_calls_attempted,
        cache_hits=cache_hits,
        duration_ms=duration_ms,
    )


# ---------------------------------------------------------------------------
# Background job manager
# ---------------------------------------------------------------------------
@dataclass
class LimeJob:
    job_id: str
    product_id: int
    batch_id: int
    track_id: int
    criterion: str
    parameters: LimeParameters
    status: str = "queued"
    phase: str = "queued"
    completed: int = 0
    total: int = 0
    created_at: datetime = field(default_factory=utcnow)
    started_at: datetime | None = None
    finished_at: datetime | None = None
    error_code: str | None = None
    error_message: str | None = None
    explanation_id: int | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event, repr=False)

    @property
    def is_active(self) -> bool:
        return self.status in {"queued", "running"}

    def progress_percent(self) -> float:
        if self.status == "completed":
            return 100.0
        if self.total <= 0:
            return 0.0
        return round(min(100.0, max(0.0, self.completed / self.total * 100.0)), 1)


class LimeJobManager:
    """Single-worker LIME job manager (one active job at a time)."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        evaluator_factory: Callable[[], Any] | None = None,
        inline: bool = False,
    ) -> None:
        self._settings = settings or get_settings()
        self._evaluator_factory = evaluator_factory or (
            lambda: GeminiImageEvaluator(self._settings)
        )
        self._inline = inline
        self._lock = threading.Lock()
        self._jobs: dict[str, LimeJob] = {}
        self._active_job_id: str | None = None
        self._executor: ThreadPoolExecutor | None = None
        if not inline:
            self._executor = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="lime-worker"
            )

    @property
    def settings(self) -> Settings:
        return self._settings

    def _active_job_locked(self) -> LimeJob | None:
        if self._active_job_id is None:
            return None
        job = self._jobs.get(self._active_job_id)
        if job is None or not job.is_active:
            self._active_job_id = None
            return None
        return job

    def get_job(self, job_id: str) -> LimeJob:
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None:
            raise LimeJobNotFoundError(job_id)
        return job

    def get_active_job(self) -> LimeJob | None:
        with self._lock:
            return self._active_job_locked()

    def active_job_for_product(self, product_id: int) -> LimeJob | None:
        with self._lock:
            job = self._active_job_locked()
        if job is not None and job.product_id == int(product_id):
            return job
        return None

    def start_job(
        self,
        *,
        product_id: int,
        batch_id: int,
        track_id: int,
        criterion: str,
        parameters: LimeParameters,
    ) -> tuple[LimeJob, bool]:
        """Start a job or return the matching active one. Returns (job, created)."""
        with self._lock:
            active = self._active_job_locked()
            if active is not None:
                same = (
                    active.product_id == int(product_id)
                    and active.criterion == criterion
                    and active.parameters == parameters
                )
                if same:
                    return active, False
                raise LimeJobConflictError(
                    "Un autre calcul LIME est déjà en cours.",
                    active_job_id=active.job_id,
                )
            job = LimeJob(
                job_id=uuid4().hex,
                product_id=int(product_id),
                batch_id=int(batch_id),
                track_id=int(track_id),
                criterion=criterion,
                parameters=parameters,
            )
            self._jobs[job.job_id] = job
            self._active_job_id = job.job_id
        if self._inline:
            self._run_job(job.job_id)
        elif self._executor is not None:
            self._executor.submit(self._run_job, job.job_id)
        return job, True

    def cancel_job(self, job_id: str) -> LimeJob:
        job = self.get_job(job_id)
        with self._lock:
            if job.is_active:
                job.cancel_event.set()
                if job.status == "queued":
                    job.status = "cancelled"
                    job.phase = "cancelled"
                    job.error_code = "cancelled"
                    job.error_message = "Explication LIME annulée avant démarrage."
                    job.finished_at = utcnow()
        return job

    def _update_progress(self, job_id: str, completed: int, total: int) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            job.completed = max(0, int(completed))
            job.total = max(0, int(total))
            if job.status == "running":
                job.phase = "evaluating"

    def _run_job(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            if job.status == "cancelled" or job.cancel_event.is_set():
                job.status = "cancelled"
                job.phase = "cancelled"
                job.finished_at = job.finished_at or utcnow()
                if self._active_job_id == job_id:
                    self._active_job_id = None
                return
            job.status = "running"
            job.phase = "initializing"
            job.started_at = utcnow()
        db = SessionLocal()
        try:
            product = db.get(ProductInspection, job.product_id)
            if product is None:
                raise LimeUnavailableError(
                    "product_not_found", "Le produit à expliquer n'existe plus."
                )
            available, reason, message = check_lime_availability(
                product, self._settings, criterion=job.criterion
            )
            if not available:
                raise LimeUnavailableError(
                    reason or "lime_unavailable", message or "LIME indisponible."
                )
            evaluator = self._evaluator_factory()
            outcome = run_lime_for_product(
                db,
                product,
                settings=self._settings,
                parameters=job.parameters,
                criterion=job.criterion,
                evaluator=evaluator,
                is_cancelled=job.cancel_event.is_set,
                progress=lambda completed, total: self._update_progress(
                    job_id, completed, total
                ),
            )
            with self._lock:
                job.status = "completed"
                job.phase = "completed"
                job.completed = max(job.total, job.completed)
                job.total = max(job.total, job.completed)
                job.explanation_id = int(outcome.row.id)
                job.finished_at = utcnow()
        except LimeCancelledError:
            with self._lock:
                job.status = "cancelled"
                job.phase = "cancelled"
                job.error_code = "cancelled"
                job.error_message = "Explication LIME annulée par l'utilisateur."
                job.finished_at = utcnow()
        except LimeUnavailableError as exc:
            with self._lock:
                job.status = "failed"
                job.phase = "failed"
                job.error_code = exc.code
                job.error_message = exc.message
                job.finished_at = utcnow()
        except GeminiDecisionError as exc:
            with self._lock:
                job.status = "failed"
                job.phase = "failed"
                job.error_code = exc.code
                job.error_message = exc.message
                job.finished_at = utcnow()
        except LimeComputationError as exc:
            with self._lock:
                job.status = "failed"
                job.phase = "failed"
                job.error_code = "lime_computation_error"
                job.error_message = str(exc)
                job.finished_at = utcnow()
        except Exception:  # noqa: BLE001 - never leak secrets or crash worker
            logger.exception("Unexpected LIME job failure")
            with self._lock:
                job.status = "failed"
                job.phase = "failed"
                job.error_code = "lime_error"
                job.error_message = "Erreur interne pendant le calcul LIME."
                job.finished_at = utcnow()
        finally:
            db.close()
            with self._lock:
                if self._active_job_id == job_id:
                    self._active_job_id = None

    def shutdown(self, *, wait: bool = False) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=wait, cancel_futures=True)
            self._executor = None


_DEFAULT_LOCK = threading.Lock()
_default_manager: LimeJobManager | None = None


def get_lime_job_manager() -> LimeJobManager:
    global _default_manager
    with _DEFAULT_LOCK:
        if _default_manager is None:
            _default_manager = LimeJobManager()
        return _default_manager


def shutdown_lime_job_manager(*, wait: bool = False) -> None:
    global _default_manager
    with _DEFAULT_LOCK:
        manager, _default_manager = _default_manager, None
    if manager is not None:
        manager.shutdown(wait=wait)
