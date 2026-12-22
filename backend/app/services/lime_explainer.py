"""Pure LIME computation for CosmeticVision AI.

This module has no network, database or FastAPI dependency. It segments a
bottle crop into SLIC superpixels, builds the LIME perturbation neighborhood,
evaluates each unique mask through an injected callback, fits a local linear
surrogate per requested criterion and renders the explanation images.

Scientific guardrails:
- LIME coefficients describe local sensitivity to superpixel occlusion. They
  are NOT a certain defect localization and NOT a causal proof.
- Gemini scores are displayed as P(true) * 100 for readability; the LIME target
  is the raw API ``noul`` probability. Confidence is never used as target.
- Masking a superpixel changes the image (out-of-distribution perturbations),
  so signs must be interpreted as local occlusion effects.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from lime.lime_image import LimeImageExplainer
from PIL import Image
from skimage.segmentation import slic

LIME_SCHEMA_VERSION = "1.0"

LIME_CAVEAT = (
    "Ces régions indiquent où le masquage de superpixels modifie le score "
    "Gemini localement. Elles ne constituent pas une localisation certaine "
    "des défauts ni une preuve causale."
)
LIME_CAVEATS: tuple[str, ...] = (
    LIME_CAVEAT,
    "Les scores P(vrai) Gemini ne sont pas des probabilités calibrées ; ils sont "
    "affichés en points (P(vrai) × 100) sans être présentés comme calibrés.",
    "Chaque image perturbée est réévaluée avec la formulation d'inspection "
    "normale ; Gemini peut être non déterministe et les images masquées sont "
    "hors distribution.",
)

_WEAK_COLOR = (115, 125, 140)
_POSITIVE_START = (255, 205, 140)
_POSITIVE_END = (255, 75, 0)
_NEGATIVE_START = (170, 230, 255)
_NEGATIVE_END = (0, 105, 255)
_SEGMENT_PALETTE = (
    (230, 25, 75),
    (60, 180, 75),
    (255, 225, 25),
    (0, 130, 200),
    (245, 130, 48),
    (145, 30, 180),
    (70, 240, 240),
    (240, 50, 230),
    (210, 245, 60),
    (0, 128, 128),
    (170, 110, 40),
    (128, 0, 0),
    (0, 0, 128),
    (128, 128, 0),
)


class LimeCancelledError(Exception):
    """Raised cooperatively when a LIME job is cancelled."""


class LimeComputationError(Exception):
    """Raised when segmentation, LIME fitting or artifact rendering fails."""


@dataclass(frozen=True)
class LimeParameters:
    """Validated parameters of one LIME neighborhood."""

    num_perturbations: int
    num_superpixels: int
    seed: int
    mask_mode: str
    weak_threshold: float
    jpeg_quality: int
    compactness: float = 10.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_perturbations": int(self.num_perturbations),
            "num_superpixels": int(self.num_superpixels),
            "seed": int(self.seed),
            "mask_mode": str(self.mask_mode),
            "weak_threshold": float(self.weak_threshold),
            "jpeg_quality": int(self.jpeg_quality),
            "compactness": float(self.compactness),
        }


@dataclass(frozen=True)
class MaskEvaluation:
    """One Gemini evaluation of a perturbed image (all 7 question scores)."""

    probabilities: dict[str, float]
    latency_ms: int = 0
    attempts: int = 1
    usage: dict[str, Any] | None = None

    def to_cache_dict(self) -> dict[str, Any]:
        return {
            "probabilities": {k: float(v) for k, v in self.probabilities.items()},
            "latency_ms": int(self.latency_ms),
            "attempts": int(self.attempts),
            "usage": self.usage,
        }

    @classmethod
    def from_cache_dict(cls, raw: Mapping[str, Any]) -> "MaskEvaluation":
        raw_probs = raw.get("probabilities")
        if not isinstance(raw_probs, Mapping):
            raise ValueError("cached evaluation has no probabilities")
        probabilities: dict[str, float] = {}
        for key, value in raw_probs.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                number = float(value)
                if math.isfinite(number) and 0.0 <= number <= 1.0:
                    probabilities[str(key)] = number
        if not probabilities:
            raise ValueError("cached evaluation has no valid probabilities")
        usage = raw.get("usage") if isinstance(raw.get("usage"), Mapping) else None
        return cls(
            probabilities=probabilities,
            latency_ms=int(raw.get("latency_ms") or 0),
            attempts=max(1, int(raw.get("attempts") or 1)),
            usage=dict(usage) if usage is not None else None,
        )


# ---------------------------------------------------------------------------
# Masks and images
# ---------------------------------------------------------------------------
def mask_key(bits: Sequence[int] | np.ndarray) -> str:
    """Stable cache key for a superpixel visibility mask (1=visible, 0=hidden)."""
    return "".join("1" if int(bit) else "0" for bit in bits)


def all_visible_key(num_superpixels: int) -> str:
    return "1" * int(num_superpixels)


def all_masked_key(num_superpixels: int) -> str:
    return "0" * int(num_superpixels)


def generate_lime_mask_matrix(
    num_samples: int, num_features: int, seed: int
) -> np.ndarray:
    """Reproduce LIME's image mask sampling (first sample is all-visible)."""
    rng = np.random.RandomState(int(seed))
    data = rng.randint(0, 2, int(num_samples) * int(num_features)).reshape(
        (int(num_samples), int(num_features))
    )
    data[0, :] = 1
    return data


def hide_color_for_mode(mask_mode: str) -> tuple[int, int, int] | None:
    if mask_mode == "mean":
        return None
    if mask_mode == "black":
        return (0, 0, 0)
    if mask_mode == "gray":
        return (128, 128, 128)
    raise LimeComputationError(f"Unsupported mask mode: {mask_mode}")


def segment_image(image_rgb: np.ndarray, parameters: LimeParameters) -> np.ndarray:
    """Segment an RGB crop into contiguous SLIC superpixel labels 0..K-1."""
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise LimeComputationError("The crop must be an RGB image with 3 channels.")
    height, width = image_rgb.shape[:2]
    max_segments = max(1, height * width)
    requested = max(2, min(int(parameters.num_superpixels), max_segments))
    try:
        raw = slic(
            image_rgb,
            n_segments=requested,
            compactness=float(parameters.compactness),
            start_label=0,
            channel_axis=-1,
            enforce_connectivity=True,
            convert2lab=False,
        )
    except Exception as exc:  # noqa: BLE001 - converted to a typed error
        raise LimeComputationError(f"SLIC segmentation failed: {exc}") from exc
    _, labels = np.unique(np.asarray(raw), return_inverse=True)
    labels = labels.reshape(height, width).astype(np.int32)
    if labels.size == 0:
        raise LimeComputationError("SLIC returned an empty segmentation.")
    return labels


def build_fudged_image(
    image_rgb: np.ndarray, segments: np.ndarray, mask_mode: str
) -> np.ndarray:
    """Build the hidden-pixel replacement image matching LIME's hide_color."""
    fudged = image_rgb.copy()
    if mask_mode == "mean":
        for segment_id in np.unique(segments):
            mask = segments == segment_id
            fudged[mask] = image_rgb[mask].mean(axis=0)
        return fudged
    hide_color = hide_color_for_mode(mask_mode)
    assert hide_color is not None
    fudged[:] = hide_color
    return fudged


def build_perturbed_image(
    image_rgb: np.ndarray,
    fudged_image: np.ndarray,
    segments: np.ndarray,
    bits: Sequence[int] | np.ndarray,
) -> np.ndarray:
    """Return the image with every superpixel whose bit is 0 replaced."""
    temp = image_rgb.copy()
    hidden_ids = [index for index, bit in enumerate(bits) if not int(bit)]
    if not hidden_ids:
        return temp
    mask = np.isin(segments, hidden_ids)
    temp[mask] = fudged_image[mask]
    return temp


def all_masked_image(
    image_rgb: np.ndarray, segments: np.ndarray, mask_mode: str
) -> np.ndarray:
    num_features = int(segments.max()) + 1
    return build_perturbed_image(
        image_rgb,
        build_fudged_image(image_rgb, segments, mask_mode),
        segments,
        [0] * num_features,
    )


def encode_rgb_jpeg(image_rgb: np.ndarray, quality: int = 95) -> bytes:
    """Encode an RGB array as JPEG bytes for the Decisions API."""
    bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    ok, buffer = cv2.imencode(
        ".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
    )
    if not ok:
        raise LimeComputationError("Could not encode perturbed image as JPEG.")
    return buffer.tobytes()


def decode_rgb_image(image_bytes: bytes) -> np.ndarray:
    """Decode crop bytes into an RGB uint8 array."""
    raw = np.frombuffer(image_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if bgr is None or getattr(bgr, "size", 0) == 0:
        raise LimeComputationError("Could not decode the selected crop image.")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


# ---------------------------------------------------------------------------
# LIME fitting
# ---------------------------------------------------------------------------
class _LimeRunState:
    """Shared mask evaluations and progress/cancellation for all criteria."""

    def __init__(
        self,
        *,
        image_rgb: np.ndarray,
        fudged_image: np.ndarray,
        segments: np.ndarray,
        criteria: tuple[str, ...],
        initial_evaluations: Mapping[str, MaskEvaluation],
        evaluate_mask: Callable[[str, np.ndarray], MaskEvaluation],
        is_cancelled: Callable[[], bool] | None,
        progress: Callable[[int, int], None] | None,
        total_keys: set[str],
    ) -> None:
        self.image_rgb = image_rgb
        self.fudged_image = fudged_image
        self.segments = segments
        self.criteria = criteria
        self.evaluations: dict[str, MaskEvaluation] = dict(initial_evaluations)
        self._evaluate_mask = evaluate_mask
        self._is_cancelled = is_cancelled or (lambda: False)
        self._progress = progress
        self._total = max(1, len(total_keys | set(self.evaluations)))
        self._completed = len(set(initial_evaluations))
        self._reported = -1
        self._emit_progress()

    def _emit_progress(self) -> None:
        if self._progress is not None and self._completed != self._reported:
            self._reported = self._completed
            self._progress(self._completed, self._total)

    def check_cancelled(self) -> None:
        if self._is_cancelled():
            raise LimeCancelledError("LIME job was cancelled.")

    def get(self, key: str, bits: np.ndarray) -> MaskEvaluation:
        existing = self.evaluations.get(key)
        if existing is not None:
            return existing
        self.check_cancelled()
        perturbed = build_perturbed_image(
            self.image_rgb, self.fudged_image, self.segments, bits
        )
        evaluation = self._evaluate_mask(key, perturbed)
        self.evaluations[key] = evaluation
        self._completed = min(self._total, self._completed + 1)
        self._emit_progress()
        # The call above may have completed while cancellation was requested;
        # keep the cached evaluation but stop before the next Gemini call.
        self.check_cancelled()
        return evaluation


class _CachedLimeImageExplainer(LimeImageExplainer):
    """LimeImageExplainer whose neighborhood uses shared cached evaluations."""

    def __init__(self, state: _LimeRunState, target_criterion: str, seed: int) -> None:
        super().__init__(feature_selection="none", random_state=int(seed))
        self._state = state
        self._target_criterion = target_criterion

    def data_labels(
        self,
        image: np.ndarray,
        fudged_image: np.ndarray,
        segments: np.ndarray,
        classifier_fn: Any,
        num_samples: int,
        batch_size: int = 10,
    ) -> tuple[np.ndarray, np.ndarray]:
        # Keep LIME's exact sampling semantics, but evaluate each unique mask
        # once through the shared cache and callback.
        del image, fudged_image, classifier_fn, batch_size
        n_features = int(np.unique(segments).shape[0])
        data = self.random_state.randint(0, 2, int(num_samples) * n_features).reshape(
            (int(num_samples), n_features)
        )
        data[0, :] = 1
        labels = np.zeros((int(num_samples), 1), dtype=float)
        for index, row in enumerate(data):
            key = mask_key(row)
            evaluation = self._state.get(key, row)
            probability = evaluation.probabilities.get(self._target_criterion)
            if probability is None or not math.isfinite(float(probability)):
                raise LimeComputationError(
                    f"Missing Gemini score for criterion '{self._target_criterion}'."
                )
            labels[index, 0] = float(probability)
        return data, labels


def compute_contributions(
    weights_by_feature: Mapping[int, float],
    segments: np.ndarray,
    weak_threshold: float,
) -> list[dict[str, Any]]:
    """Turn LIME local weights into ranked per-superpixel contributions."""
    height, width = segments.shape[:2]
    total_pixels = max(1, int(height * width))
    num_features = int(segments.max()) + 1
    items: list[dict[str, Any]] = []
    for segment_id in range(num_features):
        mask = segments == segment_id
        area = int(mask.sum())
        if area <= 0:
            continue
        ys, xs = np.nonzero(mask)
        weight = float(weights_by_feature.get(segment_id, 0.0))
        if not math.isfinite(weight):
            weight = 0.0
        if abs(weight) < float(weak_threshold):
            direction = "weak"
        elif weight > 0:
            direction = "positive"
        else:
            direction = "negative"
        items.append(
            {
                "superpixel_id": int(segment_id),
                "area_pixels": area,
                "area_ratio": round(area / total_pixels, 6),
                "centroid_x": round(float(xs.mean()), 2),
                "centroid_y": round(float(ys.mean()), 2),
                "bbox": {
                    "x1": int(xs.min()),
                    "y1": int(ys.min()),
                    "x2": int(xs.max()),
                    "y2": int(ys.max()),
                },
                "contribution": round(weight, 8),
                "contribution_points": round(weight * 100.0, 4),
                "direction": direction,
            }
        )
    items.sort(key=lambda item: abs(float(item["contribution"])), reverse=True)
    for rank, item in enumerate(items, start=1):
        item["rank"] = rank
    return items


def top_regions(contributions: Sequence[Mapping[str, Any]], limit: int = 3) -> list[dict[str, Any]]:
    """Return the strongest regions; empty/weak regions are still labelled."""
    return [dict(item) for item in contributions[: max(1, int(limit))]]


@dataclass(frozen=True)
class CriterionLimeResult:
    criterion: str
    intercept_probability: float
    local_pred_probability: float
    r2: float
    contributions: list[dict[str, Any]]
    top_regions: list[dict[str, Any]]


def explain_criteria(
    *,
    image_rgb: np.ndarray,
    segments: np.ndarray,
    parameters: LimeParameters,
    criteria: Sequence[str],
    initial_evaluations: Mapping[str, MaskEvaluation],
    evaluate_mask: Callable[[str, np.ndarray], MaskEvaluation],
    is_cancelled: Callable[[], bool] | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, CriterionLimeResult]:
    """Fit one local LIME surrogate per criterion on the same neighborhood."""
    criteria_tuple = tuple(str(c) for c in criteria)
    if not criteria_tuple:
        raise LimeComputationError("At least one criterion is required.")

    num_features = int(segments.max()) + 1
    num_samples = int(parameters.num_perturbations)
    mask_matrix = generate_lime_mask_matrix(
        num_samples, num_features, int(parameters.seed)
    )
    total_keys = {mask_key(row) for row in mask_matrix}
    total_keys.update(initial_evaluations.keys())

    fudged_image = build_fudged_image(image_rgb, segments, parameters.mask_mode)
    hide_color = hide_color_for_mode(parameters.mask_mode)
    state = _LimeRunState(
        image_rgb=image_rgb,
        fudged_image=fudged_image,
        segments=segments,
        criteria=criteria_tuple,
        initial_evaluations=initial_evaluations,
        evaluate_mask=evaluate_mask,
        is_cancelled=is_cancelled,
        progress=progress,
        total_keys=total_keys,
    )

    results: dict[str, CriterionLimeResult] = {}
    for criterion in criteria_tuple:
        state.check_cancelled()
        explainer = _CachedLimeImageExplainer(state, criterion, int(parameters.seed))
        try:
            explanation = explainer.explain_instance(
                image_rgb,
                classifier_fn=lambda images: np.zeros((len(images), 1), dtype=float),
                labels=(0,),
                hide_color=hide_color,
                top_labels=None,
                num_features=num_features,
                num_samples=num_samples,
                batch_size=1,
                segmentation_fn=lambda _image, _segments=segments: _segments,
                distance_metric="cosine",
                model_regressor=None,
                random_seed=int(parameters.seed),
            )
        except LimeCancelledError:
            raise
        except LimeComputationError:
            raise
        except Exception as exc:  # noqa: BLE001 - converted to a typed error
            raise LimeComputationError(
                f"LIME local regression failed for '{criterion}': {exc}"
            ) from exc

        local_weights = {
            int(feature): float(weight)
            for feature, weight in explanation.local_exp.get(0, [])
        }
        contributions = compute_contributions(
            local_weights, segments, float(parameters.weak_threshold)
        )
        intercept = float(explanation.intercept.get(0, 0.0))
        local_pred_raw = explanation.local_pred
        try:
            local_pred = float(np.asarray(local_pred_raw).ravel()[0])
        except (IndexError, TypeError, ValueError):
            local_pred = float("nan")
        if not math.isfinite(local_pred):
            local_pred = float(intercept + sum(local_weights.values()))
        r2 = float(explanation.score)
        if not math.isfinite(r2):
            r2 = 0.0
        results[criterion] = CriterionLimeResult(
            criterion=criterion,
            intercept_probability=intercept,
            local_pred_probability=local_pred,
            r2=r2,
            contributions=contributions,
            top_regions=top_regions(contributions),
        )
    return results


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
def _color_scale(direction: str, weight: float, max_abs: float) -> tuple[tuple[int, int, int], float]:
    if direction == "weak" or max_abs <= 1e-12:
        return _WEAK_COLOR, 0.0
    t = min(1.0, abs(weight) / max_abs)
    if direction == "positive":
        start = np.array(_POSITIVE_START, dtype=float)
        end = np.array(_POSITIVE_END, dtype=float)
        color = start + (end - start) * t
    else:
        start = np.array(_NEGATIVE_START, dtype=float)
        end = np.array(_NEGATIVE_END, dtype=float)
        color = start + (end - start) * t
    return tuple(int(round(v)) for v in color), t  # type: ignore[return-value]


def render_segmentation(
    image_rgb: np.ndarray, segments: np.ndarray
) -> np.ndarray:
    """Color-coded superpixel segmentation blended with the original crop."""
    base = image_rgb.astype(float)
    overlay = base.copy()
    for segment_id in np.unique(segments):
        mask = segments == segment_id
        color = np.array(
            _SEGMENT_PALETTE[int(segment_id) % len(_SEGMENT_PALETTE)], dtype=float
        )
        overlay[mask] = 0.55 * base[mask] + 0.45 * color
    boundary = np.zeros(segments.shape, dtype=bool)
    boundary[1:, :] |= segments[1:, :] != segments[:-1, :]
    boundary[:, 1:] |= segments[:, 1:] != segments[:, :-1]
    overlay[boundary] = (255.0, 255.0, 255.0)
    return np.clip(overlay, 0, 255).astype(np.uint8)


def render_heatmap(
    contributions: Sequence[Mapping[str, Any]], segments: np.ndarray
) -> np.ndarray:
    """Standalone signed contribution map (positive warm, negative cool)."""
    by_id = {int(item["superpixel_id"]): item for item in contributions}
    max_abs = max(
        (abs(float(item.get("contribution", 0.0))) for item in contributions),
        default=0.0,
    )
    heat = np.full((*segments.shape, 3), _WEAK_COLOR, dtype=np.uint8)
    for segment_id in np.unique(segments):
        item = by_id.get(int(segment_id))
        if item is None:
            continue
        color, _ = _color_scale(
            str(item.get("direction", "weak")),
            float(item.get("contribution", 0.0)),
            max_abs,
        )
        heat[segments == segment_id] = color
    return heat


def render_overlay(
    image_rgb: np.ndarray,
    contributions: Sequence[Mapping[str, Any]],
    segments: np.ndarray,
) -> np.ndarray:
    """Blend only meaningful (non-weak) contributions over the original crop."""
    by_id = {int(item["superpixel_id"]): item for item in contributions}
    max_abs = max(
        (abs(float(item.get("contribution", 0.0))) for item in contributions),
        default=0.0,
    )
    overlay = image_rgb.astype(float)
    for segment_id in np.unique(segments):
        item = by_id.get(int(segment_id))
        if item is None:
            continue
        direction = str(item.get("direction", "weak"))
        if direction == "weak":
            continue
        color, strength = _color_scale(
            direction, float(item.get("contribution", 0.0)), max_abs
        )
        alpha = 0.18 + 0.57 * strength
        mask = segments == segment_id
        overlay[mask] = (1.0 - alpha) * overlay[mask] + alpha * np.array(color, dtype=float)
    return np.clip(overlay, 0, 255).astype(np.uint8)


def write_png(path: Path, image_rgb: np.ndarray) -> bool:
    """Write an RGB image as PNG atomically."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = path.with_name(f"{path.name}.tmp")
        Image.fromarray(np.asarray(image_rgb, dtype=np.uint8), mode="RGB").save(
            temp_path, format="PNG"
        )
        temp_path.replace(path)
        return True
    except OSError:
        try:
            path.with_name(f"{path.name}.tmp").unlink(missing_ok=True)
        except OSError:
            pass
        return False


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def summarize_perturbation_scores(
    evaluations: Mapping[str, MaskEvaluation],
    *,
    criterion: str,
    reference_key: str,
    all_masked_key: str,
    changed_threshold_probability: float = 0.01,
) -> dict[str, Any]:
    """Describe how Gemini scores varied across the evaluated neighborhood."""
    probabilities = [
        float(evaluation.probabilities[criterion])
        for evaluation in evaluations.values()
        if criterion in evaluation.probabilities
    ]
    reference = evaluations.get(reference_key)
    all_masked = evaluations.get(all_masked_key)
    ref_probability = (
        float(reference.probabilities[criterion])
        if reference is not None and criterion in reference.probabilities
        else None
    )
    all_masked_probability = (
        float(all_masked.probabilities[criterion])
        if all_masked is not None and criterion in all_masked.probabilities
        else None
    )
    clarity_values = [
        float(evaluation.probabilities.get("image_clarity_insufficient", 0.0))
        for evaluation in evaluations.values()
    ]
    changed_count = 0
    if ref_probability is not None:
        changed_count = sum(
            1
            for value in probabilities
            if abs(value - ref_probability) > float(changed_threshold_probability)
        )
    array = np.asarray(probabilities, dtype=float)
    return {
        "unique_masks_evaluated": len(evaluations),
        "reference_probability": ref_probability,
        "reference_score_points": (
            round(ref_probability * 100.0, 4) if ref_probability is not None else None
        ),
        "all_masked_probability": all_masked_probability,
        "all_masked_score_points": (
            round(all_masked_probability * 100.0, 4)
            if all_masked_probability is not None
            else None
        ),
        "all_masked_delta_points": (
            round((all_masked_probability - ref_probability) * 100.0, 4)
            if all_masked_probability is not None and ref_probability is not None
            else None
        ),
        "min_probability": round(float(array.min()), 6) if array.size else None,
        "max_probability": round(float(array.max()), 6) if array.size else None,
        "mean_probability": round(float(array.mean()), 6) if array.size else None,
        "std_probability": round(float(array.std()), 6) if array.size else None,
        "min_score_points": round(float(array.min()) * 100.0, 4) if array.size else None,
        "max_score_points": round(float(array.max()) * 100.0, 4) if array.size else None,
        "mean_score_points": round(float(array.mean()) * 100.0, 4) if array.size else None,
        "std_score_points": round(float(array.std()) * 100.0, 4) if array.size else None,
        "changed_count": int(changed_count),
        "changed_threshold_points": round(
            float(changed_threshold_probability) * 100.0, 4
        ),
        "clarity_mean_probability": (
            round(float(np.mean(clarity_values)), 6) if clarity_values else None
        ),
        "clarity_max_probability": (
            round(float(np.max(clarity_values)), 6) if clarity_values else None
        ),
    }
