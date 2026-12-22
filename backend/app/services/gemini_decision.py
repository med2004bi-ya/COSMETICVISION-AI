"""GeminiDecisionService - one batched Decisions API call per selected bottle crop.

Verified against the installed ``google-genai`` SDK (3.6.1) and the official
Decisions API documentation:

- Client: ``genai.Client(api_key=..., http_options={"api_version": "v1beta", "timeout": <ms>, "retry_options": {"attempts": 1}})``
- Call:   ``client.decisions.create(model="gemini-decision-1", input=[...], questions={...})``
- Input:  list of content blocks: ``{"type": "text", "text": ...}`` and
  ``{"type": "image", "data": <base64>, "mime_type": "image/jpeg", "resolution": "medium"}``
- Answer: ``response.answers[key]`` -> ``.type == "noul"``, ``.noul`` (P(true), 0..1),
  ``.confidence`` (certainty of the winning outcome)
- Usage:  ``response.usage.total_input_tokens`` / ``.total_output_tokens`` / ``.total_tokens``
  and ``.input_tokens_by_modality`` (list of objects with ``.modality`` and ``.tokens``)

Retry policy is implemented here (not delegated to the SDK): the SDK client is
created with ``retry_options={"attempts": 1}`` so SDK-level retries are
disabled and our rate limiter + bounded exponential backoff are authoritative.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import math
import random
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from google import genai

from ..config import Settings, get_settings
from .questions import ALL_QUESTION_KEYS, build_inspection_questions
from .rate_limiter import RateLimiter

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
#: Shared context prepended to every request (the crop is the only image sent).
CROP_CONTEXT_TEXT = (
    "The image is one crop of a single cosmetic plastic bottle on a conveyor belt, "
    "selected as the clearest view of that bottle. Judge only what is visible in "
    "this image and do not guess about parts of the bottle that are not shown."
)

#: Media resolution hint supported by the Decisions API for image blocks.
IMAGE_RESOLUTION = "medium"

#: Image MIME types accepted by the Decisions API, keyed by file suffix.
_MIME_BY_SUFFIX: dict[str, str] = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
    ".gif": "image/gif",
    ".heic": "image/heic",
    ".heif": "image/heif",
}

#: Error codes returned by the Decisions API when input safety filters block a request.
_SAFETY_ERROR_CODES = frozenset(
    {"safety", "prohibited_content", "blocklist", "image_safety", "content_blocked"}
)

_MAX_ERROR_MESSAGE_CHARS = 300


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------
class GeminiDecisionError(Exception):
    """Base error for the Gemini decision service (never contains the API key)."""

    code: str = "gemini_error"
    retryable: bool = False

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        retryable: bool | None = None,
        status_code: int | None = None,
        attempts: int | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        if code is not None:
            self.code = code
        if retryable is not None:
            self.retryable = retryable
        self.status_code = status_code
        self.attempts = attempts


class GeminiNotConfiguredError(GeminiDecisionError):
    code = "not_configured"


class GeminiAuthError(GeminiDecisionError):
    code = "auth_error"


class GeminiQuotaExceededError(GeminiDecisionError):
    code = "quota_exceeded"
    retryable = True

    def __init__(self, message: str, **kwargs: Any) -> None:
        super().__init__(message, **kwargs)
        self.retry_after_seconds: float | None = None


class GeminiTimeoutError(GeminiDecisionError):
    code = "timeout"
    retryable = True


class GeminiNetworkError(GeminiDecisionError):
    code = "network_error"
    retryable = True


class GeminiAPIError(GeminiDecisionError):
    code = "api_error"


class GeminiSafetyBlockedError(GeminiDecisionError):
    code = "safety_blocked"


class GeminiInvalidResponseError(GeminiDecisionError):
    code = "invalid_response"


# ---------------------------------------------------------------------------
# Result value objects
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class QuestionScore:
    """Answer to one yes/no question.

    - ``probability``: P(true) as returned by the API (``answer.noul``).
    - ``confidence``: API certainty ``max(P(true), 1 - P(true))`` (``answer.confidence``).
    """

    probability: float
    confidence: float

    def to_dict(self) -> dict[str, float]:
        return {"probability": self.probability, "confidence": self.confidence}


@dataclass(frozen=True)
class GeminiInspectionResult:
    """Outcome of one Gemini decision call (real or simulated)."""

    scores: dict[str, QuestionScore]
    is_mock: bool
    mode: str  # "mock" | "live"
    model: str
    api_version: str | None
    latency_ms: int
    attempts: int
    usage: dict[str, Any] | None
    raw: dict[str, Any]

    def to_score_dict(self) -> dict[str, dict[str, float]]:
        """JSON-serialisable score mapping, shaped for ``ProductInspection.defect_scores``."""
        return {key: score.to_dict() for key, score in self.scores.items()}


# ---------------------------------------------------------------------------
# Deterministic simulated data (GEMINI_MOCK_MODE=true only)
# ---------------------------------------------------------------------------
# Each archetype is a fixed base profile; a small deterministic jitter is added
# per question. Values stay inside [0.01, 0.99] like gemini-decision-1 outputs.
_MOCK_ARCHETYPES: tuple[tuple[str, dict[str, float]], ...] = (
    (
        "clean",
        {
            "scratches_cracks": 0.06,
            "deformation": 0.04,
            "cap_closure": 0.05,
            "label_damage": 0.07,
            "stains": 0.05,
            "leakage": 0.03,
            "image_clarity_insufficient": 0.05,
        },
    ),
    (
        "scratched",
        {
            "scratches_cracks": 0.88,
            "deformation": 0.08,
            "cap_closure": 0.06,
            "label_damage": 0.10,
            "stains": 0.12,
            "leakage": 0.04,
            "image_clarity_insufficient": 0.07,
        },
    ),
    (
        "cap_defect",
        {
            "scratches_cracks": 0.10,
            "deformation": 0.07,
            "cap_closure": 0.81,
            "label_damage": 0.09,
            "stains": 0.06,
            "leakage": 0.22,
            "image_clarity_insufficient": 0.08,
        },
    ),
    (
        "label_damage",
        {
            "scratches_cracks": 0.09,
            "deformation": 0.06,
            "cap_closure": 0.07,
            "label_damage": 0.84,
            "stains": 0.15,
            "leakage": 0.05,
            "image_clarity_insufficient": 0.08,
        },
    ),
    (
        "blurry",
        {
            "scratches_cracks": 0.28,
            "deformation": 0.22,
            "cap_closure": 0.25,
            "label_damage": 0.24,
            "stains": 0.21,
            "leakage": 0.18,
            "image_clarity_insufficient": 0.83,
        },
    ),
    (
        "multiple_defects",
        {
            "scratches_cracks": 0.47,
            "deformation": 0.63,
            "cap_closure": 0.58,
            "label_damage": 0.41,
            "stains": 0.71,
            "leakage": 0.39,
            "image_clarity_insufficient": 0.12,
        },
    ),
    (
        "moderate",
        {
            "scratches_cracks": 0.46,
            "deformation": 0.21,
            "cap_closure": 0.19,
            "label_damage": 0.24,
            "stains": 0.27,
            "leakage": 0.14,
            "image_clarity_insufficient": 0.10,
        },
    ),
)

_MOCK_NOTE = (
    "SIMULATED: generated locally in GEMINI_MOCK_MODE. No Gemini API call was made; "
    "this is not a real AI prediction."
)


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------
def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _summarize_usage(usage: Any) -> dict[str, Any] | None:
    """Convert the SDK ``usage`` object into a plain JSON-serialisable dict."""
    if usage is None:
        return None
    summary: dict[str, Any] = {}
    for attr in ("total_input_tokens", "total_output_tokens", "total_tokens"):
        value = getattr(usage, attr, None)
        if isinstance(value, int):
            summary[attr] = value
    by_modality = getattr(usage, "input_tokens_by_modality", None)
    if by_modality:
        items: list[dict[str, Any]] = []
        for entry in by_modality:
            modality = getattr(entry, "modality", None)
            tokens = getattr(entry, "tokens", None)
            if modality is not None and isinstance(tokens, int):
                items.append({"modality": str(modality), "tokens": tokens})
        if items:
            summary["input_tokens_by_modality"] = items
    return summary or None


def _normalise_body(body: Any) -> Mapping[str, Any] | None:
    if isinstance(body, Mapping):
        return body
    if isinstance(body, (str, bytes, bytearray)):
        try:
            parsed = json.loads(body)
        except (ValueError, TypeError):
            return None
        return parsed if isinstance(parsed, Mapping) else None
    return None


def _extract_error_info(exc: Exception) -> dict[str, Any]:
    """Best-effort extraction of error details from an SDK exception."""
    info: dict[str, Any] = {"error_code": None, "reason": None, "message": None}
    body = _normalise_body(getattr(exc, "body", None))
    if body is not None:
        error_obj = body.get("error", body)
        if isinstance(error_obj, Mapping):
            code = error_obj.get("code")
            if isinstance(code, str):
                info["error_code"] = code
            message = error_obj.get("message")
            if isinstance(message, str):
                info["message"] = message
            details = error_obj.get("details")
            if isinstance(details, list):
                for detail in details:
                    if isinstance(detail, Mapping) and isinstance(detail.get("reason"), str):
                        info["reason"] = detail["reason"]
                        break
    if info["message"] is None:
        message = getattr(exc, "message", None)
        if isinstance(message, str):
            info["message"] = message
    return info


def _retry_after_seconds(exc: Exception) -> float | None:
    """Read a numeric Retry-After header or RetryInfo.retryDelay if present."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is not None:
        try:
            raw_value = headers.get("retry-after")
        except Exception:  # pragma: no cover - defensive
            raw_value = None
        if raw_value is not None:
            try:
                value = float(str(raw_value).strip())
                if value >= 0:
                    return value
            except ValueError:
                pass
    body = _normalise_body(getattr(exc, "body", None))
    if body is not None:
        error_obj = body.get("error", body)
        details = error_obj.get("details") if isinstance(error_obj, Mapping) else None
        if isinstance(details, list):
            for detail in details:
                if isinstance(detail, Mapping) and isinstance(detail.get("retryDelay"), str):
                    text = detail["retryDelay"].strip().lower().rstrip("s")
                    try:
                        value = float(text)
                        if value >= 0:
                            return value
                    except ValueError:
                        continue
    return None


def build_decision_request_kwargs(
    settings: Settings, image_b64: str, mime_type: str
) -> dict[str, Any]:
    """Build the exact Decisions API request used by normal inspection.

    LIME perturbed images reuse this helper so the model, shared context,
    questions and image resolution stay identical to normal inspection.
    """
    return {
        "model": settings.gemini_model,
        "input": [
            {"type": "text", "text": CROP_CONTEXT_TEXT},
            {
                "type": "image",
                "data": image_b64,
                "mime_type": mime_type,
                "resolution": IMAGE_RESOLUTION,
            },
        ],
        "questions": build_inspection_questions(),
    }


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------
class GeminiDecisionService:
    """Evaluate one selected bottle crop with the Gemini Decisions API.

    Public API:
        ``analyze_crop(crop_path, track_id=...) -> GeminiInspectionResult``

    - In mock mode, no Gemini client is created or called and the result is
      labelled simulated (``is_mock=True``, ``raw["simulated"]=True``).
    - In live mode, exactly ONE Decisions API request is made per call (plus
      bounded retries on retryable failures). All 7 questions are batched.
    - Requests are sequential (guarded by a lock) and spaced by at least
      ``GEMINI_REQUEST_DELAY`` seconds.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        client: Any | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        limiter: RateLimiter | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._sleep = sleep
        self._clock = clock
        self._client = client
        self._request_lock = threading.Lock()
        self._limiter = limiter or RateLimiter(
            self._settings.gemini_request_delay, clock=clock, sleep=sleep
        )

    # ------------------------------------------------------------- properties
    @property
    def settings(self) -> Settings:
        return self._settings

    # ---------------------------------------------------------------- public
    def analyze_crop(
        self, crop_path: str | Path, *, track_id: int | None = None
    ) -> GeminiInspectionResult:
        """Analyse exactly one selected crop and return per-question scores."""
        if self._settings.gemini_mock_mode:
            return self._simulated_result(crop_path=crop_path, track_id=track_id)

        if not self._settings.gemini_api_key_configured:
            raise GeminiNotConfiguredError(
                "live_mode_unconfigured: GEMINI_MOCK_MODE is false but GEMINI_API_KEY "
                "is not configured on the backend."
            )

        image_bytes, mime_type = self._load_crop(crop_path)
        image_b64 = base64.b64encode(image_bytes).decode("ascii")
        request_kwargs = build_decision_request_kwargs(
            self._settings, image_b64, mime_type
        )

        client = self._get_client()
        logger.info(
            "Gemini decision request: track_id=%s model=%s crop_bytes=%d questions=%d",
            track_id,
            self._settings.gemini_model,
            len(image_bytes),
            len(ALL_QUESTION_KEYS),
        )
        response, attempts, latency_ms = self._call_with_retries(
            client, request_kwargs, track_id=track_id
        )
        scores = self._parse_response(response)
        usage = _summarize_usage(getattr(response, "usage", None))
        raw: dict[str, Any] = {
            "simulated": False,
            "mock": False,
            "mode": "live",
            "model": self._settings.gemini_model,
            "api_version": self._settings.gemini_api_version,
            "answers": {
                key: {"type": "noul", "noul": score.probability, "confidence": score.confidence}
                for key, score in scores.items()
            },
            "usage": usage,
            "latency_ms": latency_ms,
            "attempts": attempts,
        }
        logger.info(
            "Gemini decision ok: track_id=%s attempts=%d latency_ms=%d "
            "total_input_tokens=%s total_output_tokens=%s",
            track_id,
            attempts,
            latency_ms,
            (usage or {}).get("total_input_tokens"),
            (usage or {}).get("total_output_tokens"),
        )
        return GeminiInspectionResult(
            scores=scores,
            is_mock=False,
            mode="live",
            model=self._settings.gemini_model,
            api_version=self._settings.gemini_api_version,
            latency_ms=latency_ms,
            attempts=attempts,
            usage=usage,
            raw=raw,
        )

    def evaluate_image_bytes(
        self,
        image_bytes: bytes,
        mime_type: str = "image/jpeg",
        *,
        label: str = "lime",
        max_retries: int | None = None,
    ) -> GeminiInspectionResult:
        """Evaluate arbitrary image bytes with the exact normal inspection wording.

        Used only by the on-demand LIME explainer. Unlike ``analyze_crop`` this
        method never simulates a result: mock/unconfigured modes raise an
        explicit error so an explanation can never be fitted to fake scores.
        """
        if self._settings.gemini_mock_mode:
            raise GeminiNotConfiguredError(
                "lime_requires_live_gemini: LIME needs real Gemini scores and is "
                "disabled while GEMINI_MOCK_MODE=true.",
                code="lime_requires_live_gemini",
            )
        if not self._settings.gemini_api_key_configured:
            raise GeminiNotConfiguredError(
                "lime_requires_live_gemini: GEMINI_API_KEY is not configured on the backend.",
                code="lime_requires_live_gemini",
            )
        if not image_bytes:
            raise GeminiDecisionError(
                "image_unavailable: the perturbed image is empty.",
                code="image_unavailable",
            )

        image_b64 = base64.b64encode(image_bytes).decode("ascii")
        request_kwargs = build_decision_request_kwargs(
            self._settings, image_b64, mime_type
        )
        client = self._get_client()
        logger.info(
            "Gemini LIME evaluation request: label=%s model=%s image_bytes=%d questions=%d",
            label,
            self._settings.gemini_model,
            len(image_bytes),
            len(ALL_QUESTION_KEYS),
        )
        response, attempts, latency_ms = self._call_with_retries(
            client,
            request_kwargs,
            track_id=None,
            max_retries=max_retries,
            log_label=f"LIME {label}",
        )
        scores = self._parse_response(response)
        usage = _summarize_usage(getattr(response, "usage", None))
        raw: dict[str, Any] = {
            "simulated": False,
            "mock": False,
            "mode": "live",
            "model": self._settings.gemini_model,
            "api_version": self._settings.gemini_api_version,
            "answers": {
                key: {"type": "noul", "noul": score.probability, "confidence": score.confidence}
                for key, score in scores.items()
            },
            "usage": usage,
            "latency_ms": latency_ms,
            "attempts": attempts,
        }
        logger.info(
            "Gemini LIME evaluation ok: label=%s attempts=%d latency_ms=%d",
            label,
            attempts,
            latency_ms,
        )
        return GeminiInspectionResult(
            scores=scores,
            is_mock=False,
            mode="live",
            model=self._settings.gemini_model,
            api_version=self._settings.gemini_api_version,
            latency_ms=latency_ms,
            attempts=attempts,
            usage=usage,
            raw=raw,
        )

    # ------------------------------------------------------------ simulation
    def _simulated_result(
        self, *, crop_path: str | Path, track_id: int | None
    ) -> GeminiInspectionResult:
        seed = self._mock_seed(crop_path, track_id)
        rng = random.Random(f"cosmeticvision-mock-{seed}")
        archetype_name, base_scores = _MOCK_ARCHETYPES[rng.randrange(len(_MOCK_ARCHETYPES))]

        scores: dict[str, QuestionScore] = {}
        raw_answers: dict[str, dict[str, Any]] = {}
        for key in ALL_QUESTION_KEYS:
            jitter = rng.uniform(-0.02, 0.02)
            probability = round(min(0.99, max(0.01, base_scores[key] + jitter)), 2)
            confidence = round(max(probability, 1.0 - probability), 4)
            scores[key] = QuestionScore(probability=probability, confidence=confidence)
            raw_answers[key] = {"type": "noul", "noul": probability, "confidence": confidence}

        raw: dict[str, Any] = {
            "simulated": True,
            "mock": True,
            "mode": "mock",
            "model": "mock",
            "api_version": None,
            "mock_archetype": archetype_name,
            "mock_seed": seed,
            "answers": raw_answers,
            "usage": None,
            "latency_ms": 0,
            "attempts": 0,
            "note": _MOCK_NOTE,
        }
        logger.info(
            "Gemini decision SIMULATED (mock mode): track_id=%s seed=%s archetype=%s",
            track_id,
            seed,
            archetype_name,
        )
        return GeminiInspectionResult(
            scores=scores,
            is_mock=True,
            mode="mock",
            model="mock",
            api_version=None,
            latency_ms=0,
            attempts=0,
            usage=None,
            raw=raw,
        )

    @staticmethod
    def _mock_seed(crop_path: str | Path, track_id: int | None) -> int:
        """Deterministic seed: the track id when known, else a hash of the crop bytes."""
        if track_id is not None:
            return int(track_id)
        try:
            digest = hashlib.sha256(Path(crop_path).read_bytes()).hexdigest()
        except OSError:
            digest = hashlib.sha256(str(crop_path).encode("utf-8")).hexdigest()
        return int(digest[:8], 16)

    # ----------------------------------------------------------------- client
    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        timeout_ms = int(self._settings.gemini_timeout_seconds * 1000)
        self._client = genai.Client(
            api_key=self._settings.gemini_api_key,
            http_options={
                "api_version": self._settings.gemini_api_version,
                "timeout": timeout_ms,
                # Disable SDK-level retries: retries are handled (and bounded) here.
                "retry_options": {"attempts": 1},
            },
        )
        return self._client

    # ------------------------------------------------------------------ input
    def _load_crop(self, crop_path: str | Path) -> tuple[bytes, str]:
        path = Path(crop_path)
        mime_type = _MIME_BY_SUFFIX.get(path.suffix.lower())
        if mime_type is None:
            raise GeminiDecisionError(
                f"unsupported_crop_format: '{path.suffix or 'no extension'}' is not a supported image format.",
                code="unsupported_crop_format",
            )
        if not path.is_file():
            raise GeminiDecisionError(
                "crop_unavailable: the selected crop file does not exist.",
                code="crop_unavailable",
            )
        try:
            image_bytes = path.read_bytes()
        except OSError as exc:
            raise GeminiDecisionError(
                "crop_unavailable: the selected crop file could not be read.",
                code="crop_unavailable",
            ) from exc
        if not image_bytes:
            raise GeminiDecisionError(
                "crop_unavailable: the selected crop file is empty.",
                code="crop_unavailable",
            )
        return image_bytes, mime_type

    # ------------------------------------------------------------------ retry
    def _sanitize(self, text: str) -> str:
        """Remove the API key (if any) and clamp error text."""
        key = self._settings.gemini_api_key
        if key and key.strip():
            text = text.replace(key.strip(), "***")
        text = " ".join(str(text).split())
        if len(text) > _MAX_ERROR_MESSAGE_CHARS:
            text = text[: _MAX_ERROR_MESSAGE_CHARS - 3] + "..."
        return text

    def _backoff_delay(self, attempt_index: int) -> float:
        """Exponential backoff: base * 2^attempt_index, capped at max backoff."""
        delay = self._settings.gemini_backoff_base_seconds * (2**attempt_index)
        return float(min(delay, self._settings.gemini_max_backoff_seconds))

    def _call_with_retries(
        self,
        client: Any,
        request_kwargs: dict[str, Any],
        *,
        track_id: int | None,
        max_retries: int | None = None,
        log_label: str = "Gemini decision",
    ) -> tuple[Any, int, int]:
        """Perform one Decisions API call with bounded retries.

        Returns ``(response, attempts_used, latency_ms_of_successful_call)``.
        """
        retries = (
            self._settings.gemini_max_retries
            if max_retries is None
            else max(0, int(max_retries))
        )
        max_attempts = 1 + retries
        last_error: GeminiDecisionError | None = None

        for attempt_index in range(max_attempts):
            response: Any = None
            caught: Exception | None = None
            latency_ms = 0
            # Sequential processing: the lock covers rate-limit wait + HTTP call.
            with self._request_lock:
                self._limiter.wait()
                started = self._clock()
                try:
                    response = client.decisions.create(**request_kwargs)
                except Exception as exc:  # noqa: BLE001 - classified below
                    caught = exc
                latency_ms = max(0, int(round((self._clock() - started) * 1000)))

            if caught is None:
                return response, attempt_index + 1, latency_ms

            error = self._classify_exception(caught, max_retries=retries)
            error.attempts = attempt_index + 1
            last_error = error

            if not error.retryable or attempt_index >= max_attempts - 1:
                logger.warning(
                    "%s failed: track_id=%s code=%s attempts=%d status=%s message=%s",
                    log_label,
                    track_id,
                    error.code,
                    error.attempts,
                    error.status_code,
                    error.message,
                )
                raise error from caught

            delay = self._backoff_delay(attempt_index)
            retry_after = getattr(error, "retry_after_seconds", None)
            if isinstance(retry_after, (int, float)) and retry_after >= 0:
                delay = max(delay, float(retry_after))
                delay = min(delay, self._settings.gemini_max_backoff_seconds)
            logger.warning(
                "%s retry: track_id=%s code=%s attempt=%d/%d status=%s "
                "waiting=%.2fs message=%s",
                log_label,
                track_id,
                error.code,
                attempt_index + 1,
                max_attempts,
                error.status_code,
                delay,
                error.message,
            )
            self._sleep(delay)

        # Loop always returns or raises; this is only a safety net.
        raise last_error or GeminiDecisionError("Gemini decision failed.", code="gemini_error")

    def _classify_exception(
        self, exc: Exception, *, max_retries: int | None = None
    ) -> GeminiDecisionError:
        """Map an SDK / transport exception to a typed, sanitised service error."""
        if isinstance(exc, GeminiDecisionError):
            return exc

        name = type(exc).__name__
        status_code = getattr(exc, "status_code", None)
        if not isinstance(status_code, int):
            legacy_code = getattr(exc, "code", None)
            status_code = legacy_code if isinstance(legacy_code, int) else None

        info = _extract_error_info(exc)
        raw_message = info.get("message") or str(exc) or name
        message = self._sanitize(raw_message)

        # Timeouts / transport errors (checked before status codes: they have none).
        if name in ("APITimeoutError", "TimeoutError", "ReadTimeout", "ConnectTimeout", "WriteTimeout", "PoolTimeout") or isinstance(exc, TimeoutError):
            return GeminiTimeoutError(
                f"Gemini request timed out after {self._settings.gemini_timeout_seconds:g}s.",
                status_code=None,
            )
        if name in (
            "APIConnectionError",
            "ConnectError",
            "NetworkError",
            "RemoteProtocolError",
            "ReadError",
            "WriteError",
        ) or isinstance(exc, ConnectionError):
            return GeminiNetworkError(f"Network error while contacting the Gemini API: {message}")

        # HTTP 429: quota / rate limit exceeded.
        if status_code == 429 or info["reason"] == "RATE_LIMIT_EXCEEDED":
            retries = (
                self._settings.gemini_max_retries
                if max_retries is None
                else max(0, int(max_retries))
            )
            error = GeminiQuotaExceededError(
                f"Gemini API quota or rate limit exceeded (HTTP 429) after {retries} "
                f"retries. Wait for the quota to reset or reduce the number of bottles per batch. Details: {message}",
                status_code=429,
            )
            error.retry_after_seconds = _retry_after_seconds(exc)
            return error

        # Input blocked by safety filters (HTTP 400 with a documented error code).
        if info["error_code"] in _SAFETY_ERROR_CODES:
            return GeminiSafetyBlockedError(
                f"Gemini blocked the request with safety filter '{info['error_code']}': {message}",
                status_code=status_code,
            )

        # Authentication problems (the API reports an invalid key as HTTP 400 API_KEY_INVALID).
        if (
            status_code in (401, 403)
            or info["reason"] == "API_KEY_INVALID"
            or "API key not valid" in raw_message
        ):
            return GeminiAuthError(
                "Gemini API authentication failed. Check that GEMINI_API_KEY in backend/.env is valid.",
                status_code=status_code or 401,
            )

        if status_code == 404:
            return GeminiAPIError(
                f"Gemini model '{self._settings.gemini_model}' was not found or is not available "
                f"for this API key (HTTP 404).",
                status_code=404,
            )

        # Transient server-side failures: retry with backoff.
        if isinstance(status_code, int) and (status_code >= 500 or status_code == 408):
            return GeminiAPIError(
                f"Gemini API server error (HTTP {status_code}): {message}",
                status_code=status_code,
                retryable=True,
            )

        if isinstance(status_code, int) and 400 <= status_code < 500:
            return GeminiAPIError(
                f"Gemini API rejected the request (HTTP {status_code}): {message}",
                status_code=status_code,
            )

        return GeminiAPIError(
            f"Unexpected Gemini client error ({name}): {message}",
            status_code=status_code,
        )

    # ------------------------------------------------------------------ parse
    def _parse_response(self, response: Any) -> dict[str, QuestionScore]:
        """Validate and convert the real SDK response (never guesses missing fields)."""
        answers = getattr(response, "answers", None)
        if not isinstance(answers, Mapping) or not answers:
            raise GeminiInvalidResponseError(
                "Gemini response contained no answers.", code="invalid_response"
            )

        scores: dict[str, QuestionScore] = {}
        for key in ALL_QUESTION_KEYS:
            answer = answers.get(key)
            if answer is None:
                raise GeminiInvalidResponseError(
                    f"Gemini response is missing the answer for question '{key}'.",
                    code="missing_answer",
                )
            answer_type = getattr(answer, "type", None)
            if answer_type != "noul":
                raise GeminiInvalidResponseError(
                    f"Gemini answer for '{key}' has unexpected type '{answer_type}' (expected 'noul').",
                    code="invalid_response",
                )
            probability = getattr(answer, "noul", None)
            confidence = getattr(answer, "confidence", None)
            if not _is_number(probability) or not (0.0 <= float(probability) <= 1.0):
                raise GeminiInvalidResponseError(
                    f"Gemini answer for '{key}' has an invalid probability value.",
                    code="invalid_response",
                )
            if not _is_number(confidence) or not (0.0 <= float(confidence) <= 1.0):
                raise GeminiInvalidResponseError(
                    f"Gemini answer for '{key}' has an invalid confidence value.",
                    code="invalid_response",
                )
            scores[key] = QuestionScore(
                probability=float(probability), confidence=float(confidence)
            )
        return scores
