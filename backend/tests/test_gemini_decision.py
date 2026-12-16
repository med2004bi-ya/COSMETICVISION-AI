"""Unit tests for GeminiDecisionService using a fake SDK client and fake clock.

No real network call is made and no Gemini quota is consumed.
"""

from __future__ import annotations

import base64
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from app.config import Settings
from app.services import gemini_decision as gemini_module
from app.services.gemini_decision import (
    IMAGE_RESOLUTION,
    GeminiAPIError,
    GeminiAuthError,
    GeminiDecisionError,
    GeminiDecisionService,
    GeminiInvalidResponseError,
    GeminiNetworkError,
    GeminiNotConfiguredError,
    GeminiQuotaExceededError,
    GeminiSafetyBlockedError,
    GeminiTimeoutError,
)
from app.services.questions import ALL_QUESTION_KEYS

API_KEY = "test-secret-key-123"


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------
class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(round(seconds, 6))
        self.now += seconds


class FakeAnswer:
    def __init__(self, **kwargs: Any) -> None:
        for key, value in kwargs.items():
            setattr(self, key, value)


class FakeModality:
    def __init__(self, modality: str, tokens: int) -> None:
        self.modality = modality
        self.tokens = tokens


class FakeUsage:
    def __init__(self) -> None:
        self.total_input_tokens = 856
        self.total_output_tokens = 0
        self.total_tokens = 856
        self.input_tokens_by_modality = [FakeModality("text", 327), FakeModality("image", 529)]


class FakeResponse:
    def __init__(self, answers: Any, usage: Any = None) -> None:
        self.answers = answers
        self.usage = usage if usage is not None else FakeUsage()
        self.prompt_feedback = None


class FakeDecisions:
    def __init__(self, script: list[Any]) -> None:
        self._script = list(script)
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if not self._script:
            raise AssertionError("Fake client received more calls than scripted")
        item = self._script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


class FakeClient:
    def __init__(self, script: list[Any] | None = None) -> None:
        self.decisions = FakeDecisions(script or [])


# Exceptions named like the real SDK exceptions (the service classifies by
# status_code attribute and class name).
class APITimeoutError(Exception):
    pass


class APIConnectionError(Exception):
    pass


class FakeStatusError(Exception):
    def __init__(
        self,
        status_code: int,
        body: Any = None,
        message: str = "api error",
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.body = body
        self.message = message
        self.response = type("Resp", (), {"headers": headers or {}})()


def http_error(
    status: int,
    message: str = "error",
    *,
    code: Any = None,
    reason: str | None = None,
    headers: dict[str, str] | None = None,
) -> FakeStatusError:
    error: dict[str, Any] = {"code": code if code is not None else status, "message": message, "status": "ERROR"}
    if reason:
        error["details"] = [{"reason": reason}]
    return FakeStatusError(
        status, body={"error": error}, message=f"HTTP {status}: {message}", headers=headers
    )


def make_answers(**overrides: float) -> dict[str, FakeAnswer]:
    answers: dict[str, FakeAnswer] = {}
    for key in ALL_QUESTION_KEYS:
        probability = overrides.get(key, 0.05)
        answers[key] = FakeAnswer(type="noul", noul=probability, confidence=max(probability, 1 - probability))
    return answers


def make_settings(**overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "_env_file": None,
        "gemini_mock_mode": False,
        "gemini_api_key": API_KEY,
        "gemini_model": "gemini-decision-1",
        "gemini_api_version": "v1beta",
        "gemini_request_delay": 0.5,
        "gemini_timeout_seconds": 30.0,
        "gemini_max_retries": 3,
        "gemini_backoff_base_seconds": 2.0,
        "gemini_max_backoff_seconds": 30.0,
    }
    base.update(overrides)
    return Settings(**base)


@pytest.fixture()
def crop_file(tmp_path: Path) -> Path:
    path = tmp_path / "track_0007.jpg"
    path.write_bytes(b"\xff\xd8\xff\xe0fake-jpeg-crop-bytes")
    return path


def build_service(
    script: list[Any] | None = None, **settings_overrides: Any
) -> tuple[GeminiDecisionService, FakeClient, FakeClock]:
    clock = FakeClock()
    client = FakeClient(script)
    service = GeminiDecisionService(
        make_settings(**settings_overrides),
        client=client,
        sleep=clock.sleep,
        clock=clock,
    )
    return service, client, clock


# ---------------------------------------------------------------------------
# Mock mode
# ---------------------------------------------------------------------------
def test_mock_mode_never_calls_client_and_labels_results_simulated(crop_file):
    clock = FakeClock()
    forbidden_client = FakeClient([])
    service = GeminiDecisionService(
        make_settings(gemini_mock_mode=True),
        client=forbidden_client,
        sleep=clock.sleep,
        clock=clock,
    )
    result = service.analyze_crop(crop_file, track_id=7)

    assert forbidden_client.decisions.calls == []
    assert result.is_mock is True
    assert result.mode == "mock"
    assert result.model == "mock"
    assert result.attempts == 0
    assert result.usage is None
    assert result.raw["simulated"] is True
    assert result.raw["mock"] is True
    assert "SIMULATED" in result.raw["note"]
    assert set(result.scores) == set(ALL_QUESTION_KEYS)
    for score in result.scores.values():
        assert 0.01 <= score.probability <= 0.99
        assert score.confidence == pytest.approx(max(score.probability, 1 - score.probability), abs=1e-4)


def test_mock_mode_works_without_api_key_and_without_crop_file():
    service = GeminiDecisionService(make_settings(gemini_mock_mode=True, gemini_api_key=None))
    result = service.analyze_crop("does/not/exist.jpg")
    assert result.is_mock is True
    assert result.raw["simulated"] is True
    assert set(result.scores) == set(ALL_QUESTION_KEYS)


def test_mock_mode_is_deterministic_for_same_track_and_same_file(crop_file, tmp_path):
    service = GeminiDecisionService(make_settings(gemini_mock_mode=True))

    first = service.analyze_crop(crop_file, track_id=42)
    second = service.analyze_crop(crop_file, track_id=42)
    assert first.to_score_dict() == second.to_score_dict()
    assert first.raw["mock_archetype"] == second.raw["mock_archetype"]

    other_file = tmp_path / "other.jpg"
    other_file.write_bytes(crop_file.read_bytes())
    third = service.analyze_crop(crop_file)
    fourth = service.analyze_crop(other_file)
    assert third.to_score_dict() == fourth.to_score_dict()


def test_mock_mode_covers_multiple_archetypes(crop_file):
    service = GeminiDecisionService(make_settings(gemini_mock_mode=True))
    archetypes = Counter(
        service.analyze_crop(crop_file, track_id=track_id).raw["mock_archetype"]
        for track_id in range(60)
    )
    assert len(archetypes) >= 5


# ---------------------------------------------------------------------------
# Live mode: request shape and parsing
# ---------------------------------------------------------------------------
def test_live_success_makes_one_batched_request_with_image_block(crop_file):
    answers = make_answers(scratches_cracks=0.82, stains=0.41)
    service, client, clock = build_service([FakeResponse(answers)])

    result = service.analyze_crop(crop_file, track_id=4)

    # Exactly one request, no retries, no rate-limit sleep on first request.
    assert len(client.decisions.calls) == 1
    assert clock.sleeps == []
    assert result.attempts == 1
    assert result.is_mock is False
    assert result.mode == "live"
    assert result.model == "gemini-decision-1"
    assert result.api_version == "v1beta"

    call = client.decisions.calls[0]
    assert set(call) == {"model", "input", "questions"}
    assert call["model"] == "gemini-decision-1"

    # One text block + ONE image block (the selected crop only).
    assert len(call["input"]) == 2
    assert call["input"][0]["type"] == "text" and call["input"][0]["text"].strip()
    image_block = call["input"][1]
    assert image_block["type"] == "image"
    assert image_block["mime_type"] == "image/jpeg"
    assert image_block["resolution"] == IMAGE_RESOLUTION
    assert image_block["data"] == base64.b64encode(crop_file.read_bytes()).decode("ascii")
    assert "uri" not in image_block

    # Seven batched noul questions in the same single call.
    questions = call["questions"]
    assert list(questions) == list(ALL_QUESTION_KEYS)
    assert all(q["type"] == "noul" for q in questions.values())

    # Parsed scores preserve API probability and confidence for every question.
    assert set(result.scores) == set(ALL_QUESTION_KEYS)
    assert result.scores["scratches_cracks"].probability == pytest.approx(0.82)
    assert result.scores["scratches_cracks"].confidence == pytest.approx(0.82)
    assert result.scores["stains"].probability == pytest.approx(0.41)
    assert result.scores["stains"].confidence == pytest.approx(0.59)
    assert result.to_score_dict()["deformation"] == {"probability": 0.05, "confidence": pytest.approx(0.95)}

    # Usage summary and raw payload.
    assert result.usage == {
        "total_input_tokens": 856,
        "total_output_tokens": 0,
        "total_tokens": 856,
        "input_tokens_by_modality": [{"modality": "text", "tokens": 327}, {"modality": "image", "tokens": 529}],
    }
    assert result.raw["simulated"] is False
    assert result.raw["answers"]["scratches_cracks"] == {"type": "noul", "noul": 0.82, "confidence": 0.82}
    assert result.raw["attempts"] == 1
    assert result.raw["latency_ms"] == result.latency_ms >= 0


def test_live_mode_detects_png_mime_type(tmp_path):
    png = tmp_path / "crop.png"
    png.write_bytes(b"\x89PNG\r\n\x1a\nfake")
    service, client, _ = build_service([FakeResponse(make_answers())])
    service.analyze_crop(png, track_id=1)
    assert client.decisions.calls[0]["input"][1]["mime_type"] == "image/png"


def test_missing_answer_raises_invalid_response_without_retry(crop_file):
    answers = make_answers()
    del answers["leakage"]
    service, client, clock = build_service([FakeResponse(answers)])

    with pytest.raises(GeminiInvalidResponseError) as excinfo:
        service.analyze_crop(crop_file, track_id=1)

    assert excinfo.value.code == "missing_answer"
    assert "leakage" in excinfo.value.message
    assert len(client.decisions.calls) == 1
    assert clock.sleeps == []


@pytest.mark.parametrize(
    "bad_answer",
    [
        FakeAnswer(type="choice", noul=0.2, confidence=0.8),
        FakeAnswer(type=None, noul=0.2, confidence=0.8),
        FakeAnswer(type="noul", noul=1.5, confidence=0.9),
        FakeAnswer(type="noul", noul=-0.1, confidence=0.9),
        FakeAnswer(type="noul", noul=float("nan"), confidence=0.9),
        FakeAnswer(type="noul", noul="0.2", confidence=0.9),
        FakeAnswer(type="noul", noul=True, confidence=0.9),
        FakeAnswer(type="noul", confidence=0.9),
        FakeAnswer(type="noul", noul=0.2, confidence=1.2),
        FakeAnswer(type="noul", noul=0.2, confidence=None),
        FakeAnswer(type="noul", noul=0.2),
    ],
)
def test_invalid_answer_payload_raises_invalid_response(crop_file, bad_answer):
    answers = make_answers()
    answers["stains"] = bad_answer
    service, client, _ = build_service([FakeResponse(answers)])

    with pytest.raises(GeminiInvalidResponseError) as excinfo:
        service.analyze_crop(crop_file, track_id=1)
    assert excinfo.value.code == "invalid_response"
    assert len(client.decisions.calls) == 1


@pytest.mark.parametrize("answers", [None, {}, [], "nope"])
def test_missing_or_empty_answers_raises_invalid_response(crop_file, answers):
    service, _, _ = build_service([FakeResponse(answers)])
    with pytest.raises(GeminiInvalidResponseError):
        service.analyze_crop(crop_file, track_id=1)


def test_probability_range_is_not_restricted_to_decision_1_bounds(crop_file):
    # Values outside [0.01, 0.99] (e.g. 0.997) must be accepted, not rejected.
    service, _, _ = build_service([FakeResponse(make_answers(leakage=0.997, stains=0.0))])
    result = service.analyze_crop(crop_file, track_id=1)
    assert result.scores["leakage"].probability == pytest.approx(0.997)
    assert result.scores["stains"].probability == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Retry, backoff, rate limiting
# ---------------------------------------------------------------------------
def test_429_retries_with_exponential_backoff_then_succeeds(crop_file):
    script = [
        http_error(429, "Resource exhausted", reason="RATE_LIMIT_EXCEEDED"),
        http_error(429, "Resource exhausted", reason="RATE_LIMIT_EXCEEDED"),
        FakeResponse(make_answers()),
    ]
    service, client, clock = build_service(script)

    result = service.analyze_crop(crop_file, track_id=2)

    assert result.attempts == 3
    assert len(client.decisions.calls) == 3
    assert clock.sleeps == [2.0, 4.0]  # base * 2^0, base * 2^1


def test_429_exhausts_retries_with_clear_quota_error(crop_file):
    script = [http_error(429, "Quota exceeded", reason="RATE_LIMIT_EXCEEDED") for _ in range(4)]
    service, client, clock = build_service(script)

    with pytest.raises(GeminiQuotaExceededError) as excinfo:
        service.analyze_crop(crop_file, track_id=3)

    error = excinfo.value
    assert error.code == "quota_exceeded"
    assert error.retryable is True
    assert error.status_code == 429
    assert error.attempts == 4
    assert "quota" in error.message.lower()
    assert len(client.decisions.calls) == 4  # never retries indefinitely
    assert clock.sleeps == [2.0, 4.0, 8.0]


def test_retry_after_header_is_respected(crop_file):
    script = [
        http_error(429, "Resource exhausted", headers={"retry-after": "5"}),
        FakeResponse(make_answers()),
    ]
    service, _, clock = build_service(script)
    service.analyze_crop(crop_file, track_id=1)
    assert clock.sleeps == [5.0]  # max(backoff 2.0, Retry-After 5)


def test_retry_after_is_capped_by_max_backoff(crop_file):
    script = [
        http_error(429, "Resource exhausted", headers={"retry-after": "600"}),
        FakeResponse(make_answers()),
    ]
    service, _, clock = build_service(script)
    service.analyze_crop(crop_file, track_id=1)
    assert clock.sleeps == [30.0]


def test_backoff_is_capped_at_max_backoff(crop_file):
    script = [http_error(429, "Quota", reason="RATE_LIMIT_EXCEEDED") for _ in range(4)]
    service, _, clock = build_service(script, gemini_backoff_base_seconds=2.0, gemini_max_backoff_seconds=5.0)
    with pytest.raises(GeminiQuotaExceededError):
        service.analyze_crop(crop_file, track_id=1)
    assert clock.sleeps == [2.0, 4.0, 5.0]


def test_zero_retries_means_single_attempt(crop_file):
    service, client, clock = build_service([http_error(429, "Quota")], gemini_max_retries=0)
    with pytest.raises(GeminiQuotaExceededError) as excinfo:
        service.analyze_crop(crop_file, track_id=1)
    assert excinfo.value.attempts == 1
    assert len(client.decisions.calls) == 1
    assert clock.sleeps == []


def test_timeout_retried_then_raises_timeout_error(crop_file):
    script = [APITimeoutError("request timed out") for _ in range(4)]
    service, client, clock = build_service(script)

    with pytest.raises(GeminiTimeoutError) as excinfo:
        service.analyze_crop(crop_file, track_id=5)

    assert excinfo.value.code == "timeout"
    assert excinfo.value.attempts == 4
    assert len(client.decisions.calls) == 4
    assert clock.sleeps == [2.0, 4.0, 8.0]


def test_connection_error_retried_then_raises_network_error(crop_file):
    script = [APIConnectionError("connection refused") for _ in range(4)]
    service, client, _ = build_service(script)

    with pytest.raises(GeminiNetworkError) as excinfo:
        service.analyze_crop(crop_file, track_id=6)

    assert excinfo.value.code == "network_error"
    assert excinfo.value.retryable is True
    assert len(client.decisions.calls) == 4


def test_server_error_503_is_retried_then_succeeds(crop_file):
    script = [http_error(503, "Service unavailable"), FakeResponse(make_answers())]
    service, client, clock = build_service(script)
    result = service.analyze_crop(crop_file, track_id=1)
    assert result.attempts == 2
    assert len(client.decisions.calls) == 2
    assert clock.sleeps == [2.0]


def test_server_error_exhausted_raises_api_error(crop_file):
    script = [http_error(500, "Internal error") for _ in range(4)]
    service, _, _ = build_service(script)
    with pytest.raises(GeminiAPIError) as excinfo:
        service.analyze_crop(crop_file, track_id=1)
    assert excinfo.value.code == "api_error"
    assert excinfo.value.status_code == 500


# ---------------------------------------------------------------------------
# Non-retryable failures
# ---------------------------------------------------------------------------
def test_invalid_api_key_400_is_auth_error_and_not_retried(crop_file):
    error = http_error(
        400,
        "API key not valid. Please pass a valid API key.",
        reason="API_KEY_INVALID",
    )
    service, client, clock = build_service([error])

    with pytest.raises(GeminiAuthError) as excinfo:
        service.analyze_crop(crop_file, track_id=1)

    assert excinfo.value.code == "auth_error"
    assert excinfo.value.retryable is False
    assert excinfo.value.attempts == 1
    assert "GEMINI_API_KEY" in excinfo.value.message
    assert len(client.decisions.calls) == 1
    assert clock.sleeps == []


@pytest.mark.parametrize("status", [401, 403])
def test_401_and_403_are_auth_errors(crop_file, status):
    service, client, _ = build_service([http_error(status, "Unauthorized")])
    with pytest.raises(GeminiAuthError):
        service.analyze_crop(crop_file, track_id=1)
    assert len(client.decisions.calls) == 1


def test_safety_block_is_not_retried(crop_file):
    blocked = FakeStatusError(
        400,
        body={"error": {"code": "safety", "message": "Request blocked due to safety violations."}},
        message="HTTP 400: blocked",
    )
    service, client, clock = build_service([blocked])

    with pytest.raises(GeminiSafetyBlockedError) as excinfo:
        service.analyze_crop(crop_file, track_id=1)
    assert excinfo.value.code == "safety_blocked"
    assert len(client.decisions.calls) == 1
    assert clock.sleeps == []


def test_other_400_is_non_retryable_api_error(crop_file):
    error = http_error(400, "Invalid question key", code=400)
    service, client, clock = build_service([error])

    with pytest.raises(GeminiAPIError) as excinfo:
        service.analyze_crop(crop_file, track_id=1)
    assert excinfo.value.retryable is False
    assert excinfo.value.status_code == 400
    assert len(client.decisions.calls) == 1
    assert clock.sleeps == []


def test_404_model_not_found_is_non_retryable(crop_file):
    service, client, _ = build_service([http_error(404, "Model not found")])
    with pytest.raises(GeminiAPIError) as excinfo:
        service.analyze_crop(crop_file, track_id=1)
    assert excinfo.value.status_code == 404
    assert "gemini-decision-1" in excinfo.value.message
    assert len(client.decisions.calls) == 1


def test_error_messages_never_contain_the_api_key(crop_file):
    error = http_error(400, f"Invalid field for key {API_KEY}")
    service, _, _ = build_service([error])

    with pytest.raises(GeminiAPIError) as excinfo:
        service.analyze_crop(crop_file, track_id=1)
    assert API_KEY not in excinfo.value.message
    assert "***" in excinfo.value.message
    assert API_KEY not in str(excinfo.value)


# ---------------------------------------------------------------------------
# Rate limiting, configuration, input validation
# ---------------------------------------------------------------------------
def test_consecutive_requests_are_spaced_by_request_delay(crop_file):
    script = [FakeResponse(make_answers()), FakeResponse(make_answers())]
    service, client, clock = build_service(script, gemini_request_delay=0.5)

    service.analyze_crop(crop_file, track_id=1)
    service.analyze_crop(crop_file, track_id=2)

    assert len(client.decisions.calls) == 2
    assert clock.sleeps == [0.5]


def test_unconfigured_live_mode_raises_not_configured(crop_file):
    service, client, _ = build_service([FakeResponse(make_answers())], gemini_api_key=None)
    with pytest.raises(GeminiNotConfiguredError) as excinfo:
        service.analyze_crop(crop_file, track_id=1)
    assert excinfo.value.code == "not_configured"
    assert client.decisions.calls == []


def test_missing_crop_file_raises_crop_unavailable_without_api_call(tmp_path):
    service, client, _ = build_service([FakeResponse(make_answers())])
    with pytest.raises(GeminiDecisionError) as excinfo:
        service.analyze_crop(tmp_path / "missing.jpg", track_id=1)
    assert excinfo.value.code == "crop_unavailable"
    assert client.decisions.calls == []


def test_empty_crop_file_raises_crop_unavailable(tmp_path):
    empty = tmp_path / "empty.jpg"
    empty.write_bytes(b"")
    service, client, _ = build_service([FakeResponse(make_answers())])
    with pytest.raises(GeminiDecisionError) as excinfo:
        service.analyze_crop(empty, track_id=1)
    assert excinfo.value.code == "crop_unavailable"
    assert client.decisions.calls == []


def test_unsupported_crop_extension_is_rejected(tmp_path):
    weird = tmp_path / "crop.txt"
    weird.write_text("not an image")
    service, client, _ = build_service([FakeResponse(make_answers())])
    with pytest.raises(GeminiDecisionError) as excinfo:
        service.analyze_crop(weird, track_id=1)
    assert excinfo.value.code == "unsupported_crop_format"
    assert client.decisions.calls == []


def test_client_is_created_with_v1beta_timeout_and_sdk_retries_disabled(monkeypatch, crop_file):
    created: list[dict[str, Any]] = []

    class FakeGenAIClient:
        def __init__(self, **kwargs: Any) -> None:
            created.append(kwargs)
            self.decisions = FakeDecisions([FakeResponse(make_answers()), FakeResponse(make_answers())])

    monkeypatch.setattr(gemini_module.genai, "Client", FakeGenAIClient)

    settings = make_settings(gemini_timeout_seconds=12.5)
    clock = FakeClock()
    service = GeminiDecisionService(settings, sleep=clock.sleep, clock=clock)

    first = service.analyze_crop(crop_file, track_id=1)
    second = service.analyze_crop(crop_file, track_id=2)

    assert first.attempts == 1 and second.attempts == 1
    # The underlying SDK client is created once and reused.
    assert len(created) == 1
    kwargs = created[0]
    assert kwargs["api_key"] == API_KEY
    http_options = kwargs["http_options"]
    assert http_options["api_version"] == "v1beta"
    assert http_options["timeout"] == 12_500  # milliseconds
    assert http_options["retry_options"] == {"attempts": 1}  # SDK retries disabled
