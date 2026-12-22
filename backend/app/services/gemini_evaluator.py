"""Reusable Gemini evaluator for on-demand LIME perturbed images.

This module is deliberately independent from the normal inspection pipeline.
It reuses the exact Decisions API request construction, response parsing,
retry/backoff and sanitised error taxonomy of ``GeminiDecisionService`` so a
perturbed image is judged with the same model, shared context, seven ``noul``
questions and image resolution as a normal bottle crop.

Mock mode is never accepted: an explanation fitted to simulated scores would
be misleading. Callers receive an explicit ``lime_requires_live_gemini`` error.
"""

from __future__ import annotations

from collections.abc import Callable
import time
from typing import Any

from ..config import Settings, get_settings
from .gemini_decision import (
    GeminiDecisionService,
    GeminiInspectionResult,
    GeminiNotConfiguredError,
)
from .rate_limiter import RateLimiter

LIME_LIVE_REQUIRED_CODE = "lime_requires_live_gemini"


class GeminiImageEvaluator:
    """Evaluate arbitrary image bytes with the exact normal inspection prompt."""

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
        self._service = GeminiDecisionService(
            self._settings,
            client=client,
            sleep=sleep,
            clock=clock,
            limiter=limiter,
        )

    @property
    def settings(self) -> Settings:
        return self._settings

    def availability(self) -> tuple[bool, str | None]:
        """Return ``(available, reason)`` for live LIME evaluation."""
        if self._settings.gemini_effective_mode != "live":
            return False, LIME_LIVE_REQUIRED_CODE
        return True, None

    def evaluate_image_bytes(
        self,
        image_bytes: bytes,
        mime_type: str = "image/jpeg",
        *,
        label: str = "lime",
        max_retries: int | None = None,
    ) -> GeminiInspectionResult:
        """Call Gemini on one image; raises typed, sanitised errors on failure."""
        available, reason = self.availability()
        if not available:
            raise GeminiNotConfiguredError(
                f"{reason}: LIME requires live Gemini (GEMINI_MOCK_MODE=false and a valid API key).",
                code=reason,
            )
        return self._service.evaluate_image_bytes(
            image_bytes,
            mime_type,
            label=label,
            max_retries=(
                self._settings.lime_max_retries if max_retries is None else max_retries
            ),
        )
