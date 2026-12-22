"""Fake Gemini image evaluator for LIME tests (never touches the network)."""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np

from app.services.questions import ALL_QUESTION_KEYS


class FakeLimeEvaluator:
    """Deterministic image-content evaluator with an optional per-call hook."""

    def __init__(
        self,
        *,
        on_call: Callable[[int, bytes, str], None] | None = None,
        error: BaseException | None = None,
        raise_on_call: int | None = None,
    ) -> None:
        self.calls: list[dict[str, Any]] = []
        self._on_call = on_call
        self._error = error
        self._raise_on_call = raise_on_call

    def evaluate_image_bytes(
        self,
        image_bytes: bytes,
        mime_type: str = "image/jpeg",
        *,
        label: str = "lime",
        max_retries: int | None = None,
    ) -> Any:
        call_number = len(self.calls) + 1
        self.calls.append(
            {
                "bytes": image_bytes,
                "mime_type": mime_type,
                "label": label,
                "max_retries": max_retries,
            }
        )
        if self._on_call is not None:
            self._on_call(call_number, image_bytes, label)
        if self._error is not None and (
            self._raise_on_call is None or call_number >= self._raise_on_call
        ):
            raise self._error

        decoded = cv2.imdecode(
            np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR
        )
        if decoded is None:
            raise AssertionError("Fake evaluator received an undecodable image")
        gray = cv2.cvtColor(decoded, cv2.COLOR_BGR2GRAY).astype(float)
        height, width = gray.shape[:2]
        mean = float(gray.mean()) / 255.0
        top_region = gray[: max(1, height // 3)]
        bottom_region = gray[-max(1, height // 3) :]
        left_region = gray[:, : max(1, width // 2)]
        right_region = gray[:, -max(1, width // 2) :]
        center_region = gray[
            height // 4 : max(height // 4 + 1, 3 * height // 4),
            width // 4 : max(width // 4 + 1, 3 * width // 4),
        ]

        def region_std(region: np.ndarray) -> float:
            return float(region.std()) / 255.0

        top_std = region_std(top_region)
        bottom_std = region_std(bottom_region)
        left_std = region_std(left_region)
        right_std = region_std(right_region)
        center_std = region_std(center_region)
        raw = {
            "scratches_cracks": 0.10 + 0.80 * top_std + 0.40 * left_std,
            "deformation": 0.10 + 0.80 * bottom_std + 0.40 * right_std,
            "cap_closure": 0.12 + 0.80 * top_std + 0.40 * right_std,
            "label_damage": 0.08 + 0.80 * center_std + 0.40 * left_std,
            "stains": 0.15 + 0.80 * bottom_std + 0.40 * left_std,
            "leakage": 0.05 + 0.80 * right_std + 0.40 * center_std,
            "image_clarity_insufficient": 0.10 + 0.80 * center_std + 0.40 * bottom_std + 0.20 * mean,
        }
        scores = {
            key: SimpleNamespace(
                probability=float(min(0.98, max(0.01, raw[key]))),
                confidence=0.8,
            )
            for key in ALL_QUESTION_KEYS
        }
        return SimpleNamespace(
            scores=scores,
            latency_ms=12,
            attempts=1,
            usage={"total_tokens": 120, "total_input_tokens": 120, "total_output_tokens": 0},
            is_mock=False,
            mode="live",
        )
