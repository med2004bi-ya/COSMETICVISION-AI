"""Shared helpers for offline LIME tests (settings, crops, seeded products)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.database import SessionLocal, init_db
from app.models import InspectionBatch, ProductInspection
from app.services.lime_explainer import LimeParameters
from app.services.questions import ALL_QUESTION_KEYS
from tests.pipeline_fakes import make_step_settings


def make_live_settings(**overrides: Any):
    values: dict[str, Any] = {
        "gemini_mock_mode": False,
        "gemini_api_key": "test-key-not-used",
        "gemini_request_delay": 0.0,
        "gemini_max_retries": 0,
        "lime_default_perturbations": 12,
        "lime_min_perturbations": 4,
        "lime_max_perturbations": 50,
        "lime_default_superpixels": 4,
        "lime_min_superpixels": 2,
        "lime_max_superpixels": 10,
        "lime_max_retries": 0,
    }
    values.update(overrides)
    return make_step_settings(**values)


def make_crop(settings, batch_id: int, track_id: int, *, seed: int = 7) -> Path:
    path = settings.crops_dir / f"batch_{batch_id:04d}" / f"track_{track_id:04d}.jpg"
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    image = rng.integers(0, 255, size=(140, 80, 3), dtype=np.uint8)
    image[:50, :30] = (230, 40, 40)
    image[90:, 45:] = (20, 80, 220)
    ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    assert ok
    path.write_bytes(encoded.tobytes())
    return path


def seed_product(
    settings,
    *,
    track_id: int = 1,
    is_mock: bool = False,
    gemini_response: dict[str, Any] | None = None,
    with_crop: bool = True,
    scores: dict[str, dict[str, float]] | None = None,
) -> tuple[int, int, int]:
    """Seed a batch + product and return (batch_id, product_id, track_id)."""
    init_db()
    with SessionLocal() as db:
        batch = InspectionBatch(
            original_video_filename="seed.mp4",
            original_video_path="uploads/seed.mp4",
            status="COMPLETED",
        )
        db.add(batch)
        db.flush()
        bid = batch.id
        crop_path = make_crop(settings, bid, track_id)
        if not with_crop:
            crop_path.unlink(missing_ok=True)
        if scores is None:
            scores = {
                key: {"probability": 0.42, "confidence": 0.8}
                for key in ALL_QUESTION_KEYS
            }
        if gemini_response is None:
            gemini_response = {
                "simulated": False,
                "mock": False,
                "mode": "live",
                "answers": {
                    key: {"type": "noul", "noul": 0.42, "confidence": 0.8}
                    for key in ALL_QUESTION_KEYS
                },
            }
        product = ProductInspection(
            batch_id=bid,
            track_id=track_id,
            frame_number=5,
            timestamp_seconds=0.5,
            crop_path=f"crops/batch_{bid:04d}/track_{track_id:04d}.jpg",
            yolo_confidence=0.9,
            verdict="A_VERIFIER",
            severity="LOW",
            defect_scores=scores,
            detected_defects=[],
            is_mock=is_mock,
            gemini_response=gemini_response,
        )
        db.add(product)
        db.commit()
        db.refresh(product)
        return bid, product.id, track_id


def default_params(**overrides: Any) -> LimeParameters:
    values: dict[str, Any] = {
        "num_perturbations": 12,
        "num_superpixels": 4,
        "seed": 42,
        "mask_mode": "mean",
        "weak_threshold": 0.01,
        "jpeg_quality": 95,
    }
    values.update(overrides)
    return LimeParameters(**values)
