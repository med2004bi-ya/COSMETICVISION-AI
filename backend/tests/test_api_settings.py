"""API tests for GET/POST /api/settings and the runtime settings store (Phase 5)."""

from __future__ import annotations

import json

import pytest

from app.config import get_settings
from app.dependencies import get_app_settings
from app.main import app
from app.services.settings_store import (
    default_thresholds,
    get_effective_settings,
    load_overrides,
    runtime_settings_path,
    update_runtime_settings,
)
from tests.api_test_support import (
    clear_dependency_overrides,
    reset_all,
    upload_video,
)
from tests.pipeline_fakes import make_step_settings


@pytest.fixture(autouse=True)
def isolated_state():
    reset_all()
    yield
    clear_dependency_overrides()
    reset_all()


def test_get_settings_returns_non_secret_view_in_mock_mode(client):
    response = client.get("/api/settings")
    assert response.status_code == 200
    body = response.json()
    assert body["app_name"] == "CosmeticVision AI"
    assert body["gemini"] == {
        "mock_mode": True,
        "api_key_configured": False,
        "model": "gemini-decision-1",
        "api_version": "v1beta",
        "mode": "mock",
    }
    assert body["defect_non_conforme_threshold"] == 0.75
    assert body["defect_verifier_threshold"] == 0.35
    assert body["clarity_insufficient_threshold"] == 0.50
    assert body["default_thresholds"] == {
        "defect_non_conforme_threshold": 0.75,
        "defect_verifier_threshold": 0.35,
        "clarity_insufficient_threshold": 0.50,
    }
    assert body["thresholds_overridden"] is False
    assert body["inspection_zone_x_min"] == 0.35
    assert body["inspection_zone_x_max"] == 0.65
    assert body["yolo_model"] == "yolov8n.pt"
    assert body["max_upload_size_mb"] == 200
    assert body["allowed_video_extensions"] == ["mp4", "avi", "mov", "mkv", "webm"]
    assert set(body["gemini"]) == {
        "mock_mode",
        "api_key_configured",
        "model",
        "api_version",
        "mode",
    }
    assert "gemini_api_key" not in body
    assert "test-secret-key" not in response.text


def test_get_settings_never_returns_configured_api_key(client):
    app.dependency_overrides[get_app_settings] = lambda: make_step_settings()
    response = client.get("/api/settings")
    assert response.status_code == 200
    body = response.json()
    assert body["gemini"]["api_key_configured"] is True
    assert body["gemini"]["mode"] == "live"
    assert body["gemini"]["mock_mode"] is False
    assert "test-secret-key" not in response.text


def test_post_settings_updates_thresholds_and_persists(client):
    response = client.post(
        "/api/settings",
        json={
            "defect_non_conforme_threshold": 0.85,
            "defect_verifier_threshold": 0.40,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["defect_non_conforme_threshold"] == 0.85
    assert body["defect_verifier_threshold"] == 0.40
    assert body["clarity_insufficient_threshold"] == 0.50
    assert body["thresholds_overridden"] is True
    assert body["default_thresholds"]["defect_non_conforme_threshold"] == 0.75

    overrides_file = runtime_settings_path(get_settings())
    assert overrides_file.is_file()
    stored = json.loads(overrides_file.read_text(encoding="utf-8"))
    assert stored == {
        "defect_non_conforme_threshold": 0.85,
        "defect_verifier_threshold": 0.40,
    }

    effective = get_effective_settings()
    assert effective.defect_non_conforme_threshold == 0.85
    assert effective.defect_verifier_threshold == 0.40
    assert effective.clarity_insufficient_threshold == 0.50

    # A partial second update keeps previously stored values.
    second = client.post(
        "/api/settings", json={"clarity_insufficient_threshold": 0.6}
    )
    assert second.status_code == 200
    assert second.json()["clarity_insufficient_threshold"] == 0.6
    assert second.json()["defect_non_conforme_threshold"] == 0.85
    assert client.get("/api/settings").json() == second.json()


def test_post_settings_reset_restores_defaults(client):
    client.post(
        "/api/settings",
        json={"defect_non_conforme_threshold": 0.9, "clarity_insufficient_threshold": 0.4},
    )
    assert runtime_settings_path(get_settings()).is_file()

    response = client.post("/api/settings", json={"reset": True})
    assert response.status_code == 200
    body = response.json()
    assert body["defect_non_conforme_threshold"] == 0.75
    assert body["defect_verifier_threshold"] == 0.35
    assert body["clarity_insufficient_threshold"] == 0.50
    assert body["thresholds_overridden"] is False
    assert not runtime_settings_path(get_settings()).exists()
    assert load_overrides() == {}


def test_post_settings_rejects_inconsistent_thresholds(client):
    response = client.post("/api/settings", json={"defect_verifier_threshold": 0.9})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_settings"
    assert "defect_verifier_threshold" in response.json()["error"]["message"]
    assert not runtime_settings_path(get_settings()).exists()
    assert client.get("/api/settings").json()["thresholds_overridden"] is False

    # Merge is checked against stored overrides too.
    ok = client.post(
        "/api/settings",
        json={
            "defect_non_conforme_threshold": 0.9,
            "defect_verifier_threshold": 0.8,
        },
    )
    assert ok.status_code == 200
    rejected = client.post(
        "/api/settings", json={"defect_non_conforme_threshold": 0.5}
    )
    assert rejected.status_code == 422
    assert rejected.json()["error"]["code"] == "invalid_settings"
    effective = get_effective_settings()
    assert effective.defect_non_conforme_threshold == 0.9
    assert effective.defect_verifier_threshold == 0.8


@pytest.mark.parametrize(
    "payload",
    [
        {"defect_non_conforme_threshold": 1.5},
        {"defect_verifier_threshold": -0.1},
        {"clarity_insufficient_threshold": "not-a-number"},
    ],
)
def test_post_settings_rejects_out_of_range_values(client, payload):
    response = client.post("/api/settings", json=payload)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"
    assert not runtime_settings_path(get_settings()).exists()


def test_post_settings_rejects_unknown_or_secret_fields(client):
    response = client.post(
        "/api/settings",
        json={"gemini_api_key": "sk-should-never-be-accepted"},
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"
    assert "sk-should-never-be-accepted" not in response.text
    assert not runtime_settings_path(get_settings()).exists()
    assert load_overrides() == {}


def test_post_settings_rejects_empty_and_reset_with_updates(client):
    empty = client.post("/api/settings", json={})
    assert empty.status_code == 422
    assert empty.json()["error"]["code"] == "invalid_settings"

    combined = client.post(
        "/api/settings",
        json={"reset": True, "clarity_insufficient_threshold": 0.6},
    )
    assert combined.status_code == 422
    assert combined.json()["error"]["code"] == "invalid_settings"


def test_corrupt_runtime_settings_file_is_ignored(client):
    path = runtime_settings_path(get_settings())
    path.write_text("{not valid json", encoding="utf-8")
    response = client.get("/api/settings")
    assert response.status_code == 200
    assert response.json()["defect_non_conforme_threshold"] == 0.75
    assert response.json()["thresholds_overridden"] is False

    path.write_text(
        json.dumps(
            {
                "defect_non_conforme_threshold": 0.2,
                "defect_verifier_threshold": 0.9,
            }
        ),
        encoding="utf-8",
    )
    assert load_overrides() == {}
    assert get_effective_settings().defect_non_conforme_threshold == 0.75


def test_updated_threshold_changes_pipeline_decision(client):
    """A batch processed after a threshold update uses the new threshold."""
    from app.database import SessionLocal
    from app.models import ProductInspection
    from tests.api_test_support import install_manager
    from tests.pipeline_fakes import FakeAnalyzer, FakeDecisionService, make_gemini_result, TrackSpec

    # Raise the A_VERIFIER gate to 0.50: a 0.45 scratch becomes CONFORME.
    update_runtime_settings({"defect_verifier_threshold": 0.50})
    decisions = FakeDecisionService({1: make_gemini_result({"scratches_cracks": 0.45})})
    # install_manager uses explicit settings, so simulate the effective settings.
    effective = get_effective_settings()
    install_manager(
        FakeAnalyzer([TrackSpec(1)]),
        decisions=decisions,
        defect_verifier_threshold=effective.defect_verifier_threshold,
    )
    batch_id = upload_video(client).json()["id"]
    with SessionLocal() as db:
        product = db.query(ProductInspection).filter_by(batch_id=batch_id).one()
        assert product.verdict == "CONFORME"
        assert product.detected_defects == []
