"""Tests for the configuration module."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.config import Settings, get_settings


def _fresh_settings(**overrides) -> Settings:
    """Build Settings ignoring .env / environment so values are fully controlled."""
    base = {
        "gemini_mock_mode": True,
        "gemini_api_key": None,
        "defect_non_conforme_threshold": 0.75,
        "defect_verifier_threshold": 0.35,
        "inspection_zone_x_min": 0.35,
        "inspection_zone_x_max": 0.65,
    }
    base.update(overrides)
    return Settings(_env_file=None, **base)


def test_default_thresholds():
    settings = _fresh_settings()
    assert settings.defect_non_conforme_threshold == 0.75
    assert settings.defect_verifier_threshold == 0.35
    assert settings.clarity_insufficient_threshold == 0.50
    assert settings.gemini_request_delay == 0.5
    assert settings.gemini_model == "gemini-decision-1"
    assert settings.gemini_api_version == "v1beta"


def test_threshold_ordering_is_validated():
    with pytest.raises(ValidationError):
        _fresh_settings(defect_verifier_threshold=0.8, defect_non_conforme_threshold=0.75)


def test_threshold_range_is_validated():
    with pytest.raises(ValidationError):
        _fresh_settings(defect_non_conforme_threshold=1.2)
    with pytest.raises(ValidationError):
        _fresh_settings(defect_verifier_threshold=-0.1)


def test_inspection_zone_is_validated():
    with pytest.raises(ValidationError):
        _fresh_settings(inspection_zone_x_min=0.7, inspection_zone_x_max=0.6)


def test_gemini_effective_mode():
    assert _fresh_settings(gemini_mock_mode=True, gemini_api_key="dummy").gemini_effective_mode == "mock"
    assert _fresh_settings(gemini_mock_mode=False, gemini_api_key=None).gemini_effective_mode == "unconfigured"
    assert _fresh_settings(gemini_mock_mode=False, gemini_api_key="   ").gemini_effective_mode == "unconfigured"
    assert _fresh_settings(gemini_mock_mode=False, gemini_api_key="dummy").gemini_effective_mode == "live"


def test_api_key_configured_flag_never_returns_value():
    settings = _fresh_settings(gemini_api_key="super-secret-value")
    assert settings.gemini_api_key_configured is True
    assert "super-secret-value" not in repr(settings.gemini_api_key_configured)


def test_csv_style_settings_are_split():
    settings = _fresh_settings(
        cors_origins="http://localhost:5173, http://127.0.0.1:5173",
        allowed_video_extensions="mp4, .AVI ,mov",
    )
    assert settings.cors_origin_list == ["http://localhost:5173", "http://127.0.0.1:5173"]
    assert settings.allowed_video_extension_list == ["mp4", "avi", "mov"]


def test_derived_storage_paths(tmp_path):
    settings = _fresh_settings(storage_dir=tmp_path)
    assert settings.storage_path == tmp_path.resolve()
    assert settings.uploads_dir == tmp_path.resolve() / "uploads"
    assert settings.outputs_dir == tmp_path.resolve() / "outputs"
    assert settings.crops_dir == tmp_path.resolve() / "crops"
    assert settings.evidence_dir == tmp_path.resolve() / "evidence"
    assert settings.sqlalchemy_database_url.startswith("sqlite:///")
    assert settings.sqlalchemy_database_url.endswith("cosmeticvision.db")


def test_database_url_override():
    settings = _fresh_settings(database_url="sqlite:///:memory:")
    assert settings.sqlalchemy_database_url == "sqlite:///:memory:"


def test_get_settings_is_cached_singleton():
    assert get_settings() is get_settings()
