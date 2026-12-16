"""Settings endpoints: non-secret configuration view + runtime decision thresholds.

Only the three decision thresholds can be updated through the API (persisted in
``STORAGE_DIR/runtime_settings.json``). The Gemini API key is never returned,
accepted or stored here.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends

from ..config import Settings
from ..dependencies import get_app_settings
from ..errors import APIError
from ..schemas import SettingsGeminiOut, SettingsResponse, SettingsUpdateRequest
from ..services.settings_store import (
    SettingsStoreError,
    default_thresholds,
    get_effective_settings,
    load_overrides,
    update_runtime_settings,
)

router = APIRouter(prefix="/settings", tags=["settings"])


def _to_response(effective: Settings, base: Settings) -> SettingsResponse:
    overrides = load_overrides(base)
    return SettingsResponse(
        app_name=base.app_name,
        app_version=base.app_version,
        environment=base.app_env,
        gemini=SettingsGeminiOut(
            mock_mode=base.gemini_mock_mode,
            api_key_configured=base.gemini_api_key_configured,
            model=base.gemini_model,
            api_version=base.gemini_api_version,
            mode=base.gemini_effective_mode,  # type: ignore[arg-type]
        ),
        defect_non_conforme_threshold=effective.defect_non_conforme_threshold,
        defect_verifier_threshold=effective.defect_verifier_threshold,
        clarity_insufficient_threshold=effective.clarity_insufficient_threshold,
        default_thresholds=default_thresholds(),
        thresholds_overridden=bool(overrides),
        inspection_zone_x_min=effective.inspection_zone_x_min,
        inspection_zone_x_max=effective.inspection_zone_x_max,
        yolo_model=effective.yolo_model_path,
        yolo_confidence=effective.yolo_confidence,
        max_missing_frames=effective.max_missing_frames,
        min_crop_width=effective.min_crop_width,
        min_crop_height=effective.min_crop_height,
        min_crop_sharpness=effective.min_crop_sharpness,
        max_upload_size_mb=effective.max_upload_size_mb,
        allowed_video_extensions=effective.allowed_video_extension_list,
    )


@router.get("", response_model=SettingsResponse, summary="Effective non-secret settings")
def get_settings_view(
    base: Settings = Depends(get_app_settings),
) -> SettingsResponse:
    return _to_response(get_effective_settings(base), base)


@router.post(
    "",
    response_model=SettingsResponse,
    summary="Update runtime decision thresholds (or reset them)",
)
def update_settings(
    payload: SettingsUpdateRequest,
    base: Settings = Depends(get_app_settings),
) -> SettingsResponse:
    updates = {
        key: value
        for key, value in payload.model_dump(exclude_unset=True, exclude={"reset"}).items()
        if value is not None
    }
    try:
        effective = update_runtime_settings(
            updates, reset=payload.reset, base=base
        )
    except SettingsStoreError as exc:
        raise APIError(422, exc.code, exc.message) from exc
    return _to_response(effective, base)
