"""Runtime-adjustable settings persisted inside ``STORAGE_DIR`` (Phase 5).

Only the three decision thresholds can be changed through the API. Secrets and
infrastructure settings stay in ``backend/.env`` and are never readable or
writable through this store. Overrides are stored in
``STORAGE_DIR/runtime_settings.json`` and merged on top of the base settings
from the environment.
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from ..config import Settings, get_settings

logger = logging.getLogger(__name__)

#: The only settings an operator may change at runtime (all in [0, 1]).
OVERRIDABLE_FIELDS: tuple[str, ...] = (
    "defect_non_conforme_threshold",
    "defect_verifier_threshold",
    "clarity_insufficient_threshold",
)

RUNTIME_SETTINGS_FILENAME = "runtime_settings.json"

_LOCK = threading.Lock()


class SettingsStoreError(ValueError):
    """Invalid runtime settings request or file content."""

    def __init__(self, message: str, *, code: str = "invalid_settings") -> None:
        super().__init__(message)
        self.message = message
        self.code = code


def runtime_settings_path(base: Settings) -> Path:
    return base.storage_path / RUNTIME_SETTINGS_FILENAME


def default_thresholds() -> dict[str, float]:
    """Code-level default thresholds (independent of .env overrides)."""
    fields = Settings.model_fields
    return {name: float(fields[name].default) for name in OVERRIDABLE_FIELDS}


def _validate_values(values: Mapping[str, Any]) -> dict[str, float]:
    cleaned: dict[str, float] = {}
    for name, raw in values.items():
        if name not in OVERRIDABLE_FIELDS:
            raise SettingsStoreError(
                f"Setting '{name}' cannot be changed at runtime."
            )
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise SettingsStoreError(f"{name} must be a number between 0 and 1.")
        value = float(raw)
        if not (0.0 <= value <= 1.0):
            raise SettingsStoreError(f"{name} must be between 0 and 1.")
        cleaned[name] = value
    return cleaned


def _ensure_consistency(base: Settings, overrides: Mapping[str, float]) -> None:
    non_conforme = overrides.get(
        "defect_non_conforme_threshold", base.defect_non_conforme_threshold
    )
    verifier = overrides.get(
        "defect_verifier_threshold", base.defect_verifier_threshold
    )
    if float(verifier) > float(non_conforme):
        raise SettingsStoreError(
            "defect_verifier_threshold must be <= defect_non_conforme_threshold."
        )


def apply_overrides(base: Settings, overrides: Mapping[str, float]) -> Settings:
    """Return a validated copy of ``base`` with ``overrides`` applied."""
    if not overrides:
        return base
    _ensure_consistency(base, overrides)
    data = base.model_dump()
    data.update(overrides)
    try:
        return Settings(**data)
    except ValidationError as exc:  # pragma: no cover - defensive
        raise SettingsStoreError("Invalid settings values.") from exc


def load_overrides(base: Settings | None = None) -> dict[str, float]:
    """Read stored overrides; a missing/corrupt file is treated as empty."""
    base = base or get_settings()
    path = runtime_settings_path(base)
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        logger.warning("Ignoring unreadable runtime settings file.")
        return {}
    if not isinstance(raw, dict):
        logger.warning("Ignoring malformed runtime settings file.")
        return {}
    try:
        overrides = _validate_values(
            {key: value for key, value in raw.items() if key in OVERRIDABLE_FIELDS}
        )
        _ensure_consistency(base, overrides)
    except SettingsStoreError:
        logger.warning("Ignoring invalid runtime settings overrides.")
        return {}
    return overrides


def save_overrides(base: Settings, overrides: Mapping[str, float]) -> None:
    path = runtime_settings_path(base)
    if not overrides:
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(".json.tmp")
    temp_path.write_text(
        json.dumps(dict(overrides), indent=2, sort_keys=True), encoding="utf-8"
    )
    temp_path.replace(path)


def get_effective_settings(base: Settings | None = None) -> Settings:
    """Base environment settings merged with persisted runtime overrides."""
    base = base or get_settings()
    return apply_overrides(base, load_overrides(base))


def update_runtime_settings(
    updates: Mapping[str, Any] | None = None,
    *,
    reset: bool = False,
    base: Settings | None = None,
) -> Settings:
    """Validate, persist and return the effective settings."""
    base = base or get_settings()
    with _LOCK:
        current = load_overrides(base)
        if reset:
            if updates:
                raise SettingsStoreError(
                    "reset cannot be combined with threshold updates."
                )
            save_overrides(base, {})
            return base
        cleaned = _validate_values(updates or {})
        if not cleaned:
            raise SettingsStoreError("No settings were provided.")
        merged = {**current, **cleaned}
        effective = apply_overrides(base, merged)
        save_overrides(base, merged)
        return effective
