"""Application configuration.

All tunable settings live here and are loaded from environment variables or
``backend/.env``. Secrets (such as ``GEMINI_API_KEY``) are only ever read on the
backend and must never be returned by an API endpoint or written to logs.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_DIR.parent


class Settings(BaseSettings):
    """Typed application settings (validated by Pydantic)."""

    model_config = SettingsConfigDict(
        env_file=BACKEND_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # ------------------------------------------------------------------ App
    app_name: str = "CosmeticVision AI"
    app_version: str = "0.1.0"
    app_env: str = "development"
    debug: bool = False
    log_level: str = "INFO"

    # -------------------------------------------------------------- Storage
    storage_dir: Path = PROJECT_ROOT / "storage"
    max_upload_size_mb: int = Field(default=200, ge=1, le=4096)
    allowed_video_extensions: str = "mp4,avi,mov,mkv,webm"

    # ------------------------------------------------------------- Database
    # Optional SQLAlchemy URL override. When empty, a SQLite file inside the
    # storage directory is used.
    database_url: str | None = None

    # ----------------------------------------------- Gemini Decisions API
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-decision-1"
    gemini_api_version: str = "v1beta"
    gemini_mock_mode: bool = True
    gemini_request_delay: float = Field(default=0.5, ge=0.0, le=60.0)
    gemini_timeout_seconds: float = Field(default=30.0, ge=1.0, le=300.0)
    gemini_max_retries: int = Field(default=3, ge=0, le=10)
    gemini_backoff_base_seconds: float = Field(default=2.0, ge=0.1, le=60.0)
    gemini_max_backoff_seconds: float = Field(default=30.0, ge=0.1, le=600.0)

    # ------------------------------------------- Decision thresholds (0..1)
    # Initial engineering values, NOT scientifically calibrated probabilities.
    defect_non_conforme_threshold: float = Field(default=0.75, ge=0.0, le=1.0)
    defect_verifier_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    clarity_insufficient_threshold: float = Field(default=0.50, ge=0.0, le=1.0)

    # ------------------------------------------------------ Computer vision
    yolo_model_path: str = "yolov8n.pt"
    yolo_confidence: float = Field(default=0.35, ge=0.0, le=1.0)
    yolo_tracker: str = "bytetrack.yaml"
    max_missing_frames: int = Field(default=15, ge=1, le=300)
    inspection_zone_x_min: float = Field(default=0.35, ge=0.0, le=1.0)
    inspection_zone_x_max: float = Field(default=0.65, ge=0.0, le=1.0)
    min_crop_width: int = Field(default=64, ge=16, le=1024)
    min_crop_height: int = Field(default=64, ge=16, le=1024)
    min_crop_sharpness: float = Field(default=15.0, ge=0.0)

    # ---------------------------------------------------------------- CORS
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    # ----------------------------------------------------------- Validators
    @model_validator(mode="after")
    def _validate_consistency(self) -> "Settings":
        if self.defect_verifier_threshold > self.defect_non_conforme_threshold:
            raise ValueError(
                "DEFECT_VERIFIER_THRESHOLD must be <= DEFECT_NON_CONFORME_THRESHOLD"
            )
        if self.inspection_zone_x_min >= self.inspection_zone_x_max:
            raise ValueError("INSPECTION_ZONE_X_MIN must be < INSPECTION_ZONE_X_MAX")
        return self

    # ------------------------------------------------------------ Derived paths
    @property
    def storage_path(self) -> Path:
        """Absolute storage directory (relative values resolve to project root)."""
        path = Path(self.storage_dir)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        return path.resolve()

    @property
    def uploads_dir(self) -> Path:
        return self.storage_path / "uploads"

    @property
    def outputs_dir(self) -> Path:
        return self.storage_path / "outputs"

    @property
    def crops_dir(self) -> Path:
        return self.storage_path / "crops"

    @property
    def database_path(self) -> Path:
        return self.storage_path / "cosmeticvision.db"

    @property
    def sqlalchemy_database_url(self) -> str:
        if self.database_url:
            return self.database_url
        return f"sqlite:///{self.database_path.as_posix()}"

    @property
    def yolo_model_file(self) -> Path:
        """Absolute path of the YOLO weights (relative paths -> backend/)."""
        path = Path(self.yolo_model_path)
        if not path.is_absolute():
            path = BACKEND_DIR / path
        return path

    # --------------------------------------------------------- Derived values
    @property
    def allowed_video_extension_list(self) -> list[str]:
        return [
            ext.strip().lower().lstrip(".")
            for ext in self.allowed_video_extensions.split(",")
            if ext.strip()
        ]

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    @property
    def gemini_api_key_configured(self) -> bool:
        """True when a non-empty key is present. Never exposes the value."""
        return bool(self.gemini_api_key and self.gemini_api_key.strip())

    @property
    def gemini_effective_mode(self) -> str:
        """'mock' | 'live' | 'unconfigured' (live requires mock=false + a key)."""
        if self.gemini_mock_mode:
            return "mock"
        return "live" if self.gemini_api_key_configured else "unconfigured"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings singleton."""
    return Settings()
