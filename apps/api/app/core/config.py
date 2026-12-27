"""Centralized runtime configuration loaded from environment variables."""

from __future__ import annotations

import base64
import secrets
from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Repo root is four levels above apps/api/app/core/config.py -> parents[4]
_REPO_ROOT = Path(__file__).resolve().parents[4]
_DEFAULT_MODELS_DIR = _REPO_ROOT / "ml" / "models"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(_REPO_ROOT / ".env", ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "FaceGate API"
    app_env: str = "development"  # development | test | production
    api_prefix: str = "/v1"
    debug: bool = False

    # Network & CORS
    cors_origins: str = "http://localhost:3000"
    allowed_upload_types: tuple[str, ...] = ("image/jpeg", "image/png", "image/webp")
    max_upload_bytes: int = 5 * 1024 * 1024  # 5 MiB per frame
    max_image_pixels: int = 4096 * 4096
    max_enrollment_frames: int = 6
    max_verify_frames: int = 12
    min_verify_frames: int = 3

    # Storage
    database_url: str = "sqlite+aiosqlite:///./facegate_dev.db"
    redis_url: str = "redis://localhost:6379/0"
    allow_memory_fallback: bool = True  # set False in production

    # Cryptography & Sessions
    # Base64-encoded 32-byte key for AES-256-GCM biometric template encryption.
    template_encryption_key: str = Field(default="")
    session_cookie_name: str = "facegate_session"
    csrf_cookie_name: str = "facegate_csrf"
    csrf_header_name: str = "x-csrf-token"
    session_ttl_seconds: int = 60 * 60 * 24  # 24 hours
    recent_auth_window_seconds: int = 60 * 10  # 10 minutes before biometric changes
    cookie_secure: bool = False  # True in production (HTTPS)
    cookie_samesite: str = "lax"
    cookie_domain: str | None = None

    # Challenges & Rate Limiting
    challenge_ttl_seconds: int = 45
    rate_limit_login_per_ip: int = 20
    rate_limit_login_per_email: int = 8
    rate_limit_face_per_ip: int = 25
    rate_limit_face_per_email: int = 8
    rate_limit_window_seconds: int = 60 * 5
    lockout_failure_threshold: int = 5
    lockout_duration_seconds: int = 60 * 15

    # ML models & thresholds
    models_dir: Path = _DEFAULT_MODELS_DIR
    yunet_model_file: str = "face_detection_yunet_2023mar.onnx"
    sface_model_file: str = "face_recognition_sface_2021dec.onnx"
    liveness_model_file: str = "minifasnet_v2.onnx"
    embedding_model_version: str = "sface_2021dec_v1"

    # SFace published cosine similarity threshold is 0.363; tune on validation split.
    cosine_match_threshold: float = 0.363
    same_face_consistency_threshold: float = 0.35
    liveness_threshold: float = 0.65
    liveness_real_class_index: int = 1
    liveness_input_scale: float = 1.0  # upstream Silent-Face uses raw [0, 255] float32
    liveness_crop_scale: float = 2.7
    liveness_enabled: bool = True

    # Quality gates
    min_face_score: float = 0.75
    min_face_area_ratio: float = 0.04
    min_sharpness_laplacian: float = 20.0
    min_brightness: float = 40.0
    max_brightness: float = 220.0
    min_contrast: float = 18.0
    head_turn_yaw_threshold: float = 0.18  # normalized nose offset from eye midpoint

    # Consent versioning
    consent_version: str = "1.0"

    # Bootstrap admin (optional, only created when explicitly set via env)
    bootstrap_admin_email: str = ""
    bootstrap_admin_password: str = ""

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def yunet_path(self) -> Path:
        return self.models_dir / self.yunet_model_file

    @property
    def sface_path(self) -> Path:
        return self.models_dir / self.sface_model_file

    @property
    def liveness_path(self) -> Path:
        return self.models_dir / self.liveness_model_file

    @field_validator("app_env")
    @classmethod
    def validate_env(cls, v: str) -> str:
        allowed = {"development", "test", "production"}
        val = v.lower().strip()
        if val not in allowed:
            raise ValueError(f"app_env must be one of {sorted(allowed)}")
        return val

    @field_validator("database_url")
    @classmethod
    def normalize_database_url(cls, v: str) -> str:
        # Cloud hosts (Render, Railway, Neon, Supabase) emit postgres:// or postgresql://
        if v.startswith("postgres://"):
            return "postgresql+psycopg://" + v[len("postgres://") :]
        if v.startswith("postgresql://"):
            return "postgresql+psycopg://" + v[len("postgresql://") :]
        return v

    def resolved_encryption_key(self) -> bytes:
        """Return 32-byte AES-256 key. Refuses ephemeral key in production."""
        if self.template_encryption_key:
            try:
                raw = base64.b64decode(self.template_encryption_key, validate=True)
            except Exception as exc:
                raise ValueError("TEMPLATE_ENCRYPTION_KEY must be valid base64") from exc
            if len(raw) != 32:
                raise ValueError("TEMPLATE_ENCRYPTION_KEY must decode to exactly 32 bytes")
            return raw
        if self.app_env == "production":
            raise RuntimeError("TEMPLATE_ENCRYPTION_KEY is required in production")
        # Deterministic dev fallback derived solely for local runs when unset.
        return secrets.token_bytes(32)


# Ephemeral key holder for non-production runs without an explicit env var.
_DEV_FALLBACK_KEY: bytes | None = None


def get_template_encryption_key(settings: Settings | None = None) -> bytes:
    global _DEV_FALLBACK_KEY
    cfg = settings or get_settings()
    if cfg.template_encryption_key:
        return cfg.resolved_encryption_key()
    if cfg.app_env == "production":
        raise RuntimeError("TEMPLATE_ENCRYPTION_KEY is required in production")
    if _DEV_FALLBACK_KEY is None:
        _DEV_FALLBACK_KEY = secrets.token_bytes(32)
    return _DEV_FALLBACK_KEY


@lru_cache
def get_settings() -> Settings:
    return Settings()
