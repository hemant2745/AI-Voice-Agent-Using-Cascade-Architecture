from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from cryptography.fernet import Fernet
from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic_settings.sources import ENV_FILE_SENTINEL

BACKEND_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT_DIR = BACKEND_DIR.parent


def resolve_backend_env_file() -> Path:
    """Resolve optional `CV_BACKEND_ENV_FILE` (defaults strictly to `backend/.env`).

    Fails closed when `CV_BACKEND_ENV_FILE` is explicitly set to a missing path or
    non-file (such as a directory), never silently falling back to `backend/.env`.
    """
    raw = (os.environ.get("CV_BACKEND_ENV_FILE") or "").strip()
    if not raw:
        return BACKEND_DIR / ".env"
    candidate = Path(raw)
    resolved = candidate if candidate.is_absolute() else (BACKEND_DIR / candidate)
    if not resolved.exists() or not resolved.is_file():
        raise FileNotFoundError(
            f"Configured CV_BACKEND_ENV_FILE does not exist or is not a file: '{resolved}'."
        )
    return resolved


class BackendSettings(BaseSettings):
    """Isolated settings for the Phase 3 FastAPI backend (`backend/.env` or `CV_BACKEND_ENV_FILE`)."""

    model_config = SettingsConfigDict(
        env_file=str(BACKEND_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    def __init__(self, _env_file: Any = ENV_FILE_SENTINEL, **values: Any) -> None:
        resolved_env_file = (
            resolve_backend_env_file() if _env_file is ENV_FILE_SENTINEL else _env_file
        )
        super().__init__(_env_file=resolved_env_file, **values)

    app_name: str = "College Vidya AI Voice Calling Platform API"
    app_env: Literal["development", "staging", "production"] = "development"
    log_level: str = "INFO"

    database_url: str = (
        "postgresql+asyncpg://cv_admin:cv_local_dev_password@localhost:5432/cv_voice_platform"
    )
    alembic_database_url: str = (
        "postgresql+psycopg://cv_admin:cv_local_dev_password@localhost:5432/cv_voice_platform"
    )
    redis_url: str = "redis://localhost:6379/0"

    credential_encryption_key: str = ""
    cors_origins: str = "http://localhost:3000,http://127.0.0.1:3000"
    max_upload_bytes: int = Field(default=5 * 1024 * 1024, ge=1024)

    max_concurrent_calls: int = Field(default=2, ge=1, le=20)
    embedded_worker_enabled: bool = True
    claim_ttl_seconds: int = Field(default=300, ge=10)
    stale_in_progress_seconds: float = Field(default=600.0, ge=1.0)
    worker_poll_interval_seconds: float = Field(default=0.25, ge=0.02)
    shutdown_grace_period_seconds: float = Field(default=15.0, ge=0.1)
    db_pool_size: int = Field(default=5, ge=2)
    db_max_overflow: int = Field(default=5, ge=0)
    db_pool_timeout_seconds: float = Field(default=30.0, ge=1.0)

    # Agent Playground (browser-based live voice testing; independent of Vobiz telephony)
    playground_enabled: bool = True
    playground_max_concurrent_sessions: int = Field(default=2, ge=1, le=10)
    playground_max_session_seconds: int = Field(default=600, ge=30, le=3600)
    playground_stream_token_ttl_seconds: int = Field(default=120, ge=15, le=600)
    playground_sample_rate_hz: int = Field(default=16000, ge=8000, le=48000)
    playground_access_token: str = ""

    # Stage 5 Telephony (strictly disabled by default; requires explicit approval & KYC)
    telephony_enabled: bool = False
    vobiz_api_base_url: str = "https://api.vobiz.ai/api/v1"
    vobiz_public_webhook_base_url: str = ""
    vobiz_public_ws_base_url: str = ""
    vobiz_trust_proxy_headers: bool = False
    vobiz_trusted_proxy_ips: str = "127.0.0.1,::1"
    vobiz_webhook_replay_ttl_seconds: int = Field(default=300, ge=30)
    vobiz_stream_token_ttl_seconds: int = Field(default=300, ge=30)
    vobiz_route_ttl_seconds: int = Field(default=3600, ge=60)
    vobiz_ring_timeout_seconds: float = Field(default=45.0, ge=5.0)
    vobiz_allow_v2_signature_fallback: bool = False
    vobiz_require_redis_replay_cache: bool = False
    telephony_multi_worker_routing_required: bool = False
    worker_routing_id: str = "worker-local-1"
    telephony_deployment_region: str = "ap-south-1"

    agents_discovery_dir: Path = REPO_ROOT_DIR / "agents"
    prompts_dir: Path = REPO_ROOT_DIR / "prompts"

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def trusted_proxy_ip_tuple(self) -> tuple[str, ...]:
        return tuple(ip.strip() for ip in self.vobiz_trusted_proxy_ips.split(",") if ip.strip())

    @model_validator(mode="after")
    def _validate_production_required_fields(self) -> "BackendSettings":
        if self.app_env != "production":
            return self

        key = (self.credential_encryption_key or "").strip()
        if not key or key.startswith("REPLACE_WITH_"):
            raise ValueError(
                "Production configuration requires a valid CREDENTIAL_ENCRYPTION_KEY."
            )
        try:
            Fernet(key.encode("utf-8"))
        except Exception as exc:  # noqa: BLE001
            raise ValueError(
                "CREDENTIAL_ENCRYPTION_KEY must be a valid 32-byte url-safe base64 Fernet key in production."
            ) from exc

        for field_name in ("database_url", "alembic_database_url", "redis_url"):
            if field_name not in self.model_fields_set:
                raise ValueError(
                    f"Production configuration requires '{field_name}' to be explicitly configured."
                )
            val = str(getattr(self, field_name) or "").strip()
            if not val or "cv_local_dev_password" in val or "REPLACE_WITH_" in val:
                raise ValueError(
                    f"Production '{field_name}' must not use development passwords or placeholder values."
                )
        return self


def validate_production_runtime_settings(settings: BackendSettings) -> None:
    """Enforce fail-closed runtime guardrails when booting API/worker in production."""
    if settings.app_env != "production":
        return

    for label, url_val in (
        ("DATABASE_URL", settings.database_url),
        ("ALEMBIC_DATABASE_URL", settings.alembic_database_url),
        ("REDIS_URL", settings.redis_url),
    ):
        lowered = (url_val or "").strip().lower()
        if "localhost" in lowered or "127.0.0.1" in lowered:
            raise ValueError(
                f"Production {label} must not point to localhost or 127.0.0.1."
            )

    origins = settings.cors_origin_list
    if not origins:
        raise ValueError("Production CORS_ORIGINS must configure at least one allowed frontend origin.")
    for origin in origins:
        low_origin = origin.lower()
        if origin == "*" or "localhost" in low_origin or "127.0.0.1" in low_origin:
            raise ValueError(
                "Production CORS_ORIGINS must not allow '*' or localhost origins."
            )

    if settings.vobiz_allow_v2_signature_fallback:
        raise ValueError("VOBIZ_ALLOW_V2_SIGNATURE_FALLBACK must remain false in production.")
    if not settings.vobiz_require_redis_replay_cache:
        raise ValueError("VOBIZ_REQUIRE_REDIS_REPLAY_CACHE must be true in production.")

    if settings.telephony_enabled:
        if not settings.vobiz_public_webhook_base_url.strip().startswith("https://"):
            raise ValueError(
                "Production TELEPHONY_ENABLED=true requires https:// VOBIZ_PUBLIC_WEBHOOK_BASE_URL."
            )
        if not settings.vobiz_public_ws_base_url.strip().startswith("wss://"):
            raise ValueError(
                "Production TELEPHONY_ENABLED=true requires wss:// VOBIZ_PUBLIC_WS_BASE_URL."
            )


@lru_cache(maxsize=1)
def get_settings() -> BackendSettings:
    """Return cached settings instance for the backend process."""
    return BackendSettings()
