from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "Car Multi-Agent Platform"
    environment: str = "development"
    api_prefix: str = "/api/v1"
    database_url: str = Field(
        default="postgresql+asyncpg://car:car@localhost:5432/car_agents",
        pattern=r"^postgresql\+asyncpg://",
    )
    minio_endpoint: str = Field(default="localhost:9000", min_length=1)
    minio_access_key: str = Field(default="minioadmin", min_length=1)
    minio_secret_key: str = Field(default="minioadmin", min_length=1)
    minio_secure: bool = False
    data_event_fallback_max: int = Field(default=1000, ge=1, le=100_000)
    media_metadata_ttl_days: int = Field(default=30, ge=1, le=3650)
    minio_raw_bucket: str = Field(default="vehicle-raw", min_length=3, max_length=63)
    minio_redacted_bucket: str = Field(default="vehicle-redacted", min_length=3, max_length=63)
    model_provider: str = "mock"
    model_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    model_name: str = "qwen-plus"
    model_api_key: str | None = None
    safety_model_mode: str = "mock"
    model_timeout_seconds: float = Field(default=40.0, ge=1.0, le=60.0)
    model_connect_timeout_seconds: float = Field(default=3.0, ge=0.5, le=15.0)
    safety_model_timeout_seconds: float = Field(default=40.0, ge=1.0, le=60.0)
    autonomous_planning_enabled: bool = False
    autonomous_preview_budget_seconds: float = Field(default=90.0, ge=10.0, le=180.0)
    cors_origins: str = "http://localhost:3000,http://localhost:3001,http://localhost:5173"

    model_config = SettingsConfigDict(env_file=".env", env_prefix="CAR_", extra="ignore")


@lru_cache
def get_settings() -> Settings:
    return Settings()
