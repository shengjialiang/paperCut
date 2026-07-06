from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        protected_namespaces=(),
    )

    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "INFO"

    api_key: str = Field(..., min_length=1)
    model_version: str = "v1.0.0"
    models_dir: str = "/app/models"

    max_upload_mb: int = Field(20, gt=0, le=100)
    min_image_dim: int = Field(200, gt=0)
    rate_limit_per_minute: int = Field(60, gt=0)
    default_conf_threshold: float = Field(0.25, ge=0.0, le=1.0)
    default_iou_threshold: float = Field(0.5, ge=0.0, le=1.0)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
