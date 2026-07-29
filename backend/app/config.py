"""
Centralized application configuration.
All values are read from environment variables.
"""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    APP_NAME: str = "AgriVision AI"
    ENVIRONMENT: str = "development"
    FRONTEND_ORIGIN: str = "http://localhost:5173"

    # Security
    SECRET_KEY: str = "insecure-dev-secret-change-me"
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60
    REFRESH_TOKEN_EXPIRE_DAYS: int = 7

    # Database
    DATABASE_URL: str = "sqlite:///./agrivision.db"

    # ML
    MODEL_PATH: str = str(
        Path(__file__).resolve().parent.parent
        / "model"
        / "plant_disease_model.keras"
    )

    MODEL_INPUT_SIZE: int = 224
    CONFIDENCE_THRESHOLD: float = 0.55


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()