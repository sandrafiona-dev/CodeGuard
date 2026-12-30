
import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    APP_NAME: str = "CodeGuard API"
    APP_VERSION: str = "1.0.0"
    APP_DESCRIPTION: str = (
        "Explainable Software Defect Prediction System"
    )

    ENVIRONMENT: str = os.getenv(
        "ENVIRONMENT", "development"
    )

    API_PREFIX: str = "/api/v1"

    CODEGUARD_REPOSITORY_ROOT: str | None = os.getenv(
        "CODEGUARD_REPOSITORY_ROOT"
    )

    CORS_ORIGINS: tuple = tuple(
        origin.strip()
        for origin in os.getenv(
            "CORS_ORIGINS",
            "http://localhost:5173,http://127.0.0.1:5173"
        ).split(",")
        if origin.strip()
    )


settings = Settings()
