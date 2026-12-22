"""Application settings loaded from .env (Project 1).

Reads environment variables via pydantic-settings.  All fields have sensible
defaults so the fetchers run without a .env file (the current APIs need no key).
A key is accepted as SecretStr to prevent it appearing in logs or repr output.

Usage:
    from src.config import settings

    r = requests.get(settings.arbeitnow_url, timeout=settings.request_timeout)
"""
from __future__ import annotations

from pydantic import AnyHttpUrl, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for the Project 1 ingestion pipeline.

    All values can be overridden via environment variables or a .env file at
    the repository root.  Variable names are matched case-insensitively.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        # Ignore extra variables in .env (e.g. project-specific keys we don't use)
        extra="ignore",
    )

    # ----- API endpoint URLs -----
    arbeitnow_url: AnyHttpUrl = "https://www.arbeitnow.com/api/job-board-api"  # type: ignore[assignment]
    remotive_url: AnyHttpUrl = "https://remotive.com/api/remote-jobs"  # type: ignore[assignment]

    # ----- Pagination / request limits -----
    max_pages: int = 10          # maximum pages to fetch from paginated APIs
    request_timeout: int = 30    # HTTP timeout in seconds

    # ----- Optional API key (SecretStr so it never appears in logs) -----
    # Leave empty or unset when no key is needed (all current sources are free).
    api_key: SecretStr | None = None


# Module-level singleton — import and use directly.
settings = Settings()
