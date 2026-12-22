"""Tests for src/config.py (Task 1)."""
import os

import pytest


def test_settings_loads_without_env_file(monkeypatch, tmp_path):
    """Settings must work with no .env file and no environment variables set."""
    # Ensure the module is re-imported cleanly with a fresh env
    import importlib
    monkeypatch.chdir(tmp_path)  # no .env here
    # Remove any stray values
    for key in ("ARBEITNOW_URL", "REMOTIVE_URL", "MAX_PAGES", "REQUEST_TIMEOUT", "API_KEY"):
        monkeypatch.delenv(key, raising=False)

    import src.config as cfg_mod
    importlib.reload(cfg_mod)
    s = cfg_mod.Settings()

    assert "arbeitnow.com" in str(s.arbeitnow_url)
    assert "remotive.com" in str(s.remotive_url)
    assert s.max_pages == 10
    assert s.request_timeout == 30
    assert s.api_key is None


def test_settings_respects_env_override(monkeypatch):
    """Environment variables must override the defaults."""
    import importlib
    monkeypatch.setenv("MAX_PAGES", "5")
    monkeypatch.setenv("REQUEST_TIMEOUT", "60")

    import src.config as cfg_mod
    importlib.reload(cfg_mod)
    s = cfg_mod.Settings()

    assert s.max_pages == 5
    assert s.request_timeout == 60


def test_api_key_is_secretstr(monkeypatch):
    """API key must be SecretStr — it must not appear in repr or str."""
    import importlib
    monkeypatch.setenv("API_KEY", "my-super-secret")

    import src.config as cfg_mod
    importlib.reload(cfg_mod)
    s = cfg_mod.Settings()

    assert s.api_key is not None
    # SecretStr repr must NOT contain the actual value
    assert "my-super-secret" not in repr(s)
    assert "my-super-secret" not in str(s)
    # But get_secret_value() must return it
    assert s.api_key.get_secret_value() == "my-super-secret"


def test_api_key_absent_means_none(monkeypatch):
    """When API_KEY is not set, api_key must be None."""
    import importlib
    monkeypatch.delenv("API_KEY", raising=False)

    import src.config as cfg_mod
    importlib.reload(cfg_mod)
    s = cfg_mod.Settings()

    assert s.api_key is None


def test_fetchers_import_without_error():
    """fetch_arbeitnow and fetch_remotive must import cleanly (settings available)."""
    import src.ingestion.fetch_arbeitnow  # noqa: F401
    import src.ingestion.fetch_remotive   # noqa: F401
