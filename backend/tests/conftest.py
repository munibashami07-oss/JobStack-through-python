"""Shared pytest fixtures for backend tests."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client():
    """FastAPI test client for the entire application."""
    from backend.app.main import app
    return TestClient(app)
