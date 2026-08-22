"""Tests for Firebase token authentication — get_current_user dependency.

All Firebase SDK calls are mocked. No real Firebase project is required.

Test cases:
  1. Valid token → AuthenticatedUser returned
  2. Invalid token → 401
  3. Expired token (verify_id_token returns None) → 401
  4. Missing Authorization header → 401
  5. Malformed header (no "Bearer") → 401
  6. Firebase not configured (not available) → 503
  7. Demo endpoint (POST /demo/run) → 200 without any token
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.dependencies import get_current_user, get_firestore_service
from app.schemas.auth import AuthenticatedUser


# ── Helpers ───────────────────────────────────────────────────────────────────

VALID_UID = "uid_test_alice_001"
VALID_TOKEN_DECODED = {
    "uid": VALID_UID,
    "email": "alice@example.com",
    "name": "Alice Demo",
    "email_verified": True,
}

VALID_AUTH_HEADER = {"Authorization": "Bearer valid_token_abc"}


def _authed_user_override():
    """FastAPI dependency override returning a pre-verified user."""
    return AuthenticatedUser(
        uid=VALID_UID,
        email="alice@example.com",
        display_name="Alice Demo",
        email_verified=True,
    )


def _no_firestore_override():
    """Firestore override returning None (unconfigured)."""
    return None


# ── Test: valid token flow ────────────────────────────────────────────────────

class TestGetCurrentUser:
    """Unit tests for the get_current_user dependency (no HTTP layer)."""

    @pytest.mark.asyncio
    async def test_valid_token_returns_authenticated_user(self):
        with (
            patch("app.core.firebase.is_firebase_available", return_value=True),
            patch("app.core.firebase.verify_id_token", return_value=VALID_TOKEN_DECODED),
        ):
            user = await get_current_user(authorization="Bearer valid_token")
            assert user.uid == VALID_UID
            assert user.email == "alice@example.com"
            assert user.email_verified is True

    @pytest.mark.asyncio
    async def test_missing_header_raises_401(self):
        from fastapi import HTTPException
        with pytest.raises(HTTPException) as exc_info:
            await get_current_user(authorization=None)
        assert exc_info.value.status_code == 401

    @pytest.mark.asyncio
    async def test_malformed_header_raises_401(self):
        from fastapi import HTTPException
        with pytest.raises(HTTPException) as exc_info:
            await get_current_user(authorization="Token not_bearer_format")
        assert exc_info.value.status_code == 401

    @pytest.mark.asyncio
    async def test_invalid_token_returns_401(self):
        from fastapi import HTTPException
        with (
            patch("app.core.firebase.is_firebase_available", return_value=True),
            patch("app.core.firebase.verify_id_token", return_value=None),
        ):
            with pytest.raises(HTTPException) as exc_info:
                await get_current_user(authorization="Bearer bad_token")
            assert exc_info.value.status_code == 401

    @pytest.mark.asyncio
    async def test_expired_token_returns_401(self):
        """Expired token: verify_id_token returns None (SDK raises internally)."""
        from fastapi import HTTPException
        with (
            patch("app.core.firebase.is_firebase_available", return_value=True),
            patch("app.core.firebase.verify_id_token", return_value=None),
        ):
            with pytest.raises(HTTPException) as exc_info:
                await get_current_user(authorization="Bearer expired_token")
            assert exc_info.value.status_code == 401

    @pytest.mark.asyncio
    async def test_firebase_not_configured_returns_503(self):
        from fastapi import HTTPException
        with patch("app.core.firebase.is_firebase_available", return_value=False):
            with pytest.raises(HTTPException) as exc_info:
                await get_current_user(authorization="Bearer any_token")
            assert exc_info.value.status_code == 503


# ── Test: demo endpoint is public ─────────────────────────────────────────────

class TestDemoEndpointPublic:
    """Demo endpoint must work without any Authorization header."""

    def test_demo_run_no_auth_required(self):
        """POST /api/v1/demo/run must return 200 without a token."""
        with TestClient(app) as client:
            response = client.post("/api/v1/demo/run")
        assert response.status_code == 200
        data = response.json()
        assert "risk_assessment" in data
        assert "carb_decomposition" in data
        assert "recommendation" in data

    def test_demo_run_returns_simulated_flag(self):
        """Demo response must contain the demo_scenario section."""
        with TestClient(app) as client:
            response = client.post("/api/v1/demo/run")
        data = response.json()
        assert "demo_scenario" in data


# ── Test: protected endpoint rejects unauthenticated ─────────────────────────

class TestProtectedEndpointRejectsUnauth:
    """Protected P1 endpoints must return 401/503 without a valid token."""

    def test_history_requires_auth(self):
        with TestClient(app) as client:
            response = client.get("/api/v1/history")
        assert response.status_code in (401, 503)

    def test_log_requires_auth(self):
        with TestClient(app) as client:
            response = client.post("/api/v1/log", json={
                "glucose": {"value_mg_dl": 78, "timestamp": "2026-08-19T10:00:00Z"},
                "client_event_id": "test-event-001",
            })
        assert response.status_code in (401, 503)

    def test_outcomes_requires_auth(self):
        with TestClient(app) as client:
            response = client.post("/api/v1/outcomes", json={
                "client_event_id": "test-outcome-001",
                "risk_log_id": "test-event-001",
            })
        assert response.status_code in (401, 503)


# ── Test: user A cannot access user B data ───────────────────────────────────

class TestAuthorizationIsolation:
    """User A's token must never return user B's history."""

    def test_history_scoped_to_authenticated_uid(self):
        """History endpoint returns user_uid matching the authenticated user."""

        def user_a_override():
            return AuthenticatedUser(uid="uid_user_a", email="a@test.com")

        def no_firestore():
            return None  # Empty history — but uid must match

        with TestClient(app) as client:
            app.dependency_overrides[get_current_user] = user_a_override
            app.dependency_overrides[get_firestore_service] = no_firestore
            try:
                response = client.get("/api/v1/history")
                assert response.status_code == 200
                data = response.json()
                assert data["user_uid"] == "uid_user_a"
                assert data["entries"] == []
            finally:
                app.dependency_overrides.clear()
