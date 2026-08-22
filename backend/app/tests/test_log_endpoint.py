"""Tests for POST /api/v1/log — authenticated quick log endpoint.

Mocks:
  - get_current_user → returns a pre-verified AuthenticatedUser
  - get_firestore_service → returns a mock FirestoreService
  - P0 engines (carb, risk, recommendation) used from real session fixtures

Tests:
  1. Full pipeline succeeds — returns risk + recommendation
  2. Carb engine runs when meal_text provided
  3. Firestore save is called with correct uid and client_event_id
  4. Duplicate client_event_id → same doc ID (idempotency at service layer)
  5. Firestore failure → 200 with persistence_warning (not 500)
  6. Missing glucose → 422 (Pydantic validation)
  7. Result always includes disclaimer
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch
import uuid

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.dependencies import get_current_user, get_firestore_service
from app.schemas.auth import AuthenticatedUser

DEMO_UID = "uid_test_demo_log"


def _make_auth_override(uid: str = DEMO_UID):
    def _override():
        return AuthenticatedUser(uid=uid, email=f"{uid}@test.com", display_name="Test User")
    return _override


def _make_mock_firestore(save_returns: bool = True):
    """Return a mock FirestoreService where save_risk_log returns save_returns."""
    mock = MagicMock()
    mock.save_risk_log.return_value = save_returns
    mock.get_calibration_profile.return_value = MagicMock(
        alpha=3.0, beta=3.0, n_observations=0,
        posterior_mean=0.5, correction_factor=1.0, insulin_regimen="REGULAR"
    )
    mock.save_calibration_profile.return_value = True
    return mock


VALID_LOG_BODY = {
    "client_event_id": str(uuid.uuid4()),
    "glucose": {
        "value_mg_dl": 78.0,
        "timestamp": "2026-08-19T10:00:00Z",
        "rate_of_change": -1.8,
        "trend": "FALLING",
    },
    "insulin_logs": [
        {"insulin_type": "REGULAR", "dose_units": 4.0, "timestamp": "2026-08-19T09:15:00Z"}
    ],
    "meal_text": "Rajma Chawal",
    "activity_logs": [
        {"activity_type": "WALKING", "duration_minutes": 20.0, "intensity": "MODERATE", "timestamp": "2026-08-19T09:30:00Z"}
    ],
}


class TestQuickLogEndpoint:

    def _post_log(self, body: dict, uid: str = DEMO_UID, firestore_mock=None):
        if firestore_mock is None:
            firestore_mock = _make_mock_firestore(True)
        with TestClient(app) as client:
            app.dependency_overrides[get_current_user] = _make_auth_override(uid)
            app.dependency_overrides[get_firestore_service] = lambda: firestore_mock
            try:
                return client.post("/api/v1/log", json=body)
            finally:
                app.dependency_overrides.clear()

    def test_full_pipeline_returns_200(self):
        response = self._post_log(VALID_LOG_BODY)
        assert response.status_code == 200

    def test_response_contains_risk_assessment(self):
        response = self._post_log(VALID_LOG_BODY)
        data = response.json()
        assert "risk_assessment" in data
        assert data["risk_assessment"]["risk_level"] in ("LOW", "MEDIUM", "HIGH")
        assert "probability" in data["risk_assessment"]

    def test_response_contains_recommendation(self):
        response = self._post_log(VALID_LOG_BODY)
        data = response.json()
        assert "recommendation" in data
        assert "primary_action" in data["recommendation"]
        assert "disclaimer" in data["recommendation"]

    def test_carb_result_present_when_meal_text_provided(self):
        response = self._post_log(VALID_LOG_BODY)
        data = response.json()
        assert data["carb_result"] is not None
        assert data["carb_result"]["total_carbs_g"] is not None
        assert data["carb_result"]["total_carbs_g"] > 0

    def test_carb_result_absent_when_no_meal_text(self):
        body = {**VALID_LOG_BODY, "meal_text": None}
        response = self._post_log(body)
        data = response.json()
        assert data["carb_result"] is None

    def test_firestore_called_with_correct_uid(self):
        mock_fs = _make_mock_firestore(True)
        response = self._post_log(VALID_LOG_BODY, uid=DEMO_UID, firestore_mock=mock_fs)
        assert response.status_code == 200
        # Verify save_risk_log was called with the correct uid
        call_args = mock_fs.save_risk_log.call_args
        assert call_args is not None
        assert call_args.kwargs.get("uid") == DEMO_UID or call_args.args[0] == DEMO_UID

    def test_firestore_called_with_client_event_id(self):
        event_id = str(uuid.uuid4())
        body = {**VALID_LOG_BODY, "client_event_id": event_id}
        mock_fs = _make_mock_firestore(True)
        response = self._post_log(body, firestore_mock=mock_fs)
        assert response.status_code == 200
        data = response.json()
        assert data["log_id"] == event_id

    def test_duplicate_event_id_idempotent(self):
        """Submitting the same client_event_id twice returns 200 both times."""
        event_id = str(uuid.uuid4())
        body = {**VALID_LOG_BODY, "client_event_id": event_id}
        mock_fs = _make_mock_firestore(True)
        r1 = self._post_log(body, firestore_mock=mock_fs)
        r2 = self._post_log(body, firestore_mock=mock_fs)
        assert r1.status_code == 200
        assert r2.status_code == 200
        # Both return the same log_id
        assert r1.json()["log_id"] == r2.json()["log_id"] == event_id

    def test_firestore_failure_returns_200_with_warning(self):
        """Firestore write failure must not crash the endpoint."""
        mock_fs = _make_mock_firestore(False)  # save returns False
        response = self._post_log(VALID_LOG_BODY, firestore_mock=mock_fs)
        assert response.status_code == 200
        data = response.json()
        assert data["persisted"] is False
        assert data["persistence_warning"] is not None
        # Clinical result still present
        assert "risk_assessment" in data
        assert "recommendation" in data

    def test_missing_glucose_returns_422(self):
        """Glucose is required — missing it must return 422 Unprocessable Entity."""
        bad_body = {k: v for k, v in VALID_LOG_BODY.items() if k != "glucose"}
        response = self._post_log(bad_body)
        assert response.status_code == 422

    def test_demo_scenario_produces_high_risk(self):
        """The standard demo inputs produce HIGH risk."""
        response = self._post_log(VALID_LOG_BODY)
        data = response.json()
        assert data["risk_assessment"]["risk_level"] == "HIGH"

    def test_response_contains_log_id(self):
        event_id = VALID_LOG_BODY["client_event_id"]
        response = self._post_log(VALID_LOG_BODY)
        data = response.json()
        assert data["log_id"] == event_id
