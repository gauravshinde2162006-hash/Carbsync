"""Tests for Firestore persistence layer and outcome/calibration flow.

All Firestore SDK interactions are mocked — no real Firebase project needed.

Tests:
  1. save_risk_log returns True on success
  2. save_risk_log returns False (gracefully) on Firestore exception
  3. Duplicate client_event_id → service calls set() (idempotent in Firestore)
  4. get_history returns HistoryResponse with correct entries
  5. Outcome save + calibration update flow
  6. Calibration failure does not delete already-persisted outcome
  7. POST /api/v1/outcomes returns calibration_updated=True on happy path
  8. POST /api/v1/outcomes persisted=False when Firestore unavailable
  9. POST /api/v1/outcomes calibration_updated=False but outcome still saved when calibration throws
 10. GET /api/v1/history returns only authenticated user's data
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch, call

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.dependencies import get_current_user, get_firestore_service
from app.schemas.auth import AuthenticatedUser
from app.schemas.history import HistoryEntry, HistoryResponse
from app.services.calibration.service import (
    CalibrationProfile,
    OutcomeRecord,
    PersonalCalibrationService,
)
from app.services.firestore.client import FirestoreService


# ── Helpers ───────────────────────────────────────────────────────────────────

TEST_UID = "uid_persistence_test"


def _user_override(uid: str = TEST_UID):
    def _inner():
        return AuthenticatedUser(uid=uid, email=f"{uid}@test.com")
    return _inner


def _make_firestore_client(raises: bool = False):
    """Return a mock google-cloud-firestore client."""
    client = MagicMock()
    doc_ref = MagicMock()
    if raises:
        doc_ref.set.side_effect = Exception("Firestore unavailable")
        doc_ref.get.side_effect = Exception("Firestore unavailable")
    client.collection.return_value.document.return_value = doc_ref
    client.collection.return_value.document.return_value.collection.return_value.document.return_value = doc_ref
    return client, doc_ref


# ── FirestoreService unit tests ───────────────────────────────────────────────

class TestFirestoreService:

    def test_save_risk_log_returns_true_on_success(self):
        client, doc_ref = _make_firestore_client(raises=False)
        service = FirestoreService(client)
        result = service.save_risk_log(
            uid=TEST_UID,
            client_event_id="evt-001",
            risk_log_data={"risk_level": "HIGH"},
        )
        assert result is True
        doc_ref.set.assert_called_once()

    def test_save_risk_log_returns_false_on_exception(self):
        client, doc_ref = _make_firestore_client(raises=True)
        service = FirestoreService(client)
        result = service.save_risk_log(
            uid=TEST_UID,
            client_event_id="evt-002",
            risk_log_data={"risk_level": "HIGH"},
        )
        assert result is False

    def test_duplicate_event_id_calls_set_not_add(self):
        """Idempotency: same client_event_id uses .set() not .add() — Firestore doc ID = event_id."""
        client, doc_ref = _make_firestore_client(raises=False)
        service = FirestoreService(client)
        service.save_risk_log(TEST_UID, "evt-dup", {"risk_level": "LOW"})
        service.save_risk_log(TEST_UID, "evt-dup", {"risk_level": "LOW"})
        # set() called twice — both on the same document reference (same event_id)
        assert doc_ref.set.call_count == 2
        # add() must never be called (add() auto-generates IDs — not idempotent)
        assert not hasattr(doc_ref, 'add') or not doc_ref.add.called

    def test_unavailable_client_returns_false(self):
        service = FirestoreService(None)  # None client
        result = service.save_risk_log(TEST_UID, "evt-003", {})
        assert result is False

    def test_get_history_returns_empty_when_client_none(self):
        service = FirestoreService(None)
        result = service.get_history(uid=TEST_UID, limit=10)
        assert result.entries == []
        assert result.total_count == 0
        assert result.user_uid == TEST_UID

    def test_get_calibration_profile_returns_default_when_client_none(self):
        service = FirestoreService(None)
        profile = service.get_calibration_profile(uid=TEST_UID)
        assert profile.user_id == TEST_UID
        assert profile.alpha == 3.0  # default prior
        assert profile.beta == 3.0

    def test_save_calibration_profile_returns_false_when_client_none(self):
        service = FirestoreService(None)
        profile = CalibrationProfile(user_id=TEST_UID)
        result = service.save_calibration_profile(uid=TEST_UID, profile=profile)
        assert result is False

    def test_save_outcome_returns_true_on_success(self):
        client, doc_ref = _make_firestore_client(raises=False)
        service = FirestoreService(client)
        result = service.save_outcome(TEST_UID, "outcome-001", {"recovery_successful": True})
        assert result is True

    def test_save_outcome_returns_false_on_exception(self):
        client, doc_ref = _make_firestore_client(raises=True)
        service = FirestoreService(client)
        result = service.save_outcome(TEST_UID, "outcome-002", {"recovery_successful": True})
        assert result is False


# ── CalibrationService unit tests ─────────────────────────────────────────────

class TestCalibrationService:

    def test_positive_outcome_increases_alpha(self):
        svc = PersonalCalibrationService()
        profile = CalibrationProfile(user_id="u1")
        initial_alpha = profile.alpha
        outcome = OutcomeRecord(recovered_successfully=True, additional_carbs_required=False)
        updated = svc.update(profile, outcome)
        assert updated.alpha == initial_alpha + 1.0

    def test_negative_outcome_increases_beta(self):
        svc = PersonalCalibrationService()
        profile = CalibrationProfile(user_id="u1")
        initial_beta = profile.beta
        outcome = OutcomeRecord(recovered_successfully=False)
        updated = svc.update(profile, outcome)
        assert updated.beta == initial_beta + 1.0

    def test_n_observations_increments(self):
        svc = PersonalCalibrationService()
        profile = CalibrationProfile(user_id="u1")
        outcome = OutcomeRecord(recovered_successfully=True)
        updated = svc.update(profile, outcome)
        assert updated.n_observations == 1

    def test_calibration_exception_does_not_raise(self):
        """Calibration failure must be swallowed — profile returned unchanged."""
        svc = PersonalCalibrationService()
        profile = CalibrationProfile(user_id="u1")
        # Corrupt the profile to force an exception inside update()
        profile.alpha = "not_a_number"  # type: ignore
        outcome = OutcomeRecord(recovered_successfully=True)
        # Must not raise
        result = svc.update(profile, outcome)
        assert result is profile  # same object returned


# ── POST /api/v1/outcomes endpoint tests ─────────────────────────────────────

class TestOutcomesEndpoint:

    OUTCOME_BODY = {
        "client_event_id": str(uuid.uuid4()),
        "risk_log_id": str(uuid.uuid4()),
        "post_event_glucose_mg_dl": 95.0,
        "time_to_recovery_minutes": 20.0,
        "additional_carbs_required": False,
        "recovery_successful": True,
    }

    def _post_outcome(self, body: dict, uid: str = TEST_UID, firestore_mock=None):
        with TestClient(app) as client:
            app.dependency_overrides[get_current_user] = _user_override(uid)
            app.dependency_overrides[get_firestore_service] = lambda: firestore_mock
            try:
                return client.post("/api/v1/outcomes", json=body)
            finally:
                app.dependency_overrides.clear()

    def test_happy_path_returns_200(self):
        mock_fs = MagicMock()
        mock_fs.save_outcome.return_value = True
        mock_fs.get_calibration_profile.return_value = CalibrationProfile(user_id=TEST_UID)
        mock_fs.save_calibration_profile.return_value = True
        mock_fs.save_risk_log.return_value = True
        response = self._post_outcome(self.OUTCOME_BODY, firestore_mock=mock_fs)
        assert response.status_code == 200

    def test_happy_path_calibration_updated_true(self):
        mock_fs = MagicMock()
        mock_fs.save_outcome.return_value = True
        mock_fs.get_calibration_profile.return_value = CalibrationProfile(user_id=TEST_UID)
        mock_fs.save_calibration_profile.return_value = True
        mock_fs.save_risk_log.return_value = True
        response = self._post_outcome(self.OUTCOME_BODY, firestore_mock=mock_fs)
        data = response.json()
        assert data["calibration_updated"] is True
        assert data["persisted"] is True

    def test_firestore_save_outcome_fails_calibration_not_run(self):
        """If outcome save fails, calibration must NOT be attempted."""
        mock_fs = MagicMock()
        mock_fs.save_outcome.return_value = False
        response = self._post_outcome(self.OUTCOME_BODY, firestore_mock=mock_fs)
        assert response.status_code == 200
        data = response.json()
        assert data["persisted"] is False
        assert data["calibration_updated"] is False
        mock_fs.get_calibration_profile.assert_not_called()

    def test_calibration_exception_outcome_still_persisted(self):
        """Calibration crash must not affect outcome persistence status."""
        mock_fs = MagicMock()
        mock_fs.save_outcome.return_value = True
        mock_fs.get_calibration_profile.side_effect = Exception("Calibration exploded")
        mock_fs.save_risk_log.return_value = True
        response = self._post_outcome(self.OUTCOME_BODY, firestore_mock=mock_fs)
        assert response.status_code == 200
        data = response.json()
        assert data["persisted"] is True
        assert data["calibration_updated"] is False

    def test_no_firestore_returns_200_with_warning(self):
        response = self._post_outcome(self.OUTCOME_BODY, firestore_mock=None)
        assert response.status_code == 200
        data = response.json()
        assert data["persisted"] is False
        assert data["persistence_warning"] is not None

    def test_disclaimer_present_in_response(self):
        mock_fs = MagicMock()
        mock_fs.save_outcome.return_value = True
        mock_fs.get_calibration_profile.return_value = CalibrationProfile(user_id=TEST_UID)
        mock_fs.save_calibration_profile.return_value = True
        mock_fs.save_risk_log.return_value = True
        response = self._post_outcome(self.OUTCOME_BODY, firestore_mock=mock_fs)
        data = response.json()
        assert "disclaimer" in data
        # Safety: disclaimer must not mention insulin dose
        assert "insulin dose" not in data["disclaimer"].lower()
        assert "inject" not in data["disclaimer"].lower()


# ── GET /api/v1/history endpoint tests ───────────────────────────────────────

class TestHistoryEndpoint:

    def _get_history(self, uid: str = TEST_UID, firestore_mock=None):
        with TestClient(app) as client:
            app.dependency_overrides[get_current_user] = _user_override(uid)
            app.dependency_overrides[get_firestore_service] = lambda: firestore_mock
            try:
                return client.get("/api/v1/history")
            finally:
                app.dependency_overrides.clear()

    def test_empty_history_returns_200(self):
        mock_fs = MagicMock()
        mock_fs.get_history.return_value = HistoryResponse(entries=[], total_count=0, user_uid=TEST_UID)
        response = self._get_history(firestore_mock=mock_fs)
        assert response.status_code == 200

    def test_history_uid_matches_authenticated_user(self):
        """History user_uid must match the authenticated uid, not any URL param."""
        mock_fs = MagicMock()
        mock_fs.get_history.return_value = HistoryResponse(entries=[], total_count=0, user_uid=TEST_UID)
        response = self._get_history(uid=TEST_UID, firestore_mock=mock_fs)
        data = response.json()
        assert data["user_uid"] == TEST_UID

    def test_history_firestore_called_with_authenticated_uid(self):
        mock_fs = MagicMock()
        mock_fs.get_history.return_value = HistoryResponse(entries=[], total_count=0, user_uid=TEST_UID)
        self._get_history(uid=TEST_UID, firestore_mock=mock_fs)
        call_kwargs = mock_fs.get_history.call_args
        # uid must be the authenticated user's uid
        uid_used = call_kwargs.kwargs.get("uid") or call_kwargs.args[0]
        assert uid_used == TEST_UID

    def test_no_firestore_returns_empty_history(self):
        response = self._get_history(firestore_mock=None)
        assert response.status_code == 200
        data = response.json()
        assert data["entries"] == []

    def test_history_entries_structure(self):
        now = datetime.now(tz=timezone.utc)
        mock_entry = HistoryEntry(
            log_id="log-abc",
            timestamp=now,
            glucose_mg_dl=78.0,
            risk_level="HIGH",
            meal_text="Rajma Chawal",
        )
        mock_fs = MagicMock()
        mock_fs.get_history.return_value = HistoryResponse(
            entries=[mock_entry], total_count=1, user_uid=TEST_UID
        )
        response = self._get_history(firestore_mock=mock_fs)
        data = response.json()
        assert len(data["entries"]) == 1
        assert data["entries"][0]["log_id"] == "log-abc"
        assert data["entries"][0]["glucose_mg_dl"] == 78.0
