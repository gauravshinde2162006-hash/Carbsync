"""Firestore persistence service for Carb Sync.

Handles all reads and writes to Cloud Firestore on behalf of authenticated users.
Every public method is safe to call even when Firestore is unavailable — it
returns None / empty gracefully and logs the failure.

Collection layout (per-user subcollections):
  users/{uid}/risk_logs/{client_event_id}    ← quick log events
  users/{uid}/outcomes/{client_event_id}     ← outcome entries
  users/{uid}/calibration                    ← single doc, Bayesian profile
  users/{uid}/dashboard_summary              ← single doc, denormalized cache

Security:
  - Document IDs for logs = client_event_id (UUID from frontend)
  - Writing the same client_event_id twice = idempotent set (no duplicate)
  - UID comes only from verified Firebase token, never from request body

IMPORTANT: This service does not validate or filter medical data.
All clinical processing happens in the engine layer before this service
is called.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

from app.schemas.history import HistoryEntry, HistoryResponse
from app.services.calibration.service import CalibrationProfile, OutcomeRecord

logger = logging.getLogger(__name__)

# Firestore top-level collection for all user data
_USERS_COLLECTION = "users"


def _utcnow() -> str:
    return datetime.now(tz=timezone.utc).isoformat()


class FirestoreService:
    """Async-compatible Firestore operations.

    Accepts the google-cloud-firestore client returned by firebase_admin.firestore.client().
    If client is None, all methods return defaults and log a warning.
    """

    def __init__(self, client) -> None:
        self._client = client  # google.cloud.firestore.Client | None

    def _available(self) -> bool:
        return self._client is not None

    def _user_ref(self, uid: str):
        return self._client.collection(_USERS_COLLECTION).document(uid)

    # ── Quick log ────────────────────────────────────────────────────────────

    def save_risk_log(
        self,
        uid: str,
        client_event_id: str,
        risk_log_data: dict[str, Any],
    ) -> bool:
        """Persist a risk log entry idempotently. Returns True on success."""
        if not self._available():
            logger.debug("Firestore unavailable — risk log not persisted for uid=%s", uid)
            return False
        try:
            doc_ref = (
                self._user_ref(uid)
                .collection("risk_logs")
                .document(client_event_id)   # idempotent: same ID = same doc
            )
            # merge=False → full replace (safe since client_event_id is immutable)
            doc_ref.set({
                **risk_log_data,
                "client_event_id": client_event_id,
                "uid": uid,
                "server_timestamp": _utcnow(),
            })
            logger.debug("risk_log saved: uid=%s event_id=%s", uid, client_event_id)
            return True
        except Exception:
            logger.exception("Failed to save risk_log for uid=%s event_id=%s", uid, client_event_id)
            return False

    # ── Outcomes ─────────────────────────────────────────────────────────────

    def save_outcome(
        self,
        uid: str,
        client_event_id: str,
        outcome_data: dict[str, Any],
    ) -> bool:
        """Persist an outcome entry idempotently. Returns True on success."""
        if not self._available():
            logger.debug("Firestore unavailable — outcome not persisted for uid=%s", uid)
            return False
        try:
            doc_ref = (
                self._user_ref(uid)
                .collection("outcomes")
                .document(client_event_id)
            )
            doc_ref.set({
                **outcome_data,
                "client_event_id": client_event_id,
                "uid": uid,
                "server_timestamp": _utcnow(),
            })
            logger.debug("outcome saved: uid=%s event_id=%s", uid, client_event_id)
            return True
        except Exception:
            logger.exception("Failed to save outcome for uid=%s event_id=%s", uid, client_event_id)
            return False

    # ── Calibration ──────────────────────────────────────────────────────────

    def get_calibration_profile(self, uid: str) -> CalibrationProfile:
        """Return the user's calibration profile, or a default profile if absent/unavailable."""
        from app.services.calibration.service import PersonalCalibrationService
        default = PersonalCalibrationService.default_profile(uid)
        if not self._available():
            return default
        try:
            doc_ref = self._user_ref(uid).collection("calibration").document("profile")
            doc = doc_ref.get()
            if not doc.exists:
                return default
            data = doc.to_dict()
            return CalibrationProfile(
                user_id=uid,
                alpha=data.get("alpha", default.alpha),
                beta=data.get("beta", default.beta),
                n_observations=data.get("n_observations", 0),
                confidence=data.get("confidence", default.confidence),
                insulin_regimen=data.get("insulin_regimen", "UNKNOWN"),
            )
        except Exception:
            logger.exception("Failed to get calibration profile for uid=%s", uid)
            return default

    def save_calibration_profile(self, uid: str, profile: CalibrationProfile) -> bool:
        """Upsert the user's calibration profile. Returns True on success."""
        if not self._available():
            return False
        try:
            doc_ref = self._user_ref(uid).collection("calibration").document("profile")
            doc_ref.set({
                "uid": uid,
                "alpha": profile.alpha,
                "beta": profile.beta,
                "n_observations": profile.n_observations,
                "confidence": profile.confidence,
                "posterior_mean": profile.posterior_mean,
                "correction_factor": profile.correction_factor,
                "insulin_regimen": profile.insulin_regimen,
                "server_timestamp": _utcnow(),
            })
            return True
        except Exception:
            logger.exception("Failed to save calibration profile for uid=%s", uid)
            return False

    # ── History ──────────────────────────────────────────────────────────────

    def get_history(self, uid: str, limit: int = 20) -> HistoryResponse:
        """Return the most recent risk_log entries for this user.

        Returns an empty HistoryResponse if Firestore is unavailable.
        """
        if not self._available():
            return HistoryResponse(entries=[], total_count=0, user_uid=uid)
        try:
            query = (
                self._user_ref(uid)
                .collection("risk_logs")
                .order_by("server_timestamp", direction="DESCENDING")
                .limit(limit)
            )
            docs = query.stream()
            entries = []
            for doc in docs:
                data = doc.to_dict()
                # Parse timestamp
                ts_raw = data.get("logged_at") or data.get("server_timestamp")
                try:
                    ts = datetime.fromisoformat(ts_raw) if isinstance(ts_raw, str) else datetime.now(tz=timezone.utc)
                except (ValueError, TypeError):
                    ts = datetime.now(tz=timezone.utc)

                entries.append(HistoryEntry(
                    log_id=doc.id,
                    timestamp=ts,
                    glucose_mg_dl=data.get("glucose_value"),
                    glucose_trend=data.get("glucose_trend"),
                    risk_level=data.get("risk_level"),
                    risk_probability=data.get("risk_probability"),
                    meal_text=data.get("meal_text"),
                    total_carbs_g=data.get("total_carbs_g"),
                    recommendation_summary=data.get("recommendation_summary"),
                    has_outcome=data.get("has_outcome", False),
                ))

            return HistoryResponse(
                entries=entries,
                total_count=len(entries),
                user_uid=uid,
            )
        except Exception:
            logger.exception("Failed to get history for uid=%s", uid)
            return HistoryResponse(entries=[], total_count=0, user_uid=uid)

    # ── Dashboard summary (denormalized cache) ────────────────────────────────

    def update_dashboard_summary(self, uid: str, summary_data: dict[str, Any]) -> bool:
        """Upsert the dashboard summary document (used for fast initial load)."""
        if not self._available():
            return False
        try:
            doc_ref = self._user_ref(uid).collection("dashboard_summary").document("latest")
            doc_ref.set({**summary_data, "uid": uid, "server_timestamp": _utcnow()}, merge=True)
            return True
        except Exception:
            logger.exception("Failed to update dashboard_summary for uid=%s", uid)
            return False
