"""Outcome logging endpoint — POST /api/v1/outcomes

Allows authenticated users to record what happened after a risk alert.
This data feeds the personal response profile (Bayesian calibration).

Clinical safety:
  - UI must use neutral language ("log what happened" — not "self-diagnose")
  - Calibration is ONLY used for risk sensitivity adaptation
  - Output is never described as an insulin dose optimizer
  - Calibration failure does not delete the outcome record

Persistence contract:
  - Outcome is saved first (idempotently via client_event_id)
  - Calibration update happens after — failure = graceful degradation
  - Response always reports both outcome.persisted and calibration_updated separately
"""
from __future__ import annotations

import logging

from fastapi import APIRouter, Depends

from app.dependencies import get_current_user, get_firestore_service
from app.schemas.auth import AuthenticatedUser
from app.schemas.outcome import OutcomeLogRequest, OutcomeLogResponse
from app.services.calibration.service import OutcomeRecord, PersonalCalibrationService

logger = logging.getLogger(__name__)
router = APIRouter()

_calibration_service = PersonalCalibrationService()


@router.post(
    "/outcomes",
    response_model=OutcomeLogResponse,
    summary="Log what happened after a risk alert",
    description=(
        "Records an observed outcome after a hypoglycemia risk event. "
        "Used to update the user's personal response profile (pattern awareness only). "
        "All outputs are advisory. This is not a clinical record and does not "
        "constitute medical advice or automated insulin dosing optimization."
    ),
)
async def log_outcome(
    request: OutcomeLogRequest,
    user: AuthenticatedUser = Depends(get_current_user),
    firestore=Depends(get_firestore_service),
) -> OutcomeLogResponse:

    outcome_persisted = False
    calibration_updated = False
    persistence_warning = None

    outcome_data = {
        "risk_log_id": request.risk_log_id,
        "post_event_glucose_mg_dl": request.post_event_glucose_mg_dl,
        "time_to_recovery_minutes": request.time_to_recovery_minutes,
        "additional_carbs_required": request.additional_carbs_required,
        "recovery_successful": request.recovery_successful,
        "notes": request.notes,
        "logged_at": request.logged_at.isoformat() if request.logged_at else None,
    }

    # ── Step 1: Persist outcome (idempotent) ─────────────────────────────────
    if firestore is not None:
        outcome_persisted = firestore.save_outcome(
            uid=user.uid,
            client_event_id=request.client_event_id,
            outcome_data=outcome_data,
        )
        if not outcome_persisted:
            persistence_warning = (
                "Your outcome was processed but could not be saved to your history. "
                "Your personal response profile was not updated. "
                "Please try again when your connection is stable."
            )
    else:
        persistence_warning = (
            "Firestore is not configured on this server. "
            "Your observation could not be saved."
        )


    # ── Step 2: Calibration update (only if outcome was persisted) ────────────
    # Calibration failure must NOT delete the outcome — they are independent.
    if outcome_persisted and firestore is not None:
        try:
            profile = firestore.get_calibration_profile(uid=user.uid)

            outcome_record = OutcomeRecord(
                recovered_successfully=request.recovery_successful,
                post_glucose_mg_dl=request.post_event_glucose_mg_dl,
                additional_carbs_required=request.additional_carbs_required,
                time_to_recovery_minutes=request.time_to_recovery_minutes,
            )

            updated_profile = _calibration_service.update(profile, outcome_record)
            calibration_updated = firestore.save_calibration_profile(
                uid=user.uid,
                profile=updated_profile,
            )

            # Also mark the original risk log as having an outcome recorded
            if calibration_updated:
                firestore.save_risk_log(
                    uid=user.uid,
                    client_event_id=request.risk_log_id,
                    risk_log_data={"has_outcome": True},
                )

        except Exception:
            logger.exception(
                "Calibration update failed for uid=%s outcome=%s — outcome is still persisted",
                user.uid,
                request.client_event_id,
            )
            calibration_updated = False

    if calibration_updated:
        profile_message = "Personal response profile updated based on your logged observation."
    elif outcome_persisted:
        profile_message = "Observation recorded. Personal response profile could not be updated at this time."
    else:
        profile_message = "Observation could not be saved. Please try again."

    logger.info(
        "Outcome logged: uid=%s outcome_event=%s risk_log=%s persisted=%s calibration=%s",
        user.uid,
        request.client_event_id,
        request.risk_log_id,
        outcome_persisted,
        calibration_updated,
    )

    return OutcomeLogResponse(
        outcome_id=request.client_event_id,
        risk_log_id=request.risk_log_id,
        persisted=outcome_persisted,
        calibration_updated=calibration_updated,
        personal_response_message=profile_message,
        persistence_warning=persistence_warning,
    )
