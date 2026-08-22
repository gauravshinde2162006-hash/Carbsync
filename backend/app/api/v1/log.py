"""Authenticated quick-log endpoint — POST /api/v1/log

Replaces the three-call P0 frontend pattern (carb → risk → recommendation)
with a single authenticated, persisted call.

P0 endpoints remain available and unchanged for direct/test use.

Pipeline:
  1. Verify Firebase ID token → get uid
  2. Optional: run Carb Engine on meal_text
  3. Run Risk Engine
  4. Run Recommendation Engine
  5. Persist to Firestore (graceful failure → 207 + warning)
  6. Return full clinical result immediately

Idempotency: client_event_id (UUID from frontend) is the Firestore document ID.
Writing the same client_event_id twice silently overwrites with identical data.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone

from fastapi import APIRouter, BackgroundTasks, Depends, status

from app.dependencies import (
    get_carb_engine,
    get_current_user,
    get_firestore_service,
    get_recommendation_engine,
    get_risk_engine,
)
from app.schemas.auth import AuthenticatedUser
from app.schemas.log import QuickLogRequest, QuickLogResponse
from app.schemas.recommendation import RecommendationRequest
from app.schemas.risk import RiskAssessRequest

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post(
    "/log",
    response_model=QuickLogResponse,
    status_code=status.HTTP_200_OK,
    summary="Authenticated quick log — full pipeline + Firestore persistence",
    description=(
        "Runs the Carb → Risk → Recommendation pipeline for an authenticated user "
        "and persists the result to Firestore. "
        "Returns the clinical result immediately; persistence happens synchronously "
        "but failures produce a 200 with persistence_warning rather than an error, "
        "ensuring the user always receives their risk assessment."
        "\n\nAll outputs are advisory. Nothing in this endpoint constitutes "
        "medical advice or automated insulin dosing."
    ),
)
async def quick_log(
    request: QuickLogRequest,
    background_tasks: BackgroundTasks,
    user: AuthenticatedUser = Depends(get_current_user),
    carb_engine=Depends(get_carb_engine),
    risk_engine=Depends(get_risk_engine),
    recommendation_engine=Depends(get_recommendation_engine),
    firestore=Depends(get_firestore_service),
) -> QuickLogResponse:

    now = datetime.now(tz=timezone.utc)
    logged_at = request.logged_at or now

    # ── Step 1: Optional Carb Engine ──────────────────────────────────────────
    carb_result = None
    carb_meal_logs = list(request.meal_logs)

    if request.meal_text:
        try:
            carb_result = carb_engine.decompose(meal_text=request.meal_text)
            # Inject into meal_logs for the risk engine if not already present
            if carb_result.total_carbs_g and not any(
                ml.meal_text == request.meal_text for ml in carb_meal_logs
            ):
                from app.schemas.meal import MealLogEntry
                carb_meal_logs.append(MealLogEntry(
                    meal_text=request.meal_text,
                    total_carbs_g=carb_result.total_carbs_g,
                    timestamp=logged_at,
                ))
        except Exception:
            logger.exception("Carb engine failed for user=%s — proceeding without meal data", user.uid)

    # ── Step 2: Risk Engine ───────────────────────────────────────────────────
    risk_request = RiskAssessRequest(
        glucose=request.glucose,
        insulin_logs=request.insulin_logs,
        meal_logs=carb_meal_logs,
        activity_logs=request.activity_logs,
    )
    risk_result = risk_engine.assess(risk_request)

    # ── Step 3: Recommendation Engine ────────────────────────────────────────
    rec = recommendation_engine.generate(
        RecommendationRequest(
            risk_assessment=risk_result,
            carb_result=carb_result,
        )
    )

    # ── Step 4: Firestore persistence ────────────────────────────────────────
    persisted = False
    persistence_warning = None

    if firestore is not None:
        log_data = {
            "logged_at": logged_at.isoformat(),
            "glucose_value": request.glucose.value_mg_dl,
            "glucose_trend": request.glucose.trend.value if request.glucose.trend else None,
            "risk_level": risk_result.risk_level.value,
            "risk_probability": risk_result.risk_probability if hasattr(risk_result, 'risk_probability') else risk_result.probability,
            "meal_text": request.meal_text,
            "total_carbs_g": carb_result.total_carbs_g if carb_result else None,
            "recommendation_summary": rec.primary_action[:200] if rec.primary_action else None,
            "has_outcome": False,
        }
        try:
            persisted = firestore.save_risk_log(
                uid=user.uid,
                client_event_id=request.client_event_id,
                risk_log_data=log_data,
            )
        except Exception:
            logger.exception("Firestore write failed for user=%s event=%s", user.uid, request.client_event_id)

        if not persisted:
            persistence_warning = (
                "Your risk assessment was completed successfully, but we were unable "
                "to save this entry to your history. Please check your connection."
            )

    logger.info(
        "QuickLog: uid=%s event=%s risk=%s prob=%.2f persisted=%s",
        user.uid,
        request.client_event_id,
        risk_result.risk_level.value,
        risk_result.probability,
        persisted,
    )

    return QuickLogResponse(
        log_id=request.client_event_id,
        carb_result=carb_result,
        risk_assessment=risk_result,
        recommendation=rec,
        persisted=persisted,
        persistence_warning=persistence_warning,
    )
