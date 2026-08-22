from __future__ import annotations

from fastapi import APIRouter, Depends

from app.dependencies import get_risk_engine
from app.schemas.risk import RiskAssessRequest, RiskAssessResponse
from app.services.risk_engine.engine import RiskEngine

router = APIRouter()


@router.post(
    "/assess",
    response_model=RiskAssessResponse,
    summary="Assess hypoglycemia risk from current glucose, insulin, meal, and activity data",
    description=(
        "Returns an estimated risk level (LOW/MEDIUM/HIGH), contributing reasons, "
        "and a prediction horizon. Combines conservative clinical safety rules with "
        "model-estimated risk probability. All optional fields (insulin_logs, meal_logs, activity_logs) "
        "default to empty — the engine degrades gracefully with fewer inputs."
    ),
)
async def assess_risk(
    request: RiskAssessRequest,
    engine: RiskEngine = Depends(get_risk_engine),
) -> RiskAssessResponse:
    # Synchronous — no blocking I/O in P0. Add run_in_threadpool in P1 (sklearn model).
    return engine.assess(request)
