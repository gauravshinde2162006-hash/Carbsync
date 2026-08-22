"""Demo endpoints — only available when DEMO_MODE=true.

These endpoints serve the deterministic live-demo scenario for Innovate4Impact 2026.
They are completely separated from production logic and should be disabled in any
real deployment by setting DEMO_MODE=false.

Demo flow:
  GET /api/v1/demo/scenario  → return seeded inputs as JSON
  POST /api/v1/demo/run      → run full pipeline and return all outputs in one response
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException

from app.core.config import settings
from app.dependencies import get_carb_engine, get_recommendation_engine, get_risk_engine
from app.schemas.activity import ActivityIntensity, ActivityLog, ActivityType
from app.schemas.carb import CarbDecomposeResponse, MealDecomposeRequest
from app.schemas.glucose import GlucoseReading, GlucoseTrend
from app.schemas.insulin import InsulinLog, InsulinType
from app.schemas.meal import MealLogEntry
from app.schemas.recommendation import RecommendationRequest, RecommendationResponse
from app.schemas.risk import RiskAssessRequest, RiskAssessResponse
from app.services.carb_engine.engine import CarbEngine
from app.services.recommendation_engine.engine import RecommendationEngine
from app.services.risk_engine.engine import RiskEngine

logger = logging.getLogger(__name__)
router = APIRouter()

_DEMO_SCENARIO_PATH = Path(settings.demo_scenario_path)


def _require_demo_mode() -> None:
    if not settings.demo_mode:
        raise HTTPException(
            status_code=404,
            detail="Demo endpoints are disabled. Set DEMO_MODE=true to enable.",
        )


def _build_demo_request() -> tuple[RiskAssessRequest, MealDecomposeRequest]:
    """Build API request objects for the demo scenario.

    Timestamps are computed relative to now() so the scenario always represents
    the same clinical state regardless of when the demo is run.
    """
    now = datetime.now(tz=timezone.utc)

    glucose = GlucoseReading(
        value_mg_dl=78.0,
        timestamp=now,
        rate_of_change=-1.8,
        trend=GlucoseTrend.FALLING,
    )

    insulin_log = InsulinLog(
        insulin_type=InsulinType.REGULAR,
        dose_units=4.0,
        timestamp=now - timedelta(minutes=45),
    )

    meal_log = MealLogEntry(
        meal_text="Rajma Chawal",
        total_carbs_g=66.0,
        timestamp=now - timedelta(minutes=60),
    )

    activity_log = ActivityLog(
        activity_type=ActivityType.WALKING,
        duration_minutes=20.0,
        intensity=ActivityIntensity.MODERATE,
        timestamp=now - timedelta(minutes=30),
    )

    risk_request = RiskAssessRequest(
        glucose=glucose,
        insulin_logs=[insulin_log],
        meal_logs=[meal_log],
        activity_logs=[activity_log],
    )

    carb_request = MealDecomposeRequest(meal_text="Rajma Chawal")

    return risk_request, carb_request


# ── Endpoints ──────────────────────────────────────────────────────────────────


@router.get(
    "/scenario",
    summary="Return the seeded demo scenario inputs",
    description="Returns the raw JSON inputs for the live demonstration scenario.",
)
async def get_demo_scenario() -> dict[str, Any]:
    _require_demo_mode()
    try:
        with _DEMO_SCENARIO_PATH.open() as f:
            return json.load(f)
    except FileNotFoundError:
        raise HTTPException(status_code=500, detail="Demo scenario file not found.")


@router.post(
    "/run",
    summary="Run the complete demo pipeline end-to-end",
    description=(
        "Executes the full Carb Sync pipeline — Carb Engine → Risk Engine → "
        "Recommendation Engine — using the seeded demo scenario. "
        "Returns all outputs in a single response for live demonstration."
    ),
)
async def run_demo(
    carb_engine: CarbEngine = Depends(get_carb_engine),
    risk_engine: RiskEngine = Depends(get_risk_engine),
    recommendation_engine: RecommendationEngine = Depends(get_recommendation_engine),
) -> dict[str, Any]:
    _require_demo_mode()

    risk_request, carb_request = _build_demo_request()

    # Step 1: Carb Engine
    carb_result: CarbDecomposeResponse = carb_engine.decompose(
        meal_text=carb_request.meal_text,
    )

    # Step 2: Risk Engine (carb + insulin + activity + glucose all factored in)
    risk_result: RiskAssessResponse = risk_engine.assess(risk_request)

    # Step 3: Recommendation Engine
    recommendation: RecommendationResponse = recommendation_engine.generate(
        RecommendationRequest(
            risk_assessment=risk_result,
            carb_result=carb_result,
        )
    )

    logger.info(
        "Demo run completed: risk=%s probability=%.2f",
        risk_result.risk_level.value,
        risk_result.probability,
    )

    return {
        "demo_scenario": {
            "description": "Classic high-risk T1D scenario for Carb Sync demonstration",
            "inputs": {
                "glucose_mg_dl": 78,
                "trend": "FALLING",
                "rate_of_change_mg_dl_per_min": -1.8,
                "insulin": "Regular 4 units, 45 min ago",
                "meal": "Rajma Chawal, 60 min ago",
                "activity": "Walking 20 min, 30 min ago",
            },
        },
        "carb_decomposition": carb_result.model_dump(),
        "risk_assessment": risk_result.model_dump(),
        "recommendation": recommendation.model_dump(),
    }
