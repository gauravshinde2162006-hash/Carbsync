from __future__ import annotations

from fastapi import APIRouter, Depends

from app.dependencies import get_recommendation_engine
from app.schemas.recommendation import RecommendationRequest, RecommendationResponse
from app.services.recommendation_engine.engine import RecommendationEngine

router = APIRouter()


@router.post(
    "/recommendation",
    response_model=RecommendationResponse,
    summary="Generate a safe, explainable recommendation based on risk assessment",
    description=(
        "Fuses the risk assessment with optional carb context to produce an advisory "
        "recommendation. Output is decision support only — never an insulin dose instruction. "
        "Always includes a disclaimer. Always explains its reasoning."
    ),
)
async def get_recommendation(
    request: RecommendationRequest,
    engine: RecommendationEngine = Depends(get_recommendation_engine),
) -> RecommendationResponse:
    return engine.generate(request)
