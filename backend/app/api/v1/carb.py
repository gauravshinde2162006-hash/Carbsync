from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from app.dependencies import get_carb_engine
from app.schemas.carb import CarbDecomposeRequest, CarbDecomposeResponse
from app.services.carb_engine.engine import CarbEngine

router = APIRouter()


@router.post(
    "/decompose",
    response_model=CarbDecomposeResponse,
    summary="Decompose an Indian meal into carbohydrate components",
    description=(
        "Accepts a meal name (text), image URL (Phase 2), or manual carb amount. "
        "Returns a structured carb breakdown with confidence and source attribution. "
        "If the meal cannot be identified, a graceful fallback is returned — never an error."
    ),
)
async def decompose_meal(
    request: CarbDecomposeRequest,
    engine: CarbEngine = Depends(get_carb_engine),
) -> CarbDecomposeResponse:
    if (
        request.meal_text is None
        and request.image_url is None
        and request.manual_carbs_g is None
    ):
        raise HTTPException(
            status_code=422,
            detail="Provide at least one of: meal_text, image_url, or manual_carbs_g.",
        )

    # Engine is synchronous; run_in_threadpool not needed until Firestore writes added (P1)
    return engine.decompose(
        meal_text=request.meal_text,
        image_url=request.image_url,
        manual_carbs_g=request.manual_carbs_g,
    )
