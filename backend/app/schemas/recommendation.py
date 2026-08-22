from __future__ import annotations

from pydantic import BaseModel, Field

from app.schemas.risk import RiskAssessResponse, RiskLevel
from app.schemas.carb import CarbDecomposeResponse


class RecommendationRequest(BaseModel):
    risk_assessment: RiskAssessResponse
    carb_result: CarbDecomposeResponse | None = Field(
        default=None,
        description="Optional carb decomposition result. Used to provide meal-specific context.",
    )


class RecommendationResponse(BaseModel):
    risk_level: RiskLevel
    primary_action: str = Field(
        description="Main recommended action. Always advisory — never an insulin dose instruction.",
    )
    reason: str = Field(
        description="Explanation of why this recommendation was generated.",
    )
    monitoring_instruction: str = Field(
        description="When and how to recheck glucose.",
    )
    suggested_carbs_advisory_g: float | None = Field(
        default=None,
        description=(
            "General educational reference amount of fast-acting carbohydrate (grams). "
            "Based on the widely referenced 15-15 rule. NOT a personalized prescription — "
            "always follow your clinician's specific instructions."
        ),
    )
    reference_guideline: str | None = Field(
        default=None,
        description="Name of the reference guideline (educational context only).",
    )
    disclaimer: str = Field(
        default=(
            "Carb Sync provides decision support only. This output is not medical advice "
            "and must not replace guidance from your healthcare provider or diabetes care team."
        )
    )
