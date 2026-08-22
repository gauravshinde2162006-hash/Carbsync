from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field

from app.schemas.glucose import GlucoseReading
from app.schemas.insulin import InsulinLog
from app.schemas.meal import MealLogEntry
from app.schemas.activity import ActivityLog


class RiskLevel(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class RiskAssessRequest(BaseModel):
    glucose: GlucoseReading
    insulin_logs: list[InsulinLog] = Field(
        default_factory=list,
        description="Recent insulin doses, most recent first. Pass as many as available within 24 h.",
    )
    meal_logs: list[MealLogEntry] = Field(
        default_factory=list,
        description="Recent meals. Used to compute carb offset against active insulin.",
    )
    activity_logs: list[ActivityLog] = Field(
        default_factory=list,
        description="Recent physical activity. Contributes to glucose-lowering risk.",
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "glucose": {
                    "value_mg_dl": 78,
                    "timestamp": "2026-08-19T13:00:00+05:30",
                    "rate_of_change": -1.8,
                    "trend": "FALLING",
                },
                "insulin_logs": [
                    {
                        "insulin_type": "REGULAR",
                        "dose_units": 4,
                        "timestamp": "2026-08-19T12:15:00+05:30",
                    }
                ],
                "meal_logs": [
                    {
                        "meal_text": "Rajma Chawal",
                        "total_carbs_g": 66.0,
                        "timestamp": "2026-08-19T12:00:00+05:30",
                    }
                ],
                "activity_logs": [
                    {
                        "activity_type": "WALKING",
                        "duration_minutes": 20,
                        "intensity": "MODERATE",
                        "timestamp": "2026-08-19T12:30:00+05:30",
                    }
                ],
            }
        }
    }


class RiskAssessResponse(BaseModel):
    risk_level: RiskLevel
    prediction_horizon_minutes: int = Field(
        description="Estimated time window within which risk is elevated.",
    )
    probability: float = Field(
        ge=0.0,
        le=1.0,
        description=(
            "Estimated risk probability (0–1). In P0 this is a normalized rule score, "
            "not a calibrated ML probability. Interpret as relative risk, not absolute."
        ),
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Confidence in the assessment based on data completeness.",
    )
    reasons: list[str] = Field(
        description="Human-readable explanations for each contributing risk factor.",
    )
    ml_probability: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Model-estimated risk probability from ML model, if available.",
    )
    model_version: str = Field(
        description="Identifier for the risk model version used.",
    )
    disclaimer: str = Field(
        default=(
            "Carb Sync provides decision support only. This risk estimation is not a "
            "clinical diagnosis. Always follow your healthcare provider's guidance."
        )
    )
